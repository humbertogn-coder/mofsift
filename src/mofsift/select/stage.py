"""The select stage: choose a batch among the eligible rows, and say why for every row.

Selection is not filtering. The filter step says which rows satisfy the conditions of the
user; this stage chooses a batch of a given size among them, under a strategy (how rows are
ranked) and constraints (caps per group, forced rows, a cost budget). Like every stage it only
adds columns: no row is removed, and every row gets ``select_selected``, ``select_reason`` and
a status.

What happens to a row, in this order:

1. **Eligibility.** A row with ``filter_pass`` false is not eligible (unless
   ``select.require_filter_pass`` is false), nor is a row for which a condition of
   ``select.eligible`` is false or undecided.
2. **Values.** An eligible row that lacks a value the strategy needs, a value in a capped
   column, or (with a budget) a cost, is not ranked. A missing value is never read as zero.
3. **Order.** The remaining rows are sorted by the score in the direction of the strategy,
   then by the columns of ``select.tie_break`` (ascending, missing last), then by the record
   ID. The order is total, so the same table gives the same batch.
4. **Batch.** :func:`mofsift.select.batch.choose_batch` takes the forced rows and walks the
   order under the caps and the budget.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from mofsift.filters import evaluate, missing_columns
from mofsift.select import strategies
from mofsift.select.batch import BUDGET, CAP, FORCED, FULL, Batch, BatchError, choose_batch
from mofsift.select.columns import COLUMNS
from mofsift.select.config import SelectConfig
from mofsift.select.cost import CostError, cost_of_rows, numeric_column
from mofsift.stages import STATUS_OK, STATUS_SKIPPED, check_contract, skip_all

if TYPE_CHECKING:  # the config module imports this package
    from mofsift.config import Config

STAGE = "select"
DISABLED = "the selection is disabled in the config (select.enabled: false)"
NOT_FILTER_PASS = "did not pass the filters"


class SelectError(ValueError):
    """The selection cannot be made on this table (a named column or a forced row is absent)."""


@dataclass
class SelectResult:
    table: pd.DataFrame
    summary: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def needed_columns(sel: SelectConfig) -> list[str]:
    """The numeric columns the strategy of ``sel`` computes its score from, in a fixed order."""
    strategy = sel.strategy
    if strategy in ("greedy", "per_cost"):
        return [sel.column]
    if strategy in ("lcb", "ucb"):
        return [sel.mean_column, sel.spread()]
    if strategy == "mofal_acquisition":
        return [sel.mean_column, sel.spread()]
    if strategy in ("pareto", "weighted_sum"):
        return [o.column for o in sel.objectives]
    if strategy == "maxmin":
        return list(sel.features)
    return []  # random


def direction_of(sel: SelectConfig) -> str:
    """Whether the smallest or the largest score is the best row under ``sel``."""
    return strategies.DIRECTIONS[sel.strategy] or sel.direction


def _require(table: pd.DataFrame, name: str, what: str) -> None:
    if name not in table.columns:
        close = difflib.get_close_matches(name, [str(c) for c in table.columns], n=1)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        raise SelectError(f"{what}: the table has no column {name!r}{hint}")


def _eligibility(table: pd.DataFrame, sel: SelectConfig) -> tuple[np.ndarray, list[str]]:
    """Mask of the eligible rows and, for the others, the conditions they do not satisfy."""
    n = len(table)
    eligible = np.ones(n, dtype=bool)
    why: list[list[str]] = [[] for _ in range(n)]
    if sel.require_filter_pass and "filter_pass" in table.columns:
        passed = table["filter_pass"].astype("boolean").fillna(True).to_numpy(dtype=bool)
        for i in np.flatnonzero(~passed):
            why[i].append(NOT_FILTER_PASS)
        eligible &= passed
    for expression in sel.eligible:
        expression = expression.strip()
        answer = evaluate(expression, table)
        undecided = answer.isna()
        missing = missing_columns(expression, table, undecided) if undecided.any() else None
        false = (~answer).fillna(False).to_numpy(dtype=bool)
        for i in np.flatnonzero(false):
            why[i].append(f"{expression} is false")
        if missing is not None:
            for i, names in zip(np.flatnonzero(undecided.to_numpy(dtype=bool)), missing, strict=True):
                tag = f"missing: {names}" if names else "division by zero or overflow"
                why[i].append(f"{expression} [{tag}]")
        eligible &= answer.fillna(False).to_numpy(dtype=bool)
    return eligible, ["; ".join(parts) for parts in why]


def _scores(
    table: pd.DataFrame, sel: SelectConfig, rows: np.ndarray, seed: int, cost: pd.Series | None
) -> np.ndarray:
    """Score of the rows at the positions ``rows`` (all of them have every value needed)."""
    part = table.iloc[rows]
    strategy = sel.strategy

    def values(name: str) -> np.ndarray:
        return numeric_column(part, name, "select").to_numpy()

    if strategy == "greedy":
        return strategies.greedy(values(sel.column))
    if strategy == "random":
        return strategies.random_scores([str(i) for i in part.index], seed)
    if strategy == "per_cost":
        assert cost is not None  # the config model requires a cost for this strategy
        return strategies.per_cost(values(sel.column), cost.to_numpy()[rows])
    if strategy == "lcb":
        return strategies.lower_confidence_bound(values(sel.mean_column), values(sel.spread()), sel.kappa)
    if strategy == "ucb":
        return strategies.upper_confidence_bound(values(sel.mean_column), values(sel.spread()), sel.kappa)
    if strategy == "mofal_acquisition":
        acq = sel.acquisition
        return strategies.mofal_acquisition(
            values(sel.mean_column),
            values(sel.spread()),
            part[acq.group_column].tolist(),
            part[sel.ood_column].tolist(),
            acq.labels_per_group,
            kappa=sel.kappa,
            alpha=acq.alpha,
            beta=acq.beta,
        )
    objectives = np.column_stack([values(o.column) for o in sel.objectives]) if sel.objectives else None
    directions = [o.direction for o in sel.objectives]
    if strategy == "weighted_sum":
        weights = [o.weight for o in sel.objectives]
        return strategies.weighted_sum(objectives, directions, weights, sel.normalisation)
    if strategy == "pareto":
        return strategies.pareto_fronts(objectives, directions).astype(float)
    raise SelectError(f"unknown strategy {strategy!r}")  # pragma: no cover  (the config model forbids it)


def _order(
    table: pd.DataFrame, rows: np.ndarray, scores: np.ndarray, direction: str, tie_break: list[str]
) -> np.ndarray:
    """The positions ``rows`` sorted from the best to the worst: score, tie-break columns, record ID."""
    frame = pd.DataFrame(
        {"_key": scores if direction == strategies.MINIMISE else -scores, "_id": table.index[rows]},
        index=rows,
    )
    keys = ["_key"]
    for k, name in enumerate(tie_break):
        frame[f"_tie{k}"] = table[name].to_numpy()[rows]
        keys.append(f"_tie{k}")
    keys.append("_id")
    return frame.sort_values(keys, kind="mergesort", na_position="last").index.to_numpy()


def _reason(outcome_kind: str, detail: str, rank: int | None, n_ranked: int) -> str:
    place = f"rank {rank} of {n_ranked}" if rank is not None else None
    if outcome_kind == FORCED:
        return "selected: forced" + (f" ({place})" if place else "")
    if outcome_kind == CAP:
        return f"not selected: cap reached ({detail})" + (f"; {place}" if place else "")
    if outcome_kind == BUDGET:
        return f"not selected: budget ({detail})" + (f"; {place}" if place else "")
    if outcome_kind == FULL:
        return f"not selected: the batch was full ({detail})" + (f"; {place}" if place else "")
    return f"selected: {place}"


def _floats(values: np.ndarray, present: np.ndarray) -> pd.arrays.FloatingArray:
    """A nullable float column: missing where ``present`` is false, never NaN and never zero."""
    values = np.asarray(values, dtype=float)
    return pd.arrays.FloatingArray(np.where(present, values, 0.0), mask=~np.asarray(present, dtype=bool))


def _maxmin_result(
    table: pd.DataFrame,
    features: np.ndarray,
    batch: Batch,
    ranked_rows: np.ndarray,
    local: dict[str, int],
    tie_break: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Scores and order of the ranked rows after a max-min selection.

    A row of the batch has the distance to the nearest row taken before it (none for the first
    one). Every other row has the distance to the nearest row of the batch. The order is the
    batch in the order it was taken, then the other rows from the farthest to the nearest.
    """
    scores = np.full(len(ranked_rows), np.nan)
    taken: list[int] = []
    for record in batch.picked:
        if record in local:
            k = local[record]
            scores[k] = strategies.distance_to_nearest(features, taken)[k]
            taken.append(k)
    rest = np.array([k for k in range(len(ranked_rows)) if k not in set(taken)], dtype=int)
    if len(rest):
        scores[rest] = strategies.distance_to_nearest(features, taken)[rest]
    tail = _order(table, ranked_rows[rest], -scores[rest], strategies.MINIMISE, tie_break)
    return scores, np.concatenate([ranked_rows[np.array(taken, dtype=int)], tail]).astype(int)


def run(table: pd.DataFrame, cfg: Config, workdir: str | Path | None = None) -> SelectResult:
    """Add the select columns to the filter table, following the ``select`` section of ``cfg``."""
    return select_table(table, cfg.select, seed=cfg.seed if cfg.select.seed is None else cfg.select.seed)


def select_table(table: pd.DataFrame, sel: SelectConfig, *, seed: int = 0) -> SelectResult:
    """Add the select columns to ``table`` (indexed by record ID) under the settings ``sel``.

    Raises :class:`SelectError` when a column or a forced row named in ``sel`` is not in the
    table, and ``FilterError`` for a condition of ``select.eligible`` that cannot be evaluated.
    """
    clash = [c for c in COLUMNS if c in table.columns]
    if clash:
        raise ValueError(
            f"the input table already has columns written by the select step: {', '.join(clash)}"
        )
    added = pd.DataFrame(
        {name: pd.Series(pd.NA, index=table.index, dtype=dtype) for name, dtype in COLUMNS.items()}
    )
    out = pd.concat([table, added], axis=1)
    if not sel.enabled:
        out = skip_all(out, STAGE, DISABLED).astype(COLUMNS)
        check_contract(table, out, STAGE)
        return SelectResult(out, {"enabled": False})
    if sel.batch_size is None:  # the config model requires it; a hand-made SelectConfig may not have it
        raise SelectError("select.batch_size is not set")

    n = len(table)
    ids = [str(i) for i in table.index]
    position = {record: i for i, record in enumerate(ids)}
    direction = direction_of(sel)
    needed = needed_columns(sel)
    acq = sel.acquisition
    presence = list(needed)  # columns that must hold a value for a row to be ranked
    if sel.strategy == "mofal_acquisition":
        presence += [acq.group_column, sel.ood_column]
    for name in presence:
        _require(table, name, f"select.strategy {sel.strategy}")
    for name in sel.caps:
        _require(table, name, "select.caps")
    for name in sel.tie_break:
        _require(table, name, "select.tie_break")
    unknown = [record for record in sel.forced if record not in position]
    if unknown:
        raise SelectError(f"select.forced: no row with the record ID {', '.join(unknown)}")
    try:
        for name in needed:
            numeric_column(table, name, f"select.strategy {sel.strategy}")
        cost, cost_source = cost_of_rows(table, sel.cost)
    except CostError as err:
        raise SelectError(str(err)) from err

    eligible, why_not = _eligibility(table, sel)

    # rows that lack a value: of the strategy, of a capped column, or (with a budget) a cost
    lacking: list[list[str]] = [[] for _ in range(n)]
    for name in dict.fromkeys([*presence, *sel.caps]):
        for i in np.flatnonzero(table[name].isna().to_numpy(dtype=bool)):
            lacking[i].append(name)
    if cost is not None and (sel.cost.budget is not None or sel.strategy == "per_cost"):
        usable = cost.notna() if sel.strategy != "per_cost" else cost > 0
        for i in np.flatnonzero(~usable.to_numpy(dtype=bool)):
            lacking[i].append("the cost" if sel.strategy != "per_cost" else "the cost (it must be positive)")
    complete = np.array([not names for names in lacking], dtype=bool)

    forced = list(sel.forced)
    left_out: dict[str, str] = {}
    for record in list(forced):
        i = position[record]
        if eligible[i]:
            continue
        if sel.forced_not_eligible == "error":
            raise SelectError(
                f"select.forced: {record} is not eligible ({why_not[i]}). Remove it from the list, "
                "change the condition, or set select.forced_not_eligible: skip"
            )
        forced.remove(record)
        left_out[record] = why_not[i]

    ranked_rows = np.flatnonzero(eligible & complete)
    features = None
    try:
        if sel.strategy == "maxmin":
            raw = np.column_stack([numeric_column(table, f, "select").to_numpy() for f in sel.features])
            features = strategies.standardise(raw[ranked_rows], sel.standardisation)
            scores = np.full(len(ranked_rows), np.nan)
            order = ranked_rows  # decided pick by pick, below
        else:
            scores = _scores(table, sel, ranked_rows, seed, cost)
            if not np.isfinite(scores).all():
                raise SelectError(
                    f"select.strategy {sel.strategy}: the score of {int((~np.isfinite(scores)).sum())} "
                    "row(s) is not a finite number"
                )
            order = _order(table, ranked_rows, scores, direction, sel.tie_break)
    except (CostError, ValueError) as err:
        if isinstance(err, SelectError):
            raise
        raise SelectError(f"select.strategy {sel.strategy}: {err}") from err

    cost_map = {ids[i]: float(v) for i, v in enumerate(cost.to_numpy())} if cost is not None else None
    groups = {
        name: {ids[i]: v for i, v in enumerate(table[name].tolist()) if not pd.isna(v)} for name in sel.caps
    }
    reorder = None
    local = {ids[row]: k for k, row in enumerate(ranked_rows)}  # record ID -> row of `features`
    if features is not None:

        def reorder(remaining: list[str], picked: list[str]) -> list[str]:
            chosen = [local[r] for r in picked if r in local]
            rows = np.array([local[r] for r in remaining], dtype=int)
            if chosen:  # the row farthest from everything chosen so far comes first
                key = -strategies.distance_to_nearest(features, chosen)[rows]
            else:  # nothing to be far from yet: start from the most central row
                key = strategies.distance_to_centre(features)[rows]
            best_first = _order(table, ranked_rows[rows], key, strategies.MINIMISE, sel.tie_break)
            return [ids[i] for i in best_first]

    try:
        batch = choose_batch(
            [ids[i] for i in order],
            batch_size=sel.batch_size,
            caps=sel.caps,
            groups=groups,
            forced=forced,
            cost=cost_map,
            budget=sel.cost.budget,
            unit=sel.cost.unit or "",
            reorder=reorder,
        )
    except BatchError as err:
        raise SelectError(f"select: {err}") from err

    if features is not None:
        scores, order = _maxmin_result(table, features, batch, ranked_rows, local, sel.tie_break)

    rank = np.zeros(n, dtype=np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    score_of = np.full(n, np.nan)
    score_of[ranked_rows] = scores
    n_ranked = len(order)

    selected = np.zeros(n, dtype=bool)
    batch_position = np.zeros(n, dtype=np.int64)
    reason = [""] * n
    status_ok = np.zeros(n, dtype=bool)
    for i, record in enumerate(ids):
        outcome = batch.outcomes.get(record)
        if outcome is not None:
            status_ok[i] = True
            selected[i] = outcome.selected
            reason[i] = _reason(outcome.kind, outcome.detail, int(rank[i]) or None, n_ranked)
        elif record in left_out:
            reason[i] = f"not selected: forced, but not eligible ({left_out[record]})"
        elif not eligible[i]:
            reason[i] = f"not eligible: {why_not[i]}"
        else:
            reason[i] = f"not ranked: missing value in {', '.join(lacking[i])}"
    for k, record in enumerate(batch.picked, start=1):
        batch_position[position[record]] = k

    has_score = np.isfinite(score_of)
    out["select_selected"] = pd.array(selected, dtype="boolean")
    out["select_eligible"] = pd.array(eligible, dtype="boolean")
    out["select_score"] = _floats(score_of, has_score)
    out["select_rank"] = pd.arrays.IntegerArray(rank, mask=rank == 0)
    out["select_batch_position"] = pd.arrays.IntegerArray(batch_position, mask=batch_position == 0)
    out["select_strategy"] = sel.strategy
    out["select_batch"] = pd.Series(np.where(selected, sel.batch, None), index=table.index, dtype="string")
    out["select_reason"] = pd.Series(reason, index=table.index, dtype="string")
    if cost is not None:
        out["select_cost"] = _floats(cost.to_numpy(), cost.notna().to_numpy())
        out["select_cost_unit"] = sel.cost.unit
    out["select_status"] = np.where(status_ok, STATUS_OK, STATUS_SKIPPED)
    out["select_skip_reason"] = pd.Series(
        [None if ok else text for ok, text in zip(status_ok, reason, strict=True)],
        index=table.index,
        dtype="string",
    )
    out = out.astype(COLUMNS)
    check_contract(table, out, STAGE)

    ranked_scores = score_of[order]
    finite = ranked_scores[np.isfinite(ranked_scores)]
    tied = int(len(finite) - len(np.unique(finite)))
    kinds = [o.kind for o in batch.outcomes.values()]
    summary: dict[str, Any] = {
        "enabled": True,
        "strategy": sel.strategy,
        "direction": direction,
        "batch": sel.batch,
        "batch_size": sel.batch_size,
        "selected": len(batch.picked),
        "complete": batch.complete,
        "forced": len(forced),
        "forced_left_out": sorted(left_out),
        "rows": n,
        "eligible": int(eligible.sum()),
        "not_eligible": int((~eligible).sum()),
        "ranked": n_ranked,
        "missing_value": sum(1 for text in reason if text.startswith("not ranked")),
        "passed_over": {
            "cap": kinds.count(CAP),
            "budget": kinds.count(BUDGET),
            "batch_full": kinds.count(FULL),
        },
        "rows_sharing_a_score": tied,
        "tie_break": [*sel.tie_break, "id"],
        "caps": {
            name: {"cap": cap, "in_batch": batch.counts.get(name, {})} for name, cap in sel.caps.items()
        },
        "selected_ids": list(batch.picked),
        "cost": None,
    }
    if sel.strategy == "random":
        summary["seed"] = seed
    if cost is not None:
        summary["cost"] = {
            "unit": sel.cost.unit,
            "source": cost_source,
            "batch_total": batch.cost,
            "batch_rows_without_cost": batch.n_without_cost,
            "budget": sel.cost.budget,
        }
    warnings = []
    if not batch.complete:
        warnings.append(
            f"the batch has {len(batch.picked)} of {sel.batch_size} rows: the constraints leave no "
            "further eligible row (see select_reason)"
        )
    if left_out:
        warnings.append(
            f"forced row(s) left out because they are not eligible: {', '.join(sorted(left_out))}"
        )
    if batch.n_without_cost:
        warnings.append(
            f"{batch.n_without_cost} row(s) of the batch have no cost; the batch total leaves them out"
        )
    return SelectResult(out, summary, warnings)
