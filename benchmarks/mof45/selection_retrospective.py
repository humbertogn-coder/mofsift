#!/usr/bin/env python3
"""What would other selection rules have chosen from the completed pool of iteration 2?

    python benchmarks/mof45/selection_retrospective.py --source /path/to/MOF_3D_Generator --out DIR

In its third iteration the reference study chose 8 of 26 eligible frameworks for DFT, and later
computed the other 18 as well. The pool is therefore complete: for every framework the outcome
of its DFT calculation (an accepted gap, or no label) and its cost in core-hours are known. This
script asks, on that one pool and with the predictions the study had when it chose, what
different rules would have selected under the caps that were in force (at most 4 frameworks per
net, 2 per metal, 4 per substituent), and what those batches contain.

Rules compared, all applied with ``mofsift.select`` to the archived predictions of iteration 2:

* ``acquisition``: the score of the study (it must give the batch the study computed);
* ``greedy_mean``: the lowest predicted gap;
* ``lcb``: the lowest ``mu - kappa * sigma_tree``;
* random selection, in three well-defined senses: any 8 of the 26 (hypergeometric, the reference
  the study used); a batch drawn uniformly from the batches of 8 that satisfy the caps (exact, by
  enumerating all batches when their number is within ``--max-batches``); and the strategy
  ``random`` of mofsift, a random order walked under the caps, which can end with fewer than 8
  rows (seeded Monte Carlo, reported with its standard error and the number of draws).

Counted for each batch: frameworks with an accepted gap below each threshold, accepted labels,
frameworks without a label, and core-hours, with the failed calculations included.

Inputs: the benchmark manifest (outcomes and cost per framework, from the DFT tables and compute
logs of the study) and, from the reference repository, ``acquisition_ranking.csv`` and
``selection_rules.json`` of ``data/al/iter2``. Nothing is written into the reference repository.

What this is not. It is one pool with one outcome. The predictions come from a model trained
with labels that earlier rounds of the same selection rule had produced. The outcome and the
cost of a framework were observed under the protocol of the campaign that computed it (the batch
of the study on one cluster with one 12 h period, the other 18 on another with a second period
where needed), so they are not properties of the framework alone. Several labels of the pool are
the gap of a spin sibling run (the result file counts them), and gaps near zero depend on the
occupation rule. A difference of one or two frameworks between rules is within what the choice
of the batch alone produces; see docs/candidate-selection.md.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import import_mof45 as source
import numpy as np
import pandas as pd
import replay_selection as archive

from mofsift.select import SelectConfig, select_table
from mofsift.select.batch import choose_batch

SCHEMA_VERSION = "1.0"
RESULT_NAME = "selection_retrospective_mof45.json"
ITERATION = 2
POOL_SPLITS = ("iteration_2", "pool_completion")
THRESHOLDS_EV = (0.5, 1.0)
MAX_BATCHES = 5_000_000
"""Largest number of batches that is enumerated; above it only the Monte Carlo estimate is made."""
DRAWS = 20_000
SEED = 20261224
NEAR_THRESHOLD_EV = 0.1
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
GROUP_COLUMNS = ("topology", "metal", "substituent")


class RetrospectiveError(RuntimeError):
    """The pool and the outcomes do not fit together."""


def _round(value: float, digits: int = 4) -> float:
    return float(round(float(value), digits))


def _key(threshold: float) -> str:
    return f"gap_below_{threshold:g}_eV"


# ----------------------------------------------------------------- the pool
def pool_table(ranking: pd.DataFrame, manifest: Mapping[str, Any]) -> pd.DataFrame:
    """The pool of the iteration with the DFT outcome and the cost of every framework.

    ``label`` is true for an accepted gap; ``gap_eV`` is missing without one and is never read
    as zero; ``core_h`` is the sum over all jobs of the framework, failed and timed-out jobs
    included.
    """
    frameworks = {f["id"]: f for f in manifest["frameworks"]}
    missing = [name for name in ranking.index if name not in frameworks]
    if missing:
        raise RetrospectiveError(f"no outcome in the manifest for {', '.join(missing[:5])}")
    outside = [name for name in ranking.index if frameworks[name]["split"] not in POOL_SPLITS]
    if outside:
        raise RetrospectiveError(f"not a framework of the pool: {', '.join(outside[:5])}")
    table = ranking.copy()
    records = [frameworks[name] for name in table.index]
    table["label"] = pd.array([bool(r["label"]["accepted"]) for r in records], dtype="boolean")
    gaps = [r["label"]["gap_eV"] if r["label"]["accepted"] else None for r in records]
    table["gap_eV"] = pd.array(gaps, dtype="Float64")
    cost = [None if r["cost"] is None else r["cost"]["core_h"] for r in records]
    if any(c is None for c in cost):
        raise RetrospectiveError("a framework of the pool has no cost record")
    table["core_h"] = pd.array(cost, dtype="Float64")
    table["label_from_sibling_run"] = pd.array(
        [r["label"]["run_kind"] == "sibling" for r in records], dtype="boolean"
    )
    table["split"] = pd.array([r["split"] for r in records], dtype="string")
    table["failure_class"] = pd.array(
        [(r.get("failure") or {}).get("class") if not r["label"]["accepted"] else None for r in records],
        dtype="string",
    )
    return table


def outcome_arrays(table: pd.DataFrame, thresholds: Sequence[float]) -> dict[str, np.ndarray]:
    """Per framework, as numbers that can be summed over a batch."""
    label = table["label"].to_numpy(dtype=bool)
    gap = table["gap_eV"].to_numpy(dtype=float, na_value=np.nan)
    out = {
        "labels": label.astype(float),
        "without_label": (~label).astype(float),
        "core_h": table["core_h"].to_numpy(dtype=float),
    }
    for threshold in thresholds:
        out[_key(threshold)] = (label & (gap < threshold)).astype(float)  # NaN < x is false: no label, no hit
    return out


def batch_metrics(outcomes: Mapping[str, np.ndarray], rows: Sequence[int]) -> dict[str, Any]:
    """Counts and cost of the batch made of the rows at the positions ``rows``."""
    rows = list(rows)
    found: dict[str, Any] = {"rows": len(rows)}
    for name, values in outcomes.items():
        total = math.fsum(values[rows])
        found[name] = _round(total, 1) if name == "core_h" else round(total)
    found["core_h_per_label"] = _round(found["core_h"] / found["labels"], 1) if found["labels"] else None
    return found


# ------------------------------------------------------------- exact random
def hypergeometric_pmf(population: int, successes: int, draws: int) -> dict[int, float]:
    """P(X = x) for the number of successes among ``draws`` rows taken without replacement."""
    if not 0 <= successes <= population or not 0 <= draws <= population:
        raise ValueError("need 0 <= successes <= population and 0 <= draws <= population")
    total = math.comb(population, draws)
    low, high = max(0, draws - (population - successes)), min(draws, successes)
    return {
        x: math.comb(successes, x) * math.comb(population - successes, draws - x) / total
        for x in range(low, high + 1)
    }


def tail_at_least(pmf: Mapping[int, float], value: float) -> float:
    return math.fsum(p for x, p in pmf.items() if x >= value)


def tail_at_most(pmf: Mapping[int, float], value: float) -> float:
    return math.fsum(p for x, p in pmf.items() if x <= value)


def all_batches(population: int, size: int) -> np.ndarray:
    """Every subset of ``size`` positions out of ``population``, one per row (lexicographic order)."""
    count = math.comb(population, size)
    flat = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(population), size)),
        dtype=np.uint8 if population <= 255 else np.int32,
        count=count * size,
    )
    return flat.reshape(count, size)


def within_caps(
    batches: np.ndarray, groups: Mapping[str, Sequence[Any]], caps: Mapping[str, int]
) -> np.ndarray:
    """Mask of the batches in which no value of a capped column appears more often than its cap."""
    allowed = np.ones(len(batches), dtype=bool)
    for column, cap in caps.items():
        values = np.asarray([str(v) for v in groups[column]])
        for value in sorted(set(values)):
            member = (values == value)[batches]
            allowed &= member.sum(axis=1) <= cap
    return allowed


def count_distribution(values: np.ndarray) -> dict[str, Any]:
    """Exact distribution of a count over equally likely batches."""
    found = Counter(round(float(v)) for v in values)
    total = len(values)
    return {
        "mean": _round(float(np.mean(values))),
        "pmf": {str(x): _round(found[x] / total, 6) for x in sorted(found)},
        "batches": {str(x): found[x] for x in sorted(found)},
    }


def cost_distribution(values: np.ndarray) -> dict[str, Any]:
    return {
        "mean": _round(float(np.mean(values)), 1),
        "sd": _round(float(np.std(values)), 1),
        "min": _round(float(np.min(values)), 1),
        "max": _round(float(np.max(values)), 1),
        "quantiles": {f"{q:g}": _round(float(np.quantile(values, q)), 1) for q in QUANTILES},
    }


def enumerate_random(
    outcomes: Mapping[str, np.ndarray],
    groups: Mapping[str, Sequence[Any]],
    caps: Mapping[str, int],
    size: int,
    names: Sequence[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Exact distributions over all batches and over the batches within the caps.

    Returns the summary and, for both sets, the value of every outcome for every batch (used to
    place a strategy within the distribution).
    """
    batches = all_batches(len(names), size)
    allowed = within_caps(batches, groups, caps)
    per_batch = {name: values[batches].sum(axis=1) for name, values in outcomes.items()}
    capped = {name: values[allowed] for name, values in per_batch.items()}

    def summary(values: Mapping[str, np.ndarray], count: int) -> dict[str, Any]:
        out: dict[str, Any] = {"batches": count, "method": "exact: every batch enumerated"}
        for name, column in values.items():
            out[name] = cost_distribution(column) if name == "core_h" else count_distribution(column)
        return out

    feasible = batches[allowed]
    in_every = (
        [names[i] for i in range(len(names)) if (feasible == i).any(axis=1).all()] if len(feasible) else []
    )
    result = {
        "any_batch": summary(per_batch, len(batches)),
        "within_caps": {
            **summary(capped, int(allowed.sum())),
            "frameworks_in_every_batch": in_every,
            "share_of_all_batches": _round(float(allowed.mean()), 6),
        },
    }
    return result, per_batch, capped


# -------------------------------------------------------- Monte Carlo random
def random_walks(
    names: Sequence[str],
    outcomes: Mapping[str, np.ndarray],
    groups: Mapping[str, Sequence[Any]],
    caps: Mapping[str, int],
    size: int,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    """The strategy ``random`` of mofsift, repeated: a uniformly random order walked under the caps.

    Every mean is given with its standard error (sample standard deviation over the square root
    of the number of draws). A walk can end with fewer than ``size`` rows when the caps leave no
    further row; such batches are counted as they are, and their share is reported.
    """
    rng = np.random.default_rng(seed)
    position = {name: i for i, name in enumerate(names)}
    group_maps = {c: {name: str(groups[c][i]) for i, name in enumerate(names)} for c in caps}
    collected: dict[str, list[float]] = {name: [] for name in outcomes}
    sizes = []
    for _ in range(draws):
        order = [names[i] for i in rng.permutation(len(names))]
        batch = choose_batch(order, batch_size=size, caps=caps, groups=group_maps)
        rows = [position[name] for name in batch.picked]
        sizes.append(len(rows))
        for name, values in outcomes.items():
            collected[name].append(math.fsum(values[rows]))

    def estimate(values: Sequence[float], digits: int) -> dict[str, float]:
        data = np.asarray(values, dtype=float)
        error = float(np.std(data, ddof=1) / math.sqrt(len(data))) if len(data) > 1 else float("nan")
        return {"mean": _round(float(data.mean()), digits), "standard_error": _round(error, digits)}

    complete = np.asarray(sizes) >= size
    out: dict[str, Any] = {
        "method": "Monte Carlo: a uniformly random order walked under the caps (the strategy 'random')",
        "draws": draws,
        "seed": seed,
        "complete_batches": estimate(complete.astype(float), 4),
        "rows": estimate(sizes, 4),
    }
    for name, values in collected.items():
        out[name] = estimate(values, 1 if name == "core_h" else 4)
    return out


# ---------------------------------------------------------------- strategies
def strategy_settings(
    rules: Mapping[str, Any], table: pd.DataFrame, *, caps: bool
) -> dict[str, SelectConfig]:
    """The rules compared, as select settings on the columns of the archive."""
    acquisition = archive.settings(rules, table, net_cap="recorded" if caps else None)
    limits = dict(acquisition.caps) if caps else {}
    common = {"enabled": True, "batch_size": int(rules["n"]), "caps": limits, "require_filter_pass": False}
    return {
        "acquisition": acquisition.model_copy(update={"caps": limits, "forced": []}),
        "greedy_mean": SelectConfig(strategy="greedy", column="mu", direction="minimise", **common),
        "lcb": SelectConfig(
            strategy="lcb",
            mean_column="mu",
            spread_column=f"sigma_{rules['sigma']}",
            kappa=float(rules["kappa"]),
            **common,
        ),
    }


DESCRIPTIONS = {
    "acquisition": "mu - kappa * sigma_tree - alpha / max(1, N_net) + beta * I_ood, lowest first (the study)",
    "greedy_mean": "mu, lowest first",
    "lcb": "mu - kappa * sigma_tree, lowest first",
}


def run_strategies(
    table: pd.DataFrame,
    rules: Mapping[str, Any],
    outcomes: Mapping[str, np.ndarray],
    *,
    caps: bool,
) -> dict[str, dict[str, Any]]:
    position = {name: i for i, name in enumerate(table.index)}
    predictors = table.drop(columns=[archive.SCORE_COLUMN], errors="ignore")
    found = {}
    for name, settings in strategy_settings(rules, table, caps=caps).items():
        out = select_table(predictors, settings).table
        chosen = list(out[out["select_selected"]].sort_values("select_batch_position").index)
        found[name] = {
            "rule": DESCRIPTIONS[name],
            "batch": chosen,
            "complete": len(chosen) >= settings.batch_size,
            **batch_metrics(outcomes, [position[c] for c in chosen]),
        }
        if len(chosen) < settings.batch_size:  # the walk does not go back: the caps can leave it short
            passed = out[out["select_reason"].str.startswith("not selected: cap reached")]
            found[name]["rows_passed_over_by_a_cap"] = len(passed)
    return found


def place(metrics: Mapping[str, Any], per_batch: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Where a batch lies among equally likely batches: shares at least as good, and at most as costly."""
    out = {}
    for name, values in per_batch.items():
        if name == "core_h":
            out["share_of_batches_costing_no_more"] = _round(
                float((values <= metrics[name] + 1e-9).mean()), 4
            )
        elif name == "without_label":
            out["share_of_batches_with_no_more_without_label"] = _round(
                float((values <= metrics[name]).mean()), 4
            )
        else:
            out[f"share_of_batches_with_at_least_as_many_{name}"] = _round(
                float((values >= metrics[name]).mean()), 4
            )
    return out


# ------------------------------------------------------------------ analysis
def analyse(
    tree: source.SourceTree,
    manifest: Mapping[str, Any],
    *,
    thresholds: Sequence[float] = THRESHOLDS_EV,
    draws: int = DRAWS,
    seed: int = SEED,
    max_batches: int = MAX_BATCHES,
) -> dict[str, Any]:
    """The comparison, as the content of the result file."""
    base = archive.folder(ITERATION)
    rules = archive.read_rules(tree, ITERATION)
    ranking = archive.read_frame(tree, f"{base}/acquisition_ranking.csv")
    archived_batch = list(archive.read_frame(tree, f"{base}/selected_batch.csv").index)
    table = pool_table(ranking, manifest)
    names = [str(name) for name in table.index]
    size = int(rules["n"])
    outcomes = outcome_arrays(table, thresholds)
    caps = dict(archive.settings(rules, table).caps)
    groups = {column: table[column].tolist() for column in caps}

    with_caps = run_strategies(table, rules, outcomes, caps=True)
    without_caps = run_strategies(table, rules, outcomes, caps=False)
    if with_caps["acquisition"]["batch"] != archived_batch:
        raise RetrospectiveError("the acquisition rule does not give the archived batch of the iteration")

    population = len(names)
    n_batches = math.comb(population, size)
    random: dict[str, Any] = {"batches_of_this_size": n_batches}
    hits = {name: round(float(values.sum())) for name, values in outcomes.items() if name != "core_h"}
    random["hypergeometric"] = {
        name: {
            "in_pool": count,
            "expected": _round(size * count / population),
            "pmf": {str(x): _round(p, 6) for x, p in hypergeometric_pmf(population, count, size).items()},
        }
        for name, count in hits.items()
    }
    if n_batches <= max_batches:
        exact, per_batch, capped = enumerate_random(outcomes, groups, caps, size, names)
        random.update(exact)
        for found in with_caps.values():
            found["among_batches_within_caps"] = place(found, capped)
            found["among_all_batches"] = place(found, per_batch)
        for found in without_caps.values():
            found["among_all_batches"] = place(found, per_batch)
    else:
        random["any_batch"] = random["within_caps"] = None
        random["not_enumerated"] = f"{n_batches} batches exceed the limit of {max_batches}"
    random["walk_under_caps"] = random_walks(names, outcomes, groups, caps, size, draws, seed)

    # the number the study reports for its prospective test, derived again from the data
    study = with_caps["acquisition"]
    prospective = {}
    for threshold in thresholds:
        key = _key(threshold)
        pmf = hypergeometric_pmf(population, hits[key], size)
        prospective[key] = {
            "in_pool": hits[key],
            "in_selected_batch": study[key],
            "expected_at_random": _round(size * hits[key] / population),
            "probability_random_at_least_as_many": _round(tail_at_least(pmf, study[key])),
        }
    pmf = hypergeometric_pmf(population, hits["labels"], size)
    prospective["labels"] = {
        "in_pool": hits["labels"],
        "in_selected_batch": study["labels"],
        "expected_at_random": _round(size * hits["labels"] / population),
        "probability_random_at_least_as_many": _round(tail_at_least(pmf, study["labels"])),
    }

    label = table["label"].to_numpy(dtype=bool)
    gap = table["gap_eV"].to_numpy(dtype=float, na_value=np.nan)
    in_batch = np.array([name in set(archived_batch) for name in names])
    core_h = outcomes["core_h"]
    pool = {
        "frameworks": population,
        "labels": int(label.sum()),
        "without_label": int((~label).sum()),
        "without_label_by_class": dict(sorted(Counter(table["failure_class"].dropna()).items())),
        **{_key(t): hits[_key(t)] for t in thresholds},
        "labels_from_a_spin_sibling_run": int(table["label_from_sibling_run"].sum()),
        "labels_within_0.1_eV_of_a_threshold": {
            _key(t): int((label & (np.abs(gap - t) <= NEAR_THRESHOLD_EV)).sum()) for t in thresholds
        },
        "core_h": _round(math.fsum(core_h), 1),
        "core_h_without_label": _round(math.fsum(core_h[~label]), 1),
        "core_h_selected_batch": _round(math.fsum(core_h[in_batch]), 1),
        "core_h_other_frameworks": _round(math.fsum(core_h[~in_batch]), 1),
        "mean_core_h_selected_batch": _round(float(core_h[in_batch].mean()), 1),
        "mean_core_h_other_frameworks": _round(float(core_h[~in_batch].mean()), 1),
        "by_metal": {
            str(metal): {
                "frameworks": int((table["metal"] == metal).sum()),
                **{
                    _key(t): int(outcomes[_key(t)][(table["metal"] == metal).to_numpy(dtype=bool)].sum())
                    for t in thresholds
                },
            }
            for metal in sorted(set(table["metal"]))
        },
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": "Retrospective comparison of selection rules on the completed pool of iteration 2",
        "generated_by": "benchmarks/mof45/selection_retrospective.py",
        "source": tree.describe(),
        "manifest": {
            "benchmark": manifest["benchmark"]["name"],
            "commit": manifest["source"]["commit"],
            "sha256": hashlib.sha256(source.to_json(manifest).encode("utf-8")).hexdigest(),
        },
        "attribution": {
            "data": "C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena, Active learning for low-band-gap "
            "3D metal-organic frameworks (code and data)",
            "files": "data/al/iter2 (predictions, ranking, settings); DFT outcomes and compute logs "
            "through the MOF45 manifest",
            "licence": "CC-BY-4.0",
            "changes": "Names of frameworks were copied; every count, sum and probability is new.",
        },
        "settings": {
            "iteration": ITERATION,
            "batch_size": size,
            "caps": caps,
            "constants": {k: rules[k] for k in ("kappa", "alpha", "beta")},
            "labels_per_net": dict(sorted(rules["n_topo_labels"].items())),
            "thresholds_eV": list(thresholds),
            "cost_unit": "core-hours (cores x wall-clock hours of every job, failed jobs included)",
        },
        "pool": pool,
        "strategies_within_caps": with_caps,
        "strategies_without_caps": without_caps,
        "random": random,
        "prospective_test_of_the_study": prospective,
    }


# -------------------------------------------------------------------- tables
def markdown_tables(result: Mapping[str, Any]) -> dict[str, str]:
    """The tables of docs/candidate-selection.md."""
    thresholds = result["settings"]["thresholds_eV"]
    keys = [_key(t) for t in thresholds]
    head = (
        "| Rule | Rows | "
        + " | ".join(f"Gap < {t:g} eV" for t in thresholds)
        + " | Labels | Without a label | Core-hours | Core-hours per label |"
    )
    rule = "|---|" + "---|" * (len(keys) + 5)
    size = result["settings"]["batch_size"]

    def number(value: float | None) -> str:
        return "-" if value is None else f"{value:,.0f}"

    def strategy_rows(block: Mapping[str, Any]) -> list[str]:
        return [
            f"| `{name}` | {found['rows']} | "
            + " | ".join(str(found[k]) for k in keys)
            + f" | {found['labels']} | {found['without_label']} | {number(found['core_h'])} "
            f"| {number(found['core_h_per_label'])} |"
            for name, found in block.items()
        ]

    random = result["random"]
    lines = [head, rule, *strategy_rows(result["strategies_within_caps"])]
    capped = random.get("within_caps")
    if capped:
        lines.append(
            f"| random batch within the caps (mean of {capped['batches']:,} batches) | {size} | "
            + " | ".join(f"{capped[k]['mean']:.2f}" for k in keys)
            + f" | {capped['labels']['mean']:.2f} | {capped['without_label']['mean']:.2f} "
            f"| {number(capped['core_h']['mean'])} | |"
        )
    hyper = random["hypergeometric"]
    any_batch = random.get("any_batch")
    lines.append(
        f"| any {size} of the {result['pool']['frameworks']} (expectation) | {size} | "
        + " | ".join(f"{hyper[k]['expected']:.2f}" for k in keys)
        + f" | {hyper['labels']['expected']:.2f} | {hyper['without_label']['expected']:.2f} "
        f"| {number(any_batch['core_h']['mean']) if any_batch else '-'} | |"
    )
    tables = {"strategies": "\n".join(lines)}
    tables["without_caps"] = "\n".join([head, rule, *strategy_rows(result["strategies_without_caps"])])
    if capped:
        first = keys[0]
        rows = [
            f"| Batches within the caps with this many frameworks below {thresholds[0]:g} eV | "
            + " | ".join(capped[first]["batches"])
            + " |",
            "|---|" + "---|" * len(capped[first]["batches"]),
            "| Number of batches | " + " | ".join(f"{n:,}" for n in capped[first]["batches"].values()) + " |",
            "| Share | " + " | ".join(f"{p:.3f}" for p in capped[first]["pmf"].values()) + " |",
        ]
        tables["within_caps"] = "\n".join(rows)
    walk = random["walk_under_caps"]
    tables["walk"] = "\n".join(
        [
            "| Quantity | Mean | Standard error |",
            "|---|---|---|",
            f"| Batches that reach {size} rows (share) "
            f"| {walk['complete_batches']['mean']:.4f} | {walk['complete_batches']['standard_error']:.4f} |",
            f"| Rows in the batch | {walk['rows']['mean']:.3f} | {walk['rows']['standard_error']:.3f} |",
            *(
                f"| Gap < {t:g} eV | {walk[k]['mean']:.3f} | {walk[k]['standard_error']:.3f} |"
                for t, k in zip(thresholds, keys, strict=True)
            ),
            f"| Labels | {walk['labels']['mean']:.3f} | {walk['labels']['standard_error']:.3f} |",
            f"| Core-hours | {walk['core_h']['mean']:,.0f} | {walk['core_h']['standard_error']:,.0f} |",
        ]
    )
    return tables


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retrospective comparison of selection rules on the completed pool of iteration 2."
    )
    parser.add_argument("--source", required=True, help="local checkout of the reference repository")
    parser.add_argument(
        "--commit", default=None, help="commit, tag or branch to read (default: the commit of the manifest)"
    )
    parser.add_argument(
        "--worktree", action="store_true", help="read the checked-out files instead of the git objects"
    )
    parser.add_argument(
        "--manifest", default=str(source.HERE / source.MANIFEST_NAME), help="benchmark manifest (JSON)"
    )
    parser.add_argument("--draws", type=int, default=DRAWS, help=f"Monte Carlo draws (default {DRAWS})")
    parser.add_argument("--seed", type=int, default=SEED, help=f"seed of the Monte Carlo (default {SEED})")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=MAX_BATCHES,
        help=f"enumerate all batches only up to this number (default {MAX_BATCHES})",
    )
    parser.add_argument("--out", help="folder for the result file")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        commit = args.commit or manifest["source"]["commit"]
        tree = source.open_source(args.source, commit, worktree=args.worktree)
        result = analyse(tree, manifest, draws=args.draws, seed=args.seed, max_batches=args.max_batches)
    except (source.BenchmarkError, RetrospectiveError, OSError, KeyError, ValueError) as err:
        print(f"selection_retrospective: {err}", file=sys.stderr)
        return 1
    print(f"commit read: {result['source']['commit']} ({result['source']['read_from']})")
    for name, text in markdown_tables(result).items():
        print(f"\n<!-- table:{name} -->\n{text}")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / RESULT_NAME).write_text(source.to_json(result), encoding="utf-8", newline="\n")
        print(f"\nwrote {out / RESULT_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
