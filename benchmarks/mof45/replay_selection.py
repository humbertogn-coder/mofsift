#!/usr/bin/env python3
"""Replay the three batch selections of the reference study with the select stage of mofsift.

    python benchmarks/mof45/replay_selection.py --source /path/to/MOF_3D_Generator --out DIR

The study selected three batches for DFT (11, 8 and 8 frameworks) with an acquisition score and
a walk under caps (``src/mofal/acquisition.py``, ``scripts/06_select_batch.py``). For each
iteration it archived, in ``data/al/iter<k>/``, the predictions of the model of that iteration
(``predictions.csv``, 131 candidates), the eligible pool sorted by score
(``acquisition_ranking.csv``), the batch (``selected_batch.csv``) and the settings
(``selection_rules.json``).

Running the script of the study again today would not give these batches: with ``--dft`` it
removes every framework of the present DFT table from the pool (the batch itself is in that
table now), counts the labels of the present table, and overwrites the archived files. This
replay therefore uses only what was known when each batch was chosen, and writes nothing into
the reference repository:

* the predictions and the settings archived for the iteration;
* the frameworks already sent to DFT, which are the batches of the earlier iterations;
* the number of accepted labels per net recorded in the settings (``n_topo_labels``).

It never reads a DFT result to make a selection. (The present DFT table is read once, after the
replay, only to count how many rows of each batch it now holds.)

Two replays per iteration, both made by ``mofsift.select.select_table`` with the strategy
``mofal_acquisition``:

``from_ranking``
    The archived ranking is the table. The score is computed again from its columns, the rows
    are ordered and the batch is chosen under the caps and forced rows of the settings.
``from_predictions``
    The archived predictions (all 131 candidates) are the table. The pool is formed by
    eligibility conditions in the filter language of mofsift: not already computed, and the
    rules of the settings (excluded node families, excluded combinations, largest cell). Then
    as above.

What is compared, and what "reproduced" means: the set of eligible rows equals the rows of the
archived ranking; the order of the rows by score equals the order of the archived ranking; the
batch equals ``selected_batch.csv`` row for row in the same order (which is the column
``selection_rank``); the scores are compared with the archived ``acquisition_score`` as
floating-point numbers read from the files, and the largest difference is reported. An iteration
is reproduced when pool, order and batch are identical in both replays.

The result (``selection_replay_mof45.json``; the copy in ``docs/data/`` is committed) holds
names of frameworks, settings and comparisons derived from files of ``data/al``, which the
reference repository releases under CC BY 4.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import import_mof45 as source
import numpy as np
import pandas as pd

from mofsift.select import SelectConfig, select_table

SCHEMA_VERSION = "1.0"
RESULT_NAME = "selection_replay_mof45.json"
ITERATIONS = (0, 1, 2)
DFT_TABLE = "data/dft/dft_results.csv"
SCORE_COLUMN = "acquisition_score"
NET_CAPS_TRIED: tuple[int | None, ...] = (2, 3, 4, 5, None)
"""Caps per net tried for iteration 0, whose cap was not recorded when the batch was chosen."""

SOURCE_LINES = {
    "score": "src/mofal/acquisition.py:21-25",
    "constants": "src/mofal/acquisition.py:17-18",
    "walk": "src/mofal/acquisition.py:28-61",
    "pool_and_label_counts": "scripts/06_select_batch.py:54-68",
    "files_written": "scripts/06_select_batch.py:75-81",
}
"""Where the reference repository defines what is replayed (line numbers at the commit read)."""


def folder(iteration: int) -> str:
    return f"data/al/iter{iteration}"


def _typed(values: list[str]) -> pd.Series:
    """One column of a CSV file: numbers, true/false or text; an empty cell is a missing value."""
    present = [v for v in values if v != ""]
    if present and all(v in ("True", "False") for v in present):
        return pd.Series([None if v == "" else v == "True" for v in values], dtype="boolean")
    try:
        # Python's float() reads a decimal number to the nearest double, whatever the CSV parser of
        # the installed pandas does; the comparison of scores below depends on it
        numbers = [float("nan") if v == "" else float(v) for v in values]
    except ValueError:
        return pd.Series([None if v == "" else v for v in values], dtype="string")
    mask = np.array([v == "" for v in values], dtype=bool)
    return pd.Series(pd.arrays.FloatingArray(np.where(mask, 0.0, np.array(numbers, dtype=float)), mask=mask))


def read_frame(tree: source.SourceTree, path: str) -> pd.DataFrame:
    """A table of the archive, indexed by framework name, with numbers read digit for digit."""
    rows = source.read_rows(tree, path, required=("name",))
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise source.BenchmarkError(f"{path}: the names are not unique")
    columns = [c for c in (rows[0] if rows else {}) if c != "name"]
    frame = pd.DataFrame({c: _typed([row[c] or "" for row in rows]) for c in columns})
    frame.index = pd.Index(names, dtype="string", name="id")
    return frame


def read_rules(tree: source.SourceTree, iteration: int) -> dict[str, Any]:
    path = f"{folder(iteration)}/selection_rules.json"
    rules = json.loads(tree.read_text(path))
    needed = ("n", "max_per_topology", "max_per_metal", "max_per_substituent", "kappa", "alpha", "beta")
    missing = [key for key in (*needed, "sigma", "forced", "n_topo_labels") if key not in rules]
    if missing:
        raise source.BenchmarkError(f"{path}: missing {', '.join(missing)}")
    return rules


def _quoted(text: str) -> str:
    if "'" in text or "\\" in text:
        raise source.BenchmarkError(f"cannot write {text!r} into an eligibility condition")
    return f"'{text}'"


def eligibility(rules: Mapping[str, Any], computed: Sequence[str]) -> list[str]:
    """The pool of ``scripts/06_select_batch.py:60-68`` as conditions in the filter language."""
    conditions = []
    if computed:
        conditions.append(f"id not in [{', '.join(_quoted(name) for name in computed)}]")
    families = rules.get("exclude_family") or []
    if families:
        conditions.append(f"node_family not in [{', '.join(_quoted(f) for f in families)}]")
    for combination in rules.get("exclude_combo") or []:
        family, topology, metal = combination.split(":")
        conditions.append(
            f"not (node_family == {_quoted(family)} and topology == {_quoted(topology)} "
            f"and metal == {_quoted(metal)})"
        )
    if rules.get("max_atoms"):  # the script applies the limit only when it is given and not zero
        conditions.append(f"n_atoms <= {int(rules['max_atoms'])}")
    return conditions


def settings(
    rules: Mapping[str, Any],
    table: pd.DataFrame,
    eligible: Sequence[str] = (),
    *,
    net_cap: int | str | None = "recorded",
) -> SelectConfig:
    """The select settings that restate the settings of one iteration."""
    caps: dict[str, int] = {}
    per_net = rules["max_per_topology"] if net_cap == "recorded" else net_cap
    if per_net is not None:
        caps["topology"] = int(per_net)
    caps["metal"] = int(rules["max_per_metal"])
    if "substituent" in table.columns:  # the walk of the study caps it only when the column exists
        caps["substituent"] = int(rules["max_per_substituent"])
    return SelectConfig(
        enabled=True,
        strategy="mofal_acquisition",
        batch_size=int(rules["n"]),
        batch=f"iteration-{rules.get('iteration', '')}",
        mean_column="mu",
        spread_column=f"sigma_{rules['sigma']}",
        ood_column="is_ood",
        kappa=float(rules["kappa"]),
        acquisition={
            "alpha": float(rules["alpha"]),
            "beta": float(rules["beta"]),
            "group_column": "topology",
            "labels_per_group": {str(k): int(v) for k, v in rules["n_topo_labels"].items()},
        },
        caps=caps,
        forced=[str(name) for name in rules["forced"] if name in table.index],
        forced_not_eligible="skip",  # the walk of the study leaves out a forced row that is not in the pool
        eligible=list(eligible),
        require_filter_pass=False,
    )


def _small(value: float) -> float:
    return float(f"{value:.3g}")


def compare(selected: pd.DataFrame, ranking: pd.DataFrame, batch: pd.DataFrame) -> dict[str, Any]:
    """One replay against the archived ranking and batch."""
    eligible = selected[selected["select_eligible"]]
    ranked = eligible[eligible["select_rank"].notna()].sort_values("select_rank")
    same_pool = set(eligible.index) == set(ranking.index)
    common = [name for name in ranking.index if name in ranked.index]
    ours = ranked.loc[common, "select_score"].to_numpy(dtype=float)
    archived = ranking.loc[common, SCORE_COLUMN].to_numpy(dtype=float)
    difference = np.abs(ours - archived)
    chosen = selected[selected["select_selected"]].sort_values("select_batch_position")
    position = batch["selection_rank"].astype(int).tolist() if "selection_rank" in batch.columns else None
    return {
        "eligible_rows": len(eligible),
        "pool_identical": same_pool,
        "scores_compared": len(common),
        "scores_identical": int((difference == 0.0).sum()),
        "score_max_abs_difference": _small(float(difference.max())) if len(difference) else None,
        "order_identical": list(ranked.index) == list(ranking.index),
        "batch_identical": list(chosen.index) == list(batch.index),
        "batch_if_different": None if list(chosen.index) == list(batch.index) else list(chosen.index),
        "archived_selection_rank_is_the_batch_order": position == list(range(1, len(batch) + 1)),
    }


def tie_report(ranking: pd.DataFrame) -> dict[str, Any]:
    """Whether two rows of an archived ranking have the same score (the study's sort had no tie-break)."""
    as_filed = ranking[SCORE_COLUMN].to_numpy(dtype=float)
    scores = np.sort(as_filed)
    gaps = np.diff(scores)
    return {
        "rows": len(scores),
        "rows_sharing_a_score": int(len(scores) - len(np.unique(scores))),
        "smallest_difference_between_two_scores": _small(float(gaps.min())) if len(gaps) else None,
        "file_sorted_by_score": bool((np.diff(as_filed) >= 0).all()),
    }


def replay_iteration(tree: source.SourceTree, iteration: int, computed: Sequence[str]) -> dict[str, Any]:
    """Both replays of one iteration; ``computed`` are the frameworks sent to DFT before it."""
    base = folder(iteration)
    rules = read_rules(tree, iteration)
    predictions = read_frame(tree, f"{base}/predictions.csv")
    ranking = read_frame(tree, f"{base}/acquisition_ranking.csv")
    batch = read_frame(tree, f"{base}/selected_batch.csv")
    conditions = eligibility(rules, computed)

    from_ranking = compare(
        select_table(ranking.drop(columns=SCORE_COLUMN), settings(rules, ranking)).table, ranking, batch
    )
    from_predictions = compare(
        select_table(predictions, settings(rules, predictions, conditions)).table, ranking, batch
    )
    not_computed = len(predictions) - len([name for name in computed if name in predictions.index])
    result: dict[str, Any] = {
        "iteration": iteration,
        "candidates": len(predictions),
        "already_computed": len(computed),
        "not_yet_computed": not_computed,
        "not_yet_computed_recorded": rules.get("n_not_yet_computed"),
        "eligible_recorded": rules.get("n_eligible"),
        "batch_size": int(rules["n"]),
        "caps": {
            "topology": rules["max_per_topology"],
            "metal": rules["max_per_metal"],
            "substituent": rules["max_per_substituent"],
        },
        "constants": {k: rules[k] for k in ("kappa", "alpha", "beta")},
        "spread_column": f"sigma_{rules['sigma']}",
        "forced": list(rules["forced"]),
        "labels_per_net": dict(sorted(rules["n_topo_labels"].items())),
        "eligibility_conditions": len(conditions),
        "archived_batch": list(batch.index),
        "ties_in_archived_ranking": tie_report(ranking),
        "from_ranking": from_ranking,
        "from_predictions": from_predictions,
    }
    shared = [c for c in ("mu", "sigma_tree") if c in ranking.columns and c in predictions.columns]
    result["predictions_file_against_ranking_file"] = {
        column: _small(
            float(
                np.abs(
                    predictions.loc[ranking.index, column].to_numpy(dtype=float)
                    - ranking[column].to_numpy(dtype=float)
                ).max()
            )
        )
        for column in shared
    }
    labels = f"{base}/training_labels.csv"
    if tree.exists(labels):  # added to the reference repository after tag v1.1
        names = read_frame(tree, labels).index
        counted = Counter(str(predictions.loc[name, "topology"]) for name in names)
        result["labels_per_net_from_training_labels"] = dict(sorted(counted.items()))
    else:
        result["labels_per_net_from_training_labels"] = None
    if iteration == 0:  # its cap per net was not recorded when the batch was chosen
        tried = {}
        for cap in NET_CAPS_TRIED:
            out = select_table(
                ranking.drop(columns=SCORE_COLUMN), settings(rules, ranking, net_cap=cap)
            ).table
            chosen = out[out["select_selected"]].sort_values("select_batch_position")
            tried["none" if cap is None else str(cap)] = list(chosen.index) == list(batch.index)
        result["net_cap_that_reproduces"] = tried
    result["reproduced"] = all(
        part[key]
        for part in (from_ranking, from_predictions)
        for key in ("pool_identical", "order_identical", "batch_identical")
    )
    return result


def replay(tree: source.SourceTree) -> dict[str, Any]:
    """The replay of the three iterations, as the content of the result file."""
    computed: list[str] = []
    iterations = []
    for iteration in ITERATIONS:
        found = replay_iteration(tree, iteration, list(computed))
        iterations.append(found)
        computed += found["archived_batch"]  # what the next iteration knew: these were sent to DFT
    # after the replay, and only for the statement on the script of the study
    today = set(read_frame(tree, DFT_TABLE).index) if tree.exists(DFT_TABLE) else None
    for found in iterations:
        found["batch_rows_in_the_present_dft_table"] = (
            None if today is None else len([name for name in found["archived_batch"] if name in today])
        )
    licence = source.licence_of("data/al/iter0/predictions.csv", source._licence_folders(tree))
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": "Replay of the three batch selections of the reference study with mofsift.select",
        "generated_by": "benchmarks/mof45/replay_selection.py",
        "source": tree.describe(),
        "attribution": {
            "data": "C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena, Active learning for low-band-gap "
            "3D metal-organic frameworks (code and data)",
            "files": "data/al/iter0, iter1, iter2: predictions.csv, acquisition_ranking.csv, "
            "selected_batch.csv, selection_rules.json",
            "licence": licence,
            "changes": "Names of frameworks and settings were copied; the comparisons are new.",
        },
        "reference_code": SOURCE_LINES,
        "strategy": "mofal_acquisition",
        "inputs_of_a_replay": [
            "predictions.csv and selection_rules.json of the iteration",
            "the batches of the earlier iterations (frameworks already sent to DFT)",
            "n_topo_labels of selection_rules.json (accepted labels per net at that time)",
        ],
        "iterations": iterations,
        "reproduced": all(found["reproduced"] for found in iterations),
    }


def markdown_table(result: Mapping[str, Any]) -> str:
    """The table of docs/candidate-selection.md."""
    lines = [
        "| Iteration | Batch | Forced | Caps net / metal / substituent | Eligible | Pool | Order | Batch "
        "| Largest score difference, ranking / predictions | Tied scores |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def word(first: bool, second: bool) -> str:
        return "identical" if first and second else "DIFFERENT"

    for found in result["iterations"]:
        a, b = found["from_ranking"], found["from_predictions"]
        caps = found["caps"]
        lines.append(
            f"| {found['iteration']} | {found['batch_size']} | {len(found['forced'])} "
            f"| {caps['topology']} / {caps['metal']} / {caps['substituent']} "
            f"| {b['eligible_rows']} of {found['not_yet_computed']} "
            f"| {word(a['pool_identical'], b['pool_identical'])} "
            f"| {word(a['order_identical'], b['order_identical'])} "
            f"| {word(a['batch_identical'], b['batch_identical'])} "
            f"| {a['score_max_abs_difference']:g} / {b['score_max_abs_difference']:g} "
            f"| {found['ties_in_archived_ranking']['rows_sharing_a_score']} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay the three batch selections of the reference study with mofsift.select."
    )
    parser.add_argument("--source", required=True, help="local checkout of the reference repository")
    parser.add_argument(
        "--commit", default=source.DEFAULT_COMMIT, help="commit, tag or branch to read (default: tag v1.1)"
    )
    parser.add_argument(
        "--worktree", action="store_true", help="read the checked-out files instead of the git objects"
    )
    parser.add_argument("--out", help="folder for the result file")
    args = parser.parse_args(argv)
    try:
        tree = source.open_source(args.source, args.commit, worktree=args.worktree)
        result = replay(tree)
    except source.BenchmarkError as err:
        print(f"replay_selection: {err}", file=sys.stderr)
        return 1
    print(f"commit read: {result['source']['commit']} ({result['source']['read_from']})")
    print(markdown_table(result))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / RESULT_NAME).write_text(source.to_json(result), encoding="utf-8", newline="\n")
        print(f"wrote {out / RESULT_NAME}")
    if not result["reproduced"]:
        print("replay_selection: at least one batch was NOT reproduced", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
