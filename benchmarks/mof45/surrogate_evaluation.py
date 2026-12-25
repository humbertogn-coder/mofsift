#!/usr/bin/env python3
"""What the archived surrogate predictions of the reference study say against its DFT labels.

    python benchmarks/mof45/surrogate_evaluation.py --source /path/to/MOF_3D_Generator --out DIR

The study archived, for each of its four surrogate models (``data/al/iter0`` to ``iter3``), the
prediction for all 131 candidates (``predictions.csv``: ``mu``, ``sigma_tree``, ``sigma_seed``,
the applicability flag) and, for the models 1 to 3, the DFT labels that had been added to the
training table (``training_labels.csv``). Together with the 36 accepted DFT gaps of the benchmark
(``manifest.json``) this allows a purely retrospective evaluation. **Nothing is trained here**: the
training table of the study (QMOF) is not needed and is not used.

What is computed, each time with the number of labels and intervals:

1. the error of each model on the labels that were **not** in its training table (for model 0
   these are all 36; for the later models 30, 25 and 18);
2. the frozen model 0 against each retrained model **on the same rows**: on the labels neither
   of the two had seen, and on all 36 labels (where the retrained model has seen some of them,
   which is stated);
3. how the archived spreads relate to the absolute errors;
4. the errors inside and outside the applicability flag;
5. trivial baselines on the same rows. The mean of the training database is not available without
   the QMOF table; what the archive gives is used instead: the mean of the DFT labels known at the
   time (overall and per metal; none exists for model 0), the mean of the evaluated labels
   themselves (not available beforehand; it bounds what any constant can do), and, for the 18
   frameworks of the pool completion, the QMOF median of the metal that the study archived.

What limits every number (also written into the result):

* 36 labels of 4 metals, 3 nets and 8 linkers; the frameworks were **chosen** by the acquisition
  rule, by hand or by the pool completion. They are not a random sample of the 131 candidates.
* 13 of the 36 gaps are those of a spin sibling run (a different start of the magnetic moments).
* Labels near zero gap are fragile: they depend on the occupation convention of the parser.
* Model 0 was trained on QMOF, which holds DFT-relaxed structures of synthesised MOFs, some of
  them the same frameworks as the candidates (MOF-5, for example); "not in the training table"
  refers to the DFT labels of the study.

Statistics come from ``mofsift.predict.metrics``: percentile bootstrap intervals over labels
(2,000 resamples, seed 0), exact binomial intervals for proportions, and no statistic from fewer
than 10 labels. Output: ``surrogate_evaluation_mof45.json`` (the copy in ``docs/data/`` is
committed; it is derived from ``data/al`` and ``data/dft`` of the source, CC BY 4.0).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import import_mof45 as source
import numpy as np

from mofsift.predict.calibration import CI_LEVEL, proportion
from mofsift.predict.metrics import (
    MIN_ROWS,
    N_RESAMPLES,
    bootstrap_interval,
    paired_error_difference,
    regression_metrics,
    signed_error,
    spread_error_relation,
    threshold_classification,
    tidy,
)

SCHEMA_VERSION = "1.0"
RESULT_NAME = "surrogate_evaluation_mof45.json"
DEFAULT_COMMIT = "3cadf199ce85fffec705f60606786564fbcc5432"
"""The commit of the reference that archives ``training_labels.csv`` (they were added after v1.1)."""
MANIFEST = Path(__file__).resolve().parent / "manifest.json"
ITERATIONS = (0, 1, 2, 3)
LOW_GAP_THRESHOLDS = (0.5, 1.0)
NEAR_ZERO_GAP = 0.1
"""Labels below this gap (eV) are counted as fragile and shown as a subset."""
POOL_TABLE = "data/al/pool_completion/predictions_before_dft.csv"

CAUTIONS = [
    "The labels are PBE-D3(BJ) gaps without a Hubbard U of frameworks with bare M(II) carboxylate nodes. No "
    "statement here extends beyond the labelled frameworks.",
    "The labelled frameworks were chosen by the acquisition rule, by hand or by the pool completion; they "
    "are not a random sample of the candidates.",
    "Gaps taken from a spin sibling run come from another start of the magnetic moments; the spin runs are "
    "not independent observations.",
    "Labels near zero gap are fragile: they depend on the occupation convention of the parser.",
    "'Not in the training table' refers to the DFT labels of the study. The training database (QMOF) holds "
    "relaxed structures of synthesised MOFs, among them frameworks that are also candidates.",
    "The spreads are compared with errors on selected frameworks: an observation, not a calibration.",
    "The comparisons share labels and are not independent of each other.",
]


# ------------------------------------------------------------------ reading
def _number(text: str | None) -> float:
    return float(text) if text not in (None, "") else float("nan")


def read_predictions(tree: source.SourceTree, iteration: int) -> dict[str, dict[str, Any]]:
    """The archived predictions of one model, by candidate name."""
    path = f"data/al/iter{iteration}/predictions.csv"
    rows = source.read_rows(tree, path, required=("name", "mu", "sigma_tree", "sigma_seed", "is_ood"))
    out = {}
    for row in rows:
        if row["is_ood"] not in ("True", "False"):
            raise source.BenchmarkError(f"{path}: is_ood of {row['name']} is {row['is_ood']!r}")
        out[row["name"]] = {
            "mu": _number(row["mu"]),
            "sigma_tree": _number(row["sigma_tree"]),
            "sigma_seed": _number(row["sigma_seed"]),
            "is_ood": row["is_ood"] == "True",
        }
    if len(out) != len(rows):
        raise source.BenchmarkError(f"{path}: candidate names are not unique")
    return out


def read_training_labels(tree: source.SourceTree, iteration: int) -> dict[str, float]:
    """The DFT labels in the training table of one model; none for model 0 (trained on QMOF alone)."""
    if iteration == 0:
        return {}
    path = f"data/al/iter{iteration}/training_labels.csv"
    return {row["name"]: _number(row["gap_eV"]) for row in source.read_rows(tree, path, ("name", "gap_eV"))}


def accepted_labels(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The accepted labels of the benchmark manifest, in its order."""
    out = []
    for framework in manifest["frameworks"]:
        label = framework["label"]
        if label["accepted"]:
            out.append(
                {
                    "id": framework["id"],
                    "gap_eV": float(label["gap_eV"]),
                    "run_kind": label["run_kind"],
                    "split": framework["split"],
                    "metal": framework["metal"],
                    "topology": framework["topology"],
                    "linker": framework.get("linker"),
                }
            )
    return out


# ----------------------------------------------------------------- analysis
def _baseline(
    model: np.ndarray, baseline: np.ndarray, gap: np.ndarray, options: Mapping[str, Any], what: str
) -> dict[str, Any]:
    """A baseline against the model on the rows both predict, with the paired difference."""
    usable = np.isfinite(baseline) & np.isfinite(model)
    return {
        "what": what,
        "n": int(usable.sum()),
        "baseline": regression_metrics(baseline[usable], gap[usable], **options),
        "model_on_the_same_rows": regression_metrics(model[usable], gap[usable], **options),
        "absolute_error_model_minus_baseline": paired_error_difference(
            model[usable], baseline[usable], gap[usable], **options
        ),
    }


def _corrected_interval(
    first: np.ndarray, second: np.ndarray, gap: np.ndarray, comparisons: int, options: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The interval of a paired difference at the level that allows for ``comparisons`` comparisons.

    Bonferroni: each of ``m`` intervals at level ``1 - 0.05 / m``, so that all of them hold together
    with probability at least 95 %. ``None`` below the minimum number of rows.
    """
    if len(gap) < options["min_rows"]:
        return None
    level = 1.0 - (1.0 - CI_LEVEL) / comparisons
    difference = np.abs(first - gap) - np.abs(second - gap)
    found = bootstrap_interval(
        signed_error,
        difference,
        np.zeros(len(gap)),
        n_resamples=options["n_resamples"],
        seed=options["seed"],
        level=level,
    )
    assert found is not None
    return {
        "level": round(level, 4),
        "comparisons": comparisons,
        "ci_low": tidy(found[0]),
        "ci_high": tidy(found[1]),
        "interval_excludes_zero": bool(found[0] > 0 or found[1] < 0),
    }


def _group_difference(
    model: np.ndarray, gap: np.ndarray, first: np.ndarray, second: np.ndarray, options: Mapping[str, Any]
) -> dict[str, Any]:
    """MAE of the rows of ``first`` minus MAE of the rows of ``second``, each group resampled on its own."""
    a, b = np.abs(model[first] - gap[first]), np.abs(model[second] - gap[second])
    out: dict[str, Any] = {"n_first": len(a), "n_second": len(b)}
    if min(len(a), len(b)) < options["min_rows"]:
        out["refused"] = f"a group has fewer than {options['min_rows']} labels"
        return out
    rng = np.random.default_rng(options["seed"])
    draws = options["n_resamples"]
    resampled = a[rng.integers(0, len(a), size=(draws, len(a)))].mean(axis=1) - b[
        rng.integers(0, len(b), size=(draws, len(b)))
    ].mean(axis=1)
    low, high = np.quantile(resampled, [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2])
    out.update(
        {
            "value": tidy(float(a.mean() - b.mean())),
            "ci_low": tidy(float(low)),
            "ci_high": tidy(float(high)),
            "interval_excludes_zero": bool(low > 0 or high < 0),
        }
    )
    return out


def _verdict(record: Mapping[str, Any], first: str, second: str, rows: str) -> str:
    """One sentence on a paired difference of absolute errors (``first`` minus ``second``)."""
    if "refused" in record:
        return f"{first} against {second} on {rows}: not computed ({record['refused']})."
    text = (
        f"mean difference of the absolute errors {record['value']:+.3f} eV "
        f"(95 % interval {record['ci_low']:+.3f} to {record['ci_high']:+.3f}; n = {record['n']})"
    )
    if not record["interval_excludes_zero"]:
        return f"{first} against {second} on {rows}: no difference shown, {text}."
    smaller = first if record["value"] < 0 else second
    return f"{first} against {second} on {rows}: {smaller} has the smaller error, {text}."


def analyse(
    manifest: Mapping[str, Any],
    tree: source.SourceTree,
    *,
    min_rows: int = MIN_ROWS,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
    thresholds: Sequence[float] = LOW_GAP_THRESHOLDS,
) -> dict[str, Any]:
    """Every block of the result from the manifest and the archived tables of ``tree``."""
    options = {"min_rows": min_rows, "n_resamples": n_resamples, "seed": seed}
    labels = accepted_labels(manifest)
    names = [label["id"] for label in labels]
    gap = np.array([label["gap_eV"] for label in labels])
    predictions = {k: read_predictions(tree, k) for k in ITERATIONS}
    training = {k: read_training_labels(tree, k) for k in ITERATIONS}
    for k in ITERATIONS:
        absent = [name for name in names if name not in predictions[k]]
        if absent:
            raise source.BenchmarkError(f"iteration {k}: no archived prediction for {', '.join(absent[:3])}")
        unknown = sorted(set(training[k]) - set(names))
        if unknown:
            raise source.BenchmarkError(
                f"iteration {k}: training label(s) that are not accepted labels of the manifest: "
                f"{', '.join(unknown[:3])}"
            )
        by_name = dict(zip(names, gap, strict=True))
        differing = [n for n, g in training[k].items() if abs(g - by_name[n]) > 5e-5]
        if differing:
            raise source.BenchmarkError(
                f"iteration {k}: training label(s) differ from the manifest: {', '.join(differing[:3])}"
            )

    def column(k: int, key: str) -> np.ndarray:
        return np.array([predictions[k][name][key] for name in names], dtype=float)

    mu = {k: column(k, "mu") for k in ITERATIONS}
    unseen = {k: np.array([name not in training[k] for name in names]) for k in ITERATIONS}
    metals = np.array([label["metal"] for label in labels], dtype=object)
    flags_equal = all(
        [predictions[k][n]["is_ood"] for n in predictions[0]]
        == [predictions[0][n]["is_ood"] for n in predictions[0]]
        for k in ITERATIONS
    )

    models: dict[str, Any] = {}
    for k in ITERATIONS:
        rows = unseen[k]
        sigma_tree, sigma_seed, flag = column(k, "sigma_tree"), column(k, "sigma_seed"), column(k, "is_ood")
        known = np.array(list(training[k].values()), dtype=float)
        baselines: dict[str, Any] = {
            "mean_of_the_evaluated_labels": _baseline(
                mu[k][rows],
                np.full(int(rows.sum()), float(gap[rows].mean())) if rows.any() else np.zeros(0),
                gap[rows],
                options,
                "the mean of the evaluated labels themselves: not available beforehand; no constant does "
                "better in mean squared error",
            )
        }
        if len(known):
            per_metal = {
                metal: float(np.mean([g for n, g in training[k].items() if metals[names.index(n)] == metal]))
                for metal in sorted({metals[names.index(n)] for n in training[k]})
            }
            baselines["mean_of_labels_known_then"] = _baseline(
                mu[k][rows],
                np.full(int(rows.sum()), float(known.mean())),
                gap[rows],
                options,
                f"the mean of the {len(known)} DFT labels in the training table of this model",
            )
            baselines["metal_mean_of_labels_known_then"] = _baseline(
                mu[k][rows],
                np.array([per_metal.get(m, np.nan) for m in metals[rows]], dtype=float),
                gap[rows],
                options,
                "the mean of the DFT labels of the same metal in the training table of this model; no value "
                "for a metal without such a label",
            )
        models[f"iter{k}"] = {
            "n_training_labels": len(training[k]),
            "n_labels_not_in_training": int(rows.sum()),
            "not_in_training": regression_metrics(mu[k][rows], gap[rows], **options),
            "all_labels": {
                "n_in_training_of_this_model": len(training[k]),
                **regression_metrics(mu[k], gap, **options),
            },
            "low_gap": threshold_classification(mu[k][rows], gap[rows], thresholds, min_rows=min_rows),
            "spread": {
                "sigma_tree": spread_error_relation(mu[k][rows], gap[rows], sigma_tree[rows], **options),
                "sigma_seed": spread_error_relation(mu[k][rows], gap[rows], sigma_seed[rows], **options),
            },
            "applicability": {
                "n_flagged_among_all_candidates": sum(p["is_ood"] for p in predictions[k].values()),
                "n_candidates": len(predictions[k]),
                "inside": regression_metrics(mu[k][rows & (flag == 0)], gap[rows & (flag == 0)], **options),
                "outside": regression_metrics(mu[k][rows & (flag == 1)], gap[rows & (flag == 1)], **options),
                "mae_outside_minus_inside": _group_difference(
                    mu[k], gap, rows & (flag == 1), rows & (flag == 0), options
                ),
            },
            "baselines": baselines,
        }

    frozen: dict[str, Any] = {}
    for k in ITERATIONS[1:]:
        rows = unseen[k]
        frozen[f"iter{k}"] = {
            "labels_neither_model_had_seen": {
                "n": int(rows.sum()),
                "frozen_iter0": regression_metrics(mu[0][rows], gap[rows], **options),
                "retrained": regression_metrics(mu[k][rows], gap[rows], **options),
                "absolute_error_retrained_minus_frozen": paired_error_difference(
                    mu[k][rows], mu[0][rows], gap[rows], **options
                ),
                "interval_for_all_comparisons_together": _corrected_interval(
                    mu[k][rows], mu[0][rows], gap[rows], len(ITERATIONS) - 1, options
                ),
                "labels_on_which_the_retrained_model_is_closer": proportion(
                    int((np.abs(mu[k][rows] - gap[rows]) < np.abs(mu[0][rows] - gap[rows])).sum()),
                    int(rows.sum()),
                ),
            },
            "all_labels": {
                "n": len(names),
                "n_in_training_of_the_retrained_model": len(training[k]),
                "frozen_iter0": regression_metrics(mu[0], gap, **options),
                "retrained": regression_metrics(mu[k], gap, **options),
                "absolute_error_retrained_minus_frozen": paired_error_difference(
                    mu[k], mu[0], gap, **options
                ),
                "note": (
                    f"the retrained model was trained on {len(training[k])} of these {len(names)} labels; "
                    "its error on them is not a prediction error"
                ),
            },
        }

    sibling = np.array([label["run_kind"] != "primary" for label in labels])
    near_zero = gap < NEAR_ZERO_GAP
    subsets = {
        "label_from_the_primary_run": regression_metrics(mu[0][~sibling], gap[~sibling], **options),
        "label_from_a_spin_sibling_run": regression_metrics(mu[0][sibling], gap[sibling], **options),
        f"gap_below_{NEAR_ZERO_GAP:g}_eV": regression_metrics(mu[0][near_zero], gap[near_zero], **options),
        f"gap_at_least_{NEAR_ZERO_GAP:g}_eV": regression_metrics(
            mu[0][~near_zero], gap[~near_zero], **options
        ),
        "by_metal": {
            metal: regression_metrics(mu[0][metals == metal], gap[metals == metal], **options)
            for metal in sorted(set(metals))
        },
    }

    pool = None
    if tree.exists(POOL_TABLE):
        rows_pool = {r["name"]: r for r in source.read_rows(tree, POOL_TABLE, ("name", "qmof_metal_median"))}
        chosen = np.array([name in rows_pool for name in names])
        median = np.array(
            [_number(rows_pool[n]["qmof_metal_median"]) if n in rows_pool else np.nan for n in names],
            dtype=float,
        )
        pool = {
            "n_frameworks_in_the_table": len(rows_pool),
            **_baseline(
                mu[2][chosen],
                median[chosen],
                gap[chosen],
                options,
                "the median PBE gap of the QMOF entries with the same metal, as archived by the study in "
                f"{POOL_TABLE}; the model is that of iteration 2, which had seen none of these labels",
            ),
        }

    statements = [
        _verdict(
            block["labels_neither_model_had_seen"]["absolute_error_retrained_minus_frozen"],
            f"the model retrained for iteration {name[4:]}",
            "the frozen model of iteration 0",
            "the labels neither had seen",
        )
        for name, block in frozen.items()
    ]
    unseen_blocks = [b["labels_neither_model_had_seen"] for b in frozen.values()]
    together = [b["interval_for_all_comparisons_together"] for b in unseen_blocks]
    computed = [b for b in unseen_blocks if "value" in b["absolute_error_retrained_minus_frozen"]]
    if not computed:
        statements.append(
            "Retraining: no comparison of a retrained model with the frozen model could be computed on "
            "labels neither had seen; these data say nothing on whether retraining helped."
        )
    else:
        shifts = [b["absolute_error_retrained_minus_frozen"]["value"] for b in computed]
        shares = [
            abs(b["absolute_error_retrained_minus_frozen"]["value"]) / b["frozen_iter0"]["mae"]["value"]
            for b in computed
        ]
        text = (
            f"Retraining: on labels neither model had seen, the mean absolute error of the {len(computed)} "
            f"retrained model(s) differs from that of the frozen model by {min(shifts):+.3f} to "
            f"{max(shifts):+.3f} eV, at most {100 * max(shares):.0f} % of the error of the frozen model. The "
            "retrained model is closer to the label on "
            + ", ".join(
                f"{b['labels_on_which_the_retrained_model_is_closer']['k']} of "
                f"{b['labels_on_which_the_retrained_model_is_closer']['n']}"
                for b in computed
            )
            + " labels."
        )
        better = [
            t
            for t, b in zip(together, unseen_blocks, strict=True)
            if t and t["interval_excludes_zero"] and b["absolute_error_retrained_minus_frozen"]["value"] < 0
        ]
        if better:
            text += (
                f" For {len(better)} of them the interval that allows for the {len(together)} comparisons "
                "excludes zero in favour of the retrained model."
            )
        else:
            text += (
                f" With intervals that allow for the {len(together)} comparisons (Bonferroni), none excludes "
                "zero: these data do not show that retraining with the DFT labels improved the surrogate."
            )
        statements.append(text)
    for name, block in models.items():
        for key, record in block["baselines"].items():
            statements.append(
                _verdict(
                    record["absolute_error_model_minus_baseline"],
                    f"the model of iteration {name[4:]}",
                    f"the baseline {key}",
                    "the labels not in its training table",
                )
            )
    if pool is not None:
        statements.append(
            _verdict(
                pool["absolute_error_model_minus_baseline"],
                "the model of iteration 2",
                "the archived QMOF median of the metal",
                "the pool-completion labels",
            )
        )
    domain = models["iter0"]["applicability"]["mae_outside_minus_inside"]
    if "refused" in domain:
        statements.append(f"Applicability flag, model of iteration 0: not compared ({domain['refused']}).")
    else:
        statements.append(
            "Applicability flag, model of iteration 0: mean absolute error of the flagged labels minus that "
            f"of the others {domain['value']:+.3f} eV (95 % interval {domain['ci_low']:+.3f} to "
            f"{domain['ci_high']:+.3f}; n = {domain['n_first']} and {domain['n_second']}): "
            + ("a difference is shown." if domain["interval_excludes_zero"] else "no difference shown.")
        )
    relation = models["iter0"]["spread"]["sigma_tree"]
    if "refused" not in relation:
        rank = relation["spearman_spread_vs_absolute_error"]
        one, two = relation["within"]
        if rank["value"] is None or rank["ci_low"] is None:
            relation_text = "is not defined (a constant variable, or too few distinct resamples)"
        else:
            positive = rank["ci_low"] > 0
            relation_text = (
                f"{rank['value']:+.2f} (95 % interval {rank['ci_low']:+.2f} to {rank['ci_high']:+.2f}; n = "
                f"{relation['n']}): {'a positive relation is shown' if positive else 'no relation shown'}"
            )
        statements.append(
            "Spread, model of iteration 0: rank correlation of sigma_tree with the absolute error "
            f"{relation_text}. {one['k']} of {one['n']} labels lie within one sigma_tree of the prediction "
            f"and {two['k']} of {two['n']} within two. An observation on selected frameworks, not a "
            "calibration."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": "surrogate_evaluation_mof45",
        "generated_by": "benchmarks/mof45/surrogate_evaluation.py",
        "source": tree.describe(),
        "labels_from": {
            "file": "benchmarks/mof45/manifest.json",
            "source_commit_of_the_manifest": manifest["source"]["commit"],
        },
        "attribution": {
            key: manifest["attribution"][key]
            for key in ("title", "authors", "citation_request", "repository", "licence_of_data")
        },
        "files": [{"path": path, "sha256": tree.sha256(path)} for path in sorted(tree.accessed)],
        "settings": {
            "min_rows": min_rows,
            "n_resamples": n_resamples,
            "seed": seed,
            "ci_level": CI_LEVEL,
            "interval": "percentile bootstrap over labels; exact binomial for proportions",
            "low_gap_thresholds_eV": [float(t) for t in thresholds],
            "near_zero_gap_eV": NEAR_ZERO_GAP,
            "unit": "eV",
            "error": "predicted minus label",
        },
        "counts": {
            "candidates_with_a_prediction": len(predictions[0]),
            "accepted_labels": len(names),
            "labels_from_a_spin_sibling_run": int(sibling.sum()),
            "labels_by_metal": {m: int((metals == m).sum()) for m in sorted(set(metals))},
            "nets_among_the_labels": len({label["topology"] for label in labels}),
            "linkers_among_the_labels": len({label["linker"] for label in labels}),
            f"labels_below_{NEAR_ZERO_GAP:g}_eV": int(near_zero.sum()),
            "training_labels_per_model": {f"iter{k}": len(training[k]) for k in ITERATIONS},
            "labels_not_in_training_per_model": {f"iter{k}": int(unseen[k].sum()) for k in ITERATIONS},
            "labels_flagged_out_of_domain": int(column(0, "is_ood").sum()),
            "applicability_flags_equal_in_all_models": flags_equal,
        },
        "models": models,
        "frozen_against_retrained": frozen,
        "subsets_of_the_frozen_model": subsets,
        "pool_completion": pool,
        "baseline_not_available": (
            "The mean of the training database (QMOF) cannot be computed without the QMOF table, and at "
            "iteration 0 no DFT label was known: model 0 has no baseline that existed beforehand."
        ),
        "labels": [
            {
                "id": label["id"],
                "gap_eV": tidy(label["gap_eV"]),
                "label_run": label["run_kind"],
                "split": label["split"],
                "first_model_trained_on_it": next(
                    (k for k in ITERATIONS if label["id"] in training[k]), None
                ),
                "out_of_domain": bool(predictions[0][label["id"]]["is_ood"]),
                **{f"mu_iter{k}": tidy(predictions[k][label["id"]]["mu"]) for k in ITERATIONS},
                "sigma_tree_iter0": tidy(predictions[0][label["id"]]["sigma_tree"]),
                "sigma_seed_iter0": tidy(predictions[0][label["id"]]["sigma_seed"]),
            }
            for label in labels
        ],
        "statements": statements,
        "cautions": CAUTIONS,
    }


# -------------------------------------------------------------------- tables
def _value(record: Mapping[str, Any] | None, name: str, spec: str = ".3f") -> str:
    if record is None or "refused" in record:
        return "not computed"
    entry = record[name]
    if entry["value"] is None:
        return "not defined"
    if entry["ci_low"] is None:
        return format(entry["value"], spec)
    return f"{entry['value']:{spec}} ({entry['ci_low']:{spec}} to {entry['ci_high']:{spec}})"


def _difference(record: Mapping[str, Any]) -> str:
    if "refused" in record:
        return "not computed"
    return f"{record['value']:+.3f} ({record['ci_low']:+.3f} to {record['ci_high']:+.3f})"


def _corrected(record: Mapping[str, Any] | None) -> str:
    if record is None:
        return "-"
    return f"{record['ci_low']:+.3f} to {record['ci_high']:+.3f}"


def _proportion(record: Mapping[str, Any]) -> str:
    if record["value"] is None:
        return f"{record['k']} of {record['n']}"
    return f"{record['k']} of {record['n']} ({record['ci_low']:.2f} to {record['ci_high']:.2f})"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def markdown_tables(result: Mapping[str, Any]) -> dict[str, str]:
    """The tables of ``docs/uncertainty.md``, by name, made from a result."""
    models, frozen = result["models"], result["frozen_against_retrained"]
    errors = _table(
        ["Model", "DFT labels in training", "Labels evaluated", "MAE (eV)", "Signed error (eV)", "Spearman"],
        [
            [
                f"iteration {name[4:]}",
                str(block["n_training_labels"]),
                str(block["not_in_training"]["n"]),
                _value(block["not_in_training"], "mae"),
                _value(block["not_in_training"], "signed_error"),
                _value(block["not_in_training"], "spearman", ".2f"),
            ]
            for name, block in models.items()
        ],
    )
    rows = []
    for name, block in frozen.items():
        for key, label in (
            ("labels_neither_model_had_seen", "seen by neither"),
            ("all_labels", "all labels"),
        ):
            part = block[key]
            seen = part.get("n_in_training_of_the_retrained_model", 0)
            rows.append(
                [
                    f"iteration {name[4:]}",
                    label,
                    str(part["n"]),
                    str(seen),
                    _value(part["frozen_iter0"], "mae"),
                    _value(part["retrained"], "mae"),
                    _difference(part["absolute_error_retrained_minus_frozen"]),
                    _corrected(part.get("interval_for_all_comparisons_together")),
                ]
            )
    retraining = _table(
        [
            "Retrained model",
            "Rows",
            "Labels",
            "Of these in its training",
            "MAE frozen (eV)",
            "MAE retrained (eV)",
            "Mean difference of absolute errors (eV)",
            "Interval for the three comparisons together",
        ],
        rows,
    )
    spread_rows = []
    for name, block in models.items():
        for kind in ("sigma_tree", "sigma_seed"):
            record = block["spread"][kind]
            if "refused" in record:
                spread_rows.append([f"iteration {name[4:]}", kind, str(record["n"]), *["not computed"] * 4])
                continue
            spread_rows.append(
                [
                    f"iteration {name[4:]}",
                    kind,
                    str(record["n"]),
                    f"{record['mean_spread']:.3f}",
                    _value(record, "spearman_spread_vs_absolute_error", ".2f"),
                    _proportion(record["within"][0]),
                    _proportion(record["within"][1]),
                ]
            )
    spread = _table(
        [
            "Model",
            "Spread",
            "Labels",
            "Mean spread (eV)",
            "Spearman with absolute error",
            "Within 1 spread",
            "Within 2 spreads",
        ],
        spread_rows,
    )
    domain = _table(
        ["Model", "Flag", "Labels", "MAE (eV)", "Signed error (eV)"],
        [
            [
                f"iteration {name[4:]}",
                flag,
                str(block["applicability"][key]["n"]),
                _value(block["applicability"][key], "mae"),
                _value(block["applicability"][key], "signed_error"),
            ]
            for name, block in models.items()
            for key, flag in (("inside", "inside the ranges"), ("outside", "out of domain"))
        ],
    )
    baseline_rows = []
    for name, block in models.items():
        for key, record in block["baselines"].items():
            baseline_rows.append(
                [
                    f"iteration {name[4:]}",
                    key.replace("_", " "),
                    str(record["n"]),
                    _value(record["model_on_the_same_rows"], "mae"),
                    _value(record["baseline"], "mae"),
                    _difference(record["absolute_error_model_minus_baseline"]),
                ]
            )
    pool = result.get("pool_completion")
    if pool is not None:
        baseline_rows.append(
            [
                "iteration 2",
                "QMOF median of the metal (archived; pool completion)",
                str(pool["n"]),
                _value(pool["model_on_the_same_rows"], "mae"),
                _value(pool["baseline"], "mae"),
                _difference(pool["absolute_error_model_minus_baseline"]),
            ]
        )
    baselines = _table(
        [
            "Model",
            "Baseline",
            "Labels",
            "MAE model (eV)",
            "MAE baseline (eV)",
            "Mean difference of absolute errors, model minus baseline (eV)",
        ],
        baseline_rows,
    )
    subsets = result["subsets_of_the_frozen_model"]
    subset_rows = [
        [key.replace("_", " "), str(record["n"]), _value(record, "mae"), _value(record, "signed_error")]
        for key, record in subsets.items()
        if key != "by_metal"
    ]
    subset_rows += [
        [f"metal {metal}", str(record["n"]), _value(record, "mae"), _value(record, "signed_error")]
        for metal, record in subsets["by_metal"].items()
    ]
    low_gap = _table(
        ["Model", "Threshold (eV)", "Labels", "Below (label)", "Below (prediction)", "Recall", "Precision"],
        [
            [
                f"iteration {name[4:]}",
                f"{record['threshold']:g}",
                str(record["n"]),
                *(
                    ["not computed"] * 4
                    if "refused" in record
                    else [
                        str(record["n_positive"]),
                        str(record["n_flagged"]),
                        _proportion(record["recall"]),
                        _proportion(record["precision"]),
                    ]
                ),
            ]
            for name, block in models.items()
            for record in block["low_gap"]
        ],
    )
    return {
        "errors": errors,
        "low_gap": low_gap,
        "retraining": retraining,
        "spread": spread,
        "applicability": domain,
        "baselines": baselines,
        "subsets": _table(
            ["Subset (model of iteration 0)", "Labels", "MAE (eV)", "Signed error (eV)"], subset_rows
        ),
    }


def summary(result: Mapping[str, Any]) -> str:
    """The result as text: tables, the generated statements and the cautions."""
    tables = markdown_tables(result)
    counts = result["counts"]
    parts = [
        f"Archived surrogate predictions against {counts['accepted_labels']} accepted DFT labels "
        f"({counts['labels_from_a_spin_sibling_run']} from a spin sibling run; by metal: "
        + ", ".join(f"{m} {n}" for m, n in counts["labels_by_metal"].items())
        + f"; {counts['nets_among_the_labels']} nets, {counts['linkers_among_the_labels']} linkers). "
        "Intervals: 95 %. "
        f"No statistic from fewer than {result['settings']['min_rows']} labels.",
        "Error on labels not in the training table of each model\n" + tables["errors"],
        "Gap below a threshold as a yes/no question (labels not in training)\n" + tables["low_gap"],
        "Frozen model of iteration 0 against the retrained models, same rows\n" + tables["retraining"],
        "Spread against absolute error (labels not in training)\n" + tables["spread"],
        "Applicability flag (labels not in training)\n" + tables["applicability"],
        "Baselines on the same rows\n" + tables["baselines"],
        "Subsets\n" + tables["subsets"],
        "\n".join(f"- {s}" for s in result["statements"]),
        "Limits\n" + "\n".join(f"- {c}" for c in result["cautions"]),
    ]
    return "\n\n".join(parts) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Archived surrogate predictions of the reference study against its accepted DFT labels."
    )
    parser.add_argument("--source", required=True, help="local checkout of the reference repository")
    parser.add_argument(
        "--commit", default=DEFAULT_COMMIT, help="commit, tag or branch to read (default: main at 3cadf19)"
    )
    parser.add_argument(
        "--worktree", action="store_true", help="read the checked-out files instead of the git objects"
    )
    parser.add_argument(
        "--manifest", default=str(MANIFEST), help="benchmark manifest with the accepted labels"
    )
    parser.add_argument("--out", help="folder for the result (JSON)")
    parser.add_argument("--markdown", action="store_true", help="print every table of docs/uncertainty.md")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        tree = source.open_source(args.source, args.commit, worktree=args.worktree)
        result = analyse(manifest, tree)
    except (source.BenchmarkError, OSError, ValueError, KeyError) as err:
        print(f"surrogate_evaluation: {err}", file=sys.stderr)
        return 1
    print(f"commit read: {result['source']['commit']} ({result['source']['read_from']})")
    if args.markdown:
        for name, text in markdown_tables(result).items():
            print(f"\n<!-- table:{name} -->\n{text}")
    else:
        print(summary(result))
    if args.out:
        folder = Path(args.out)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / RESULT_NAME).write_text(source.to_json(result), encoding="utf-8", newline="\n")
        print(f"wrote {folder / RESULT_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
