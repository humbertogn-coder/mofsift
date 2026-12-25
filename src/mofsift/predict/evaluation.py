"""Evaluation of predictions against labels: one report, three ways to get the predictions.

* :func:`evaluate_model`: a stored model applied to a labelled table;
* :func:`cross_validate`: a model specification trained and tested on folds of a labelled table
  (random folds, folds by a group column, or leave-one-group-out), out-of-fold predictions pooled;
* :func:`evaluate_predictions`: predictions that already exist (archived ones, for example).

All three give the same report (:func:`build_report`): error statistics with bootstrap intervals,
the same against trivial baselines on the same rows, per group, the "below a threshold" question
at thresholds chosen by the user, the relation between spread and error, the coverage of the
intervals, and the errors inside and outside the applicability domain. Every block carries its
number of rows, and a block with fewer rows than ``min_rows`` holds a refusal instead of numbers.

A report describes the rows that were evaluated. Its closing ``statement`` says so, and nothing
in this module extrapolates to other chemistries, other databases or hypothetical structures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mofsift.predict import applicability as rules
from mofsift.predict.calibration import METHOD_ABSOLUTE, METHOD_NORMALISED, calibrate, coverage
from mofsift.predict.dataset import Dataset
from mofsift.predict.metrics import (
    MIN_ROWS,
    N_RESAMPLES,
    compare_models,
    grouped_metrics,
    regression_metrics,
    spread_error_relation,
    threshold_classification,
)
from mofsift.predict.models import ModelSpec, fit_model, get_model_spec
from mofsift.predict.registry import LoadedModel
from mofsift.predict.splits import (
    NO_IDENTITY,
    Split,
    SplitError,
    group_kfold,
    leave_one_group_out,
    random_kfold,
    random_split,
)
from mofsift.predict.train import SIGMA_FLOOR_FRACTION

REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_KIND = "mofsift-evaluation"
STATEMENT = (
    "These numbers describe the rows evaluated here and no others. They do not show how the model "
    "performs on structures of another kind than these rows (other metals, nets or linkers, another "
    "database, hypothetical frameworks)."
)


class EvaluationError(ValueError):
    """An evaluation cannot be made as asked."""


@dataclass
class Evaluated:
    """Aligned arrays of one evaluation; anything that does not exist is ``None``."""

    reference: np.ndarray
    predicted: np.ndarray
    sigma_tree: np.ndarray | None = None
    sigma_seed: np.ndarray | None = None
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    out_of_domain: np.ndarray | None = None  # float: 1 flagged, 0 inside, NaN not assessed
    baselines: Mapping[str, np.ndarray] | None = None
    groups: pd.DataFrame | None = None


def build_report(
    data: Evaluated,
    *,
    thresholds: Sequence[float] = (),
    interval_level: float | None = None,
    min_rows: int = MIN_ROWS,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """The blocks of a report that follow from predictions and labels."""
    options = {"min_rows": min_rows, "n_resamples": n_resamples, "seed": seed}
    y, p = np.asarray(data.reference, dtype=float), np.asarray(data.predicted, dtype=float)
    report: dict[str, Any] = {
        "min_rows": min_rows,
        "overall": regression_metrics(p, y, **options),
        "baselines": None,
        "by_group": {},
        "thresholds": threshold_classification(p, y, thresholds, min_rows=min_rows) if thresholds else [],
        "spread": None,
        "coverage": None,
        "applicability": None,
    }
    if data.baselines:
        report["baselines"] = compare_models({"model": p, **data.baselines}, y, main="model", **options)
    if data.groups is not None:
        for column in data.groups.columns:
            report["by_group"][column] = grouped_metrics(p, y, data.groups[column].tolist(), **options)
    if data.sigma_tree is not None:
        report["spread"] = {
            "sigma_tree": spread_error_relation(p, y, data.sigma_tree, **options),
            "sigma_seed": spread_error_relation(p, y, data.sigma_seed, **options)
            if data.sigma_seed is not None
            else None,
            "note": (
                "An observation on these rows: how the spreads of the ensemble relate to its absolute "
                "errors. Not a calibration of the spreads."
            ),
        }
    if data.lower is not None and data.upper is not None:
        found = coverage(y, data.lower, data.upper)
        found["nominal_level"] = interval_level
        found["note"] = (
            "Fraction of labels inside their interval, with an exact binomial interval. The nominal "
            "level holds only if these rows are exchangeable with the calibration rows."
        )
        report["coverage"] = found
    if data.out_of_domain is not None:
        flag = np.asarray(data.out_of_domain, dtype=float)
        report["applicability"] = {
            "inside": regression_metrics(p[flag == 0], y[flag == 0], **options),
            "outside": regression_metrics(p[flag == 1], y[flag == 1], **options),
            "n_not_assessed": int(np.isnan(flag).sum()),
        }
    return report


def _header(mode: str, dataset: Dataset | None, notes: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"schema_version": REPORT_SCHEMA_VERSION, "kind": REPORT_KIND, "mode": mode}
    if dataset is not None:
        out["target"] = {"name": dataset.target_name, "unit": dataset.target_unit}
        out["data"] = {
            "source": dataset.source,
            "file_sha256": dataset.source_sha256,
            "content_sha256": dataset.content_sha256(),
            **dataset.counts(),
        }
    out["notes"] = notes
    out["statement"] = STATEMENT
    return out


def _flags(found: rules.Applicability) -> np.ndarray:
    return np.array([np.nan if f is None else float(f) for f in found.out_of_domain], dtype=float)


# ----------------------------------------------------------------- a model
def evaluate_model(
    loaded: LoadedModel,
    dataset: Dataset,
    *,
    thresholds: Sequence[float] = (),
    interval_level: float | None = 0.9,
    applicability: str = "auto",
    min_rows: int = MIN_ROWS,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """A stored model against the labelled rows of ``dataset`` that have every feature.

    The trivial baseline is the mean of the training targets, taken from the model card.
    """
    from mofsift.predict.inference import chosen_rule

    card = loaded.card
    stored = card["feature_set"]
    fset = dataset.feature_set
    if fset.name != stored["name"] or fset.version != stored["version"]:
        raise EvaluationError(
            f"the model reads {stored['name']}@{stored['version']}; the table was featurised with "
            f"{fset.label}"
        )
    if dataset.target_unit != card["target"]["unit"]:
        raise EvaluationError(
            f"the model predicts in {card['target']['unit']}; the labels are given in {dataset.target_unit}"
        )
    notes = list(loaded.notes)
    rows = np.flatnonzero(dataset.usable)
    if dataset.content_sha256() == card["training_data"]["content_sha256"]:
        notes.append(
            "the evaluation table is the table the model was trained on: these errors are in-sample "
            "(except for calibration rows) and say nothing about new structures"
        )
    else:
        notes.append(
            "whether single rows of this table were part of the training data is not checked; rows "
            "that were make the errors look smaller than they are"
        )
    if dataset.target_name != card["target"]["name"]:
        notes.append(
            f"the model was trained on the target {card['target']['name']!r}; the labels here are "
            f"{dataset.target_name!r}"
        )
    y = dataset.target[rows]
    result = loaded.model.predict(dataset.features.to_numpy(dtype=float)[rows])
    lower = upper = None
    calibration = loaded.calibration
    if interval_level is not None and calibration is not None:
        if calibration.problem(interval_level):
            notes.append(f"no interval: {calibration.problem(interval_level)}")
        elif calibration.method != METHOD_NORMALISED or result.sigma_tree is not None:
            lower, upper = calibration.interval(result.mean, interval_level, result.sigma_tree)  # type: ignore[misc]
    rule = chosen_rule(card, applicability)
    flag = _flags(rules.assess(rule, dataset.features.iloc[rows])) if rule is not None else None
    mean = card["training_data"]["target_summary"]["mean"]
    data = Evaluated(
        reference=y,
        predicted=result.mean,
        sigma_tree=result.sigma_tree,
        sigma_seed=result.sigma_seed,
        lower=lower,
        upper=upper,
        out_of_domain=flag,
        baselines={"training_mean": np.full(len(rows), float(mean))} if mean is not None else None,
        groups=dataset.groups.iloc[rows],
    )
    report = _header("model", dataset, notes)
    report["model"] = {
        "label": loaded.label,
        "estimator_sha256": card["estimator"]["sha256"],
        "n_training": card["training_data"]["n_training"],
        "applicability": rule["preset"] if rule is not None else None,
    }
    report.update(
        build_report(
            data,
            thresholds=thresholds,
            interval_level=interval_level if lower is not None else None,
            min_rows=min_rows,
            n_resamples=n_resamples,
            seed=seed,
        )
    )
    return report


# -------------------------------------------------------- cross-validation
def make_splits(
    dataset: Dataset, rows: np.ndarray, split: str, *, folds: int = 5, seed: int = 0
) -> list[Split]:
    """Splits of the usable rows: ``random``, ``group:<column>`` or ``logo:<column>``.

    Structure groups are kept together in every kind of split.
    """
    structure = dataset.structure[rows].tolist()
    kind, _, column = split.partition(":")
    try:
        if kind == "random" and not column:
            return random_kfold(len(rows), folds, seed, structure)
        if kind in ("group", "logo") and column:
            if column not in dataset.groups.columns:
                known = ", ".join(dataset.groups.columns) or "none"
                raise EvaluationError(f"{column!r} is not one of the group columns ({known})")
            labels = dataset.groups[column].to_numpy(dtype=object)[rows].tolist()
            if kind == "group":
                return group_kfold(labels, folds, seed, structure)
            return leave_one_group_out(labels, structure)
    except SplitError as err:
        raise EvaluationError(f"split {split!r}: {err}") from err
    raise EvaluationError(f"unknown split {split!r}; use random, group:<column> or logo:<column>")


def cross_validate(
    dataset: Dataset,
    spec: ModelSpec | str = "mofal_extra_trees",
    *,
    split: str = "random",
    folds: int = 5,
    seed: int = 0,
    thresholds: Sequence[float] = (),
    calibration_fraction: float = 0.0,
    calibration_method: str = METHOD_ABSOLUTE,
    interval_level: float | None = 0.9,
    applicability: str | None = "mofal_range",
    baselines: Sequence[str] = ("mean", "ridge"),
    n_jobs: int = 1,
    min_rows: int = MIN_ROWS,
    n_resamples: int = N_RESAMPLES,
) -> dict[str, Any]:
    """Train on each training side, predict each test side, pool the out-of-fold predictions.

    With ``calibration_fraction > 0`` a part of every training side is set apart for calibration
    and the coverage of the resulting intervals is measured on the test sides. The applicability
    rule is fitted on each training side. Baselines are fitted on the same training rows.
    """
    model_spec = get_model_spec(spec) if isinstance(spec, str) else spec
    baselines = [name for name in baselines if name != spec]  # a model is not its own baseline
    rows = np.flatnonzero(dataset.usable)
    if len(rows) < 2:
        raise EvaluationError("the table has fewer than 2 rows with a label and every feature")
    splits = make_splits(dataset, rows, split, folds=folds, seed=seed)
    x = dataset.features.to_numpy(dtype=float)[rows]
    y = dataset.target[rows]
    n = len(rows)
    predicted = np.full(n, np.nan)
    has_trees = model_spec.kind == "extra_trees"
    sigma_tree = np.full(n, np.nan) if has_trees else None
    sigma_seed = np.full(n, np.nan) if has_trees and model_spec.n_members > 1 else None
    with_interval = calibration_fraction > 0 and interval_level is not None
    lower = np.full(n, np.nan) if with_interval else None
    upper = np.full(n, np.nan) if with_interval else None
    flag = np.full(n, np.nan) if applicability else None
    base = {name: np.full(n, np.nan) for name in baselines}
    notes: list[str] = [] if dataset.structure_columns else [NO_IDENTITY]
    folds_out = []
    for part in splits:
        train_rows, test_rows = part.train, part.test
        fit_rows = train_rows
        calibration_rows = np.zeros(0, dtype=int)
        if calibration_fraction > 0:
            inner = random_split(
                len(train_rows), calibration_fraction, seed, dataset.structure[rows][train_rows].tolist()
            )
            fit_rows, calibration_rows = train_rows[inner.train], train_rows[inner.test]
        model = fit_model(model_spec, x[fit_rows], y[fit_rows], seed=seed, n_jobs=n_jobs)
        result = model.predict(x[test_rows])
        predicted[test_rows] = result.mean
        if sigma_tree is not None and result.sigma_tree is not None:
            sigma_tree[test_rows] = result.sigma_tree
        if sigma_seed is not None and result.sigma_seed is not None:
            sigma_seed[test_rows] = result.sigma_seed
        if with_interval and len(calibration_rows):
            held = model.predict(x[calibration_rows])
            floor = SIGMA_FLOOR_FRACTION * float(np.std(y[fit_rows])) or None
            fitted = calibrate(y[calibration_rows], held.mean, calibration_method, held.sigma_tree, floor)
            bounds = fitted.interval(result.mean, interval_level, result.sigma_tree)  # type: ignore[arg-type]
            if bounds is None:
                notes.append(f"{part.name}: no interval: {fitted.problem(interval_level)}")  # type: ignore[arg-type]
            else:
                lower[test_rows], upper[test_rows] = bounds  # type: ignore[index]
        if flag is not None:
            fitted_rule = rules.fit(applicability, dataset.features.iloc[rows[fit_rows]])  # type: ignore[arg-type]
            flag[test_rows] = _flags(rules.assess(fitted_rule, dataset.features.iloc[rows[test_rows]]))
        for name in baselines:
            baseline = fit_model(get_model_spec(name), x[fit_rows], y[fit_rows], seed=seed)
            base[name][test_rows] = baseline.predict(x[test_rows]).mean
        folds_out.append(
            {
                "name": part.name,
                "held_out": part.held_out,
                "n_train": len(fit_rows),
                "n_calibration": len(calibration_rows),
                "n_test": len(test_rows),
                "n_dropped_from_training": part.n_dropped_from_training,
            }
        )
    data = Evaluated(
        reference=y,
        predicted=predicted,
        sigma_tree=sigma_tree,
        sigma_seed=sigma_seed,
        lower=lower,
        upper=upper,
        out_of_domain=flag,
        baselines={f"{name}_of_training_rows": values for name, values in base.items()} or None,
        groups=dataset.groups.iloc[rows],
    )
    report = _header("cross_validation", dataset, notes)
    report["model"] = {
        "preset": spec if isinstance(spec, str) else None,
        "kind": model_spec.kind,
        "hyperparameters": model_spec.hyperparameters(),
        "seeds": model_spec.member_seeds(seed) if has_trees else [],
        "applicability": applicability,
    }
    report["split"] = {
        "kind": split,
        "seed": seed,
        "kept_together": list(dataset.structure_columns),
        "calibration_fraction": calibration_fraction,
        "calibration_method": calibration_method if with_interval else None,
        "folds": folds_out,
    }
    report.update(
        build_report(
            data,
            thresholds=thresholds,
            interval_level=interval_level if with_interval else None,
            min_rows=min_rows,
            n_resamples=n_resamples,
            seed=seed,
        )
    )
    return report


# --------------------------------------------------- existing predictions
def evaluate_predictions(
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    target: str,
    unit: str,
    prediction_column: str = "prediction",
    sigma_tree_column: str | None = "prediction_sigma_tree",
    sigma_seed_column: str | None = "prediction_sigma_seed",
    lower_column: str | None = "prediction_lower",
    upper_column: str | None = "prediction_upper",
    ood_column: str | None = "prediction_ood",
    group_columns: Sequence[str] = (),
    thresholds: Sequence[float] = (),
    interval_level: float | None = None,
    min_rows: int = MIN_ROWS,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """Predictions that already exist against a labelled table, joined on the row index.

    Rows of the labelled table without a prediction, and predictions without a label, are counted
    and left out. A column that the predictions table does not have is not evaluated. The baseline
    is the mean of the evaluated labels themselves: it is not a predictor anyone could have used,
    and it is named so.
    """
    from mofsift.predict.dataset import numeric_target

    if prediction_column not in predictions.columns:
        raise EvaluationError(f"the predictions table has no column {prediction_column!r}")
    absent = [c for c in group_columns if c not in labels.columns]
    if absent:
        raise EvaluationError(f"the labelled table has no group column {', '.join(absent)}")
    y_all = pd.Series(numeric_target(labels, target), index=labels.index)
    common = labels.index.intersection(predictions.index)
    y = y_all.loc[common].to_numpy(dtype=float)

    def column(name: str | None) -> np.ndarray | None:
        if name is None or name not in predictions.columns:
            return None
        values = predictions.loc[common, name]
        if str(values.dtype) == "boolean" or values.dtype == bool:
            return values.astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)

    predicted = column(prediction_column)
    assert predicted is not None
    usable = np.isfinite(y) & np.isfinite(predicted)
    notes = [
        f"{len(labels) - len(common)} row(s) of the labelled table have no row in the predictions table",
        f"{len(predictions) - len(common)} prediction(s) have no row in the labelled table",
        "the baseline 'mean_of_these_labels' uses the evaluated labels themselves: a lower bound on "
        "the error of a constant, not a predictor that existed beforehand",
    ]
    data = Evaluated(
        reference=y,
        predicted=predicted,
        sigma_tree=column(sigma_tree_column),
        sigma_seed=column(sigma_seed_column),
        lower=column(lower_column),
        upper=column(upper_column),
        out_of_domain=column(ood_column),
        baselines={"mean_of_these_labels": np.full(len(common), float(np.mean(y[usable])))}
        if usable.any()
        else None,
        groups=labels.loc[common, list(group_columns)].astype(object) if group_columns else None,
    )
    report = _header("predictions", None, notes)
    report["target"] = {"name": target, "unit": unit}
    report["data"] = {
        "n_rows": len(labels),
        "n_labelled": int(np.isfinite(y_all.to_numpy()).sum()),
        "n_predictions": len(predictions),
        "n_joined": len(common),
        "n_labelled_with_prediction": int(usable.sum()),
    }
    report.update(
        build_report(
            data,
            thresholds=thresholds,
            interval_level=interval_level,
            min_rows=min_rows,
            n_resamples=n_resamples,
            seed=seed,
        )
    )
    return report


# ------------------------------------------------------------------ summary
def _line(name: str, record: Mapping[str, Any] | None, unit: str = "") -> str:
    if record is None or record.get("value") is None:
        return f"{name} not defined"
    text = f"{name} {record['value']:g}"
    if record.get("ci_low") is not None:
        text += f" [{record['ci_low']:g}, {record['ci_high']:g}]"
    return text + (f" {unit}" if unit else "")


def _metrics_text(metrics: Mapping[str, Any], unit: str) -> str:
    if "refused" in metrics:
        return f"n = {metrics['n']}: not computed ({metrics['refused']})"
    parts = [
        _line("MAE", metrics["mae"], unit),
        _line("RMSE", metrics["rmse"], unit),
        _line("signed error", metrics["signed_error"], unit),
        _line("R2", metrics["r2"]),
        _line("Spearman", metrics["spearman"]),
        _line("Pearson", metrics["pearson"]),
    ]
    return f"n = {metrics['n']}: " + "; ".join(parts)


def summary_text(report: Mapping[str, Any]) -> str:
    """A short plain-text summary of a report: every line carries its number of rows."""
    unit = report.get("target", {}).get("unit", "")
    lines = [
        f"Evaluation ({report['mode']}) of {report.get('target', {}).get('name', 'the target')} in {unit}",
        f"Intervals in brackets: 95 % (bootstrap over rows; exact binomial for proportions). "
        f"Statistics are not computed below {report['min_rows']} rows.",
        "",
        "Overall      " + _metrics_text(report["overall"], unit),
    ]
    baselines = report.get("baselines")
    if baselines:
        for name, metrics in baselines["models"].items():
            if name != "model":
                lines.append(f"Baseline {name}: " + _metrics_text(metrics, unit))
        for name, record in baselines["absolute_error_difference"].items():
            if "refused" in record:
                lines.append(
                    f"  |error| {name.replace('_minus_', ' minus ')}: not computed ({record['refused']})"
                )
                continue
            verdict = (
                "the interval excludes zero"
                if record["interval_excludes_zero"]
                else "the interval contains zero: no difference shown on these rows"
            )
            lines.append(
                f"  |error| {name.replace('_minus_', ' minus ')} (n = {record['n']}): "
                + _line("mean", record, unit)
                + f"; {verdict}"
            )
    for column, groups in report.get("by_group", {}).items():
        lines += ["", f"By {column}"]
        lines += [f"  {name}: " + _metrics_text(metrics, unit) for name, metrics in groups.items()]
    for record in report.get("thresholds", []):
        head = f"Below {record['threshold']:g} {unit}"
        if "refused" in record:
            lines += ["", f"{head}: n = {record['n']}: not computed ({record['refused']})"]
            continue
        lines += [
            "",
            f"{head} (n = {record['n']}; {record['n_positive']} labels below, {record['n_flagged']} "
            "predictions below)",
            "  " + "; ".join(_proportion_text(k, record[k]) for k in ("recall", "precision", "specificity")),
        ]
    spread = report.get("spread")
    if spread:
        lines += ["", "Spread against absolute error (an observation on these rows, not a calibration)"]
        for name in ("sigma_tree", "sigma_seed"):
            record = spread.get(name)
            if record is None:
                continue
            if "refused" in record:
                lines.append(f"  {name}: n = {record['n']}: not computed ({record['refused']})")
                continue
            within = "; ".join(
                f"within {w['multiple']:g} x: {w['k']} of {w['n']} ({_ci(w)})" for w in record["within"]
            )
            lines.append(
                f"  {name} (n = {record['n']}): "
                + _line("Spearman with |error|", record["spearman_spread_vs_absolute_error"])
                + f"; {within}"
            )
    found = report.get("coverage")
    if found:
        lines += [
            "",
            f"Interval coverage at nominal level {found['nominal_level']}: "
            + (f"{found['k']} of {found['n']} ({_ci(found)})" if found["n"] else "no row with an interval"),
        ]
    domain = report.get("applicability")
    if domain:
        lines += [
            "",
            "Inside the applicability domain   " + _metrics_text(domain["inside"], unit),
            "Outside the applicability domain  " + _metrics_text(domain["outside"], unit),
        ]
    for note in report.get("notes", []):
        lines.append(f"note: {note}")
    lines += ["", report["statement"]]
    return "\n".join(lines) + "\n"


def _ci(record: Mapping[str, Any]) -> str:
    if record.get("value") is None:
        return "no value"
    return f"{record['value']:g} [{record['ci_low']:g}, {record['ci_high']:g}]"


def _proportion_text(name: str, record: Mapping[str, Any]) -> str:
    return f"{name} {record['k']} of {record['n']} ({_ci(record)})"
