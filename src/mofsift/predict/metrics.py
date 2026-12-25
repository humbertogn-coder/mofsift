"""Error statistics with sample sizes, intervals and a refusal below a minimum number of rows.

Every function returns plain records (dictionaries of numbers, ``None`` for what is not
defined), rounded for output. Three rules hold throughout:

* the number of rows ``n`` is part of every record;
* a statistic is not computed from fewer than ``min_rows`` rows: the record then holds ``n`` and
  ``refused`` (the reason) and no number;
* a statistic that is not defined (a correlation with a constant variable, a precision without
  any flagged row) is ``None``, never zero.

Intervals of error statistics are percentile bootstrap intervals over rows (2,000 resamples, a
fixed seed); intervals of proportions are exact binomial (Clopper-Pearson). They describe the
rows evaluated. They say nothing about rows of another kind.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from mofsift.predict.calibration import CI_LEVEL, proportion

MIN_ROWS = 10
"""Default smallest number of rows from which a statistic is computed."""
N_RESAMPLES = 2000
DIGITS = 4


def tidy(value: float | None, digits: int = DIGITS) -> float | None:
    """Round for output; missing and non-finite values become ``None``; no negative zero."""
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    rounded = round(number, digits)
    return 0.0 if rounded == 0 else rounded


# ------------------------------------------------------------- point values
def rankdata(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Average ranks; ``scipy.stats`` is imported on first use because it is slow to import."""
    from scipy.stats import rankdata as ranks

    return ranks(values, axis=axis)


def mae(predicted: np.ndarray, reference: np.ndarray) -> float | None:
    return float(np.mean(np.abs(predicted - reference))) if len(reference) else None


def rmse(predicted: np.ndarray, reference: np.ndarray) -> float | None:
    return float(np.sqrt(np.mean((predicted - reference) ** 2))) if len(reference) else None


def signed_error(predicted: np.ndarray, reference: np.ndarray) -> float | None:
    """Mean of predicted minus reference: positive when the prediction is too large."""
    return float(np.mean(predicted - reference)) if len(reference) else None


def r2(predicted: np.ndarray, reference: np.ndarray) -> float | None:
    """Coefficient of determination against the mean of the evaluated labels; ``None`` if constant."""
    if len(reference) < 2:
        return None
    total = float(np.sum((reference - reference.mean()) ** 2))
    if total == 0:
        return None
    return 1.0 - float(np.sum((reference - predicted) ** 2)) / total


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Rank correlation with average ranks for ties; ``None`` when a variable is constant."""
    if len(x) < 2:
        return None
    return pearson(rankdata(x), rankdata(y))


STATISTICS: dict[str, Callable[[np.ndarray, np.ndarray], float | None]] = {
    "mae": mae,
    "rmse": rmse,
    "signed_error": signed_error,
    "r2": r2,
    "pearson": pearson,
    "spearman": spearman,
}


# ---------------------------------------------------------------- bootstrap
def _rows_pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dx, dy = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    den = np.sqrt((dx**2).sum(axis=1) * (dy**2).sum(axis=1))
    constant = (np.ptp(x, axis=1) == 0) | (np.ptp(y, axis=1) == 0) | (den == 0)
    out = np.full(x.shape[0], np.nan)
    out[~constant] = (dx * dy).sum(axis=1)[~constant] / den[~constant]
    return out


def _rows_r2(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    total = ((r - r.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    out = np.full(p.shape[0], np.nan)
    out[total > 0] = 1.0 - ((r - p) ** 2).sum(axis=1)[total > 0] / total[total > 0]
    return out


_ROWWISE: dict[Callable[..., float | None], Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    mae: lambda p, r: np.abs(p - r).mean(axis=1),
    rmse: lambda p, r: np.sqrt(((p - r) ** 2).mean(axis=1)),
    signed_error: lambda p, r: (p - r).mean(axis=1),
    r2: _rows_r2,
    pearson: _rows_pearson,
    spearman: lambda x, y: _rows_pearson(rankdata(x, axis=1), rankdata(y, axis=1)),
}
"""The statistics above for many resamples at once (one resample per row; NaN where not defined)."""
_CHUNK_CELLS = 2_000_000


def bootstrap_interval(
    statistic: Callable[[np.ndarray, np.ndarray], float | None],
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
    level: float = CI_LEVEL,
    min_defined: float = 0.9,
) -> tuple[float, float] | None:
    """Percentile interval of ``statistic(x, y)`` over rows resampled with replacement.

    The pairs are resampled together. Resamples in which the statistic is not defined are left
    out; when fewer than ``min_defined`` of them are defined, no interval is returned. The
    statistics of this module are evaluated for many resamples at once; any other function is
    called once per resample.
    """
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) != len(b):
        raise ValueError("x and y must have the same length")
    if len(a) < 2 or n_resamples < 1:
        return None
    rng = np.random.default_rng(seed)
    rowwise = _ROWWISE.get(statistic)
    step = max(1, _CHUNK_CELLS // len(a))
    parts = []
    for start in range(0, n_resamples, step):
        draws = rng.integers(0, len(a), size=(min(step, n_resamples - start), len(a)))
        if rowwise is not None:
            parts.append(rowwise(a[draws], b[draws]))
        else:
            values = [statistic(a[i], b[i]) for i in draws]
            parts.append(np.array([np.nan if v is None else v for v in values], dtype=float))
    found = np.concatenate(parts)
    defined = found[np.isfinite(found)]
    if len(defined) < min_defined * n_resamples:
        return None
    alpha = 1.0 - level
    low, high = np.quantile(defined, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def _with_interval(
    statistic: Callable[[np.ndarray, np.ndarray], float | None],
    x: np.ndarray,
    y: np.ndarray,
    n_resamples: int,
    seed: int,
) -> dict[str, float | None]:
    value = statistic(x, y)
    interval = (
        bootstrap_interval(statistic, x, y, n_resamples=n_resamples, seed=seed) if value is not None else None
    )
    return {
        "value": tidy(value),
        "ci_low": tidy(interval[0]) if interval else None,
        "ci_high": tidy(interval[1]) if interval else None,
    }


def _refusal(n: int, min_rows: int) -> str:
    return f"n = {n} is below the minimum of {min_rows} rows"


def _pairs(predicted: Sequence[float], reference: Sequence[float]) -> tuple[np.ndarray, np.ndarray, int]:
    p, r = np.asarray(predicted, dtype=float), np.asarray(reference, dtype=float)
    if p.shape != r.shape:
        raise ValueError("predictions and labels must have the same length")
    usable = np.isfinite(p) & np.isfinite(r)
    return p[usable], r[usable], int((~usable).sum())


# ---------------------------------------------------------------- records
def regression_metrics(
    predicted: Sequence[float],
    reference: Sequence[float],
    *,
    min_rows: int = MIN_ROWS,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """MAE, RMSE, signed error, R2, Pearson and Spearman with bootstrap intervals.

    Rows without a prediction or without a label are left out and counted in ``n_without``.
    """
    p, r, without = _pairs(predicted, reference)
    out: dict[str, Any] = {"n": len(r), "n_without": without}
    if len(r) < min_rows:
        out["refused"] = _refusal(len(r), min_rows)
        return out
    for name, statistic in STATISTICS.items():
        out[name] = _with_interval(statistic, p, r, n_resamples, seed)
    out["ci"] = {"level": CI_LEVEL, "method": "percentile bootstrap over rows", "n_resamples": n_resamples}
    return out


def grouped_metrics(
    predicted: Sequence[float],
    reference: Sequence[float],
    groups: Sequence[object],
    **options: Any,
) -> dict[str, dict[str, Any]]:
    """:func:`regression_metrics` per group, in sorted order; rows without a group under ``(missing)``."""
    labels = np.array(["(missing)" if g is None or g != g else str(g) for g in groups], dtype=object)
    p, r = np.asarray(predicted, dtype=float), np.asarray(reference, dtype=float)
    if len(labels) != len(p):
        raise ValueError("groups must have one entry per row")
    return {
        name: regression_metrics(p[labels == name], r[labels == name], **options)
        for name in sorted(set(labels))
    }


def paired_error_difference(
    predicted: Sequence[float],
    other: Sequence[float],
    reference: Sequence[float],
    *,
    min_rows: int = MIN_ROWS,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """Mean of ``|predicted - reference| - |other - reference|`` on the same rows, with an interval.

    Negative: ``predicted`` has the smaller absolute error on these rows. ``interval_excludes_zero``
    says whether the bootstrap interval lies on one side of zero; when it does not, the rows do
    not show a difference.
    """
    p, o, r = (np.asarray(a, dtype=float) for a in (predicted, other, reference))
    usable = np.isfinite(p) & np.isfinite(o) & np.isfinite(r)
    n = int(usable.sum())
    out: dict[str, Any] = {"n": n, "n_without": int((~usable).sum())}
    if n < min_rows:
        out["refused"] = _refusal(n, min_rows)
        return out
    difference = np.abs(p[usable] - r[usable]) - np.abs(o[usable] - r[usable])
    # the mean of the differences is the signed error of the differences against zero
    record = _with_interval(signed_error, difference, np.zeros(n), n_resamples, seed)
    low, high = record["ci_low"], record["ci_high"]
    out.update(record)
    out["interval_excludes_zero"] = None if low is None or high is None else bool(low > 0 or high < 0)
    return out


def compare_models(
    predictions: Mapping[str, Sequence[float]],
    reference: Sequence[float],
    *,
    main: str,
    min_rows: int = MIN_ROWS,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """The statistics of several predictors on the rows all of them predicted, and paired differences.

    ``main`` is compared with every other entry by :func:`paired_error_difference`.
    """
    if main not in predictions:
        raise ValueError(f"{main!r} is not among the predictions")
    r = np.asarray(reference, dtype=float)
    arrays = {name: np.asarray(values, dtype=float) for name, values in predictions.items()}
    usable = np.isfinite(r)
    for values in arrays.values():
        usable &= np.isfinite(values)
    options = {"min_rows": min_rows, "n_resamples": n_resamples, "seed": seed}
    return {
        "n": int(usable.sum()),
        "models": {name: regression_metrics(v[usable], r[usable], **options) for name, v in arrays.items()},
        "absolute_error_difference": {
            f"{main}_minus_{name}": paired_error_difference(
                arrays[main][usable], v[usable], r[usable], **options
            )
            for name, v in arrays.items()
            if name != main
        },
    }


def threshold_classification(
    predicted: Sequence[float],
    reference: Sequence[float],
    thresholds: Sequence[float],
    *,
    min_rows: int = MIN_ROWS,
) -> list[dict[str, Any]]:
    """ "Below the threshold" as a binary question, for thresholds given by the user.

    A row is positive when its label is below the threshold and flagged when its prediction is.
    Recall, precision and specificity come with counts and exact binomial intervals; a proportion
    without trials (precision when nothing is flagged) has no value.
    """
    p, r, without = _pairs(predicted, reference)
    out = []
    for threshold in thresholds:
        record: dict[str, Any] = {"threshold": float(threshold), "n": len(r), "n_without": without}
        if len(r) < min_rows:
            record["refused"] = _refusal(len(r), min_rows)
            out.append(record)
            continue
        positive, flagged = r < threshold, p < threshold
        tp, fp = int((flagged & positive).sum()), int((flagged & ~positive).sum())
        fn, tn = int((~flagged & positive).sum()), int((~flagged & ~positive).sum())
        record.update(
            {
                "n_positive": tp + fn,
                "n_negative": fp + tn,
                "n_flagged": tp + fp,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "recall": proportion(tp, tp + fn),
                "precision": proportion(tp, tp + fp),
                "specificity": proportion(tn, tn + fp),
            }
        )
        out.append(record)
    return out


def spread_error_relation(
    predicted: Sequence[float],
    reference: Sequence[float],
    spread: Sequence[float],
    *,
    multiples: Sequence[float] = (1.0, 2.0),
    min_rows: int = MIN_ROWS,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """How a spread relates to the absolute errors on labelled rows.

    Rank correlation between spread and absolute error, and the fraction of labels within
    ``prediction -/+ k * spread``. An observation on the rows given; it is a calibration only if
    those rows are a sample of the rows the model will be applied to.
    """
    p, r, s = (np.asarray(a, dtype=float) for a in (predicted, reference, spread))
    usable = np.isfinite(p) & np.isfinite(r) & np.isfinite(s)
    n = int(usable.sum())
    out: dict[str, Any] = {"n": n, "n_without": int((~usable).sum())}
    if n < min_rows:
        out["refused"] = _refusal(n, min_rows)
        return out
    error = np.abs(p[usable] - r[usable])
    out["spearman_spread_vs_absolute_error"] = _with_interval(spearman, s[usable], error, n_resamples, seed)
    out["mean_spread"] = tidy(float(s[usable].mean()))
    out["mean_absolute_error"] = tidy(float(error.mean()))
    out["within"] = [
        {"multiple": float(k), **proportion(int((error <= k * s[usable]).sum()), n)} for k in multiples
    ]
    return out
