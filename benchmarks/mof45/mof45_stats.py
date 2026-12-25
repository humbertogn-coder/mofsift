"""Statistics shared by the MOF45 analyses.

Everything here is small and explicit on purpose: the data set has 45 frameworks, 36 labels and five
structural failures, so every proportion is reported with its counts and with an interval, and no
statistic is computed on fewer rows than the caller allows.

* Proportions get exact binomial (Clopper-Pearson) intervals.
* Balanced accuracy is the mean of two proportions measured on different rows. Its interval is the
  mean of the two Clopper-Pearson intervals taken at level ``1 - (1 - level) / 2`` each (Bonferroni),
  which covers the true value with at least the stated probability. It is conservative.
* ROC-AUC is the Mann-Whitney probability that a positive has the larger score, ties counted half.
* Bootstrap intervals are percentile intervals over rows resampled with replacement, from a seeded
  generator, so the same input gives the same numbers.

A statistic that cannot be computed is ``None``, never zero.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import beta, hypergeom, rankdata

LEVEL = 0.95
"""Default confidence level of every interval."""


def tidy(value: float | None, digits: int = 4) -> float | None:
    """Round for output; missing and non-finite values become ``None``; no negative zero."""
    if value is None or not math.isfinite(value):
        return None
    out = round(float(value), digits)
    return 0.0 if out == 0 else out


# ------------------------------------------------------------ proportions
def clopper_pearson(k: int, n: int, level: float = LEVEL) -> tuple[float, float] | None:
    """Exact two-sided binomial interval for ``k`` successes in ``n`` trials; ``None`` when n is 0."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"not a count of successes in trials: k={k}, n={n}")
    if n == 0:
        return None
    alpha = 1.0 - level
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


def proportion(k: int, n: int, level: float = LEVEL, digits: int = 4) -> dict[str, Any]:
    """``k`` of ``n`` as a record: counts, value and Clopper-Pearson interval (``None`` when n is 0)."""
    interval = clopper_pearson(k, n, level)
    return {
        "k": int(k),
        "n": int(n),
        "value": tidy(k / n, digits) if n else None,
        "ci_low": tidy(interval[0], digits) if interval else None,
        "ci_high": tidy(interval[1], digits) if interval else None,
    }


def confusion(flagged: Sequence[bool], positive: Sequence[bool]) -> dict[str, int]:
    """Counts of a binary screen: ``flagged`` is the prediction, ``positive`` the outcome."""
    if len(flagged) != len(positive):
        raise ValueError("flagged and positive must have the same length")
    pairs = list(zip(flagged, positive, strict=True))
    return {
        "tp": sum(1 for f, p in pairs if f and p),
        "fp": sum(1 for f, p in pairs if f and not p),
        "fn": sum(1 for f, p in pairs if not f and p),
        "tn": sum(1 for f, p in pairs if not f and not p),
    }


def binary_metrics(tp: int, fp: int, fn: int, tn: int, level: float = LEVEL) -> dict[str, Any]:
    """Recall, precision, specificity, false-rejection rate and balanced accuracy, with intervals.

    The false-rejection rate is the share of negatives that the screen flags, ``fp / (fp + tn)``.
    Precision is ``None`` when nothing is flagged.
    """
    recall = proportion(tp, tp + fn, level)
    specificity = proportion(tn, tn + fp, level)
    out: dict[str, Any] = {
        "n_positive": tp + fn,
        "n_negative": fp + tn,
        "recall": recall,
        "precision": proportion(tp, tp + fp, level),
        "specificity": specificity,
        "false_rejection_rate": proportion(fp, fp + tn, level),
    }
    balanced: dict[str, Any] = {"value": None, "ci_low": None, "ci_high": None}
    if tp + fn and fp + tn:
        joint = 1.0 - (1.0 - level) / 2.0
        r = clopper_pearson(tp, tp + fn, joint)
        s = clopper_pearson(tn, tn + fp, joint)
        assert r is not None and s is not None
        balanced = {
            "value": tidy(0.5 * (tp / (tp + fn) + tn / (tn + fp))),
            "ci_low": tidy(0.5 * (r[0] + s[0])),
            "ci_high": tidy(0.5 * (r[1] + s[1])),
        }
    out["balanced_accuracy"] = balanced
    return out


# ------------------------------------------------------------------ ranks
def roc_auc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float | None:
    """Probability that a positive has a larger score than a negative; ties count one half."""
    pos = np.asarray(positive_scores, dtype=float)
    neg = np.asarray(negative_scores, dtype=float)
    if len(pos) == 0 or len(neg) == 0 or np.isnan(pos).any() or np.isnan(neg).any():
        return None
    ranks = rankdata(np.concatenate([pos, neg]))
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Pearson correlation; ``None`` with fewer than two rows or a constant variable."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman rank correlation (average ranks for ties); ``None`` when it is not defined."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) < 2:
        return None
    return pearson(rankdata(a), rankdata(b))


# ----------------------------------------------------------------- errors
def mean_absolute_error(predicted: Sequence[float], reference: Sequence[float]) -> float | None:
    d = np.asarray(predicted, dtype=float) - np.asarray(reference, dtype=float)
    return float(np.abs(d).mean()) if len(d) else None


def root_mean_square_error(predicted: Sequence[float], reference: Sequence[float]) -> float | None:
    d = np.asarray(predicted, dtype=float) - np.asarray(reference, dtype=float)
    return float(np.sqrt((d**2).mean())) if len(d) else None


def mean_signed_error(predicted: Sequence[float], reference: Sequence[float]) -> float | None:
    """Mean of predicted minus reference: positive when the prediction is too large."""
    d = np.asarray(predicted, dtype=float) - np.asarray(reference, dtype=float)
    return float(d.mean()) if len(d) else None


# -------------------------------------------------------------- bootstrap
def bootstrap_interval(
    statistic: Callable[[np.ndarray, np.ndarray], float | None],
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    level: float = LEVEL,
    min_defined: float = 0.9,
) -> tuple[float, float] | None:
    """Percentile interval of ``statistic(x, y)`` over rows resampled with replacement.

    The pairs are resampled together. Resamples in which the statistic is not defined (a constant
    variable, for example) are left out; when fewer than ``min_defined`` of them are defined, no
    interval is returned.
    """
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) != len(b):
        raise ValueError("x and y must have the same length")
    if len(a) < 2 or n_resamples < 1:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(a), size=(n_resamples, len(a)))
    values = [statistic(a[i], b[i]) for i in draws]
    defined = np.array([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if len(defined) < min_defined * n_resamples:
        return None
    alpha = 1.0 - level
    low, high = np.quantile(defined, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


# ------------------------------------------------------------- enrichment
def top_k_enrichment(scores: Sequence[float], hit: Sequence[bool], k: int) -> dict[str, Any] | None:
    """Hits among the ``k`` rows with the smallest score, against random selection of ``k`` rows.

    Rows are ordered by score, then by their position, so that ties are broken the same way every
    time; ``ties_at_cut`` says whether a tie crosses the cut. ``p_random_at_least`` is the
    hypergeometric probability that ``k`` rows drawn at random hold at least as many hits.
    ``None`` when ``k`` is not between 1 and the number of rows.
    """
    s = np.asarray(scores, dtype=float)
    h = np.asarray(hit, dtype=bool)
    n = len(s)
    if not 1 <= k <= n:
        return None
    order = np.lexsort((np.arange(n), s))
    chosen = order[:k]
    hits_top, hits_all = int(h[chosen].sum()), int(h.sum())
    expected = k * hits_all / n
    return {
        "k": int(k),
        "n": int(n),
        "hits_in_top_k": hits_top,
        "hits_total": hits_all,
        "expected_at_random": tidy(expected),
        "enrichment_factor": tidy(hits_top / expected) if expected > 0 else None,
        "p_random_at_least": tidy(float(hypergeom.sf(hits_top - 1, n, hits_all, k))),
        "ties_at_cut": bool(k < n and s[order[k - 1]] == s[order[k]]),
    }
