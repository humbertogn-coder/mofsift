"""Split conformal prediction intervals, and the measurement of their coverage.

**Method.** A calibration set is kept apart from training. For each of its ``n`` rows a score is
computed from the label ``y`` and the prediction of the model that never saw the row:

* ``split_absolute``: ``|y - mean|``. The interval of a new row is ``mean -/+ q``, the same width
  for every row.
* ``split_normalised``: ``|y - mean| / max(sigma_tree, floor)``. The interval is
  ``mean -/+ q * max(sigma_tree, floor)``: wider where the trees disagree. ``floor`` is fixed
  before calibration (from the training targets) so that a row on which all trees agree does not
  get an interval of zero width.

``q`` is the ``k``-th smallest score with ``k = ceil((n + 1) * level)``. If ``k > n`` the quantile
does not exist: the calibration set is too small for that level (``n`` must be at least
``level / (1 - level)``: 9 rows for 0.90, 19 for 0.95, 99 for 0.99) and no interval is given.

**What is guaranteed, and when.** If the calibration rows and the new row are exchangeable (drawn
alike, in any order), the interval contains the true value with probability at least ``level``,
on average over calibration sets and new rows. It is a statement about the average, not about a
single row or a subgroup (a metal, a topology).

**When it does not hold.** Exchangeability fails whenever the new rows are not drawn like the
calibration rows. That is the normal case in this package: a model calibrated on a database of
synthesised, DFT-relaxed frameworks and applied to hypothetical, as-assembled ones. The coverage
on such rows can be far below ``level`` and nothing in the calibration can reveal it; only labels
of the new kind of row can (:func:`coverage`). An interval is therefore reported together with
the applicability flag, and ``docs/uncertainty.md`` says what was measured.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

METHOD_ABSOLUTE = "split_absolute"
METHOD_NORMALISED = "split_normalised"
METHODS = (METHOD_ABSOLUTE, METHOD_NORMALISED)
CI_LEVEL = 0.95


class CalibrationError(ValueError):
    """A calibration cannot be computed or used as asked."""


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise CalibrationError(f"an interval level must lie between 0 and 1, got {level}")


def conformal_rank(n: int, level: float) -> int | None:
    """Rank ``k = ceil((n + 1) * level)`` of the score that bounds the interval; ``None`` if ``k > n``."""
    _check_level(level)
    k = math.ceil((n + 1) * level - 1e-9)
    return k if 1 <= k <= n else None


def min_calibration_size(level: float) -> int:
    """Smallest calibration set for which the quantile of ``level`` exists."""
    _check_level(level)
    return math.ceil(level / (1.0 - level) - 1e-9)


def conformal_quantile(scores: Sequence[float], level: float) -> float | None:
    """The finite-sample quantile of the calibration scores; ``None`` when it does not exist."""
    values = np.sort(np.asarray(scores, dtype=float))
    if np.isnan(values).any():
        raise CalibrationError("calibration scores must not be missing")
    k = conformal_rank(len(values), level)
    return None if k is None else float(values[k - 1])


def conformal_scores(
    y: Sequence[float],
    mean: Sequence[float],
    method: str = METHOD_ABSOLUTE,
    sigma: Sequence[float] | None = None,
    sigma_floor: float | None = None,
) -> np.ndarray:
    """Scores of calibration rows: absolute residuals, divided by the spread for the normalised method."""
    residual = np.abs(np.asarray(y, dtype=float) - np.asarray(mean, dtype=float))
    if method == METHOD_ABSOLUTE:
        return residual
    if method != METHOD_NORMALISED:
        raise CalibrationError(f"unknown interval method {method!r}; known: {', '.join(METHODS)}")
    if sigma is None or sigma_floor is None or not sigma_floor > 0:
        raise CalibrationError("the normalised method needs the spread of every row and a positive floor")
    return residual / np.maximum(np.asarray(sigma, dtype=float), sigma_floor)


@dataclass(frozen=True)
class ConformalCalibration:
    """Sorted calibration scores of one model, with what is needed to turn them into intervals."""

    method: str
    scores: tuple[float, ...]
    sigma_floor: float | None = None
    spread: str | None = None  # the spread the normalised method divides by ("sigma_tree")

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise CalibrationError(f"unknown interval method {self.method!r}; known: {', '.join(METHODS)}")
        if list(self.scores) != sorted(self.scores):
            raise CalibrationError("calibration scores must be sorted")

    @property
    def n(self) -> int:
        return len(self.scores)

    def quantile(self, level: float) -> float | None:
        return conformal_quantile(self.scores, level)

    def problem(self, level: float) -> str | None:
        """Why no interval of ``level`` can be given, or ``None`` when it can."""
        if conformal_rank(self.n, level) is None:
            return (
                f"the calibration set ({self.n} rows) is too small for level {level:g}: the "
                f"finite-sample quantile needs at least {min_calibration_size(level)} rows"
            )
        return None

    def interval(
        self, mean: Sequence[float], level: float, sigma: Sequence[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Lower and upper bounds for every row; ``None`` when the quantile does not exist."""
        q = self.quantile(level)
        if q is None:
            return None
        centre = np.asarray(mean, dtype=float)
        if self.method == METHOD_ABSOLUTE:
            half = np.full_like(centre, q)
        else:
            if sigma is None or self.sigma_floor is None:
                raise CalibrationError("the normalised method needs the spread of every row")
            half = q * np.maximum(np.asarray(sigma, dtype=float), self.sigma_floor)
        return centre - half, centre + half

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n": self.n,
            "scores": [float(s) for s in self.scores],
            "sigma_floor": self.sigma_floor,
            "spread": self.spread,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConformalCalibration:
        return cls(
            method=str(data["method"]),
            scores=tuple(float(s) for s in data["scores"]),
            sigma_floor=None if data.get("sigma_floor") is None else float(data["sigma_floor"]),
            spread=data.get("spread"),
        )


def calibrate(
    y: Sequence[float],
    mean: Sequence[float],
    method: str = METHOD_ABSOLUTE,
    sigma: Sequence[float] | None = None,
    sigma_floor: float | None = None,
) -> ConformalCalibration:
    """Calibration from rows the model was not trained on."""
    scores = conformal_scores(y, mean, method, sigma, sigma_floor)
    if len(scores) == 0:
        raise CalibrationError("the calibration set is empty")
    if not np.isfinite(scores).all():
        raise CalibrationError("a calibration row has a missing label or prediction")
    normalised = method == METHOD_NORMALISED
    return ConformalCalibration(
        method=method,
        scores=tuple(float(s) for s in np.sort(scores)),
        sigma_floor=float(sigma_floor) if normalised and sigma_floor is not None else None,
        spread="sigma_tree" if normalised else None,
    )


def clopper_pearson(k: int, n: int, level: float = CI_LEVEL) -> tuple[float, float] | None:
    """Exact two-sided binomial interval for ``k`` successes in ``n`` trials; ``None`` when n is 0."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"cannot have {k} successes in {n} trials")
    if n == 0:
        return None
    alpha = 1.0 - level
    from scipy.stats import beta  # here: slow to import, and the command line imports this module

    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


def proportion(k: int, n: int, level: float = CI_LEVEL, digits: int = 4) -> dict[str, Any]:
    """``k`` of ``n`` as a record with its exact binomial interval (values ``None`` when n is 0)."""
    interval = clopper_pearson(k, n, level)
    if interval is None:
        return {"k": k, "n": n, "value": None, "ci_low": None, "ci_high": None}
    return {
        "k": k,
        "n": n,
        "value": round(k / n, digits),
        "ci_low": round(interval[0], digits),
        "ci_high": round(interval[1], digits),
    }


def coverage(
    y: Sequence[float], lower: Sequence[float], upper: Sequence[float], level: float = CI_LEVEL
) -> dict[str, Any]:
    """Fraction of labels inside their interval, with counts and an exact binomial interval.

    Rows without a label or without an interval are left out and counted in ``n_without``.
    """
    truth, low, high = (np.asarray(a, dtype=float) for a in (y, lower, upper))
    usable = np.isfinite(truth) & np.isfinite(low) & np.isfinite(high)
    inside = (truth[usable] >= low[usable]) & (truth[usable] <= high[usable])
    out = proportion(int(inside.sum()), int(usable.sum()), level)
    out["n_without"] = int((~usable).sum())
    out["ci_level"] = level
    return out
