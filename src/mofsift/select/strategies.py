"""Selection strategies: small numerical functions that turn columns into a score.

Every function states its direction: whether the smallest or the largest score is the best
row. None of them chooses anything: the batch is chosen by :mod:`mofsift.select.batch`, which
walks the rows in the order of the score under the constraints.

Missing values. ``greedy``, the confidence bounds, ``per_cost`` and ``mofal_acquisition`` work
row by row and return NaN for a row with a missing input. ``weighted_sum``, ``pareto_fronts``,
``standardise`` and the max-min functions compare rows with each other and refuse an input with
a missing value; the stage hands them the rows that have every value. A missing value is never
replaced by zero or by a default.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

MINIMISE, MAXIMISE = "minimise", "maximise"

DIRECTIONS: dict[str, str | None] = {
    "greedy": None,  # the direction of the column, given by the user
    "random": MINIMISE,
    "lcb": MINIMISE,
    "ucb": MAXIMISE,
    "maxmin": MAXIMISE,
    "pareto": MINIMISE,
    "weighted_sum": MINIMISE,
    "per_cost": MAXIMISE,
    "mofal_acquisition": MINIMISE,
}
"""Whether the smallest or the largest score of a strategy is the best row."""


def _floats(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _complete(matrix: Any, what: str) -> np.ndarray:
    out = np.asarray(matrix, dtype=float)
    if out.ndim != 2:
        raise ValueError(f"{what} must be a table of rows and columns")
    if not np.isfinite(out).all():
        raise ValueError(f"{what} must not hold missing or infinite values")
    return out


def greedy(values: Any) -> np.ndarray:
    """The column itself. Direction: the one the user states for the column."""
    return _floats(values).copy()


def lower_confidence_bound(mean: Any, spread: Any, kappa: float = 1.0) -> np.ndarray:
    """``mean - kappa * spread``. Direction: minimise (for a quantity that should be small).

    With ``kappa = 0`` this is the greedy rule on the mean. The spread of an ensemble is not a
    calibrated uncertainty, so the bound is not a confidence limit in the statistical sense.
    """
    return _floats(mean) - kappa * _floats(spread)


def upper_confidence_bound(mean: Any, spread: Any, kappa: float = 1.0) -> np.ndarray:
    """``mean + kappa * spread``. Direction: maximise (for a quantity that should be large)."""
    return _floats(mean) + kappa * _floats(spread)


def random_scores(ids: Sequence[str], seed: int) -> np.ndarray:
    """One uniform number in [0, 1) per record ID. Direction: minimise.

    The numbers are drawn with ``numpy.random.default_rng(seed)`` for the IDs in sorted order,
    so that the result depends on the seed and on the set of IDs, not on the order of the rows.
    """
    ids = [str(i) for i in ids]
    if len(set(ids)) != len(ids):
        raise ValueError("record IDs must be unique")
    drawn = np.random.default_rng(seed).random(len(ids))
    by_id = dict(zip(sorted(ids), drawn, strict=True))
    return np.array([by_id[i] for i in ids], dtype=float)


def per_cost(benefit: Any, cost: Any) -> np.ndarray:
    """``benefit / cost``. Direction: maximise.

    The benefit must be a quantity that is better when larger and is never negative (a
    probability, an expected improvement): the ratio of a negative benefit would rank the more
    expensive of two equally bad rows first. A cost that is not positive gives NaN.
    """
    benefit, cost = _floats(benefit), _floats(cost)
    if (benefit[np.isfinite(benefit)] < 0).any():
        raise ValueError("per_cost needs a benefit that is never negative")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cost > 0, benefit / cost, np.nan)


def mofal_acquisition(
    mean: Any,
    spread: Any,
    groups: Sequence[Any],
    ood: Any,
    labels_per_group: Mapping[str, int],
    *,
    kappa: float = 1.0,
    alpha: float = 0.3,
    beta: float = 0.5,
) -> np.ndarray:
    """The acquisition score of the reference study. Direction: minimise.

    ``score = mean - kappa * spread - alpha / max(1, N_group) + beta * I_ood``

    ``N_group`` is the number of accepted labels already held for the group of the row (the net
    in the study), taken from ``labels_per_group``; a group that is not listed has none. Because
    of ``max(1, .)`` a group with one label gets the same bonus as a group with none. ``I_ood``
    is 1 for a row outside the applicability domain and 0 otherwise. The operations are carried
    out in the order of ``src/mofal/acquisition.py:23-25`` of the reference repository, so the
    result is the same floating-point number. A row with a missing mean, spread, group or flag
    gets NaN: a missing flag is not read as "inside the domain".
    """
    mean, spread = _floats(mean), _floats(spread)
    novelty = np.full(len(mean), np.nan)
    flag = np.full(len(mean), np.nan)
    for i, (group, outside) in enumerate(zip(groups, ood, strict=True)):
        if not pd.isna(group):
            novelty[i] = 1.0 / max(1, int(labels_per_group.get(str(group), 0)))
        if not pd.isna(outside):
            if not isinstance(outside, (bool, np.bool_)) and outside not in (0, 1):
                raise ValueError(f"the out-of-domain flag must be true or false, not {outside!r}")
            flag[i] = float(bool(outside))
    return mean - kappa * spread - alpha * novelty + beta * flag


# ------------------------------------------------------------- several columns
def standardise(matrix: Any, how: str = "zscore") -> np.ndarray:
    """Put the columns of ``matrix`` on one scale, with statistics over the rows given.

    ``zscore``: ``(x - mean) / s`` with the population standard deviation ``s`` (divisor n).
    ``range``: ``(x - min) / (max - min)``. ``none``: unchanged. A constant column becomes
    zero in the first two cases, so it contributes nothing to a distance or a sum.
    """
    x = _complete(matrix, "the values to standardise")
    if how == "none" or x.shape[0] == 0:
        return x.copy()
    if how == "zscore":
        shift, scale = x.mean(axis=0), x.std(axis=0)
    elif how == "range":
        shift, scale = x.min(axis=0), x.max(axis=0) - x.min(axis=0)
    else:
        raise ValueError(f"unknown scaling {how!r} (zscore, range or none)")
    out = np.zeros_like(x)
    varying = scale > 0
    out[:, varying] = (x[:, varying] - shift[varying]) / scale[varying]
    return out


def _oriented(objectives: Any, directions: Sequence[str]) -> np.ndarray:
    """The objectives with every column turned so that smaller is better."""
    x = _complete(objectives, "the objectives")
    if x.shape[1] != len(directions):
        raise ValueError("one direction per objective is needed")
    for direction in directions:
        if direction not in (MINIMISE, MAXIMISE):
            raise ValueError(f"unknown direction {direction!r} (minimise or maximise)")
    sign = np.array([1.0 if d == MINIMISE else -1.0 for d in directions])
    return x * sign


def weighted_sum(
    objectives: Any, directions: Sequence[str], weights: Sequence[float], normalisation: str = "range"
) -> np.ndarray:
    """Scalarised objectives: ``sum_j w_j * z_ij / sum_j w_j``. Direction: minimise.

    Each objective is first turned so that smaller is better and then scaled over the rows
    given (:func:`standardise`). With ``range`` the best value of an objective is 0 and the
    worst 1, so the score lies between 0 (best in every objective) and 1. The result depends on
    which rows are in the table: it is a rank within one selection, not a property of a row.
    """
    weights = _floats(weights)
    if (weights <= 0).any():
        raise ValueError("weights must be positive")
    scaled = standardise(_oriented(objectives, directions), normalisation)
    if scaled.shape[1] != len(weights):
        raise ValueError("one weight per objective is needed")
    return scaled @ weights / weights.sum()


def pareto_fronts(objectives: Any, directions: Sequence[str]) -> np.ndarray:
    """Non-dominated sorting: the number of the front of each row. Direction: minimise.

    Row a dominates row b when a is at least as good as b in every objective and better in at
    least one. Front 1 holds the rows no row dominates; front 2 the rows that only rows of
    front 1 dominate; and so on. Rows with equal values in every objective share a front. No
    scaling is needed.

    The front of a row is one more than the highest front among the rows that dominate it. The
    rows are visited in lexicographic order of their (oriented) objectives, in which every row
    comes after the rows that dominate it. The work grows with the square of the number of rows.
    """
    x = _oriented(objectives, directions)
    n = x.shape[0]
    front = np.zeros(n, dtype=np.int64)
    if n == 0:
        return front
    order = np.lexsort(x.T[::-1])  # by the first objective, then the second, ...
    sorted_x = x[order]
    sorted_front = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        earlier = sorted_x[:i]
        dominating = (earlier <= sorted_x[i]).all(axis=1) & (earlier < sorted_x[i]).any(axis=1)
        if dominating.any():
            sorted_front[i] = 1 + sorted_front[:i][dominating].max()
    front[order] = sorted_front
    return front


def distance_to_centre(features: Any) -> np.ndarray:
    """Euclidean distance of each row from the mean of the rows (in the scale given)."""
    x = _complete(features, "the features")
    return np.sqrt(((x - x.mean(axis=0)) ** 2).sum(axis=1)) if x.shape[0] else np.zeros(0)


def distance_to_nearest(features: Any, chosen: Sequence[int]) -> np.ndarray:
    """Euclidean distance of each row to the nearest of the rows ``chosen`` (their positions).

    This is the criterion of max-min (farthest-point) selection, direction: maximise. The next
    row is the one farthest from everything chosen so far. With nothing chosen the distance is
    not defined and NaN is returned for every row.
    """
    x = _complete(features, "the features")
    if len(chosen) == 0:
        return np.full(x.shape[0], np.nan)
    best = np.full(x.shape[0], np.inf)
    for position in chosen:
        best = np.minimum(best, np.sqrt(((x - x[position]) ** 2).sum(axis=1)))
    return best
