"""Applicability domain: is a row inside the part of feature space the model was trained on?

Out of domain is a **flag with a reason**. It never removes a row and never changes a
prediction; what to do with it is decided by a filter or by a selection rule.

Two presets, both fitted on the training rows and stored in the model card:

``mofal_range``
    The rule of the reference study (``mofal.surrogate``: ``OOD_DESCRIPTORS``, ``OOD_QUANTILES``,
    ``ood_ranges``, ``flag_ood``; MOF_3D_Generator ``src/mofal/surrogate.py:17-18, 59-71``). For
    each of ``density``, ``PLD_A``, ``n_atoms``, ``metal_frac`` and ``C_per_atom`` the range is
    the 5 % and the 95 % quantile of the training rows (linear interpolation, as pandas does).
    A row is out of domain when any of the five lies outside its range; the bounds belong to the
    range (``lo <= x <= hi`` is inside). The reason lists the violated bounds with two decimals,
    in the study's format (``density<0.58;PLD_A>9.88``). By construction up to 10 % of the
    training rows are outside each range, so the flag says "unusual for the training set in one
    of five descriptors", nothing more.

``zscore_distance``
    A generic check on all features: the root mean square of the standardised deviations from
    the training mean, ``sqrt(mean_j(((x_j - mean_j) / std_j)^2))``, against the 99 % quantile of
    the same distance over the training rows. A feature that is constant in the training set has
    no scale; a row that differs in it is flagged for that reason. The distance treats the
    training set as one cloud and knows nothing about the model; it is a coarse check.

A feature of the rule that is missing for a row is not treated as inside: if no other feature
decides the row is out of domain, the flag is missing (not assessed) and the reason says so.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

MOFAL_RANGE_FEATURES = ("density", "PLD_A", "n_atoms", "metal_frac", "C_per_atom")
MOFAL_RANGE_QUANTILES = (0.05, 0.95)
ZSCORE_QUANTILE = 0.99


class ApplicabilityError(ValueError):
    """An applicability preset is unknown or cannot be fitted on these features."""


@dataclass
class Applicability:
    """The flag of every row (``None`` where it could not be assessed) and its reason."""

    out_of_domain: list[bool | None]
    reason: list[str | None]


# --------------------------------------------------------------- mofal_range
def fit_range(
    features: pd.DataFrame,
    names: tuple[str, ...] = MOFAL_RANGE_FEATURES,
    quantiles: tuple[float, float] = MOFAL_RANGE_QUANTILES,
) -> dict[str, Any]:
    """Quantile ranges of ``names`` over the rows of ``features`` (missing values are left out)."""
    absent = [n for n in names if n not in features.columns]
    if absent:
        raise ApplicabilityError(f"mofal_range needs the feature(s) {', '.join(absent)}")
    low, high = quantiles
    if not 0.0 <= low < high <= 1.0:
        raise ApplicabilityError(f"quantiles must satisfy 0 <= low < high <= 1, got {quantiles}")
    bounds: dict[str, list[float]] = {}
    for name in names:
        column = features[name].astype(float)
        if column.notna().sum() == 0:
            raise ApplicabilityError(f"mofal_range: feature {name} has no value in the training rows")
        bounds[name] = [float(column.quantile(low)), float(column.quantile(high))]
    return {
        "preset": "mofal_range",
        "quantiles": [low, high],
        "bounds": bounds,
        "n_rows": len(features),
    }


def apply_range(features: pd.DataFrame, fitted: dict[str, Any]) -> Applicability:
    flags: list[bool | None] = []
    reasons: list[str | None] = []
    bounds = {name: (float(lo), float(hi)) for name, (lo, hi) in fitted["bounds"].items()}
    absent = [n for n in bounds if n not in features.columns]
    if absent:
        raise ApplicabilityError(f"mofal_range needs the feature(s) {', '.join(absent)}")
    columns = {name: features[name].to_numpy(dtype=float) for name in bounds}
    for i in range(len(features)):
        violated: list[str] = []
        unknown: list[str] = []
        for name, (lo, hi) in bounds.items():
            value = columns[name][i]
            if np.isnan(value):
                unknown.append(name)
            elif not lo <= value <= hi:
                violated.append(f"{name}<{lo:.2f}" if value < lo else f"{name}>{hi:.2f}")
        if violated:
            flags.append(True)
            reasons.append(";".join(violated))
        elif unknown:
            flags.append(None)
            reasons.append("not assessed: " + ", ".join(unknown) + " missing")
        else:
            flags.append(False)
            reasons.append(None)
    return Applicability(flags, reasons)


# ------------------------------------------------------------ zscore_distance
def _distance(z: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(z**2, axis=1)) if z.shape[1] else np.zeros(z.shape[0])


def fit_zscore(features: pd.DataFrame, quantile: float = ZSCORE_QUANTILE) -> dict[str, Any]:
    """Training mean and scale of every feature and the distance quantile of the training rows.

    Rows with a missing feature are left out of the fit.
    """
    if not 0.0 < quantile < 1.0:
        raise ApplicabilityError(f"the quantile must lie between 0 and 1, got {quantile}")
    complete = features.dropna()
    if len(complete) < 2:
        raise ApplicabilityError("zscore_distance needs at least two training rows without missing features")
    values = complete.to_numpy(dtype=float)
    mean, std = values.mean(axis=0), values.std(axis=0)
    varying = std > 0
    distance = _distance((values[:, varying] - mean[varying]) / std[varying])
    names = list(features.columns)
    return {
        "preset": "zscore_distance",
        "quantile": quantile,
        "threshold": float(pd.Series(distance).quantile(quantile)),
        "features": [n for n, v in zip(names, varying, strict=True) if v],
        "mean": [float(m) for m in mean[varying]],
        "std": [float(s) for s in std[varying]],
        "constant": {n: float(m) for n, m, v in zip(names, mean, varying, strict=True) if not v},
        "n_rows": len(complete),
    }


def apply_zscore(features: pd.DataFrame, fitted: dict[str, Any]) -> Applicability:
    names, constant = list(fitted["features"]), dict(fitted["constant"])
    absent = [n for n in [*names, *constant] if n not in features.columns]
    if absent:
        raise ApplicabilityError(f"zscore_distance needs the feature(s) {', '.join(absent)}")
    values = features[names].to_numpy(dtype=float)
    z = (values - np.asarray(fitted["mean"], dtype=float)) / np.asarray(fitted["std"], dtype=float)
    fixed = features[list(constant)].to_numpy(dtype=float)
    threshold = float(fitted["threshold"])
    flags: list[bool | None] = []
    reasons: list[str | None] = []
    for i in range(len(features)):
        found: list[str] = []
        differs = [n for n, v in zip(constant, fixed[i], strict=True) if not np.isnan(v) and v != constant[n]]
        if differs:
            found.append("constant in the training set, differs here: " + ", ".join(differs))
        unknown = bool(np.isnan(z[i]).any() or np.isnan(fixed[i]).any())
        if not unknown:
            distance = float(_distance(z[i : i + 1])[0])
            if distance > threshold:
                largest = np.argsort(-np.abs(z[i]), kind="stable")[:3]
                parts = ", ".join(f"{names[j]} z={z[i][j]:+.1f}" for j in largest)
                found.append(f"distance {distance:.2f} > {threshold:.2f} (largest: {parts})")
        if found:
            flags.append(True)
            reasons.append("; ".join(found))
        elif unknown:
            flags.append(None)
            reasons.append("not assessed: a feature is missing")
        else:
            flags.append(False)
            reasons.append(None)
    return Applicability(flags, reasons)


# ------------------------------------------------------------------ presets
PRESETS: dict[str, tuple[Callable[[pd.DataFrame], dict[str, Any]], Callable[..., Applicability]]] = {
    "mofal_range": (fit_range, apply_range),
    "zscore_distance": (fit_zscore, apply_zscore),
}


def fit(preset: str, features: pd.DataFrame) -> dict[str, Any]:
    """Fit a preset on the training features; the result is JSON and goes into the model card."""
    try:
        fitter = PRESETS[preset][0]
    except KeyError:
        known = ", ".join(sorted(PRESETS))
        raise ApplicabilityError(f"unknown applicability preset {preset!r}; known: {known}") from None
    return fitter(features)


def assess(fitted: dict[str, Any], features: pd.DataFrame) -> Applicability:
    """Apply a fitted preset to the features of other rows."""
    preset = fitted.get("preset")
    if preset not in PRESETS:
        raise ApplicabilityError(f"unknown applicability preset {preset!r} in the model card")
    return PRESETS[preset][1](features, fitted)
