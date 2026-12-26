"""Apply a loaded model to a table: prediction, spreads, interval, applicability, reliability.

The result has one row per row of the table and exactly the columns of
:mod:`mofsift.predict.columns`. Nothing is filled in for a row that was not predicted except its
status, the reason and the reliability category ``not_predicted``.

**Missing features** (``on_missing_feature``):

``skip`` (default)
    A row with a missing feature is not predicted; status ``skipped``, with the missing input.
``fail``
    The same row gets status ``failed``: for runs in which every row is expected to be complete.
``impute``
    The missing features are replaced by the training medians of the model (the imputer of its
    pipeline, as in the reference study's code) and the row is predicted.
    ``prediction_imputed_features`` lists them and the reliability category is ``imputed_inputs``.
    A row without any feature is still not predicted.

**Reliability** (``prediction_reliability``), the first category that applies:

=========================== ==============================================================
``not_predicted``           the status is not ``ok``
``imputed_inputs``          predicted from at least one imputed feature
``out_of_domain``           predicted; the applicability rule flags the row
``domain_not_assessed``     predicted; no applicability rule was applied, or it had no answer
``in_domain_no_interval``   predicted, inside the domain, no interval (no calibration, or too small)
``in_domain_with_interval`` predicted, inside the domain, with a conformal interval
=========================== ==============================================================

The categories say what is known about a row. They are not ordered by accuracy and none of them
is a probability: ``in_domain_with_interval`` does not mean that the prediction is right.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mofsift.predict import applicability as rules
from mofsift.predict import columns as C
from mofsift.predict.calibration import METHOD_NORMALISED
from mofsift.predict.features import FeatureError, InputMap, compute_features, get_feature_set
from mofsift.predict.models import ModelError
from mofsift.predict.registry import LoadedModel
from mofsift.stages import STATUS_FAILED, STATUS_OK, STATUS_SKIPPED

GENERATED, RELAXED = "generated", "relaxed"
"""The values of descriptor_structure (mofsift.describe.relax)."""
ON_MISSING = ("skip", "fail", "impute")
DIGITS = 6
"""Decimals of the numbers written into the table."""


@dataclass
class PredictionOutcome:
    """The prediction columns of a table, and what a reader of the run must be told."""

    columns: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


def chosen_rule(card: Mapping[str, Any], applicability: str) -> dict[str, Any] | None:
    """The fitted applicability rule to apply: by name, or the first of the card for ``auto``."""
    stored = list(card.get("applicability") or [])
    if applicability == "none":
        return None
    if applicability == "auto":
        return stored[0] if stored else None
    for rule in stored:
        if rule.get("preset") == applicability:
            return rule
    held = ", ".join(str(r.get("preset")) for r in stored) or "none"
    raise ModelError(
        f"the model card holds no applicability rule {applicability!r} (it holds: {held}); the rule is "
        "fitted when the model is trained"
    )


def geometry_protocol_note(card: Mapping[str, Any], structures: Sequence[str]) -> str | None:
    """A warning when rows are described on another kind of geometry than the training rows.

    A density or a pore diameter computed on a relaxed structure is not the same descriptor as one
    computed on the structure as built, although it has the same name. Nothing is said when the
    model card or the table does not tell.
    """
    trained = card["training_data"].get("input_structures") or {}
    known = {name for name in trained if name in (GENERATED, RELAXED)}
    other = [name for name in structures if name not in known]
    if not known or not other:
        return None
    return (
        f"{len(other)} of {len(structures)} row(s) are described on the {' and '.join(sorted(set(other)))} "
        f"structure, and the model was trained on descriptors of the {' and '.join(sorted(known))} one: "
        "the two are not the same descriptors, and the interval of the model does not cover the difference"
    )


def predict_table(
    table: pd.DataFrame,
    loaded: LoadedModel,
    *,
    on_missing_feature: str = "skip",
    interval_level: float | None = 0.9,
    applicability: str = "auto",
    input_map: str | InputMap | Mapping[str, str] = "mofsift",
) -> PredictionOutcome:
    """Predict every row of ``table`` that has the features the model reads."""
    if on_missing_feature not in ON_MISSING:
        raise ModelError(f"on_missing_feature must be one of {', '.join(ON_MISSING)}")
    card = loaded.card
    stored = card["feature_set"]
    try:
        fset = get_feature_set(stored["name"])
    except FeatureError as err:
        raise ModelError(
            f"the model reads a feature set this version of mofsift does not have: {err}"
        ) from err
    if fset.version != stored["version"] or list(fset.feature_names) != list(stored["feature_names"]):
        raise ModelError(
            f"the model was trained on feature set {stored['name']}@{stored['version']}; this version of "
            f"mofsift computes {fset.label} with other features. Predictions would not be comparable"
        )
    rule = chosen_rule(card, applicability)
    features = compute_features(table, fset, input_map)
    values = features.values.to_numpy(dtype=float)
    complete = features.complete.to_numpy(dtype=bool)
    has_any = np.isfinite(values).any(axis=1) if values.shape[1] else complete
    predicted = complete | (has_any if on_missing_feature == "impute" else False)
    imputed = predicted & ~complete

    n = len(table)
    out = pd.DataFrame(
        {name: pd.Series(pd.NA, index=table.index, dtype=dtype) for name, dtype in C.COLUMNS.items()}
    )
    notes = list(loaded.notes)
    rows = np.flatnonzero(predicted)
    unit, target = card["target"]["unit"], card["target"]["name"]

    def put(column: str, numbers: Any) -> None:
        if C.COLUMNS[column] == "Float64":
            numbers = np.round(np.asarray(numbers, dtype=float), DIGITS)
        out.iloc[rows, out.columns.get_loc(column)] = pd.array(numbers, dtype=C.COLUMNS[column])

    interval_method = None
    if len(rows):
        result = loaded.model.predict(values[rows])
        put("prediction", result.mean)
        put("prediction_unit", [unit] * len(rows))
        put("prediction_target", [target] * len(rows))
        put("prediction_model", [loaded.label] * len(rows))
        put("prediction_feature_set", [fset.label] * len(rows))
        structure = features.input_structure.to_numpy(dtype=object)[rows]
        put("prediction_input_structure", [None if pd.isna(s) else s for s in structure])
        protocol = geometry_protocol_note(card, [s for s in structure if not pd.isna(s)])
        if protocol:
            notes.append(protocol)
        if imputed.any():
            names = np.array(fset.feature_names, dtype=object)
            lists = [";".join(names[np.isnan(values[i])]) or None for i in rows]
            put("prediction_imputed_features", lists)
        if result.sigma_tree is not None:
            put("prediction_sigma_tree", result.sigma_tree)
            put("prediction_uncertainty", result.uncertainty)
            put("prediction_uncertainty_kind", [result.uncertainty_kind] * len(rows))
        if result.sigma_seed is not None:
            put("prediction_sigma_seed", result.sigma_seed)

        calibration = loaded.calibration
        if interval_level is None:
            pass
        elif calibration is None:
            notes.append(
                "no interval: the model was trained without a calibration set (prediction_lower and "
                "prediction_upper are empty)"
            )
        elif calibration.problem(interval_level):
            notes.append(f"no interval: {calibration.problem(interval_level)}")
        elif calibration.method == METHOD_NORMALISED and result.sigma_tree is None:
            notes.append("no interval: the calibration needs the tree spread, which this model does not have")
        else:
            lower, upper = calibration.interval(result.mean, interval_level, result.sigma_tree)  # type: ignore[misc]
            interval_method = calibration.method
            put("prediction_lower", lower)
            put("prediction_upper", upper)
            put("prediction_interval_level", [interval_level] * len(rows))
            put("prediction_interval_method", [interval_method] * len(rows))

        if rule is not None:
            try:
                found = rules.assess(rule, features.values.iloc[rows])
            except rules.ApplicabilityError as err:
                raise ModelError(str(err)) from err
            prefix = f"{rule['preset']}: "
            put("prediction_ood", found.out_of_domain)
            put("prediction_ood_reason", [None if r is None else prefix + r for r in found.reason])

    status = np.full(n, STATUS_SKIPPED if on_missing_feature != "fail" else STATUS_FAILED, dtype=object)
    status[predicted] = STATUS_OK
    reasons = features.missing.to_numpy(dtype=object).copy()
    reasons[predicted] = None
    out[C.STATUS_COLUMN] = pd.array(status, dtype="string")
    out[C.REASON_COLUMN] = pd.array(reasons, dtype="string")

    ood = out["prediction_ood"]
    has_interval = out["prediction_lower"].notna().to_numpy()
    reliability: list[str] = []
    why: list[str] = []
    for i in range(n):
        if not predicted[i]:
            reliability.append(C.RELIABILITY_NOT_PREDICTED)
            why.append(f"{status[i]}: {reasons[i]}")
        elif imputed[i]:
            reliability.append(C.RELIABILITY_IMPUTED)
            why.append("missing features were replaced by training medians")
        elif ood.iloc[i] is pd.NA:
            reliability.append(C.RELIABILITY_NOT_ASSESSED)
            why.append(
                "no applicability rule was applied"
                if rule is None
                else "the applicability rule had no answer"
            )
        elif bool(ood.iloc[i]):
            reliability.append(C.RELIABILITY_OUT_OF_DOMAIN)
            why.append(f"flagged by {rule['preset']}")  # type: ignore[index]
        elif has_interval[i]:
            reliability.append(C.RELIABILITY_WITH_INTERVAL)
            why.append(f"inside {rule['preset']}; interval by {interval_method}")  # type: ignore[index]
        else:
            reliability.append(C.RELIABILITY_NO_INTERVAL)
            why.append(f"inside {rule['preset']}; no interval available")  # type: ignore[index]
    out["prediction_reliability"] = pd.array(reliability, dtype="string")
    out["prediction_reliability_reason"] = pd.array(why, dtype="string")
    out = out.astype(C.COLUMNS)

    counts = out["prediction_reliability"].value_counts()
    details = {
        "model": {
            "name": card["name"],
            "label": loaded.label,
            "estimator_sha256": card["estimator"]["sha256"],
            "card_sha256": loaded.card_sha256,
            "kind": card["model"]["kind"],
            "preset": card["model"]["preset"],
            "feature_set": fset.label,
            "target": target,
            "unit": unit,
            "training_data_sha256": card["training_data"]["content_sha256"],
            "n_training": card["training_data"]["n_training"],
            "libraries": dict(card["libraries"]),
            "mofsift_version": card["mofsift_version"],
        },
        "on_missing_feature": on_missing_feature,
        "applicability": rule["preset"] if rule is not None else None,
        "interval": {"level": interval_level, "method": interval_method},
        "predicted": len(rows),
        "imputed": int(imputed.sum()),
        "out_of_domain": int(ood.fillna(False).astype(bool).sum()),
        "reliability": {name: int(counts.get(name, 0)) for name in C.RELIABILITY_CATEGORIES},
    }
    return PredictionOutcome(columns=out, notes=notes, details=details)
