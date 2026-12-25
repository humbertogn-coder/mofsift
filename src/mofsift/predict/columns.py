"""The columns the predict stage writes: name, pandas dtype, unit and description.

:mod:`mofsift.columns` copies the entries into the column dictionary. This module must not
import it (it is imported from there), and it needs no optional dependency.
"""

from __future__ import annotations

from mofsift.io.tables import register_columns

GROUP = "predict"
STAGE = "predict"
STATUS_COLUMN = "predict_status"
REASON_COLUMN = "predict_skip_reason"

RELIABILITY_NOT_PREDICTED = "not_predicted"
RELIABILITY_IMPUTED = "imputed_inputs"
RELIABILITY_OUT_OF_DOMAIN = "out_of_domain"
RELIABILITY_NOT_ASSESSED = "domain_not_assessed"
RELIABILITY_NO_INTERVAL = "in_domain_no_interval"
RELIABILITY_WITH_INTERVAL = "in_domain_with_interval"
RELIABILITY_CATEGORIES = (
    RELIABILITY_NOT_PREDICTED,
    RELIABILITY_IMPUTED,
    RELIABILITY_OUT_OF_DOMAIN,
    RELIABILITY_NOT_ASSESSED,
    RELIABILITY_NO_INTERVAL,
    RELIABILITY_WITH_INTERVAL,
)
"""Values of ``prediction_reliability``; the first that applies to a row is its category."""

_FLOAT, _TEXT, _BOOL = "Float64", "string", "boolean"
_IN_UNIT = "In the unit named in prediction_unit"

COLUMN_SPECS: dict[str, tuple[str, str | None, str]] = {
    "prediction": (
        _FLOAT,
        None,
        f"Value predicted by the surrogate model named in prediction_model: for an ensemble the mean of "
        f"the member means. {_IN_UNIT}. A model output, not a calculation or a measurement.",
    ),
    "prediction_unit": (
        _TEXT,
        None,
        "Unit of the prediction, its spreads and its interval, from the model card.",
    ),
    "prediction_target": (
        _TEXT,
        None,
        "Name of the quantity the model was trained to predict, from the model card.",
    ),
    "prediction_model": (
        _TEXT,
        None,
        "Name of the model and the first 12 characters of the SHA-256 of its estimator file.",
    ),
    "prediction_feature_set": (_TEXT, None, "Feature set and version the model reads, as name@version."),
    "prediction_input_structure": (
        _TEXT,
        None,
        "Structure the input descriptors of the row describe: generated or relaxed (from "
        "descriptor_structure). Empty when the table does not say.",
    ),
    "prediction_imputed_features": (
        _TEXT,
        None,
        "Features that were missing and were replaced by the training median, separated by ; . Filled "
        "only with predict.on_missing_feature: impute.",
    ),
    "prediction_uncertainty": (
        _FLOAT,
        None,
        f"The spread a decision rule may use; what it is stands in prediction_uncertainty_kind. {_IN_UNIT}. "
        "Not a calibrated uncertainty.",
    ),
    "prediction_uncertainty_kind": (
        _TEXT,
        None,
        "What prediction_uncertainty is: tree_spread = prediction_sigma_tree. Empty when the model has "
        "no spread.",
    ),
    "prediction_sigma_tree": (
        _FLOAT,
        None,
        f"Standard deviation of the predictions of all trees of all ensemble members pooled; it mixes "
        f"trees and seeds. {_IN_UNIT}. A spread of the model, not a calibrated uncertainty.",
    ),
    "prediction_sigma_seed": (
        _FLOAT,
        None,
        f"Standard deviation of the mean predictions of the ensemble members, which differ by their seed. "
        f"{_IN_UNIT}. A spread of the model, not a calibrated uncertainty.",
    ),
    "prediction_lower": (
        _FLOAT,
        None,
        f"Lower bound of the split conformal interval. {_IN_UNIT}. Empty without a calibration that is "
        "large enough. Its coverage holds only for rows exchangeable with the calibration rows.",
    ),
    "prediction_upper": (_FLOAT, None, f"Upper bound of the split conformal interval. {_IN_UNIT}."),
    "prediction_interval_level": (
        _FLOAT,
        None,
        "Nominal coverage of the interval (predict.interval_level), for rows exchangeable with the "
        "calibration rows. Not a probability for a single row.",
    ),
    "prediction_interval_method": (
        _TEXT,
        None,
        "How the interval was made: split_absolute (absolute residuals of a calibration set) or "
        "split_normalised (residuals divided by the tree spread).",
    ),
    "prediction_ood": (
        _BOOL,
        None,
        "The row lies outside the applicability domain fitted on the training rows of the model. A flag, "
        "never a rejection. Empty when no rule was applied or the rule could not be assessed.",
    ),
    "prediction_ood_reason": (
        _TEXT,
        None,
        "Rule and the descriptors that put the row outside the domain (mofal_range: density<0.58;...), or "
        "why the flag could not be assessed.",
    ),
    "prediction_reliability": (
        _TEXT,
        None,
        "Category from status, applicability and interval, first that applies: not_predicted, "
        "imputed_inputs, out_of_domain, domain_not_assessed, in_domain_no_interval, "
        "in_domain_with_interval. Says what is known about the row, not how accurate the prediction is.",
    ),
    "prediction_reliability_reason": (_TEXT, None, "What prediction_reliability rests on."),
    STATUS_COLUMN: (_TEXT, None, "Whether the row was predicted: ok, skipped or failed."),
    REASON_COLUMN: (_TEXT, None, "Why, when the status is not ok."),
}

COLUMNS: dict[str, str] = {name: dtype for name, (dtype, _, _) in COLUMN_SPECS.items()}
register_columns(COLUMNS)
