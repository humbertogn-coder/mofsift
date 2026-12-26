"""Training: from a labelled data set to a fitted model and its model card.

Only rows with a label **and** every feature are used. Unlabelled rows and rows with a missing
feature are counted in the card and are otherwise left alone (the reference study did the same:
``featurize_qmof`` drops rows with a missing descriptor or target).

**Calibration.** With ``calibration_fraction > 0`` a part of the usable rows is set apart before
fitting (whole structure groups, and whole groups of ``calibration_group_columns``, go to one
side). The model is fitted on the rest and **stays** that model: the calibration rows are never
added back, so the stored scores are scores of the model that is shipped. The price is a model
trained on fewer rows. With ``calibration_fraction = 0`` the model is trained on every usable
row and has no interval.

**Applicability.** The presets are fitted on the training rows (not on the calibration rows),
or on the subset given by ``applicability_rows``: the reference study fitted its ranges on the
database rows only, not on the DFT labels it added later.

**Metrics in the card.** ``in_sample`` are the errors on the training rows themselves: they say
that the fit worked and nothing about predictive accuracy (an ExtraTrees forest without
bootstrap nearly reproduces its training targets). ``calibration_holdout`` are errors on the
calibration rows, which the model did not see.
"""

from __future__ import annotations

import platform
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from mofsift import __version__
from mofsift.predict import applicability as applicability_rules
from mofsift.predict.calibration import METHOD_ABSOLUTE, METHOD_NORMALISED, METHODS, calibrate
from mofsift.predict.dataset import Dataset, summary
from mofsift.predict.metrics import MIN_ROWS, regression_metrics
from mofsift.predict.models import (
    FittedModel,
    ModelError,
    ModelSpec,
    fit_model,
    get_model_spec,
    require_sklearn,
)
from mofsift.predict.splits import NO_IDENTITY, SplitError, merge_groups, random_split

CARD_SCHEMA_VERSION = "1.0.0"
CARD_KIND = "mofsift-model-card"
SIGMA_FLOOR_FRACTION = 1e-3
"""Floor of the spread in the normalised interval, as a fraction of the std of the training targets."""
SECURITY_NOTE = (
    "The estimator file is a joblib (pickle) file. Loading it runs code. Load a model only from a "
    "source you trust; the checksum shows that the file is the one this card describes, not that it is safe."
)


NOT_STATED = "not stated"
"""Structure of a training row whose table has no descriptor_structure."""


class TrainError(ValueError):
    """A model cannot be trained on this data set as asked."""


@dataclass
class TrainingResult:
    model: FittedModel
    card: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    training_ids: list[str] = field(default_factory=list)
    calibration_ids: list[str] = field(default_factory=list)


def library_versions() -> dict[str, str | None]:
    """Versions of what a stored estimator depends on."""
    import importlib.metadata

    def version(dist: str) -> str | None:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "pandas": version("pandas"),
        "scikit-learn": version("scikit-learn"),
        "joblib": version("joblib"),
    }


def train(
    dataset: Dataset,
    spec: ModelSpec | str = "mofal_extra_trees",
    *,
    name: str | None = None,
    seed: int = 0,
    calibration_fraction: float = 0.0,
    calibration_method: str = METHOD_ABSOLUTE,
    calibration_group_columns: Sequence[str] = (),
    applicability: Sequence[str] = ("mofal_range",),
    applicability_rows: np.ndarray | None = None,
    n_jobs: int = 1,
    min_rows: int = MIN_ROWS,
) -> TrainingResult:
    """Fit a model on the labelled rows of ``dataset`` and describe it in a model card."""
    preset = spec if isinstance(spec, str) else None
    try:
        model_spec = get_model_spec(spec) if isinstance(spec, str) else spec
    except ModelError as err:
        raise TrainError(str(err)) from err
    if model_spec.kind != "mean":
        require_sklearn()
    if not 0.0 <= calibration_fraction < 1.0:
        raise TrainError(f"calibration_fraction must lie in [0, 1), got {calibration_fraction}")
    if calibration_method not in METHODS:
        raise TrainError(f"unknown interval method {calibration_method!r}; known: {', '.join(METHODS)}")
    if calibration_method == METHOD_NORMALISED and model_spec.kind != "extra_trees":
        raise TrainError("the normalised interval needs a model with a tree spread (kind extra_trees)")
    absent = [c for c in calibration_group_columns if c not in dataset.groups.columns]
    if absent:
        raise TrainError(f"calibration group column(s) not among the group columns: {', '.join(absent)}")

    notes: list[str] = []
    if not dataset.structure_columns:
        notes.append(NO_IDENTITY)
    usable = np.flatnonzero(dataset.usable)
    counts = dataset.counts()
    if len(usable) < 2:
        raise TrainError(
            f"training needs at least 2 rows with a label and every feature; the table has {len(usable)} "
            f"({counts['n_labelled']} labelled, {counts['n_incomplete_features']} with a missing feature)"
        )
    if counts["n_unlabelled"]:
        notes.append(
            f"{counts['n_unlabelled']} row(s) without a label were not used (unlabelled, not negatives)"
        )
    lacking = int((dataset.labelled & ~dataset.complete).sum())
    if lacking:
        notes.append(f"{lacking} labelled row(s) with a missing feature were not used")

    x_all = dataset.features.to_numpy(dtype=float)
    train_rows, calibration_rows = usable, np.zeros(0, dtype=int)
    if calibration_fraction > 0:
        together = [dataset.structure[usable].tolist()]
        together += [
            dataset.groups[c].to_numpy(dtype=object)[usable].tolist() for c in calibration_group_columns
        ]
        try:
            split = random_split(len(usable), calibration_fraction, seed, merge_groups(*together))
        except SplitError as err:
            raise TrainError(f"no calibration set can be set apart: {err}") from err
        train_rows, calibration_rows = usable[split.train], usable[split.test]
    y_train = dataset.target[train_rows]
    model = fit_model(model_spec, x_all[train_rows], y_train, seed=seed, n_jobs=n_jobs)

    calibration_card: dict[str, Any] | None = None
    holdout_metrics: dict[str, Any] | None = None
    if len(calibration_rows):
        predicted = model.predict(x_all[calibration_rows])
        floor = None
        if calibration_method == METHOD_NORMALISED:
            floor = SIGMA_FLOOR_FRACTION * float(np.std(y_train))
            if not floor > 0:
                raise TrainError("the normalised interval needs training targets that are not all equal")
        fitted = calibrate(
            dataset.target[calibration_rows], predicted.mean, calibration_method, predicted.sigma_tree, floor
        )
        calibration_card = {
            **fitted.as_dict(),
            "fraction": calibration_fraction,
            "seed": seed,
            "kept_together": [*dataset.structure_columns, *calibration_group_columns],
            "assumption": (
                "exchangeability of calibration rows and new rows; it does not hold for rows of another "
                "kind than the training table (for example hypothetical frameworks)"
            ),
        }
        holdout_metrics = regression_metrics(
            predicted.mean, dataset.target[calibration_rows], min_rows=min_rows, seed=seed
        )

    fit_rows = train_rows
    if applicability_rows is not None:
        mask = np.asarray(applicability_rows, dtype=bool)
        if mask.shape != (len(dataset.ids),):
            raise TrainError("applicability_rows must be a mask with one entry per row of the table")
        fit_rows = train_rows[mask[train_rows]]
        if len(fit_rows) == 0:
            raise TrainError("applicability_rows selects no training row")
    fitted_rules = []
    for rule in applicability:
        try:
            fitted_rules.append(applicability_rules.fit(rule, dataset.features.iloc[fit_rows]))
        except applicability_rules.ApplicabilityError as err:
            raise TrainError(str(err)) from err

    in_sample = regression_metrics(
        model.predict(x_all[train_rows]).mean, y_train, min_rows=min_rows, seed=seed
    )
    fset = dataset.feature_set
    described = dataset.feature_table.input_structure.astype(object).iloc[train_rows]
    structures = {str(k): int(v) for k, v in described.fillna(NOT_STATED).value_counts().sort_index().items()}
    if len(set(structures) - {NOT_STATED}) > 1:
        counted = ", ".join(f"{n} {name}" for name, n in structures.items())
        notes.append(
            f"the training rows are described on different geometries ({counted}); their pore and density "
            "descriptors are not computed by one protocol"
        )
    card: dict[str, Any] = {
        "schema_version": CARD_SCHEMA_VERSION,
        "kind": CARD_KIND,
        "name": name or preset or model_spec.kind,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mofsift_version": __version__,
        "model": {
            "preset": preset,
            "kind": model_spec.kind,
            "hyperparameters": model_spec.hyperparameters(),
            "seeds": model_spec.member_seeds(seed) if model_spec.kind == "extra_trees" else [],
            "n_members": model.n_members,
            "n_trees": model.n_trees,
        },
        "seed": seed,
        "feature_set": {
            "name": fset.name,
            "version": fset.version,
            "feature_names": list(fset.feature_names),
            "input_map": dataset.feature_table.input_map.name,
        },
        "target": {"name": dataset.target_name, "unit": dataset.target_unit},
        "training_data": {
            "source": dataset.source,
            "file_sha256": dataset.source_sha256,
            "content_sha256": dataset.content_sha256(),
            **counts,
            "n_training": len(train_rows),
            "n_calibration": len(calibration_rows),
            "n_applicability": len(fit_rows),
            "group_columns": list(dataset.groups.columns),
            "structure_columns": list(dataset.structure_columns),
            "target_summary": summary(y_train),
            "input_structures": structures,
        },
        "calibration": calibration_card,
        "applicability": fitted_rules,
        "training_metrics": {
            "in_sample": in_sample,
            "calibration_holdout": holdout_metrics,
            "note": (
                "in_sample: errors on the training rows, not a measure of predictive accuracy. "
                "calibration_holdout: errors on the rows set apart for calibration."
            ),
        },
        "libraries": library_versions(),
        "estimator": None,  # file name, checksum and size are filled in when the model is saved
        "security_note": SECURITY_NOTE,
    }
    return TrainingResult(
        model=model,
        card=card,
        notes=notes,
        training_ids=[str(i) for i in dataset.ids[train_rows]],
        calibration_ids=[str(i) for i in dataset.ids[calibration_rows]],
    )
