"""Model folders: an estimator file and a model card, written and read with checks.

A trained model is a folder with two files:

``model.joblib``
    The fitted estimators (scikit-learn objects in a dictionary), written with joblib.
``model_card.json``
    What the model is: feature set and version, feature names in order, target and unit,
    checksum and row counts of the training data, group columns, hyperparameters, seeds, library
    versions, mofsift version, training metrics, calibration scores, applicability bounds, time,
    and the SHA-256 of the estimator file. Schema version ``1.0.0``; unknown keys are errors.

.. warning::
   A joblib file is a pickle file. **Loading it runs code**: whoever wrote the file decides what
   happens on the machine that loads it. Load a model only from a source you trust. The checksum
   in the card shows that the estimator file is the one the card describes; a card and a file
   forged together pass the check. For this reason models are never put into export bundles
   (``mofsift validate`` rejects such files); a bundle names the model and its checksum instead.

Reading a model: the card is parsed and validated first (plain JSON, no code runs), then the
checksum of the estimator file is compared, then the library versions. Only then is the file
unpickled. A scikit-learn version other than the one that wrote the file is a refusal by
default (``on_version_mismatch="error"``): scikit-learn does not support loading estimators
across versions, and a tree ensemble read by another version can predict differently without
any error. With ``"warn"`` the file is loaded and the difference is reported in the notes of
whatever used the model. Other Python or numpy versions are reported as notes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from mofsift.io.tables import sha256_file
from mofsift.predict.calibration import ConformalCalibration
from mofsift.predict.models import (
    PAYLOAD_FORMAT,
    PAYLOAD_VERSION,
    FittedModel,
    ModelError,
    require_sklearn,
)
from mofsift.predict.train import CARD_KIND, CARD_SCHEMA_VERSION, TrainingResult, library_versions

ESTIMATOR_FILE = "model.joblib"
CARD_FILE = "model_card.json"
VersionPolicy = Literal["error", "warn"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _ModelPart(_Strict):
    preset: str | None
    kind: Literal["extra_trees", "ridge", "mean"]
    hyperparameters: dict[str, Any]
    seeds: list[int]
    n_members: int
    n_trees: int | None


class _FeatureSetPart(_Strict):
    name: str
    version: str
    feature_names: list[str]
    input_map: str


class _TargetPart(_Strict):
    name: str
    unit: str


class _TrainingDataPart(_Strict):
    source: str | None
    file_sha256: str | None
    content_sha256: str
    n_rows: int
    n_labelled: int
    n_unlabelled: int
    n_incomplete_features: int
    n_labelled_with_features: int
    n_training: int
    n_calibration: int
    n_applicability: int
    group_columns: list[str]
    structure_columns: list[str]
    target_summary: dict[str, Any]
    input_structures: dict[str, int] | None = None
    """Training rows by the structure their descriptors were computed on (generated, relaxed,
    not stated); None in the cards written before this was recorded."""


class _CalibrationPart(_Strict):
    method: str
    n: int
    scores: list[float]
    sigma_floor: float | None
    spread: str | None
    fraction: float
    seed: int
    kept_together: list[str]
    assumption: str


class _EstimatorPart(_Strict):
    file: str
    format: Literal["joblib"]
    sha256: str
    bytes: int


class ModelCard(_Strict):
    """The validated content of ``model_card.json`` (schema version 1.0.0)."""

    schema_version: str
    kind: Literal["mofsift-model-card"]
    name: str
    created_utc: str
    mofsift_version: str
    model: _ModelPart
    seed: int
    feature_set: _FeatureSetPart
    target: _TargetPart
    training_data: _TrainingDataPart
    calibration: _CalibrationPart | None
    applicability: list[dict[str, Any]]
    training_metrics: dict[str, Any]
    libraries: dict[str, str | None]
    estimator: _EstimatorPart
    security_note: str


def card_json_schema() -> dict[str, Any]:
    """JSON Schema of the model card."""
    return ModelCard.model_json_schema()


@dataclass
class LoadedModel:
    """A model read from its folder, with the notes of the checks that were made."""

    model: FittedModel
    card: dict[str, Any]
    folder: Path
    notes: list[str] = field(default_factory=list)
    card_sha256: str = ""

    @property
    def label(self) -> str:
        """Model name and the first characters of the estimator checksum (``prediction_model``)."""
        return model_label(self.card)

    @property
    def calibration(self) -> ConformalCalibration | None:
        data = self.card.get("calibration")
        return ConformalCalibration.from_dict(data) if data else None


def model_label(card: dict[str, Any]) -> str:
    return f"{card['name']}@{card['estimator']['sha256'][:12]}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def save_model(result: TrainingResult, folder: str | Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Write the estimator file and the model card into ``folder``; returns the finished card."""
    import joblib

    folder = Path(folder)
    existing = [name for name in (ESTIMATOR_FILE, CARD_FILE) if (folder / name).exists()]
    if existing and not overwrite:
        raise ModelError(f"{folder} already holds a model ({', '.join(existing)}); use --force to replace it")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ESTIMATOR_FILE
    tmp = target.with_name(target.name + ".tmp")
    payload = {
        "format": PAYLOAD_FORMAT,
        "format_version": PAYLOAD_VERSION,
        "kind": result.model.kind,
        "payload": result.model.payload,
    }
    joblib.dump(payload, tmp, compress=3)
    os.replace(tmp, target)
    card = dict(result.card)
    card["estimator"] = {
        "file": ESTIMATOR_FILE,
        "format": "joblib",
        "sha256": sha256_file(target),
        "bytes": target.stat().st_size,
    }
    try:
        ModelCard.model_validate(card)
    except ValidationError as err:  # a programming error, not a user error
        raise ModelError(f"the model card does not follow its schema: {err}") from err
    _write_json(folder / CARD_FILE, card)
    return card


def read_card(folder: str | Path) -> dict[str, Any]:
    """Read and validate the model card of a folder. No code of the model runs."""
    folder = Path(folder)
    path = folder / CARD_FILE
    if not folder.is_dir():
        raise ModelError(f"{folder}: model folder not found")
    if not path.is_file():
        raise ModelError(f"{folder}: no {CARD_FILE}; this is not a model folder written by 'mofsift train'")
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ModelError(f"{path}: cannot read the model card ({err})") from err
    if not isinstance(card, dict) or card.get("kind") != CARD_KIND:
        raise ModelError(f"{path}: not a mofsift model card")
    version = str(card.get("schema_version", ""))
    if version.split(".")[0] != CARD_SCHEMA_VERSION.split(".")[0]:
        raise ModelError(
            f"{path}: model card schema {version or 'unknown'} cannot be read by this version of mofsift "
            f"(it reads {CARD_SCHEMA_VERSION.split('.')[0]}.x)"
        )
    try:
        ModelCard.model_validate(card)
    except ValidationError as err:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'card'}: {e['msg']}" for e in err.errors()[:5]
        )
        raise ModelError(f"{path}: the model card is not valid: {problems}") from err
    return card


def version_notes(card: dict[str, Any]) -> tuple[str | None, list[str]]:
    """The scikit-learn mismatch (or ``None``) and notes on other library differences."""
    stored, here = card.get("libraries", {}), library_versions()
    mismatch = None
    if stored.get("scikit-learn") != here.get("scikit-learn"):
        mismatch = (
            f"the model was written with scikit-learn {stored.get('scikit-learn')}; "
            f"scikit-learn {here.get('scikit-learn')} is installed"
        )
    notes = [
        f"the model was written with {name} {stored.get(name)}; {name} {here.get(name)} is installed"
        for name in ("python", "numpy")
        if stored.get(name) != here.get(name)
    ]
    return mismatch, notes


def load_model(folder: str | Path, *, on_version_mismatch: VersionPolicy = "error") -> LoadedModel:
    """Read a model folder: card, checksum, library versions, then the estimator file.

    Loading the estimator file runs code (see the module text). Only call this for a model from a
    source you trust.
    """
    folder = Path(folder)
    card = read_card(folder)
    target = folder / card["estimator"]["file"]
    if Path(card["estimator"]["file"]).name != card["estimator"]["file"]:
        raise ModelError(f"{folder}: the model card names an estimator file outside the model folder")
    if not target.is_file():
        raise ModelError(f"{folder}: the estimator file {card['estimator']['file']} is missing")
    found = sha256_file(target)
    if found != card["estimator"]["sha256"]:
        raise ModelError(
            f"{target}: checksum {found[:12]}... does not match the model card "
            f"({card['estimator']['sha256'][:12]}...); the file was changed or replaced and is not loaded"
        )
    notes: list[str] = []
    if card["model"]["kind"] != "mean":
        require_sklearn()
        mismatch, notes = version_notes(card)
        if mismatch:
            if on_version_mismatch == "error":
                raise ModelError(
                    f"{folder}: {mismatch}. scikit-learn does not support estimators across versions "
                    "and the predictions may differ without an error. Train the model again with the "
                    "installed version, install the version of the card, or accept the risk with "
                    "predict.on_version_mismatch: warn (option --allow-version-mismatch)"
                )
            notes.insert(0, mismatch + "; predictions may differ from those of the original model")
    import joblib

    try:
        data = joblib.load(target)
    except Exception as err:  # unpickling can fail in any way
        raise ModelError(f"{target}: cannot load the estimator file ({type(err).__name__}: {err})") from err
    if (
        not isinstance(data, dict)
        or data.get("format") != PAYLOAD_FORMAT
        or data.get("format_version") != PAYLOAD_VERSION
        or data.get("kind") != card["model"]["kind"]
    ):
        raise ModelError(f"{target}: not an estimator file of the model this card describes")
    return LoadedModel(
        model=FittedModel(kind=data["kind"], payload=data["payload"]),
        card=card,
        folder=folder,
        notes=notes,
        card_sha256=sha256_file(folder / CARD_FILE),
    )
