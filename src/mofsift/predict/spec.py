"""The training spec: a small YAML file that says what ``mofsift train`` shall do.

Every key is validated and unknown keys are errors, as in the run config. Paths are relative
to the folder of the spec file. Options of the command line override the spec.

.. code-block:: yaml

    table: labelled.csv          # CSV or parquet with one row per structure
    id_column: id
    target: {column: gap_pbe, unit: eV}
    feature_set: mofal_c
    input_map: mofsift           # mofsift | mofal | qmof | {input: column, ...}
    model: mofal_extra_trees     # a preset, or {kind: extra_trees, n_members: 3, ...}
    group_columns: [metal, topology]
    calibration: {fraction: 0.2, method: split_absolute}
    applicability: [mofal_range]
    seed: 0
    output: models/my_model
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mofsift.predict.models import ModelSpec


class SpecError(ValueError):
    """A training spec is missing, is not valid YAML, or fails validation."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class TargetSpec(_Strict):
    column: str = Field(description="Column of the table that holds the label.")
    unit: str = Field(
        description="Unit of the label, for example eV. Required: a number without a unit is not data."
    )


class CalibrationSpec(_Strict):
    fraction: float = Field(
        0.0, ge=0, lt=1, description="Part of the labelled rows set apart for conformal intervals; 0 = none."
    )
    method: Literal["split_absolute", "split_normalised"] = Field(
        "split_absolute",
        description="Score of the calibration: absolute residuals, or divided by the tree spread.",
    )
    group_columns: list[str] = Field(
        default_factory=list,
        description="Group columns whose groups stay on one side of the calibration split.",
    )


class TrainSpec(_Strict):
    """What to train, on what, and where to write it."""

    table: Path = Field(description="Labelled table (CSV or parquet).")
    id_column: str = Field("id", description="Column that identifies the rows.")
    target: TargetSpec
    feature_set: str = Field("mofal_c", description="Registered feature set.")
    input_map: str | dict[str, str] = Field(
        "mofsift", description="Where the inputs of the feature set are: a named map or {input: column}."
    )
    model: str | ModelSpec = Field(
        "mofal_extra_trees", description="A model preset (mofal_extra_trees, ridge, mean) or its settings."
    )
    name: str | None = Field(None, description="Name of the model; default: the preset or the kind.")
    group_columns: list[str] = Field(
        default_factory=list, description="Columns recorded as groups (metal, linker, topology, ...)."
    )
    structure_columns: list[str] | None = Field(
        None,
        description="Columns that say that rows hold the same structure. Default: structure_id, "
        "geometry_hash and composition_group as far as the table has them.",
    )
    calibration: CalibrationSpec = Field(default_factory=CalibrationSpec)
    applicability: list[str] = Field(
        default_factory=lambda: ["mofal_range"],
        description="Applicability rules fitted on the training rows: mofal_range, zscore_distance.",
    )
    seed: int = Field(
        0, ge=0, description="Seed of the calibration split and of members without a seed of their own."
    )
    output: Path = Field(description="Folder of the model.")
    n_jobs: int = Field(1, ge=1, description="Processes used to fit the trees.")


def _format(err: ValidationError, source: str) -> str:
    lines = [f"{source}: the training spec is not valid"]
    for e in err.errors():
        where = ".".join(str(p) for p in e["loc"]) or "(top level)"
        lines.append(f"  - {where}: {e['msg']}")
    return "\n".join(lines)


def parse_train_spec(data: Any, source: str = "spec") -> TrainSpec:
    if not isinstance(data, dict):
        raise SpecError(f"{source}: a training spec must be a mapping of keys to values")
    try:
        return TrainSpec.model_validate(data)
    except ValidationError as err:
        raise SpecError(_format(err, source)) from err


def read_spec_file(path: str | Path) -> dict[str, Any]:
    """The content of a spec file as a mapping, with ``table`` and ``output`` made absolute."""
    path = Path(path)
    if not path.is_file():
        raise SpecError(f"{path}: training spec not found")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as err:
        raise SpecError(f"{path}: not valid YAML ({err})") from err
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise SpecError(f"{path}: a training spec must be a mapping of keys to values")
    for key in ("table", "output"):
        value = data.get(key)
        if isinstance(value, str) and not Path(value).is_absolute():
            data[key] = str(path.resolve().parent / value)
    return data
