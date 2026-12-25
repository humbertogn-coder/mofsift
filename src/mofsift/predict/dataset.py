"""A labelled table: features, a target with its unit, groups and checksums.

A :class:`Dataset` keeps every row of the table it was built from and says, per row, what is
known:

* the **target** is a float, missing (NaN) where the table has no value. A missing label is
  never read as zero and a hypothetical structure without a label is **unlabelled**, not a
  negative example: it is not used for training or evaluation and is counted separately;
* the **features** are those of a registered feature set, missing where an input is missing
  (the reason is kept per row);
* **groups** are the columns named by the caller (metal, linker, topology, ...), as text;
* **structure groups** say which rows hold the same structure (:mod:`mofsift.predict.splits`).

``content_sha256`` identifies the data a model saw: record IDs, feature values and targets, in
table order. It does not depend on the file format or on columns that were not used.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mofsift.io.tables import EXACT_FLOATS, ID_COLUMN, TableError, read_table, sha256_file
from mofsift.predict.features import FeatureSet, FeatureTable, InputMap, compute_features
from mofsift.predict.splits import structure_groups


class DatasetError(ValueError):
    """A table cannot be used as a labelled data set."""


@dataclass
class Dataset:
    """Features, target, groups and identity of every row of a table."""

    ids: pd.Index
    features: pd.DataFrame
    target: np.ndarray
    target_name: str
    target_unit: str
    groups: pd.DataFrame
    structure: np.ndarray
    feature_table: FeatureTable
    structure_columns: tuple[str, ...]
    source: str | None = None
    source_sha256: str | None = None

    @property
    def feature_set(self) -> FeatureSet:
        return self.feature_table.feature_set

    @property
    def labelled(self) -> np.ndarray:
        """Mask of the rows that have a label."""
        return np.isfinite(self.target)

    @property
    def complete(self) -> np.ndarray:
        """Mask of the rows that have every feature."""
        return self.feature_table.complete.to_numpy(dtype=bool)

    @property
    def usable(self) -> np.ndarray:
        """Mask of the rows a model can be trained or evaluated on: labelled, with every feature."""
        return self.labelled & self.complete

    def counts(self) -> dict[str, int]:
        return {
            "n_rows": len(self.ids),
            "n_labelled": int(self.labelled.sum()),
            "n_unlabelled": int((~self.labelled).sum()),
            "n_incomplete_features": int((~self.complete).sum()),
            "n_labelled_with_features": int(self.usable.sum()),
        }

    def content_sha256(self) -> str:
        """SHA-256 of the record IDs, the feature matrix and the targets, in table order."""
        digest = hashlib.sha256()
        digest.update(self.feature_set.label.encode("utf-8"))
        digest.update("\x1f".join(self.features.columns).encode("utf-8"))
        digest.update("\x1e".join(str(i) for i in self.ids).encode("utf-8"))
        digest.update(np.ascontiguousarray(self.features.to_numpy(dtype="<f8")).tobytes())
        digest.update(f"{self.target_name}\x1f{self.target_unit}".encode())
        digest.update(np.ascontiguousarray(self.target.astype("<f8")).tobytes())
        return digest.hexdigest()


def read_table_file(path: str | Path, id_column: str = ID_COLUMN) -> pd.DataFrame:
    """Read a CSV or parquet table and index it by ``id_column``.

    A working table of mofsift (a CSV with an ``id`` column) is read with its declared column
    types. In any other CSV only empty cells are missing values.
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"{path}: table not found")
    try:
        if path.suffix.lower() == ".parquet":
            table = pd.read_parquet(path)
            if table.index.name != id_column and id_column in table.columns:
                table = table.set_index(id_column)
        elif id_column == ID_COLUMN:
            table = read_table(path)
        else:
            table = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False, **EXACT_FLOATS)
            table.columns = [str(c).strip() for c in table.columns]
            if id_column not in table.columns:
                raise DatasetError(
                    f"{path}: no column {id_column!r} to identify the rows (columns: "
                    f"{', '.join(map(str, table.columns[:8]))}, ...)"
                )
            table = table.set_index(id_column)
    except TableError as err:
        raise DatasetError(str(err)) from err
    except (ValueError, ImportError, pd.errors.ParserError, pd.errors.EmptyDataError) as err:
        if isinstance(err, DatasetError):
            raise
        raise DatasetError(f"{path}: cannot read the table ({err})") from err
    if table.index.name != id_column:
        raise DatasetError(f"{path}: no column {id_column!r} to identify the rows")
    table.index = table.index.astype("string")
    if table.index.isna().any() or not table.index.is_unique:
        raise DatasetError(f"{path}: the values of {id_column!r} must be present and unique")
    return table


def numeric_target(table: pd.DataFrame, column: str) -> np.ndarray:
    """The target column as floats; an empty cell is NaN, text that is not a number is an error."""
    if column not in table.columns:
        raise DatasetError(f"the table has no target column {column!r}")
    raw = table[column]
    values = np.array(pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float, na_value=np.nan))
    unreadable = np.isnan(values) & raw.notna().to_numpy()
    if unreadable.any():
        examples = ", ".join(repr(v) for v in raw[unreadable].head(3))
        raise DatasetError(
            f"target column {column!r}: {int(unreadable.sum())} value(s) are not numbers ({examples})"
        )
    values[~np.isfinite(values)] = np.nan
    return values


def identical_rows(features: pd.DataFrame) -> np.ndarray:
    """Group number per row: rows with the same value of every feature share one."""
    groups = np.arange(len(features), dtype=int)
    first: dict[bytes, int] = {}
    values = features.to_numpy(dtype=float)
    for i in np.flatnonzero(np.isfinite(values).all(axis=1)):
        groups[i] = first.setdefault((values[i] + 0.0).tobytes(), i)
    return groups


def build_dataset(
    table: pd.DataFrame,
    target: str,
    unit: str,
    *,
    feature_set: str | FeatureSet = "mofal_c",
    input_map: str | InputMap | Mapping[str, str] = "mofsift",
    group_columns: Sequence[str] = (),
    structure_columns: Sequence[str] | None = None,
    source: str | Path | None = None,
) -> Dataset:
    """Features, target and groups of ``table``.

    ``structure_columns=None`` uses the identity columns of the qc stage as far as the table has
    them (see :func:`mofsift.predict.splits.structure_groups`).
    """
    if not unit or not unit.strip():
        raise DatasetError("the target needs a unit (use 'dimensionless' for a pure number)")
    absent = [c for c in group_columns if c not in table.columns]
    if absent:
        raise DatasetError(f"the table has no group column {', '.join(absent)}")
    features = compute_features(table, feature_set, input_map)
    groups = pd.DataFrame(
        {c: table[c].astype(object).where(table[c].notna(), None) for c in group_columns}, index=table.index
    )
    try:
        structure = structure_groups(table, structure_columns)
    except ValueError as err:
        raise DatasetError(str(err)) from err
    used = structure_columns
    if used is None:
        from mofsift.predict.splits import STRUCTURE_COLUMNS

        used = [c for c in STRUCTURE_COLUMNS if c in table.columns]
        if not used:  # duplicates can still be told by identical features
            structure = identical_rows(features.values)
    return Dataset(
        ids=table.index,
        features=features.values,
        target=numeric_target(table, target),
        target_name=target,
        target_unit=unit.strip(),
        groups=groups,
        structure=structure,
        feature_table=features,
        structure_columns=tuple(used),
        source=Path(source).name if source is not None else None,
        source_sha256=sha256_file(source) if source is not None else None,
    )


def summary(values: np.ndarray) -> dict[str, Any]:
    """Mean, median, standard deviation and range of a target, for a model card."""
    if len(values) == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }
