"""The chemistry checks as part of the qc stage.

:func:`add_columns` is called once by :func:`mofsift.qc.stage.run`, after the structural
checks and only when ``qc.chemistry.enabled`` is true. It reads every structure that qc could
read, runs the checks and appends the ``chem_`` columns. Rows are never dropped: a row
without a readable structure is ``skipped``, and a row on which the checks raise is ``failed``
with the error as the reason; both keep the result of the structural checks.

By default the chemistry checks do not change ``qc_pass``. ``qc.chemistry.affects_qc_pass``
names the checks that count: a row whose check is at the given level gets ``qc_pass`` false
and one more entry in ``qc_reasons``, starting with ``chemistry:``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from mofsift.chemistry.categories import CATEGORIES, CHECKS, FAIL, WARNING
from mofsift.chemistry.checks import RowInfo, check_structure, method_text
from mofsift.chemistry.columns import COLUMNS, REASON_COLUMN, STATUS_COLUMN
from mofsift.chemistry.config import ChemistryConfig
from mofsift.io.structures import read_structure
from mofsift.stages import STATUS_FAILED, STATUS_OK, STATUS_SKIPPED

if TYPE_CHECKING:  # the config module imports this package
    from mofsift.config import Config

REASON_PREFIX = "chemistry: "


def _value(row: pd.Series, column: str) -> Any:
    value = row.get(column, pd.NA)
    return None if pd.isna(value) else value


def counts_for_qc(chem: ChemistryConfig, check: str, category: str) -> bool:
    """Whether ``category`` of ``check`` makes ``qc_pass`` false under ``affects_qc_pass``."""
    level = chem.affects_qc_pass.get(check)  # type: ignore[call-overload]
    if level is None:
        return False
    return category == FAIL or (level == WARNING and category == WARNING)


def add_columns(table: pd.DataFrame, cfg: Config, workdir: Path) -> pd.DataFrame:
    """Append the chemistry columns to a table that already holds the columns of the qc stage."""
    chem = cfg.qc.chemistry
    workdir = Path(workdir)
    for needed in ("cif_path", "qc_status", "qc_pass", "qc_reasons"):
        if needed not in table.columns:
            raise ValueError(f"the chemistry checks need the column {needed!r} of the qc stage")
    clash = [c for c in COLUMNS if c in table.columns]
    if clash:
        raise ValueError(f"the table already has columns written by the chemistry checks: {', '.join(clash)}")
    method = method_text()
    rows: list[dict[str, Any]] = []
    extra_reasons: dict[Any, list[str]] = {}
    for record_id, row in table.iterrows():
        out: dict[str, Any] = dict.fromkeys(COLUMNS, pd.NA)
        cif_path = _value(row, "cif_path")
        if _value(row, "qc_status") != STATUS_OK or cif_path is None:
            out[STATUS_COLUMN] = STATUS_SKIPPED
            out[REASON_COLUMN] = f"qc did not check the structure (qc: {_value(row, 'qc_status')})"
            rows.append(out)
            continue
        try:
            atoms = read_structure(workdir / cif_path)
            composition_ok = _value(row, "qc_composition_ok")
            result = check_structure(
                atoms,
                chem,
                cfg.qc.bond_factor,
                RowInfo(
                    linker_smiles=_value(row, "linker_smiles"),
                    expected_formula=_value(row, "expected_formula"),
                    composition_ok=None if composition_ok is None else bool(composition_ok),
                ),
            )
        except Exception as err:  # one structure must never stop the stage; the reason is recorded
            text = " ".join(str(err).split())[:200]
            out[STATUS_COLUMN] = STATUS_FAILED
            out[REASON_COLUMN] = f"the chemistry checks raised {type(err).__name__}" + (
                f": {text}" if text else ""
            )
            rows.append(out)
            continue
        out.update({k: (pd.NA if v is None else v) for k, v in result.row().items()})
        out["chem_method"] = method
        out[STATUS_COLUMN] = STATUS_OK
        rows.append(out)
        counted = [
            f"{REASON_PREFIX}{name} is {res.category} ({res.reason})"
            for name, res in result.checks.items()
            if counts_for_qc(chem, name, res.category)
        ]
        if counted:
            extra_reasons[record_id] = counted
    added = pd.DataFrame(rows, columns=list(COLUMNS), index=table.index).astype(COLUMNS)
    out_table = pd.concat([table, added], axis=1)
    for record_id, reasons in extra_reasons.items():
        before = out_table.at[record_id, "qc_reasons"]
        out_table.at[record_id, "qc_reasons"] = "; ".join(([] if pd.isna(before) else [before]) + reasons)
        out_table.at[record_id, "qc_pass"] = False
    return out_table


def category_counts(table: pd.DataFrame, column: str = "chem_overall") -> dict[str, int]:
    """Number of rows per category of a category column, always with the five keys."""
    if column not in table.columns:
        raise ValueError(f"the table has no column {column!r}")
    counts = table[column].value_counts()
    return {category: int(counts.get(category, 0)) for category in CATEGORIES}


def check_columns() -> list[str]:
    """Names of the category columns, one per check, in table order."""
    return [f"chem_{name}" for name in CHECKS]
