"""Optional chemical-consistency checks: charges, oxidation states, coordination, carboxylates.

The checks grade a structure on the bond graph of the qc stage. Each returns one of five
categories (``pass``, ``warning``, ``fail``, ``indeterminate``, ``not_applicable``) with a
reason; see :mod:`mofsift.chemistry.categories` for what they mean and ``docs/chemistry.md``
for every check. Oxidation states that are not given by the user are estimates and are
labelled as such. The checks are off by default (``qc.chemistry.enabled``).

Importing this package is cheap: it loads the config model and registers the column types.
The checks themselves (ASE neighbour lists, pymatgen tables, RDKit) are imported on first use.
"""

from __future__ import annotations

from typing import Any

from mofsift.chemistry.categories import (
    CATEGORIES,
    CHECKS,
    FAIL,
    INDETERMINATE,
    NOT_APPLICABLE,
    PASS,
    WARNING,
    CheckResult,
    combine,
)
from mofsift.chemistry.columns import COLUMNS, GROUP
from mofsift.chemistry.config import ChemistryConfig

_LAZY = {
    "ChemistryResult": "mofsift.chemistry.checks",
    "RowInfo": "mofsift.chemistry.checks",
    "check_structure": "mofsift.chemistry.checks",
    "add_columns": "mofsift.chemistry.stage",
    "category_counts": "mofsift.chemistry.stage",
}

__all__ = [
    "CATEGORIES",
    "CHECKS",
    "COLUMNS",
    "FAIL",
    "GROUP",
    "INDETERMINATE",
    "NOT_APPLICABLE",
    "PASS",
    "WARNING",
    "CheckResult",
    "ChemistryConfig",
    "ChemistryResult",
    "RowInfo",
    "add_columns",
    "category_counts",
    "check_structure",
    "combine",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
