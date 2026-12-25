"""Candidate selection: choose a batch among the eligible rows under a strategy and constraints.

A stage of its own, after ``filter`` and off by default (``select.enabled``). The strategies
are small numerical functions (:mod:`mofsift.select.strategies`); the batch is chosen by one
walk under caps, forced rows and a budget (:mod:`mofsift.select.batch`); the stage writes the
choice and its reason for every row (:mod:`mofsift.select.stage`). ``docs/candidate-selection.md``
describes all of it, with the acquisition rule of the reference study as a compatibility preset.

Importing this package is cheap: it loads the config model and registers the column types.
"""

from __future__ import annotations

from typing import Any

from mofsift.select.columns import COLUMNS, GROUP
from mofsift.select.config import SelectConfig

STAGE = "select"

_LAZY = {
    "SelectError": "mofsift.select.stage",
    "SelectResult": "mofsift.select.stage",
    "run": "mofsift.select.stage",
    "select_table": "mofsift.select.stage",
    "Batch": "mofsift.select.batch",
    "choose_batch": "mofsift.select.batch",
}

__all__ = [
    "COLUMNS",
    "GROUP",
    "STAGE",
    "Batch",
    "SelectConfig",
    "SelectError",
    "SelectResult",
    "choose_batch",
    "run",
    "select_table",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
