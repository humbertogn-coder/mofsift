"""Describe stage: composition, optional pre-relaxation (CHGNet), pore geometry (Zeo++), xTB proxies."""

from mofsift.describe.composition import composition_features, primary_metal
from mofsift.describe.failures import CATEGORIES as FAILURE_CATEGORIES
from mofsift.describe.failures import parse_categories
from mofsift.describe.isolate import WorkerError
from mofsift.describe.stage import (
    STAGE,
    STORED,
    SUBSTAGES,
    VALUE_COLUMNS,
    DescribeResult,
    Retry,
    SubstageReport,
    parse_block,
    parse_only,
    run,
)

__all__ = [
    "FAILURE_CATEGORIES",
    "STAGE",
    "STORED",
    "SUBSTAGES",
    "VALUE_COLUMNS",
    "DescribeResult",
    "Retry",
    "SubstageReport",
    "WorkerError",
    "composition_features",
    "parse_block",
    "parse_categories",
    "parse_only",
    "primary_metal",
    "run",
]
