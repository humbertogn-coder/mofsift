"""Cost of computing a row, from a stated source.

A cost is either read from a column of the table or computed from a power law of a size column
with coefficients the user gives. mofsift ships no coefficients: how the cost of a calculation
grows with the size of the cell depends on the code, the settings and the machine, and has to
be fitted to compute logs of the same kind of calculation (failed runs included).

A row without a value in the source column has no cost. It is never given zero.
"""

from __future__ import annotations

import difflib

import numpy as np
import pandas as pd

from mofsift.select.config import CostConfig


class CostError(ValueError):
    """The cost cannot be taken from the table (no such column, text instead of numbers)."""


def numeric_column(table: pd.DataFrame, name: str, what: str) -> pd.Series:
    """The column ``name`` as floats (NaN = missing); a clear error when it is absent or not numeric."""
    if name not in table.columns:
        close = difflib.get_close_matches(name, [str(c) for c in table.columns], n=1)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        raise CostError(f"{what}: the table has no column {name!r}{hint}")
    series = table[name]
    if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(series.dtype):
        converted = pd.to_numeric(series, errors="coerce")
        if pd.api.types.is_bool_dtype(series.dtype) or (converted.isna() & series.notna()).any():
            raise CostError(f"{what}: the column {name!r} does not hold numbers")
        series = converted
    return pd.Series(series.to_numpy(dtype=float, na_value=np.nan), index=table.index, name=name)


def power_law(size: np.ndarray, coefficient: float, exponent: float) -> np.ndarray:
    """``coefficient * size ** exponent``; NaN where the size is missing or not positive."""
    size = np.asarray(size, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(size > 0, coefficient * np.power(size, exponent), np.nan)


def cost_of_rows(table: pd.DataFrame, cfg: CostConfig) -> tuple[pd.Series | None, str | None]:
    """Cost of every row (NaN = unknown) and how it was obtained, or ``(None, None)`` without a cost."""
    if cfg.source == "none":
        return None, None
    if cfg.source == "column":
        assert cfg.column is not None
        values = numeric_column(table, cfg.column, "select.cost.column")
        described = f"column {cfg.column}"
    else:
        assert cfg.coefficient is not None and cfg.exponent is not None
        size = numeric_column(table, cfg.size_column, "select.cost.size_column")
        values = pd.Series(power_law(size.to_numpy(), cfg.coefficient, cfg.exponent), index=table.index)
        described = (
            f"{cfg.coefficient:g} * {cfg.size_column} ** {cfg.exponent:g} (coefficients of the config)"
        )
    negative = values < 0
    if negative.any():
        raise CostError(f"select.cost: {int(negative.sum())} row(s) have a negative cost")
    return values, described
