"""The columns the select stage writes: name, pandas dtype, unit and description.

:mod:`mofsift.columns` copies the entries into the column dictionary. This module must not
import it (it is imported from there).
"""

from __future__ import annotations

from mofsift.io.tables import register_columns

GROUP = "select"

COLUMN_SPECS: dict[str, tuple[str, str | None, str]] = {
    "select_selected": (
        "boolean",
        None,
        "The row is in the batch. false for a row that was considered and not chosen, and for a row "
        "that was not eligible; empty when the selection did not run.",
    ),
    "select_eligible": (
        "boolean",
        None,
        "The row could be chosen: it passed the filters (unless select.require_filter_pass is false) "
        "and every condition of select.eligible.",
    ),
    "select_score": (
        "Float64",
        None,
        "Score of the strategy for the row, in the unit of the columns it is computed from. Whether "
        "smaller or larger is better depends on the strategy (docs/candidate-selection.md). Empty for "
        "a row that is not eligible or lacks a value the strategy needs.",
    ),
    "select_rank": (
        "Int64",
        None,
        "Position of the row among the eligible rows that have a score, 1 for the best. Ties are "
        "broken by select.tie_break and then by the record ID.",
    ),
    "select_batch_position": (
        "Int64",
        None,
        "Order in which the rows of the batch were taken: forced rows first, then by rank under the "
        "constraints. Empty for rows outside the batch.",
    ),
    "select_strategy": ("string", None, "The strategy that produced the score (select.strategy)."),
    "select_batch": ("string", None, "Label of the batch (select.batch), for the rows in it."),
    "select_reason": (
        "string",
        None,
        "Why the row is in the batch (its rank, or forced) or is not: not eligible and the condition, "
        "a missing value and the column, a cap that was reached and which, the budget, or the batch "
        "was full.",
    ),
    "select_cost": (
        "Float64",
        None,
        "Cost of computing the row, from the source named in select.cost, in the unit of "
        "select_cost_unit. Empty when the source has no value for the row.",
    ),
    "select_cost_unit": ("string", None, "Unit of select_cost (select.cost.unit)."),
    "select_status": (
        "string",
        None,
        "Whether the row took part in the selection: ok (ranked or forced), skipped (not eligible, or a "
        "value the strategy needs is missing) or failed.",
    ),
    "select_skip_reason": ("string", None, "Why, when the status is not ok."),
}

COLUMNS = {name: dtype for name, (dtype, _, _) in COLUMN_SPECS.items()}
register_columns(COLUMNS)
