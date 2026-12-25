"""Choose a batch: walk a ranking under constraints and record why each row was taken or not.

The walk is the one of the reference study (``select_batch`` in ``src/mofal/acquisition.py``),
made explicit and extended:

1. The forced rows are taken first, in the order given. They count toward the batch size, the
   caps and the budget, and they are not tested against the caps or the budget.
2. The other rows are visited from the best to the worst. A row is passed over when one of its
   groups already holds as many rows of the batch as its cap allows, or when its cost does not
   fit into what is left of the budget; the walk then goes on to the next row. Both conditions
   are permanent (the counts and the sum only grow), so a row that was passed over is never
   looked at again.
3. The walk stops when the batch is full. A batch that the constraints leave short is returned
   short, and :attr:`Batch.complete` is false: nothing is filled in silently.

For a strategy whose order depends on what was already chosen (max-min diversity), ``reorder``
is called before every pick with the rows still available and the rows chosen so far.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

FORCED, RANKED = "forced", "ranked"
CAP, BUDGET, FULL = "cap", "budget", "full"
KINDS = (FORCED, RANKED, CAP, BUDGET, FULL)
"""Why a row is in the batch (forced, ranked) or is not (cap, budget, full)."""


class BatchError(ValueError):
    """The constraints cannot be applied to these rows (a forced row without a group or a cost)."""


@dataclass(frozen=True)
class Outcome:
    """What the walk decided for one row."""

    kind: str
    detail: str = ""

    @property
    def selected(self) -> bool:
        return self.kind in (FORCED, RANKED)


@dataclass
class Batch:
    """The rows chosen, in the order they were taken, and the outcome of every row visited."""

    picked: list[str]
    outcomes: dict[str, Outcome]
    batch_size: int
    counts: dict[str, dict[str, int]] = field(default_factory=dict)  # cap column -> value -> rows
    cost: float | None = None  # summed cost of the picked rows that have one
    n_without_cost: int = 0

    @property
    def complete(self) -> bool:
        return len(self.picked) >= self.batch_size


def _number(value: float) -> str:
    return f"{value:.6g}"


def choose_batch(
    ranking: Sequence[str],
    *,
    batch_size: int,
    caps: Mapping[str, int] | None = None,
    groups: Mapping[str, Mapping[str, Any]] | None = None,
    forced: Sequence[str] = (),
    cost: Mapping[str, float] | None = None,
    budget: float | None = None,
    unit: str = "",
    reorder: Callable[[list[str], list[str]], list[str]] | None = None,
) -> Batch:
    """Choose up to ``batch_size`` rows from ``ranking`` (record IDs, best first).

    ``caps`` maps a group column to the largest number of rows per value; ``groups`` gives the
    value of each row for each of these columns. ``cost`` maps a row to its cost (a missing
    entry or NaN = no cost known). Every row of ``ranking`` must have a value in every capped
    column and, when there is a budget, a cost; so must the forced rows. ``forced`` rows need
    not be in the ranking.
    """
    if batch_size < 1:
        raise BatchError("the batch size must be at least 1")
    if len(set(ranking)) != len(ranking):
        raise BatchError("a row appears twice in the ranking")
    if len(set(forced)) != len(forced):
        raise BatchError("a row appears twice among the forced rows")
    caps = dict(caps or {})
    groups = groups or {}
    cost = cost or {}
    unit_text = f" {unit}" if unit else ""

    def cost_of(row: str) -> float | None:
        value = cost.get(row)
        return None if value is None or math.isnan(value) else float(value)

    def group_of(row: str, column: str) -> str:
        value = groups.get(column, {}).get(row)
        if value is None or value != value:
            raise BatchError(f"row {row} has no value in the capped column {column}")
        return str(value)

    counts: dict[str, Counter[str]] = {column: Counter() for column in caps}
    picked: list[str] = []
    spent: list[float] = []
    outcomes: dict[str, Outcome] = {}

    def take(row: str, outcome: Outcome) -> None:
        picked.append(row)
        outcomes[row] = outcome
        for column in caps:
            counts[column][group_of(row, column)] += 1
        value = cost_of(row)
        if value is not None:
            spent.append(value)

    for row in forced:
        if budget is not None and cost_of(row) is None:
            raise BatchError(f"the forced row {row} has no cost, so the budget cannot be applied")
        take(row, Outcome(FORCED))

    def blocked(row: str) -> Outcome | None:
        full = [
            f"{column} = {group_of(row, column)}: {counts[column][group_of(row, column)]} of {cap}"
            for column, cap in caps.items()
            if counts[column][group_of(row, column)] >= cap
        ]
        if full:
            return Outcome(CAP, "; ".join(full))
        if budget is not None:
            value = cost_of(row)
            if value is None:
                raise BatchError(f"row {row} has no cost, so the budget cannot be applied")
            left = budget - math.fsum(spent)
            if value > left:
                return Outcome(
                    BUDGET,
                    f"cost {_number(value)}{unit_text}, {_number(max(left, 0.0))} of "
                    f"{_number(budget)}{unit_text} left",
                )
        return None

    taken = set(picked)
    remaining = [row for row in ranking if row not in taken]
    while len(picked) < batch_size and remaining:
        if reorder is not None:
            remaining = reorder(list(remaining), list(picked))
        chosen = None
        for position, row in enumerate(remaining):
            outcome = blocked(row)
            if outcome is None:
                chosen = position
                break
            outcomes[row] = outcome
        if chosen is None:
            remaining = []
            break
        take(remaining[chosen], Outcome(RANKED))
        remaining = remaining[chosen + 1 :]
    for row in remaining:
        outcomes[row] = Outcome(FULL, f"{len(picked)} of {batch_size}")
    with_cost = [row for row in picked if cost_of(row) is not None]
    return Batch(
        picked=picked,
        outcomes=outcomes,
        batch_size=batch_size,
        counts={column: dict(sorted(found.items())) for column, found in counts.items()},
        cost=math.fsum(spent) if cost else None,
        n_without_cost=len(picked) - len(with_cost) if cost else 0,
    )
