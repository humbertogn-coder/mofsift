"""Splits of a labelled table: random, grouped, leave-one-group-out, and structure groups.

Every split is a pair of integer position arrays (train, test) and is deterministic given its
seed. Two kinds of grouping act together:

* **Structure groups** (``keep_together``): rows that hold the same structure never sit on both
  sides of a split. :func:`structure_groups` builds them from ``structure_id``, ``geometry_hash``
  and ``composition_group`` (columns of the qc stage) when the table has them, or from columns
  named by the caller; rows that share a value in any of these columns are one group.
* **Group columns** (metal, linker, topology, ...): for a grouped split whole groups move
  together; for leave-one-group-out each group is the test set once.

In a leave-one-group-out split a training row that shares a structure group with a test row is
dropped from training (and counted), so the rule on structures holds there as well.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

STRUCTURE_COLUMNS = ("structure_id", "geometry_hash", "composition_group")
"""Columns of the qc stage that say that two rows hold the same structure or composition."""


class SplitError(ValueError):
    """A split cannot be made as asked."""


@dataclass(frozen=True)
class Split:
    """One train/test division, as positions in the table."""

    name: str
    train: np.ndarray
    test: np.ndarray
    held_out: str | None = None  # the group that is the test set (leave-one-group-out)
    n_dropped_from_training: int = 0  # training rows left out because they share a structure with a test row


def _find(parent: dict[int, int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def merge_groups(*labels: Sequence[object]) -> np.ndarray:
    """Group numbers such that rows sharing a (non-missing) label in any argument share a number.

    Numbers are given in the order in which the groups first appear, so the result does not
    depend on the label values.
    """
    if not labels:
        raise SplitError("merge_groups needs at least one list of labels")
    n = len(labels[0])
    if any(len(column) != n for column in labels):
        raise SplitError("the lists of labels differ in length")
    parent = {i: i for i in range(n)}
    for position, column in enumerate(labels):
        first: dict[object, int] = {}
        for i, value in enumerate(pd.Series(list(column), dtype=object)):
            if pd.isna(value):
                continue
            key = (position, value)
            if key in first:
                a, b = _find(parent, first[key]), _find(parent, i)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[key] = i
    roots = [_find(parent, i) for i in range(n)]
    numbering: dict[int, int] = {}
    return np.array([numbering.setdefault(r, len(numbering)) for r in roots], dtype=int)


NO_IDENTITY = (
    "the table has no column that identifies structures (structure_id, geometry_hash, composition_group): "
    "only rows with identical features are treated as one structure"
)


def structure_groups(table: pd.DataFrame, columns: Sequence[str] | None = None) -> np.ndarray:
    """Group number of every row: rows that hold the same structure share one.

    Without ``columns`` the qc columns ``structure_id``, ``geometry_hash`` and
    ``composition_group`` are used as far as the table has them; a table with none of them gives
    every row its own group (nothing is known about duplicates). A column named by the caller
    must exist.
    """
    if columns is None:
        columns = [c for c in STRUCTURE_COLUMNS if c in table.columns]
    else:
        absent = [c for c in columns if c not in table.columns]
        if absent:
            raise SplitError(f"the table has no column {', '.join(absent)}")
    if not columns:
        return np.arange(len(table), dtype=int)
    return merge_groups(*(table[c].astype(object).tolist() for c in columns))


def _units(n: int, keep_together: Sequence[object] | None) -> np.ndarray:
    if keep_together is None:
        return np.arange(n, dtype=int)
    if len(keep_together) != n:
        raise SplitError("keep_together must have one entry per row")
    return merge_groups(list(keep_together))


def random_split(
    n: int, test_fraction: float, seed: int, keep_together: Sequence[object] | None = None
) -> Split:
    """A random division; whole structure groups go to one side.

    Groups are taken in a shuffled order until the test side holds at least
    ``test_fraction`` of the rows. Both sides are non-empty or the split is refused.
    """
    if not 0.0 < test_fraction < 1.0:
        raise SplitError(f"test_fraction must lie between 0 and 1, got {test_fraction}")
    units = _units(n, keep_together)
    labels = np.unique(units)
    if len(labels) < 2:
        raise SplitError("a split needs at least two rows that do not hold the same structure")
    order = np.random.default_rng(seed).permutation(labels)
    sizes = np.bincount(units, minlength=int(labels.max()) + 1)
    target = test_fraction * n
    chosen: list[int] = []
    total = 0
    for label in order[:-1]:  # the last group always stays in training
        if total >= target:
            break
        chosen.append(int(label))
        total += int(sizes[label])
    if not chosen:
        chosen = [int(order[0])]
    test = np.isin(units, chosen)
    return Split("random", np.flatnonzero(~test), np.flatnonzero(test))


def group_kfold(
    groups: Sequence[object],
    n_splits: int,
    seed: int,
    keep_together: Sequence[object] | None = None,
) -> list[Split]:
    """``n_splits`` folds in which no group (and no structure group) is on both sides.

    A row without a group label is a group of its own. Groups are shuffled and dealt, largest
    first, to the fold that holds the fewest rows.
    """
    own = [
        g if not pd.isna(g) else f"\x00row{i}" for i, g in enumerate(pd.Series(list(groups), dtype=object))
    ]
    units = merge_groups(own) if keep_together is None else merge_groups(own, list(keep_together))
    labels = np.unique(units)
    if n_splits < 2 or n_splits > len(labels):
        raise SplitError(f"cannot make {n_splits} folds from {len(labels)} group(s)")
    sizes = np.bincount(units, minlength=int(labels.max()) + 1)
    shuffled = np.random.default_rng(seed).permutation(labels)
    order = sorted(shuffled, key=lambda label: -int(sizes[label]))  # stable: ties keep the shuffled order
    load = [0] * n_splits
    fold_of: dict[int, int] = {}
    for label in order:
        fold = min(range(n_splits), key=lambda k: (load[k], k))
        fold_of[int(label)] = fold
        load[fold] += int(sizes[label])
    folds = np.array([fold_of[int(u)] for u in units])
    return [
        Split(f"fold_{k + 1}", np.flatnonzero(folds != k), np.flatnonzero(folds == k))
        for k in range(n_splits)
    ]


def random_kfold(
    n: int, n_splits: int, seed: int, keep_together: Sequence[object] | None = None
) -> list[Split]:
    """Random folds; whole structure groups stay in one fold."""
    return group_kfold([f"row{i}" for i in range(n)], n_splits, seed, keep_together)


def leave_one_group_out(
    groups: Sequence[object], keep_together: Sequence[object] | None = None
) -> list[Split]:
    """One split per group value, in sorted order: that group is the test set.

    Rows without a group label are never tested and stay in training. A training row that
    shares a structure group with a test row is dropped from training.
    """
    labels = pd.Series(list(groups), dtype=object)
    n = len(labels)
    units = _units(n, keep_together)
    known = sorted({str(v) for v in labels.dropna()})
    if len(known) < 2:
        raise SplitError("leave-one-group-out needs at least two groups")
    as_text = labels.map(lambda v: None if pd.isna(v) else str(v)).to_numpy(dtype=object)
    out = []
    for value in known:
        test = as_text == value
        shared = np.isin(units, np.unique(units[test])) & ~test
        train = ~test & ~shared
        if not train.any():
            raise SplitError(f"leaving out {value!r} leaves no training row")
        out.append(
            Split(f"without_{value}", np.flatnonzero(train), np.flatnonzero(test), value, int(shared.sum()))
        )
    return out
