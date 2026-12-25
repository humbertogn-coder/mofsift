"""The two spreads of a tree ensemble, kept apart.

An ensemble here is a list of members; each member is a forest and differs from the others by
its seed only. For one row, with ``t[m][j]`` the prediction of tree ``j`` of member ``m``:

* ``mean``: the mean of the member means (the member mean is the mean over its trees);
* ``sigma_tree``: the population standard deviation (``ddof=0``) of **all** tree predictions of
  all members pooled. It mixes the variation between trees with the variation between seeds and
  is dominated by the former;
* ``sigma_seed``: the population standard deviation of the member means. It says how much the
  ensemble mean depends on the seed and is typically an order of magnitude smaller.

These are the definitions of ``mofal.surrogate.Ensemble.predict`` (MOF_3D_Generator,
``src/mofal/surrogate.py:26-43``). The two numbers answer different questions and are never
merged into one. **Neither is a calibrated uncertainty**: a spread of predictions is not an
error bar until its relation to the actual errors has been measured on data the model has not
seen (``docs/uncertainty.md``).

A spread that cannot be computed is missing, not zero: ``sigma_seed`` of a single member and
``sigma_tree`` of a single tree are ``None``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

KIND_TREE_SPREAD = "tree_spread"
"""Value of ``prediction_uncertainty_kind`` when ``prediction_uncertainty`` is ``sigma_tree``."""


@dataclass(frozen=True)
class EnsembleStatistics:
    """Mean and the two spreads for every row; a spread that is not defined is ``None``."""

    mean: np.ndarray
    sigma_tree: np.ndarray | None
    sigma_seed: np.ndarray | None
    n_members: int
    n_trees: int


def ensemble_statistics(tree_predictions: Sequence[np.ndarray]) -> EnsembleStatistics:
    """Combine the tree predictions of the members of an ensemble.

    ``tree_predictions`` has one array per member, of shape ``(trees of the member, rows)``.
    """
    if len(tree_predictions) == 0:
        raise ValueError("an ensemble needs at least one member")
    members = [np.asarray(t, dtype=float) for t in tree_predictions]
    if any(t.ndim != 2 or t.shape[0] == 0 for t in members):
        raise ValueError("each member needs an array of shape (trees, rows) with at least one tree")
    if len({t.shape[1] for t in members}) != 1:
        raise ValueError("the members predicted different numbers of rows")
    member_means = np.stack([t.mean(axis=0) for t in members])
    all_trees = np.concatenate(members, axis=0)
    return EnsembleStatistics(
        mean=member_means.mean(axis=0),
        sigma_tree=all_trees.std(axis=0) if all_trees.shape[0] > 1 else None,
        sigma_seed=member_means.std(axis=0) if len(members) > 1 else None,
        n_members=len(members),
        n_trees=int(all_trees.shape[0]),
    )
