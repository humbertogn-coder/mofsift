"""What the tests of the selection share: the selection of the reference study, transcribed.

The two functions restate ``src/mofal/acquisition.py`` of the reference repository
(MOF_3D_Generator; MIT licence, C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena) in plain
Python, as an oracle that does not use any code of ``mofsift.select``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


def reference_score(
    row: Mapping[str, Any],
    labels: Mapping[str, int],
    kappa: float = 1.0,
    alpha: float = 0.3,
    beta: float = 0.5,
) -> float:
    """``acquisition_score`` (lines 21-25) for one row with mu, sigma_tree, topology and is_ood."""
    novelty = 1.0 / max(1, labels.get(row["topology"], 0))
    return row["mu"] - kappa * row["sigma_tree"] - alpha * novelty + beta * float(row["is_ood"])


def reference_select_batch(
    rows: Sequence[Mapping[str, Any]],
    n: int,
    max_per_topology: int,
    max_per_metal: int,
    forced: Sequence[str],
    max_per_substituent: int,
) -> list[str]:
    """``select_batch`` (lines 28-61): names in the order they were picked.

    ``rows`` have name, score, topology, metal and substituent, with scores that are all
    different (the sort of the original is not stable and has no second key).
    """
    picked: list[str] = []
    topo_c: Counter[str] = Counter()
    metal_c: Counter[str] = Counter()
    sub_c: Counter[str] = Counter()
    by_name = {r["name"]: r for r in rows}
    for name in forced:
        if name in by_name:
            r = by_name[name]
            picked.append(name)
            topo_c[r["topology"]] += 1
            metal_c[r["metal"]] += 1
            sub_c[r["substituent"]] += 1
    for r in sorted(rows, key=lambda r: r["score"]):
        if len(picked) >= n:
            break
        if r["name"] in picked:
            continue
        if topo_c[r["topology"]] >= max_per_topology or metal_c[r["metal"]] >= max_per_metal:
            continue
        if sub_c[r["substituent"]] >= max_per_substituent:
            continue
        picked.append(r["name"])
        topo_c[r["topology"]] += 1
        metal_c[r["metal"]] += 1
        sub_c[r["substituent"]] += 1
    return picked
