"""What the tests of the selection share: the selection of the reference study, transcribed,
and a synthetic archive of three selection rounds.

``reference_score`` and ``reference_select_batch`` restate ``src/mofal/acquisition.py`` of the
reference repository (MOF_3D_Generator; MIT licence, C. H. Guerrero Navarro, M. Ghotbi,
P. B. Balbuena) in plain Python, as an oracle that does not use any code of ``mofsift.select``.

``write_archive`` writes ``data/al/iter0..2`` with the layout of the reference repository and
**synthetic** content: forty-eight invented candidates with invented predictions, and batches
chosen by the oracle. Nothing in it is a result of the study.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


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


# ------------------------------------------------------- a synthetic archive
_LICENCE = (
    "MIT License\n\nData files produced in this work (data/catalogue, data/al, data/dft, results)\n"
    "are released under the Creative Commons Attribution 4.0 licence (CC-BY-4.0).\n"
)
COLUMNS = ["name", "node_family", "topology", "metal", "substituent", "n_atoms", "mu", "sigma_tree", "is_ood"]
RULES = [
    {"n": 6, "caps": (3, 2, 3), "forced": ["pcu__Zn-A__H", "cds__Zn-B__H"], "labels": {}},
    {
        "n": 4,
        "caps": (4, 2, 4),
        "forced": ["cds__Mn-B__F4"],
        "labels": {"bcu": 2, "cds": 1},
        "exclude_family": ["trimer"],
        "exclude_combo": ["paddlewheel:cds:Zn"],
        "max_atoms": 160,
    },
    {
        "n": 4,
        "caps": (4, 2, 4),
        "forced": [],
        "labels": {"bcu": 3, "cds": 3, "pcu": 1},
        "exclude_family": ["trimer"],
        "exclude_combo": ["paddlewheel:cds:Zn", "paddlewheel:cds:Mn"],
        "max_atoms": 160,
    },
]


def _candidates() -> list[dict]:
    """Forty-eight invented candidates: every net, metal and substituent of a small grid."""
    rng = np.random.default_rng(45)
    family = {"pcu": "trimer", "cds": "paddlewheel", "bcu": "tetramer"}
    block = {"pcu": "A", "cds": "B", "bcu": "C"}
    rows = []
    for topology in ("pcu", "cds", "bcu"):
        for metal in ("Mn", "Fe", "Co", "Zn"):
            for substituent in ("H", "F4", "NH2", "long"):
                zn4o = topology == "pcu" and metal == "Zn"
                rows.append(
                    {
                        "name": f"{topology}__{metal}-{block[topology]}__{substituent}",
                        "node_family": "Zn4O" if zn4o else family[topology],
                        "topology": topology,
                        "metal": metal,
                        "substituent": substituent,
                        "n_atoms": int(rng.integers(40, 150)) + (120 if substituent == "long" else 0),
                        "mu": float(rng.uniform(0.2, 0.9)) + (1.5 if metal == "Zn" else 0.0),
                        "sigma_tree": float(rng.uniform(0.1, 0.6)),
                        "is_ood": bool(rng.random() < 0.4),
                    }
                )
    return rows


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({c: repr(r[c]) if isinstance(r[c], float) else r[c] for c in columns} for r in rows)


def write_archive(root: Path) -> list[list[str]]:
    """Write ``data/al/iter0..2`` as the study's script would have; returns the three batches."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "LICENSE").write_text(_LICENCE, encoding="utf-8")
    candidates = _candidates()
    computed: set[str] = set()
    batches = []
    for iteration, rule in enumerate(RULES):
        folder = root / "data" / "al" / f"iter{iteration}"
        # the model of each iteration differs a little: the predictions move
        shift = np.random.default_rng(iteration).normal(0.0, 0.02, len(candidates))
        predictions = [{**c, "mu": c["mu"] + float(d)} for c, d in zip(candidates, shift, strict=True)]
        pool = [r for r in predictions if r["name"] not in computed]
        not_computed = len(pool)
        pool = [r for r in pool if r["node_family"] not in rule.get("exclude_family", [])]
        for combination in rule.get("exclude_combo", []):
            family, topology, metal = combination.split(":")
            pool = [
                r
                for r in pool
                if not (r["node_family"] == family and r["topology"] == topology and r["metal"] == metal)
            ]
        if rule.get("max_atoms"):
            pool = [r for r in pool if r["n_atoms"] <= rule["max_atoms"]]
        ranking = sorted(
            ({**r, "score": reference_score(r, rule["labels"])} for r in pool), key=lambda r: r["score"]
        )
        batch = reference_select_batch(ranking, rule["n"], *rule["caps"][:2], rule["forced"], rule["caps"][2])
        assert len(batch) == rule["n"]
        by_name = {r["name"]: r for r in ranking}
        write_csv(folder / "predictions.csv", COLUMNS, predictions)
        write_csv(
            folder / "acquisition_ranking.csv",
            [*COLUMNS, "acquisition_score"],
            [{**r, "acquisition_score": r["score"]} for r in ranking],
        )
        write_csv(
            folder / "selected_batch.csv",
            [*COLUMNS, "acquisition_score", "selection_rank"],
            [
                {**by_name[name], "acquisition_score": by_name[name]["score"], "selection_rank": k}
                for k, name in enumerate(batch, start=1)
            ],
        )
        rules = {
            "iteration": iteration,
            "n": rule["n"],
            "exclude_family": rule.get("exclude_family", []),
            "exclude_combo": rule.get("exclude_combo", []),
            "max_atoms": rule.get("max_atoms"),
            "max_per_topology": rule["caps"][0],
            "max_per_metal": rule["caps"][1],
            "max_per_substituent": rule["caps"][2],
            "kappa": 1.0,
            "alpha": 0.3,
            "beta": 0.5,
            "sigma": "tree",
            "forced": rule["forced"],
            "n_not_yet_computed": not_computed,
            "n_eligible": len(pool),
            "n_topo_labels": rule["labels"],
        }
        (folder / "selection_rules.json").write_text(json.dumps(rules, indent=2) + "\n", encoding="utf-8")
        computed |= set(batch)
        batches.append(batch)
    return batches
