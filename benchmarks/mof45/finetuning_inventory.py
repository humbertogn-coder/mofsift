#!/usr/bin/env python3
"""How much of the DFT data of MOF45 could train an interatomic potential? A count, not a training.

    python benchmarks/mof45/finetuning_inventory.py --source /path/to/MOF_3D_Generator --write docs/data

Reads the OSZICAR and INCAR files of the reference repository. A training frame needs the geometry
and, computed for that geometry in one converged electronic step, the energy, the forces and the
stress. OSZICAR holds the energy and the moment of every ionic step and nothing else; the repository
holds no OUTCAR, no vasprun.xml and no XDATCAR, which are in the raw-data record on Zenodo
(10.5281/zenodo.25618593, version 1.1). This script therefore says how many steps *exist*, how many
of them had a converged electronic step, how many are nearly the same as the step before, and how
they fall into parent structures. ``raw_outputs.py`` counts the same in the raw outputs, where the
geometries, forces and stresses are.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import import_mof45 as source

SAME_ENERGY_MEV_PER_ATOM = 1.0
"""A step whose energy is this close to the last one kept is counted as nearly the same frame."""
MOMENT_CHANGE = 0.5
"""Bohr magneton per metal atom: a larger change of the total moment along a run is a change of state."""
METHOD_TAGS = (
    "ENCUT",
    "GGA",
    "METAGGA",
    "IVDW",
    "LDAU",
    "LASPH",
    "PREC",
    "ISMEAR",
    "SIGMA",
    "EDIFF",
    "ISPIN",
)
RAW = ("OUTCAR", "vasprun.xml", "XDATCAR", "ML_ABN")


def incar_tags(text: str) -> dict[str, str]:
    return {m[1].upper(): m[2].strip() for m in re.finditer(r"^\s*(\w+)\s*=\s*([^\n#!]*)", text, re.M)}


def inventory(tree: source.SourceTree) -> dict[str, Any]:
    from mofsift.dft.outputs import OutputError, parse_oszicar

    frameworks = {f["id"]: f for f in source.build(tree).frameworks}
    files = tree.list("runs")
    runs, unread = [], []
    for path in files:
        if not path.endswith("/OSZICAR"):
            continue
        name = path.split("/")[2]
        parent = name if name in frameworks else source.parent_of(name)
        framework = frameworks.get(parent)
        tags = incar_tags(tree.read_text(path[: -len("OSZICAR")] + "INCAR"))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "OSZICAR"
            file.write_bytes(tree.read_bytes(path))
            try:
                found = parse_oszicar(file)
            except OutputError as err:
                unread.append({"path": path, "why": str(err)})
                continue
        if framework is None:
            unread.append({"path": path, "why": "not a primary framework of the benchmark"})
            continue
        limit = int(tags.get("NELM", "60"))
        converged = [s for s in found.steps if s.electronic_steps < limit]
        kept: list[float] = []
        for step in converged:
            energy = 1000 * step.energy / framework["n_atoms"]
            if not kept or abs(energy - kept[-1]) > SAME_ENERGY_MEV_PER_ATOM:
                kept.append(energy)
        moments = [s.magnetization for s in found.steps if s.magnetization is not None]
        metals = _metals(framework)
        runs.append(
            {
                "path": path,
                "parent": parent,
                "family": f"{framework['topology']}__{framework['metal']}-{framework['node_block']}",
                "class": (framework["failure"] or {}).get("class", "accepted"),
                "kind": "relaxation" if int(tags.get("NSW", "0")) > 0 else "static",
                "ionic_steps": len(found.steps),
                "electronically_converged": len(converged),
                "distinct_in_energy": len(kept),
                "moment_changed": bool(moments)
                and (max(moments) - min(moments)) / max(metals, 1) > MOMENT_CHANGE,
                "method": {t: tags[t] for t in METHOD_TAGS if t in tags},
            }
        )

    def total(selection: Sequence[dict[str, Any]], key: str) -> int:
        return sum(int(r[key]) for r in selection)

    relaxations = [r for r in runs if r["kind"] == "relaxation"]
    families: dict[str, dict[str, Any]] = defaultdict(lambda: {"parents": set(), "distinct_in_energy": 0})
    for r in relaxations:
        families[r["family"]]["parents"].add(r["parent"])
        families[r["family"]]["distinct_in_energy"] += r["distinct_in_energy"]
    largest = max((r["distinct_in_energy"] for r in relaxations), default=0)
    methods = Counter(json.dumps(r["method"], sort_keys=True) for r in relaxations)
    raw = {name: sum(path.rsplit("/", 1)[-1].startswith(name) for path in files) for name in RAW}
    return {
        "schema_version": "1.0",
        "analysis": "DFT data of MOF45 that could train an interatomic potential",
        "generated_by": "benchmarks/mof45/finetuning_inventory.py",
        "source": {"repository": source.REPOSITORY, "commit": tree.commit},
        "raw_output_files_in_the_repository": raw,
        "training_frames_available_here": 0,
        "why_none": "no file of the repository holds the forces or the stress of a geometry",
        "relaxations": {
            "runs": len(relaxations),
            "parent_structures": len({r["parent"] for r in relaxations}),
            "families_topology_metal_node": len(families),
            "ionic_steps": total(relaxations, "ionic_steps"),
            "electronically_converged": total(relaxations, "electronically_converged"),
            "distinct_in_energy": total(relaxations, "distinct_in_energy"),
            "largest_share_of_one_run": round(largest / max(total(relaxations, "distinct_in_energy"), 1), 3),
            "runs_whose_moment_changed": total(relaxations, "moment_changed"),
            "steps_of_runs_whose_moment_changed": total(
                [r for r in relaxations if r["moment_changed"]], "ionic_steps"
            ),
            "by_outcome": {
                c: {
                    "runs": sum(r["class"] == c for r in relaxations),
                    "distinct_in_energy": total(
                        [r for r in relaxations if r["class"] == c], "distinct_in_energy"
                    ),
                }
                for c in sorted({r["class"] for r in relaxations})
            },
        },
        "static_runs": {"runs": len(runs) - len(relaxations)},
        "by_family": {
            name: {"parents": len(v["parents"]), "distinct_in_energy": v["distinct_in_energy"]}
            for name, v in sorted(families.items())
        },
        "method_groups_of_the_relaxations": [
            {"runs": n, "tags": json.loads(t)} for t, n in methods.most_common()
        ],
        "definitions": {
            "electronically_converged": "fewer electronic steps than NELM",
            "distinct_in_energy": f"energy more than {SAME_ENERGY_MEV_PER_ATOM:g} meV/atom from the last "
            "step kept in the same run: a measure of redundancy, not a count of independent frames",
            "moment_changed": f"the total moment moved by more than {MOMENT_CHANGE:g} Bohr magneton per "
            "metal atom along the run",
        },
        "not_read": unread,
        "split_rule": "by family (topology, metal, node), or at least by parent structure, chosen before "
        "any step; the steps of one relaxation and the magnetic solutions of one framework stay together",
    }


def _metals(framework: dict[str, Any]) -> int:
    found = re.search(rf"{framework['metal']}(\d*)", framework["formula"] or "")
    return int(found[1] or 1) if found else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--source", required=True, help="local checkout of the reference repository")
    parser.add_argument("--write", type=Path, help="folder for finetuning_inventory_mof45.json")
    args = parser.parse_args(argv)
    try:
        result = inventory(
            source.ArchiveTree(Path(args.source), source.DEFAULT_COMMIT, (*source.NEEDED_PATHS, "runs"))
        )
    except source.BenchmarkError as err:
        print(f"finetuning_inventory: {err}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2) + "\n"
    if args.write:
        target = args.write / "finetuning_inventory_mof45.json"
        target.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
