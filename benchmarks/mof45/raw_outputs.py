#!/usr/bin/env python3
"""Do the readers of ``mofsift.dft`` read real OUTCAR and vasprun.xml files, and do its rules give the
labels of the study from the raw VASP outputs alone?

    python benchmarks/mof45/raw_outputs.py --raw RAW --source /path/to/MOF_3D_Generator --write docs/data

``RAW`` holds ``iter0``, ``iter1``, ``iter2`` and ``pool_completion``: the four archives of the Zenodo
record 10.5281/zenodo.25618593 (CC BY 4.0), unpacked. ``--controls`` adds the folder with the unpacked
archives of the magnetic controls to the reading test.

Four questions, in this order:

1. Which files can be read, and what is said about the others?
2. Do the files of one run agree with each other (energy, forces, gap, moments, convergence)?
3. With nothing supplied from a table, do the acceptance rules give the 36 labels and the 9 exclusions?
4. How many ionic steps are usable to train or test a potential, and what do they cover?

Nothing is written into the archive or into the reference repository.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import dft_validation as archive
import numpy as np
import pandas as pd

RESULT_NAME = "raw_outputs_mof45.json"
FILES = ("OUTCAR", "vasprun.xml", "OSZICAR", "EIGENVAL", "CONTCAR")
FOLDS = ("iter0", "iter1", "iter2", "pool_completion")
RECORD = "10.5281/zenodo.25618593"
FAR = {"force_eV_per_A": 0.5, "volume_pct": 5.0, "energy_meV_per_atom": 5.0}
"""What counts as a step away from the end of its relaxation, for the count of informative frames."""


def tables(source: Path) -> dict[str, pd.DataFrame]:
    folder = source / "data" / "dft"
    labels = pd.concat(
        [pd.read_csv(folder / "dft_results.csv"), pd.read_csv(folder / "pool_completion_results.csv")]
    ).set_index("name")
    spin = pd.concat(
        [
            pd.read_csv(folder / "spin_solutions.csv"),
            pd.read_csv(folder / "pool_completion_spin_solutions.csv"),
        ]
    ).set_index(["name", "start"])
    excluded = pd.read_csv(source / "results/final/table_excluded.csv").set_index("name")
    return {"table": labels, "spin": spin, "excluded": excluded}


def specifications(raw: Path, source: Path, data: dict[str, Any]) -> list[Any]:
    """One specification per folder of the archive that holds a run, with its broken-symmetry sibling."""
    from ase.io import read

    from mofsift.dft.parse import RunSpec

    specs = []
    for fold in FOLDS:
        for folder in sorted(p for p in (raw / fold).iterdir() if p.is_dir()):
            parts = folder.name.split("__")
            suffix = parts[3] if len(parts) > 3 else None
            parent = "__".join(parts[:3])
            cif = source / "data/catalogue/cifs" / f"{parent}.cif"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                generated = read(str(cif))
            stages = {name: folder / name for name in ("relax", "static") if (folder / name).is_dir()}
            if suffix is None:
                stages.setdefault("static", folder / "static")  # absent: the run never reached it
                specs.append(RunSpec(parent, "fm", stages, folder))
            else:
                specs.append(RunSpec(parent, suffix, {"static": folder / "static"}, folder, role="sibling"))
            specs[-1].generated = generated
            if (folder / "static_bs").is_dir():
                bs = RunSpec(
                    parent, "afmbs", {"static": folder / "static_bs"}, folder / "static_bs", "sibling"
                )
                bs.generated = generated
                specs.append(bs)
    for spec in specs:
        spec.run_dir_text = spec.run_dir.relative_to(raw).as_posix()
    return specs


def expected(specs: Sequence[Any], data: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """The rows of the study's tables that describe each run (as ``dft_validation.discover``)."""
    out = {}
    for spec in specs:
        key = (spec.record_id, spec.label)
        row = data["table"].loc[spec.record_id]
        start = archive.SIBLING_START.get(spec.label, "fm-start")
        at = (spec.record_id, start)
        solution = data["spin"].loc[at] if at in data["spin"].index else None
        chosen = row.get("spin_solution")
        own = spec.role == "reference" and (archive._nan(chosen) or chosen in ("fm-start", "undetermined"))
        out[key] = {"row": row, "solution": solution, "describes_this_run": bool(own or chosen == start)}
    return out


def read_files(folders: Sequence[Path]) -> dict[str, Any]:
    from mofsift.dft import outputs

    readers = {
        "OUTCAR": outputs.parse_outcar,
        "vasprun.xml": outputs.parse_vasprun,
        "OSZICAR": outputs.parse_oszicar,
        "EIGENVAL": outputs.parse_eigenval,
        "CONTCAR": lambda p: outputs.read_poscar(p, "CONTCAR"),
    }
    counts: dict[str, Any] = {name: {"files": 0, "read": 0, "not_read": []} for name in FILES}
    for base in folders:
        for name, reader in readers.items():
            for path in sorted(base.rglob(name)):
                counts[name]["files"] += 1
                try:
                    reader(path)
                    counts[name]["read"] += 1
                except outputs.OutputError as err:
                    counts[name]["not_read"].append(
                        {"file": path.relative_to(base).as_posix(), "why": str(err)}
                    )
    return counts


def cross_checks(results: Sequence[Any]) -> dict[str, Any]:
    """The same quantity read from two files of one stage."""
    found: dict[str, list[float]] = defaultdict(list)
    flags: dict[str, list[bool]] = defaultdict(list)
    where: dict[str, tuple[float, str]] = {}

    def add(name: str, value: float, spec: Any, stage: str) -> None:
        found[name].append(abs(value))
        if abs(value) >= where.get(name, (-1.0, ""))[0]:
            where[name] = (abs(value), f"{spec.run_dir_text}/{stage}")

    for result in results:
        for name, stage in result.stages.items():
            osz, out, xml, eig = stage.oszicar, stage.outcar, stage.vasprun, stage.eigenval
            if stage.steps_source != "OSZICAR":
                continue  # nothing to compare: the steps are those of vasprun.xml
            if osz and xml:
                add("energy_OSZICAR_minus_vasprun_eV", osz.last.energy - xml.energy, result.spec, name)
                flags["ionic_steps_OSZICAR_equal_vasprun"].append(len(osz.steps) == xml.ionic_steps)
                if stage.converged_electronic is not None:
                    flags["last_scf_converged_OSZICAR_equal_vasprun"].append(
                        stage.converged_electronic == bool(xml.converged_electronic)
                    )
            if osz and out and out.site_moments and osz.last.magnetization is not None:
                add(
                    "total_moment_minus_sum_of_sites_muB",
                    osz.last.magnetization - sum(out.site_moments),
                    result.spec,
                    name,
                )
            last = name == list(result.stages)[-1] and result.row.get("dft_gap_source") == "EIGENVAL"
            if last and eig is not None and xml and xml.gap is not None:
                add("gap_EIGENVAL_minus_vasprun_eV", result.row["dft_gap"] - xml.gap, result.spec, name)
    return {
        "differences": {
            k: {
                "n": len(v),
                "median": round(float(np.median(v)), 7),
                "largest": round(max(v), 6),
                "largest_in": where[k][1],
            }
            for k, v in found.items()
        },
        "agreements": {k: {"n": len(v), "agree": sum(v)} for k, v in flags.items()},
    }


def outcar_magnetization(path: Path) -> float | None:
    """The last total moment an OUTCAR prints, with seven decimals: the source of the study's tables."""
    last = None
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "number of electron" in line and "magnetization" in line:
                last = line.split("magnetization")[1].split()
    return float(last[0]) if last else None


def explain(differences: Sequence[dict[str, Any]], results: Sequence[Any]) -> None:
    """Replace a supposed cause by what the files show, where they can show it."""
    by_run = {f"{r.spec.record_id} [{r.spec.label}]": r for r in results}
    for item in differences:
        result = by_run[item["run"]]
        final = next(reversed(result.stages.values()))
        converged = final.converged_electronic
        item["scf_converged"] = converged
        if item["quantity"] == "total_magnetization":
            printed = outcar_magnetization(final.folder / "OUTCAR")
            item["outcar"] = printed
            if printed is not None and abs(printed - float(item["archive"])) < 1e-6:
                item["likely_cause"] = (
                    "verified: the table holds the value of OUTCAR, and OSZICAR prints another one for the "
                    "same step" + ("" if converged else "; the SCF cycle had not converged")
                )
        elif item["quantity"] == "gap" and not converged:
            item["likely_cause"] = (
                "the SCF cycle did not converge, and EIGENVAL and vasprun.xml hold different eigenvalues and "
                "occupations; no label comes from this run"
            )


# ------------------------------------------------------------------------------- frames
def frames(raw: Path) -> list[dict[str, Any]]:
    """Every ionic step of every relaxation of the archive, with what a potential would be fitted to."""
    from pymatgen.io.vasp import Vasprun

    from mofsift.dft import outputs

    out = []
    for path in sorted(raw.rglob("relax/vasprun.xml")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                run = Vasprun(
                    str(path),
                    parse_potcar_file=False,
                    parse_dos=False,
                    parse_eigen=False,
                    exception_on_bad_xml=False,
                )
            except Exception:  # no finished ionic step: counted by read_files
                continue
        moments = [None] * len(run.ionic_steps)
        if (path.parent / "OSZICAR").is_file():
            steps = outputs.parse_oszicar(path.parent / "OSZICAR").steps
            if len(steps) == len(moments):
                moments = [s.magnetization for s in steps]
        limit = int(run.parameters["NELM"])
        folder = path.parent.relative_to(raw).as_posix()
        for k, step in enumerate(run.ionic_steps):
            forces, structure = np.array(step["forces"], dtype=float), step["structure"]
            out.append(
                {
                    "run": folder,
                    "parent": "__".join(folder.split("/")[1].split("__")[:3]),
                    "step": k,
                    "n_atoms": len(structure),
                    "converged": len(step["electronic_steps"]) < limit,
                    "complete": step.get("stress") is not None and len(forces) == len(structure),
                    "energy": float(step["e_0_energy"]) / len(structure),
                    "fmax": float(np.linalg.norm(forces, axis=1).max()),
                    "volume": float(structure.volume),
                    "pressure_kB": float(np.trace(np.array(step["stress"], dtype=float)) / 3),
                    "moment": moments[k],
                    "metals": sum(1 for site in structure if site.specie.is_metal),
                    "numbers": [site.specie.Z for site in structure],
                    "forces": forces,
                    "stress_kB": np.array(step["stress"], dtype=float),
                    "coordinates": structure.frac_coords,
                    "cell": structure.lattice.matrix,
                }
            )
    return out


def distinct(run: Sequence[dict[str, Any]], limit: float = 0.05) -> list[dict[str, Any]]:
    """The first step and every step whose atoms moved more than ``limit`` angstrom (RMS) from the last kept.

    A cell component that changed by more than ``limit`` counts as well.
    """
    kept: list[dict[str, Any]] = []
    for frame in run:
        if kept:
            shift = frame["coordinates"] - kept[-1]["coordinates"]
            shift -= np.rint(shift)
            moved = np.sqrt(((shift @ frame["cell"]) ** 2).sum(axis=1).mean())
            strain = abs(frame["cell"] - kept[-1]["cell"]).max()
            if moved < limit and strain < limit:
                continue
        kept.append(frame)
    return kept


def frame_summary(all_frames: Sequence[dict[str, Any]], outcome: dict[str, str]) -> dict[str, Any]:
    usable = [f for f in all_frames if f["converged"] and f["complete"]]
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in usable:
        by_run[frame["run"]].append(frame)
    runs = []
    for name, run in by_run.items():
        last = run[-1]
        moments = [f["moment"] for f in run if f["moment"] is not None]
        spread = (max(moments) - min(moments)) / max(last["metals"], 1) if moments else 0.0
        far = [
            f
            for f in run
            if f["fmax"] > FAR["force_eV_per_A"]
            or abs(100 * (f["volume"] / last["volume"] - 1)) > FAR["volume_pct"]
            or 1000 * abs(f["energy"] - last["energy"]) > FAR["energy_meV_per_atom"]
        ]
        family = "__".join(last["parent"].split("__")[:2])
        runs.append(
            {
                "run": name,
                "parent": last["parent"],
                "family": family,
                "class": outcome.get(last["parent"], "accepted"),
                "steps": len(run),
                "distinct": len(distinct(run)),
                "far": len(far),
                "fmax_first": round(run[0]["fmax"], 3),
                "fmax_last": round(last["fmax"], 3),
                "volume_change_pct": round(100 * (last["volume"] / run[0]["volume"] - 1), 2),
                "energy_change_meV_per_atom": round(1000 * (last["energy"] - run[0]["energy"]), 2),
                "moment_spread_per_metal": round(spread, 3),
            }
        )
    families: dict[str, Counter] = defaultdict(Counter)
    parents: dict[str, set[str]] = defaultdict(set)
    for r in runs:
        families[r["family"]].update(steps=r["steps"], distinct=r["distinct"], far=r["far"])
        parents[r["family"]].add(r["parent"])
    forces = np.array([f["fmax"] for f in usable])
    return {
        "ionic_steps": len(all_frames),
        "with_energy_forces_and_stress": sum(f["complete"] for f in all_frames),
        "and_a_converged_electronic_step": len(usable),
        "runs": len(runs),
        "parents": len({r["parent"] for r in runs}),
        "families": len(families),
        "runs_with_one_step": sum(r["steps"] == 1 for r in runs),
        "distinct_geometries": sum(r["distinct"] for r in runs),
        "steps_away_from_the_end": sum(r["far"] for r in runs),
        "largest_force_quantiles_eV_per_A": {
            q: round(float(np.quantile(forces, float(q))), 3) for q in ("0.05", "0.5", "0.95", "1.0")
        },
        "runs_whose_moment_changed": sum(r["moment_spread_per_metal"] > 0.5 for r in runs),
        "steps_in_runs_whose_moment_changed": sum(
            r["steps"] for r in runs if r["moment_spread_per_metal"] > 0.5
        ),
        "by_family": {k: {"parents": len(parents[k]), **v} for k, v in sorted(families.items())},
        "by_run": runs,
        "definitions": {
            "distinct_geometries": "steps moved by more than 0.05 angstrom (atoms RMS or a cell component) "
            "from the last one kept in the same run",
            "steps_away_from_the_end": f"largest force above {FAR['force_eV_per_A']} eV/angstrom, or "
            f"volume {FAR['volume_pct']} % or energy {FAR['energy_meV_per_atom']} meV/atom from the last "
            "step of the run",
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    from mofsift.config import QCConfig
    from mofsift.dft.config import DftAcceptanceConfig
    from mofsift.dft.parse import qc_structure_check, summarise_run

    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--source", required=True, type=Path, help="checkout of the reference repository")
    parser.add_argument("--write", type=Path, help=f"folder for {RESULT_NAME}")
    args = parser.parse_args(argv)
    data = tables(args.source)
    specs = specifications(args.raw, args.source, data)
    acceptance = DftAcceptanceConfig()
    check = qc_structure_check(QCConfig())
    results = []
    for spec in specs:
        results.append(summarise_run(spec, acceptance, check))
        print(f"  {spec.run_dir_text} [{spec.label}]: {results[-1].decision.category}", file=sys.stderr)
    want = expected(specs, data)
    comparison = archive.Comparison()
    archive.compare_runs(results, want, comparison)
    explain(comparison.disagreements, results)
    labels = archive.compare_labels(results, data, acceptance, "raw outputs only")
    outcome = {n: str(r.outcome) for n, r in data["excluded"].iterrows()}
    folders = [args.raw] + ([args.controls] if args.controls else [])
    report = {
        "schema_version": "1.0",
        "analysis": "Raw VASP outputs of MOF45 read by mofsift, and compared with the tables of the study",
        "generated_by": "benchmarks/mof45/raw_outputs.py",
        "source": {"record": RECORD, "licence": "CC BY 4.0", "tables": archive.git_commit(args.source)},
        "runs": len(specs),
        "files": read_files(folders),
        "files_of_one_run_against_each_other": cross_checks(results),
        "values_against_the_tables": comparison.summary(),
        "values_not_checkable": {k: len(v) for k, v in comparison.not_checkable.items()},
        "values_that_differ": comparison.disagreements,
        "labels": labels,
        "frames": frame_summary(frames(args.raw), outcome),
    }
    text = json.dumps(report, indent=1, default=archive._plain) + "\n"
    if args.write:
        (args.write / RESULT_NAME).write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
