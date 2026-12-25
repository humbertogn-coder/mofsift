#!/usr/bin/env python3
"""Does ``mofsift.dft`` read the archived VASP runs of MOF45 as the reference study did?

    python benchmarks/mof45/dft_validation.py --source /path/to/MOF_3D_Generator --out DIR

The reference repository keeps, for its three iterations (27 frameworks), the small output files
of its VASP runs (OSZICAR, EIGENVAL of the static runs, CONTCAR of the relaxations) and every
input file, and it keeps the tables its own parser made from the complete outputs
(``data/dft/dft_results.csv``, ``spin_solutions.csv``). This script

1. reads every stage folder under ``runs/`` that holds an output file with the readers of
   ``mofsift.dft`` and counts what could be read;
2. compares, for every run that has a row in the tables, what ``mofsift.dft`` reads with what the
   table says: final energy, total magnetisation, gap and band edges, ionic steps, SCF
   convergence, change of the cell, the result of the structural check;
3. applies the acceptance rule set ``mofal_labels_v1`` and compares the decision for every
   framework (label or no label, the run that gives the gap, the class of an exclusion), twice:
   from the files of the repository alone, and with the quantities that only OUTCAR holds taken
   from the archived table (ionic convergence, largest forces, largest moment on a non-metal
   atom), which tests the rules but not the reading of those quantities;
4. writes the inputs of every archived run again with the preset ``mofal_v2`` and compares them
   with the archived INCAR (tag by tag), KPOINTS (text) and POSCAR (element order, cell,
   positions) and MAGMOM.

It reads the source and writes nothing into it. No OUTCAR and no ``vasprun.xml`` is in the
repository (they are in the Zenodo record of the study), so the readers of those two files are
not tested here; the 18 frameworks of the pool completion have input files only, so nothing of
their results is checked. Every disagreement is listed one by one with its likely cause; the
rule set is not adjusted to make one disappear.

Output: ``dft_validation_mof45.json`` (the copy in ``docs/data/`` is committed). It holds counts,
the list of disagreements and the names of the frameworks concerned.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0"
RESULT_NAME = "dft_validation_mof45.json"
ITERATIONS = ("iter0", "iter1", "iter2")
POOL = "pool_completion"
OUTPUT_FILES = ("OSZICAR", "EIGENVAL", "CONTCAR", "OUTCAR", "vasprun.xml")
SIBLING_START = {"afm": "afm-start", "afm2": "afm2-start", "afmbs": "afmbs-start"}

GAP_TOLERANCE = 1.0e-4
"""eV: the tables hold gaps and band edges from vasprun.xml, which prints four decimals."""
MAGNETIZATION_TOLERANCE = 1.0e-4
"""Bohr magneton: OSZICAR prints the magnetisation with four decimals."""
CELL_TOLERANCE = 0.051
"""Percent and degree: the tables hold the change of the cell rounded to one decimal."""
POSITION_TOLERANCE = 1.0e-6
"""Fractional coordinate and relative cell length, for the POSCAR written again."""

STUDY_CLASS = {
    "collapse/shear": "structural",
    "SCF not converged (relaxation)": "electronic or stability",
    "unstable relaxation": "electronic or stability",
    "SCF not converged (static)": "electronic or stability",
    "relaxation unfinished": "unfinished",
}
OUR_CLASS = {
    "collapse_or_shear": "structural",
    "electronic_nonconvergence": "electronic or stability",
    "backend_failure": "electronic or stability",
    "geometry_nonconvergence": "unfinished",
    "timeout": "unfinished",
    "interrupted": "unfinished",
    "incomplete": "unfinished",
}


def energy_tolerance(value: float) -> float:
    """One unit of the last digit OSZICAR prints: eight significant digits (``-.47340929E+03``)."""
    return 10.0 ** (math.floor(math.log10(abs(value))) + 1 - 8) if value else 1e-8


def git_commit(source: Path) -> str | None:
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        done = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, check=True, env=env
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.decode().strip()


def _nan(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA


def _bool(value: Any) -> bool | None:
    if _nan(value):
        return None
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


# -------------------------------------------------------------------------- discovery
def discover(source: Path) -> dict[str, Any]:
    """Run specifications for every row of ``dft_results.csv``, and every stage folder with outputs."""
    from ase.io import read

    from mofsift.dft.parse import RunSpec

    table = pd.read_csv(source / "data/dft/dft_results.csv").set_index("name")
    spin = pd.read_csv(source / "data/dft/spin_solutions.csv").set_index(["name", "start"])
    excluded = pd.read_csv(source / "results/final/table_excluded.csv").set_index("name")
    specs, expected = [], {}
    for name, row in table.iterrows():
        parts = name.split("__")
        suffix = parts[-1] if parts[-1].startswith("afm") else None
        parent = "__".join(parts[:-1]) if suffix else name
        folder = source / "runs" / f"iter{int(row.iteration)}"
        cif = source / "data/catalogue/cifs" / f"{parent}.cif"
        generated = read(str(cif)) if cif.is_file() else None
        if suffix is None:
            spec = RunSpec(
                parent,
                "fm",
                {"relax": folder / name / "relax", "static": folder / name / "static"},
                folder / name,
            )
        elif suffix == "afmbs":
            spec = RunSpec(
                parent,
                "afmbs",
                {"static": folder / parent / "static_bs"},
                folder / parent / "static_bs",
                role="sibling",
            )
        else:
            spec = RunSpec(
                parent, suffix, {"static": folder / name / "static"}, folder / name, role="sibling"
            )
        spec.generated = generated
        spec.run_dir_text = spec.run_dir.relative_to(source).as_posix()
        specs.append(spec)
        start = SIBLING_START.get(spec.label, "fm-start")
        solution = spin.loc[(parent, start)] if (parent, start) in spin.index else None
        describes_this_run = (
            suffix is not None
            or _nan(row.get("spin_solution"))
            or row.spin_solution
            in (
                "fm-start",
                "undetermined",
            )
        )
        expected[(parent, spec.label)] = {
            "row": row,
            "solution": solution,
            "describes_this_run": bool(describes_this_run),
        }
    stage_folders = sorted(
        {p.parent for f in OUTPUT_FILES for p in (source / "runs").rglob(f) if p.is_file()}
    )
    return {
        "specs": specs,
        "expected": expected,
        "table": table,
        "excluded": excluded,
        "stage_folders": stage_folders,
    }


def read_all(stage_folders: list[Path], source: Path) -> dict[str, Any]:
    """Every output file under ``runs/``: how many there are, and how many the readers accept."""
    from mofsift.dft import outputs

    readers = {
        "OSZICAR": outputs.parse_oszicar,
        "EIGENVAL": outputs.parse_eigenval,
        "CONTCAR": lambda p: outputs.read_poscar(p, "CONTCAR"),
        "OUTCAR": outputs.parse_outcar,
        "vasprun.xml": outputs.parse_vasprun,
    }
    counts = {name: {"files": 0, "read": 0, "not_read": []} for name in readers}
    for folder in stage_folders:
        for name, reader in readers.items():
            path = folder / name
            if not path.is_file():
                continue
            counts[name]["files"] += 1
            try:
                reader(path)
                counts[name]["read"] += 1
            except outputs.OutputError as err:
                counts[name]["not_read"].append(
                    {"file": path.relative_to(source).as_posix(), "reason": str(err)}
                )
    extra = sorted(p.relative_to(source).as_posix() for p in (source / "runs").glob("*/CONTCAR_*"))
    return {"by_file": counts, "stage_folders_with_output": len(stage_folders), "other_files_not_read": extra}


# ------------------------------------------------------------------------- comparison
class Comparison:
    """Counts of agreements per quantity, and the list of disagreements."""

    def __init__(self) -> None:
        self.compared: Counter[str] = Counter()
        self.agree: Counter[str] = Counter()
        self.not_checkable: dict[str, list[str]] = {}
        self.disagreements: list[dict[str, Any]] = []

    def missing(self, quantity: str, run: str, why: str) -> None:
        self.not_checkable.setdefault(quantity, []).append(f"{run}: {why}")

    def check(
        self, quantity: str, run: str, ours: Any, theirs: Any, tolerance: float | None, cause: str = ""
    ) -> bool:
        self.compared[quantity] += 1
        if tolerance is None:
            same = ours == theirs
        else:
            same = ours is not None and abs(float(ours) - float(theirs)) <= tolerance
        if same:
            self.agree[quantity] += 1
        else:
            self.disagreements.append(
                {
                    "run": run,
                    "quantity": quantity,
                    "mofsift": _plain(ours),
                    "archive": _plain(theirs),
                    "tolerance": tolerance,
                    "likely_cause": cause or "not explained",
                }
            )
        return same

    def summary(self) -> dict[str, Any]:
        return {
            q: {
                "compared": self.compared[q],
                "agree": self.agree[q],
                "disagree": self.compared[q] - self.agree[q],
            }
            for q in self.compared
        }


def _plain(value: Any) -> Any:
    if _nan(value):
        return None
    if isinstance(value, (np.floating, float)):
        return round(float(value), 8)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def four_decimal_direct(result: Any) -> bool | None:
    """Whether the gap is direct with the eigenvalues rounded to four decimals, as vasprun.xml prints them.

    The edges are searched in the order pymatgen does (spin, k-point, band; the first of equal values wins).
    """
    from mofsift.dft import outputs

    eig = next(reversed(result.stages.values())).eigenval
    if eig is None or eig.occupations is None:
        return None
    occupied = outputs.STUDY_RULE.occupied(eig.occupations)
    energies = np.round(eig.energies, 4)
    vbm, cbm, k_vbm, k_cbm = -np.inf, np.inf, None, None
    for spin in range(eig.n_spins):
        for k in range(eig.n_kpoints):
            for band in range(eig.n_bands):
                value = energies[spin, k, band]
                if occupied[spin, k, band] and value > vbm:
                    vbm, k_vbm = value, k
                elif not occupied[spin, k, band] and value < cbm:
                    cbm, k_cbm = value, k
    return k_vbm == k_cbm


def compare_runs(
    results: list[Any], expected: dict[tuple[str, str], dict[str, Any]], cmp: Comparison
) -> None:
    """Parsed values of every run against the archived tables."""
    for result in results:
        key = (result.spec.record_id, result.spec.label)
        run = f"{key[0]} [{key[1]}]"
        want, row, mine = expected[key], expected[key]["row"], result.row
        solution, own = want["solution"], want["describes_this_run"]

        # energy and magnetisation of the final stage: the spin-solution table where the run is
        # listed there, else the row (which for a framework with siblings describes the label run)
        energy = solution.energy_eV if solution is not None else (row.energy_eV if own else None)
        magnet = (
            solution.total_magnetization
            if solution is not None
            else (row.total_magnetization if own else None)
        )
        gap = solution.gap_eV if solution is not None else (row.gap_eV if own else None)
        if _nan(energy):
            cmp.missing("energy", run, "no value in the tables")
        elif mine.get("dft_energy") is None:
            cmp.missing("energy", run, "no OSZICAR with a finished step in the repository")
        else:
            cmp.check("energy", run, mine["dft_energy"], energy, energy_tolerance(float(energy)))
        if _nan(magnet):
            cmp.missing("total_magnetization", run, "no value in the tables")
        elif mine.get("dft_total_magnetization") is None:
            cmp.missing("total_magnetization", run, "no OSZICAR with a finished step in the repository")
        else:
            cause = (
                "OSZICAR and OUTCAR (the source of the table) print the magnetisation at different points "
                "of the last electronic step; they need not agree to four decimals (not verifiable here: "
                "no OUTCAR in the repository)"
            )
            if _bool(row.get("static_converged_electronic")) is False or (
                solution is not None and not bool(solution.scf_converged)
            ):
                cause = (
                    "the SCF cycle did not converge, so the magnetisation was still changing between the "
                    "two prints (OSZICAR; OUTCAR, the source of the table)"
                )
            cmp.check(
                "total_magnetization",
                run,
                mine["dft_total_magnetization"],
                magnet,
                MAGNETIZATION_TOLERANCE,
                cause,
            )
        if _nan(gap):
            cmp.missing("gap", run, "no value in the tables")
        elif mine.get("dft_gap") is None:
            cmp.missing("gap", run, "no EIGENVAL in the repository (not collected for static_bs)")
        else:
            cause = ""
            for name, column in (
                ("with a threshold of 0.5", "dft_gap_half_occupation"),
                ("with unrounded occupations", "dft_gap_unrounded"),
            ):
                other = mine.get(column)
                if other is not None and abs(other - float(gap)) <= GAP_TOLERANCE:
                    cause = f"the archived value is the gap {name}"
            if not cause and abs(mine["dft_gap"] - float(gap)) <= 2.5 * GAP_TOLERANCE:
                cause = (
                    "EIGENVAL prints six decimals and vasprun.xml (the source of the table) four: the "
                    "difference of two four-decimal edges can be off by one unit of the last digit"
                )
            cmp.check("gap", run, mine["dft_gap"], gap, GAP_TOLERANCE + 1e-9, cause)
            if own:
                for column, theirs in (("dft_vbm", row.vbm_eV), ("dft_cbm", row.cbm_eV)):
                    cmp.check(column[4:], run, mine[column], theirs, 0.5e-4 + 1e-9)
                cause = ""
                if four_decimal_direct(result) == _bool(row.is_direct):
                    cause = (
                        "an edge is degenerate between k-points within the four decimals of vasprun.xml (the "
                        "source of the table); with the eigenvalues of EIGENVAL rounded to four decimals the "
                        "archived answer is found, with its six decimals the edge lies at another k-point"
                    )
                cmp.check("gap_is_direct", run, mine["dft_gap_direct"], _bool(row.is_direct), None, cause)
        converged = (
            _bool(solution.scf_converged)
            if solution is not None
            else _bool(row.get("static_converged_electronic"))
        )
        if converged is None:
            cmp.missing("static_scf_converged", run, "no value in the tables")
        elif mine.get("dft_converged_electronic") is None:
            cmp.missing("static_scf_converged", run, "no OSZICAR of a static stage in the repository")
        elif "static" in result.spec.stages:
            cmp.check("static_scf_converged", run, bool(mine["dft_converged_electronic"]), converged, None)

        if result.spec.role != "reference":
            continue
        # relaxation and cell, primary frameworks only
        if _nan(row.get("relax_ionic_steps")):
            cmp.missing(
                "relax_ionic_steps",
                run,
                "no value in the tables (relaxation unreadable for the study's parser)",
            )
        elif mine.get("dft_relax_ionic_steps") is None:
            cmp.missing("relax_ionic_steps", run, "no OSZICAR with a finished step in the repository")
        else:
            cmp.check(
                "relax_ionic_steps", run, int(mine["dft_relax_ionic_steps"]), int(row.relax_ionic_steps), None
            )
            cmp.check(
                "relax_scf_converged",
                run,
                mine["dft_relax_converged_electronic"],
                _bool(row.relax_converged_electronic),
                None,
            )
        if _nan(row.get("vol_change_pct")):
            cmp.missing("cell_change", run, "no value in the tables")
        elif mine.get("dft_volume_change_generated") is None:
            cmp.missing("cell_change", run, "no CONTCAR in the repository")
        else:
            cmp.check(
                "volume_change", run, mine["dft_volume_change_generated"], row.vol_change_pct, CELL_TOLERANCE
            )
            cmp.check(
                "max_angle_change",
                run,
                mine["dft_max_angle_change_generated"],
                row.max_angle_change_deg,
                CELL_TOLERANCE,
            )
        if _bool(row.get("final_qc_passed")) is None:
            cmp.missing("structure_check", run, "no value in the tables")
        elif mine.get("dft_structure_check_passed") is None:
            cmp.missing("structure_check", run, "no final structure in the repository")
        else:
            cmp.check(
                "structure_check",
                run,
                bool(mine["dft_structure_check_passed"]),
                _bool(row.final_qc_passed),
                None,
                "the structural checks of mofsift are not the code of the study: "
                + str(mine.get("dft_structure_check_reasons") or ""),
            )


TABLE_GAP = "archived table"


def supplement(results: list[Any], expected: dict[tuple[str, str], dict[str, Any]], acceptance: Any) -> int:
    """Give the rules what the files in the repository lack, from the archived table: the quantities
    of OUTCAR, and the gap of a run without EIGENVAL.

    Returns the number of values taken from the table.
    """
    from mofsift.dft import rules

    given = 0
    for result in results:
        want = expected[(result.spec.record_id, result.spec.label)]
        row, info = want["row"], result.rule_input
        if result.spec.role == "reference":
            for field, column in (
                ("relax_converged_ionic", "relax_converged_ionic"),
                ("relax_fmax", "relax_fmax_final"),
            ):
                value = row.get(column)
                if not _nan(value) and getattr(info, field) is None:
                    setattr(info, field, _bool(value) if field.endswith("ionic") else float(value))
                    given += 1
            if not _nan(row.get("static_fmax")) and info.static_fmax is None:
                info.static_fmax = float(row.static_fmax)  # always that of the FM-start static
                given += 1
        if (
            want["describes_this_run"]
            and not _nan(row.get("mag_max_abs_ligand"))
            and info.max_abs_nonmetal_moment is None
        ):
            info.max_abs_nonmetal_moment = float(row.mag_max_abs_ligand)
            given += 1
        if info.gap is None and want["describes_this_run"] and not _nan(row.get("gap_eV")):
            # EIGENVAL was not collected for this run: the gap serves the decision and is not compared
            info.gap = result.row["dft_gap"] = float(row.gap_eV)
            result.row["dft_gap_source"] = TABLE_GAP
            given += 1
        result.decision = rules.decide(info, acceptance)
    return given


def compare_labels(results: list[Any], data: dict[str, Any], acceptance: Any, mode: str) -> dict[str, Any]:
    """The decision for every framework against ``label_ok``, ``spin_solution`` and the exclusion class."""
    from mofsift.dft.parse import label_rows

    labels = {row["id"]: row for row in label_rows(results, acceptance)}
    table, excluded = data["table"], data["excluded"]
    supplied = {(r.spec.record_id, r.spec.label) for r in results if r.row.get("dft_gap_source") == TABLE_GAP}
    out: dict[str, Any] = {
        "mode": mode,
        "frameworks": len(labels),
        "decision": {"agree": 0, "disagree": 0, "undetermined": 0},
        "label_run": {"compared": 0, "agree": 0},
        "label_gap": {"compared": 0, "agree": 0, "not_checkable": 0},
        "exclusion_class": {"compared": 0, "agree": 0},
        "disagreements": [],
        "undetermined": [],
    }
    study_run = {"fm-start": "fm", "afm-start": "afm", "afm2-start": "afm2", "afmbs-start": "afmbs"}
    for name, mine in labels.items():
        row = table.loc[name]
        accepted, theirs = mine.get("dft_label_accepted"), bool(row.label_ok)
        if accepted is None:
            out["decision"]["undetermined"] += 1
            out["undetermined"].append(
                {"framework": name, "archive_label": theirs, "why": mine.get("dft_label_reasons")}
            )
        elif bool(accepted) == theirs:
            out["decision"]["agree"] += 1
        else:
            out["decision"]["disagree"] += 1
            out["disagreements"].append(
                {
                    "framework": name,
                    "quantity": "label",
                    "mofsift": bool(accepted),
                    "archive": theirs,
                    "mofsift_category": mine.get("dft_label_category"),
                    "mofsift_reasons": mine.get("dft_label_reasons"),
                    "archive_reasons": None if _nan(row.label_reasons) else row.label_reasons,
                    "likely_cause": "not explained",
                }
            )
        if accepted is True and theirs:
            wanted = study_run.get(
                row.spin_solution if isinstance(row.spin_solution, str) else "fm-start", "fm"
            )
            out["label_run"]["compared"] += 1
            if mine.get("dft_label_run") == wanted:
                out["label_run"]["agree"] += 1
            else:
                out["disagreements"].append(
                    {
                        "framework": name,
                        "quantity": "label run",
                        "mofsift": mine.get("dft_label_run"),
                        "archive": wanted,
                        "likely_cause": "not explained",
                    }
                )
            if (name, mine.get("dft_label_run")) in supplied:
                out["label_gap"]["not_checkable"] += 1
            else:
                out["label_gap"]["compared"] += 1
                if abs(mine["dft_label_gap"] - float(row.gap_eV)) <= GAP_TOLERANCE + 1e-9:
                    out["label_gap"]["agree"] += 1
                else:
                    out["disagreements"].append(
                        {
                            "framework": name,
                            "quantity": "label gap",
                            "mofsift": round(float(mine["dft_label_gap"]), 6),
                            "archive": round(float(row.gap_eV), 6),
                            "likely_cause": "see the disagreements of the gap of the run",
                        }
                    )
        if accepted is False and not theirs and name in excluded.index:
            study = STUDY_CLASS.get(excluded.loc[name].outcome, "other")
            ours = OUR_CLASS.get(str(mine.get("dft_label_category")), "other")
            out["exclusion_class"]["compared"] += 1
            if study == ours:
                out["exclusion_class"]["agree"] += 1
            else:
                out["disagreements"].append(
                    {
                        "framework": name,
                        "quantity": "class of the exclusion",
                        "mofsift": f"{mine.get('dft_label_category')} ({ours})",
                        "archive": f"{excluded.loc[name].outcome} ({study})",
                        "mofsift_reasons": mine.get("dft_label_reasons"),
                        "likely_cause": CLASS_CAUSES.get(excluded.loc[name].outcome, "not explained"),
                    }
                )
    return out


CLASS_CAUSES = {
    "SCF not converged (relaxation)": (
        "the class of the study was given by hand (file EXCLUDED: the SCF cycle reached NELM in most "
        "ionic steps); in the files the last SCF cycle converged and the relaxation is unfinished, "
        "which the rule set calls geometry_nonconvergence or incomplete"
    ),
    "relaxation unfinished": "",
    "unstable relaxation": (
        "the class of the study was given by hand (file EXCLUDED: a fatal ZBRENT error); the log that "
        "holds the message is not in the repository"
    ),
}


# -------------------------------------------------------------- inputs written again
def _start_structure(source: Path, name: str, poscar: Any) -> tuple[Any, str] | tuple[None, str]:
    """The archived structure the relaxation started from: the CHGNet structure or the CIF, by volume."""
    from ase.io import read

    for path, kind in (
        (source / "data/prerelaxed" / f"{name}.vasp", "prerelaxed"),
        (source / "data/catalogue/cifs" / f"{name}.cif", "as assembled"),
    ):
        if path.is_file():
            atoms = read(str(path))
            if abs(atoms.cell.volume / poscar.cell.volume - 1.0) < 1e-4:
                return atoms, kind
    return None, "neither the CIF nor the CHGNet structure has the volume of the archived POSCAR"


def _poscar_difference(ours: str, theirs_path: Path) -> dict[str, Any]:
    import io

    from ase.io import read

    mine = read(io.StringIO(ours), format="vasp")
    theirs = read(str(theirs_path), format="vasp")
    out: dict[str, Any] = {
        "element_order_equal": ours.splitlines()[5].split()
        == theirs_path.read_text().splitlines()[5].split(),
        "element_counts_equal": ours.splitlines()[6].split()
        == theirs_path.read_text().splitlines()[6].split(),
    }
    if len(mine) == len(theirs) and mine.get_chemical_symbols() == theirs.get_chemical_symbols():
        delta = mine.get_scaled_positions(wrap=False) - theirs.get_scaled_positions(wrap=False)
        delta -= np.round(delta)
        out["max_fractional_difference"] = float(np.abs(delta).max())
        a, b = mine.cell.cellpar(), theirs.cell.cellpar()
        out["max_relative_cell_length_difference"] = float(np.abs(a[:3] / b[:3] - 1.0).max())
        out["max_cell_angle_difference_degree"] = float(np.abs(a[3:] - b[3:]).max())
        out["same_cartesian_orientation"] = bool(
            np.abs(mine.cell.array - theirs.cell.array).max()
            <= POSITION_TOLERANCE * np.abs(theirs.cell.array).max()
        )
    return out


def regenerate_inputs(source: Path) -> dict[str, Any]:
    """Write the inputs of every archived run again with the preset and compare them with the archive."""
    from ase.io import read

    from mofsift.dft import inputs, magnetism
    from mofsift.dft.config import DftIncarConfig, DftKpointsConfig
    from mofsift.dft.presets import get_preset

    preset = get_preset("mofal_v2")
    user, kcfg = DftIncarConfig(), DftKpointsConfig()
    cases = []
    for group in (*ITERATIONS, POOL):
        if not (source / "runs" / group).is_dir():
            continue
        for folder in sorted(p for p in (source / "runs" / group).iterdir() if p.is_dir()):
            suffix = folder.name.split("__")[-1] if folder.name.split("__")[-1].startswith("afm") else None
            parent = folder.name[: -len(suffix) - 2] if suffix else folder.name
            stages = (
                [("relax", "fm"), ("static", "fm"), ("static_bs", "afmbs")]
                if suffix is None
                else [("static", suffix)]
            )
            for stage, label in stages:
                if (folder / stage / "INCAR").is_file():
                    cases.append((group, folder, parent, stage, label))
    report: dict[str, Any] = {
        "files": {},
        "differences": [],
        "start_structures": Counter(),
        "not_compared": [],
    }
    counts = {k: {"compared": 0, "identical": 0} for k in ("INCAR", "KPOINTS", "MAGMOM", "POSCAR")}
    patterns: Counter[str] = Counter()
    rotated: list[str] = []
    for group, folder, parent, stage, label in cases:
        run = f"{group}/{folder.name}/{stage}"
        poscar_path = folder / "relax" / "POSCAR"
        geometry_path = folder / stage / "POSCAR"
        try:
            relax_poscar = read(str(poscar_path), format="vasp") if poscar_path.is_file() else None
        except Exception:  # an archived POSCAR that ASE cannot read is reported, not guessed
            relax_poscar = None
        if relax_poscar is None and not geometry_path.is_file():
            report["not_compared"].append(f"{run}: no POSCAR in the archive to take the cell from")
            continue
        # The study wrote the inputs of every stage from the start structure of the relaxation
        # (scripts/07_prepare_vasp.py), so the cell of the start decides the mesh of the static
        # stages as well. The relaxation is written again from the archived source structure (CIF
        # or CHGNet structure), which also tests the ordering of the atoms; the other stages from
        # the archived relax/POSCAR, or from the POSCAR of the stage where a sibling folder has no
        # relaxation of its own.
        if stage == "relax":
            start, kind = _start_structure(source, parent, relax_poscar)
            if start is None:
                report["not_compared"].append(f"{run}: {kind}")
                continue
            atoms = inputs.sorted_structure(start)
            report["start_structures"][kind] += 1
        else:
            used = poscar_path if relax_poscar is not None else geometry_path
            atoms = inputs.sorted_structure(read(str(used), format="vasp"))
        symbols = atoms.get_chemical_symbols()
        base = magnetism.site_moments(symbols, magnetism.element_moments(preset), preset)
        if label == "fm":
            conf = magnetism.ferro(base)
        elif label == "afm":
            conf = magnetism.alternating(base)
        else:  # afm2 and afmbs: the broken-symmetry rule
            conf = magnetism.pairs(atoms, base, preset)
        counts["MAGMOM"]["compared"] += 1
        rule_applies = conf is not None
        if conf is None:
            report["differences"].append(
                {
                    "run": run,
                    "file": "MAGMOM",
                    "difference": f"the rule of {label} does not apply to this structure",
                }
            )
            conf = magnetism.Configuration(label, "pairs", tuple(base), "stand-in", isym_zero=True)
        wanted_stage = "relax" if stage == "relax" else "static"
        mesh = inputs.kpoint_mesh(atoms, wanted_stage, kcfg, preset)
        incar = inputs.build_incar(
            system="x",
            stage=wanted_stage,
            symbols=symbols,
            magmom=magnetism.magmom_text(conf.moments),
            isym_zero=conf.isym_zero,
            n_kpoints=mesh.n_points,
            preset=preset,
            user=user,
        )
        theirs = inputs.parse_incar((folder / stage / "INCAR").read_text())
        mine = dict(incar.tags)
        differing = {}
        for tag in sorted((set(mine) | set(theirs)) - {"SYSTEM", "MAGMOM"}):
            if mine.get(tag) != theirs.get(tag):
                differing[tag] = {"mofsift": mine.get(tag), "archive": theirs.get(tag)}
        counts["INCAR"]["compared"] += 1
        if differing:
            pattern = "; ".join(
                f"{t}: {v['archive']} in the archive, {v['mofsift']} from the preset"
                for t, v in differing.items()
            )
            patterns[pattern] += 1
            report["differences"].append({"run": run, "file": "INCAR", "difference": differing})
        else:
            counts["INCAR"]["identical"] += 1
        try:
            same = magnetism.parse_magmom(theirs.get("MAGMOM", "")) == [float(m) for m in conf.moments]
        except ValueError:
            same = False
        if not rule_applies:
            pass
        elif same:
            counts["MAGMOM"]["identical"] += 1
        else:
            report["differences"].append(
                {
                    "run": run,
                    "file": "MAGMOM",
                    "difference": {
                        "mofsift": magnetism.magmom_text(conf.moments),
                        "archive": theirs.get("MAGMOM"),
                    },
                }
            )
        counts["KPOINTS"]["compared"] += 1
        archived_kpoints = (folder / stage / "KPOINTS").read_text()
        if inputs.kpoints_text(mesh.grid) == archived_kpoints:
            counts["KPOINTS"]["identical"] += 1
        else:
            report["differences"].append(
                {
                    "run": run,
                    "file": "KPOINTS",
                    "difference": {
                        "mofsift": " ".join(map(str, mesh.grid)),
                        "archive": archived_kpoints.splitlines()[3].strip(),
                    },
                }
            )
        if stage == "relax":
            counts["POSCAR"]["compared"] += 1
            diff = _poscar_difference(inputs.poscar_text(atoms), poscar_path)
            ok = (
                diff["element_order_equal"]
                and diff["element_counts_equal"]
                and diff.get("max_fractional_difference", 1.0) <= POSITION_TOLERANCE
                and diff.get("max_relative_cell_length_difference", 1.0) <= POSITION_TOLERANCE
                and diff.get("max_cell_angle_difference_degree", 1.0) <= POSITION_TOLERANCE
            )
            if ok:
                counts["POSCAR"]["identical"] += 1
                if not diff["same_cartesian_orientation"]:
                    rotated.append(run)
            else:
                report["differences"].append({"run": run, "file": "POSCAR", "difference": diff})
    report["files"] = counts
    report["poscar_same_cell_other_orientation"] = {
        "runs": rotated,
        "what": "cell lengths, cell angles and fractional coordinates agree; the lattice vectors are rotated "
        "as a whole in Cartesian space, because mofsift reads a CIF with ASE (a along x) and the study read "
        "it with pymatgen (c along z). The lattice lines of the POSCAR differ, the crystal does not.",
    }
    report["incar_difference_patterns"] = [{"pattern": p, "runs": n} for p, n in patterns.most_common()]
    report["start_structures"] = dict(report["start_structures"])
    report["runs_compared"] = len(cases) - len(report["not_compared"])
    return report


# ----------------------------------------------------------------------------- main
def run(source: Path) -> dict[str, Any]:
    from mofsift import __version__
    from mofsift.config import QCConfig
    from mofsift.dft import rules
    from mofsift.dft.config import DftAcceptanceConfig
    from mofsift.dft.parse import qc_structure_check, summarise_run

    acceptance = DftAcceptanceConfig()
    data = discover(source)
    check = qc_structure_check(QCConfig())
    results = [summarise_run(spec, acceptance, check) for spec in data["specs"]]
    cmp = Comparison()
    compare_runs(results, data["expected"], cmp)
    labels_raw = compare_labels(results, data, acceptance, "files of the repository only")
    fragile = sorted(
        {
            r.spec.record_id
            for r in results
            if r.decision.fragile is True and r.row.get("dft_gap") is not None and r.spec.role == "reference"
        }
    )
    kinds = {
        "state(s) with a fractional occupation": "fractional occupations",
        "eV, below": "gap below the margin",
        "the gap is": "gap depends on the occupation rule",
        "relaxation without ionic convergence": "relaxation without ionic convergence",
        "accepted through the static forces": "relaxation SCF accepted through the static forces",
        "spin state not uniform": "spin state not uniform",
    }
    fragile_reasons: Counter[str] = Counter()
    for r in results:
        if r.row.get("dft_gap") is None or r.spec.role != "reference":
            continue
        for kind in {
            kind for reason in r.decision.fragile_reasons for key, kind in kinds.items() if key in reason
        }:
            fragile_reasons[kind] += 1
    given = supplement(results, data["expected"], acceptance)
    labels_supplemented = compare_labels(
        results,
        data,
        acceptance,
        "with ionic convergence, forces, ligand moments and missing gaps taken from the archived table",
    )
    labels_supplemented["values_taken_from_the_table"] = given
    pool = pd.read_csv(source / "data/dft/pool_completion_results.csv")
    rows_in_tables = len(data["table"]) + len(pool)
    return {
        "schema_version": SCHEMA_VERSION,
        "mofsift_version": __version__,
        "source": {"repository": "MOF_3D_Generator", "commit": git_commit(source)},
        "rule_set": {
            "name": rules.RULE_SET,
            "version": rules.RULE_SET_VERSION,
            "thresholds": acceptance.model_dump(),
        },
        "tolerances": {
            "energy": "one unit of the eighth significant digit of the archived value (the print of OSZICAR)",
            "gap_eV": GAP_TOLERANCE,
            "band_edge_eV": 0.5e-4,
            "total_magnetization_muB": MAGNETIZATION_TOLERANCE,
            "volume_change_percent_and_angle_degree": CELL_TOLERANCE,
        },
        "files_read": read_all(data["stage_folders"], source),
        "runs": {
            "rows_in_the_archived_tables": rows_in_tables,
            "rows_with_files_in_the_repository": len(results),
            "primary": sum(1 for r in results if r.spec.role == "reference"),
            "siblings": sum(1 for r in results if r.spec.role != "reference"),
            "status": dict(Counter(r.row["dft_status"] for r in results)),
        },
        "quantities": cmp.summary(),
        "disagreements": cmp.disagreements,
        "not_checkable": {q: sorted(v) for q, v in sorted(cmp.not_checkable.items())},
        "labels_from_files": labels_raw,
        "labels_with_outcar_quantities_from_the_table": labels_supplemented,
        "fragile": {
            "primary_runs_with_a_gap_flagged": fragile,
            "reasons": dict(sorted(fragile_reasons.items())),
            "not_checkable": "uniformity of the metal moments (needs OUTCAR)",
        },
        "not_checked": {
            "pool_completion": {
                "frameworks": int((~pool.name.str.contains("__afm")).sum()),
                "rows": len(pool),
                "why": "the repository holds the input files of these runs only; their outputs are in the "
                "Zenodo record",
            },
            "outcar_and_vasprun": "no OUTCAR and no vasprun.xml is in the repository: the readers of these "
            "files, and "
            "everything read from them (ionic convergence, forces, moments per atom, wall time), are tested "
            "on "
            "synthetic fragments only",
            "static_bs_gaps": "EIGENVAL was not collected for the broken-symmetry static runs: their gaps, "
            "and the "
            "labels that take their gap from such a run, cannot be read from the repository",
        },
        "inputs_written_again": regenerate_inputs(source),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True, type=Path, help="checkout of MOF_3D_Generator (read only)")
    parser.add_argument("--out", required=True, type=Path, help="folder for the result file")
    args = parser.parse_args(argv)
    if not (args.source / "data/dft/dft_results.csv").is_file():
        print(f"{args.source} is not a checkout of MOF_3D_Generator", file=sys.stderr)
        return 2
    result = run(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / RESULT_NAME
    path.write_text(json.dumps(result, indent=2, sort_keys=True, default=_plain) + "\n", encoding="utf-8")
    q = result["quantities"]
    print(
        f"runs with files: {result['runs']['rows_with_files_in_the_repository']} of "
        f"{result['runs']['rows_in_the_archived_tables']} table rows"
    )
    for name, c in q.items():
        print(f"  {name}: {c['agree']} of {c['compared']} agree")
    for key in ("labels_from_files", "labels_with_outcar_quantities_from_the_table"):
        d = result[key]
        print(
            f"  {d['mode']}: decision {d['decision']}; class {d['exclusion_class']}; "
            f"label run {d['label_run']}"
        )
    print(f"  disagreements: {len(result['disagreements'])} value(s)")
    print(f"  inputs written again: {result['inputs_written_again']['files']}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
