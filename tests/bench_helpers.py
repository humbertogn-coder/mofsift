"""What the tests of ``benchmarks/mof45`` share: the scripts as modules, and a synthetic reference tree.

The benchmark scripts are not part of the package; they are loaded from their folder.

``write_reference`` writes a folder with the layout of the reference repository
(MOF_3D_Generator) and **synthetic** content: six invented frameworks, four invented spin runs and
invented numbers. Nothing in it is a result of the study. It is small enough to reason about by
hand, and it holds one case of every relation the import has to handle:

==========================  ===============  ========  ==========================================
framework                   part             label     what it exercises
==========================  ===============  ========  ==========================================
``pcu__Zn-N1__short-H``     iteration 0      3.0 eV    DFT from the CIF; no CHGNet archive
``pcu__Mn-N2__short-H``     iteration 0      none      structural failure; table values missing
``cds__Cu-N3__short-H``     iteration 1      0.7 eV    label from the run ``__afm2``; a first attempt
``cds__Fe-N4__short-H``     iteration 2      none      static SCF not converged; atoms not grouped
``cds__Co-N5__short-H``     pool completion  0.1 eV    two solutions, the first one accepted
``cds__Fe-N4__long-H``      pool completion  none      relaxation not finished in the wall time
==========================  ===============  ========  ==========================================
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "mof45"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import chgnet_validation  # noqa: E402
import import_mof45  # noqa: E402
import mof45_stats  # noqa: E402
import prepare_xtb_benchmark  # noqa: E402
import xtb_benchmark  # noqa: E402

__all__ = [
    "BENCH",
    "REFERENCE_ENV",
    "ROOT",
    "SYNTHETIC_EXPECTED",
    "chgnet_validation",
    "edit_csv",
    "git",
    "import_mof45",
    "make_git_checkout",
    "mof45_stats",
    "prepare_xtb_benchmark",
    "reference_checkout",
    "write_reference",
    "xtb_benchmark",
]

REFERENCE_ENV = "MOFSIFT_REFERENCE_REPO"

A, B = "pcu__Zn-N1__short-H", "pcu__Mn-N2__short-H"
C, D = "cds__Cu-N3__short-H", "cds__Fe-N4__short-H"
E, F = "cds__Co-N5__short-H", "cds__Fe-N4__long-H"

SYNTHETIC_EXPECTED: dict[str, Any] = {
    "primary_frameworks": 6,
    "accepted_labels": 3,
    "primary_without_label": 3,
    "spin_sensitivity_runs": 4,
    "labels_from_sibling_run": 1,
    "split_sizes": {"iteration_0": 2, "iteration_1": 1, "iteration_2": 1, "pool_completion": 2},
    "failure_classes": {"structural": 1, "electronic": 1, "walltime_or_budget": 1, "other": 0},
    "dft_started_from": {"as_assembled": 2, "prerelaxed": 4, "undetermined": 0},
}
"""The counts of the synthetic tree; the counts of the real benchmark are ``import_mof45.EXPECTED``."""

_LICENCE = """MIT License

Copyright (c) 2026 Synthetic Test Data

Data files produced in this work (data/catalogue, data/al, data/dft, results)
are released under the Creative Commons Attribution 4.0 International licence
(CC-BY-4.0).
"""
_CITATION = """cff-version: 1.2.0
message: "Synthetic test data; do not cite."
title: "Synthetic reference tree of the mofsift tests"
authors:
  - family-names: Tester
    given-names: A.
"""
_PRERELAX_SCRIPT = """# stand-in for the pre-relaxation script: only the settings a test reads
ap.add_argument("--fmax", type=float, default=0.05, help="eV/A")
ap.add_argument("--steps", type=int, default=1500)
opt = StructOptimizer(model=model, optimizer_class="FIRE", use_device="cpu")
res = opt.relax(s0, fmax=args.fmax, steps=args.steps, relax_cell=True, verbose=False)
"""

_RESULT_COLUMNS = [
    "name",
    "iteration",
    "relax_converged_ionic",
    "relax_converged_electronic",
    "relax_ionic_steps",
    "relax_stopped",
    "relax_fmax_final",
    "gap_eV",
    "vbm_eV",
    "cbm_eV",
    "is_direct",
    "energy_eV",
    "static_converged_electronic",
    "total_magnetization",
    "static_fmax",
    "final_qc_passed",
    "final_qc_reasons",
    "mag_sum_abs_metal",
    "vol_change_pct",
    "max_angle_change_deg",
    "label_ok",
    "label_reasons",
    "topology",
    "metal",
    "node_id",
    "node_family",
    "linker_label",
    "substituent",
    "n_rings",
    "spin_solutions_dE_eV",
    "gap_fm_start_eV",
    "spin_solutions_gap_range_eV",
    "spin_solution",
    "relax_scf_checked_by_static",
    "spin_solutions_unconverged",
]
_SPIN_RUN = "spin-state sensitivity run (not a training label)"
_DESIGN = {
    A: ("pcu", "Zn", "N1", "Zn4O(CO2)6", "short-H", "False"),
    B: ("pcu", "Mn", "N2", "M3(CO2)6", "short-H", "True"),
    C: ("cds", "Cu", "N3", "M2(CO2)4-paddlewheel", "short-H", "True"),
    D: ("cds", "Fe", "N4", "M2(CO2)4-paddlewheel", "short-H", "True"),
    E: ("cds", "Co", "N5", "M2(CO2)4-paddlewheel", "short-H", "True"),
    F: ("cds", "Fe", "N4", "M2(CO2)4-paddlewheel", "long-H", "True"),
}


# ---------------------------------------------------------------- structures
def toy_framework(metal: str, a: float = 4.0, *, grouped: bool = True):
    """A three-dimensional net of one metal and three bridging oxygens (the ReO3 arrangement).

    Every metal has six oxygen neighbours at ``a / 2`` and every oxygen two metals; it passes the
    structural checks of mofsift. ``grouped=False`` puts an oxygen before the metal, as a CIF does
    when its atoms are not ordered by element.
    """
    from ase import Atoms

    half = a / 2
    atoms = Atoms(
        [metal, "O", "O", "O"],
        positions=[(0, 0, 0), (half, 0, 0), (0, half, 0), (0, 0, half)],
        cell=[a, a, a],
        pbc=True,
    )
    return atoms if grouped else atoms[[1, 0, 2, 3]]


def scaled(atoms, volume_factor: float):
    """The same structure with the cell volume multiplied by ``volume_factor``."""
    out = atoms.copy()
    out.set_cell(out.cell.array * volume_factor ** (1 / 3), scale_atoms=True)
    return out


def sheared(atoms, gamma: float):
    """The same structure with the cell angle gamma set to ``gamma`` degrees."""
    out = atoms.copy()
    lengths = out.cell.cellpar()[:3]
    out.set_cell([*lengths, 90.0, 90.0, gamma], scale_atoms=True)
    return out


def grouped_by_element(atoms):
    """Atoms reordered the way the POSCAR files of the reference are: by element, order kept inside."""
    symbols = atoms.get_chemical_symbols()
    first = list(dict.fromkeys(sorted(symbols, key=lambda s: (s == "O", s))))
    order = np.argsort([first.index(s) for s in symbols], kind="stable")
    return atoms[order]


def _write_structure(path: Path, atoms, kind: str) -> None:
    from ase.io import write

    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "cif":
        write(str(path), atoms, format="cif")
    else:
        write(str(path), atoms, format="vasp", direct=True)


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n", restval="")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")


def edit_csv(path: Path, change) -> None:
    """Rewrite a CSV file of the synthetic tree: ``change(rows)`` returns the new list of rows."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns, rows = list(reader.fieldnames or []), list(reader)
    _write_csv(path, columns, change(rows))


# ------------------------------------------------------------------- tables
def _result(name: str, iteration: int, **values: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"name": name, "iteration": iteration}
    if name in _DESIGN:
        topology, metal, node, family, linker, _ = _DESIGN[name]
        row.update(
            topology=topology,
            metal=metal,
            node_id=node,
            node_family=family,
            linker_label=linker,
            substituent="H",
            n_rings=1,
        )
    else:  # a spin run: never a label, and without catalogue metadata
        row.update(label_ok=False, label_reasons=_SPIN_RUN)
    row.update(values)
    return row


def _accepted(gap: float, energy: float, **values: Any) -> dict[str, Any]:
    return {
        "label_ok": True,
        "gap_eV": gap,
        "vbm_eV": -3.0,
        "cbm_eV": round(-3.0 + gap, 6),
        "is_direct": False,
        "energy_eV": energy,
        "relax_converged_ionic": True,
        "relax_converged_electronic": True,
        "relax_ionic_steps": 12,
        "relax_stopped": False,
        "relax_fmax_final": 0.04,
        "static_converged_electronic": True,
        "static_fmax": 0.05,
        "final_qc_passed": True,
        "total_magnetization": 0.0,
        "mag_sum_abs_metal": 0.0,
        **values,
    }


def write_reference(root: Path) -> Path:
    """Write the synthetic reference tree into ``root`` (see the module docstring) and return it."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "LICENSE").write_text(_LICENCE, encoding="utf-8", newline="\n")
    (root / "CITATION.cff").write_text(_CITATION, encoding="utf-8", newline="\n")
    (root / "README.md").write_text(
        "# Synthetic reference tree\n\nInvented values for tests.\n", encoding="utf-8", newline="\n"
    )
    (root / "scripts").mkdir(exist_ok=True)
    (root / "scripts" / "09_prerelax_chgnet.py").write_text(_PRERELAX_SCRIPT, encoding="utf-8", newline="\n")
    (root / "requirements-prerelax.txt").write_text("chgnet==0.4.2\n", encoding="utf-8", newline="\n")

    # --- structures: the CIF, the CHGNet archive, the DFT input and the last DFT geometry
    built = {name: toy_framework(_DESIGN[name][1], grouped=name != D) for name in _DESIGN}
    for name, atoms in built.items():
        _write_structure(root / "data/catalogue/cifs" / f"{name}.cif", atoms, "cif")
    broken = grouped_by_element(scaled(built[B], 1.01))
    broken.positions[1, 0] -= 0.5  # one oxygen leaves one of its two metals: a bond is lost, nothing else
    relaxed = {
        B: broken,
        C: grouped_by_element(scaled(built[C], 1.03)),
        D: grouped_by_element(scaled(built[D], 0.98)),
        E: grouped_by_element(scaled(built[E], 1.25)),
        F: grouped_by_element(sheared(built[F], 78.0)),
    }
    for name, atoms in relaxed.items():
        _write_structure(root / "data/prerelaxed" / f"{name}.vasp", atoms, "vasp")
    runs = {A: "iter0", B: "iter0", C: "iter1", D: "iter2", E: "pool_completion", F: "pool_completion"}
    final = {
        A: scaled(built[A], 0.95),
        B: sheared(scaled(built[B], 0.60), 70.0),
        C: scaled(built[C], 1.02),
        D: scaled(built[D], 1.005),
    }
    for name, folder in runs.items():
        relax = root / "runs" / folder / name / "relax"
        relax.mkdir(parents=True, exist_ok=True)
        if name in (A, B):  # DFT started from the CIF
            _write_structure(relax / "POSCAR", grouped_by_element(built[name]), "vasp")
        else:  # DFT started from the CHGNet structure: the same bytes
            shutil.copyfile(root / "data/prerelaxed" / f"{name}.vasp", relax / "POSCAR")
        if name in final:
            _write_structure(relax / "CONTCAR", grouped_by_element(final[name]), "vasp")
    first = root / "runs/iter1" / C / "attempt1/relax"
    _write_structure(first / "POSCAR", grouped_by_element(built[C]), "vasp")
    _write_structure(first / "CONTCAR", grouped_by_element(scaled(built[C], 0.99)), "vasp")

    # --- DFT tables
    unconverged = {"relax_converged_ionic": False, "relax_stopped": False}
    results = [
        _result(A, 0, **_accepted(3.0, -50.0, vol_change_pct=-5.0, max_angle_change_deg=0.0)),
        _result(
            B,
            0,
            label_ok=False,
            label_reasons=(
                "excluded: framework collapse in DFT relaxation (volume -40 %, cell angle change 20 deg);"
                "relax unreadable: IndexError;static unreadable: FileNotFoundError"
            ),
        ),
        _result(
            C,
            1,
            **_accepted(
                0.7,
                -100.5,
                vol_change_pct=2.0,
                max_angle_change_deg=0.0,
                spin_solution="afm2-start",
                spin_solutions_dE_eV=-0.5,
                gap_fm_start_eV=0.2,
                spin_solutions_gap_range_eV="0.200-0.700",
                mag_sum_abs_metal=2.1,
            ),
        ),
        _result(C + "__afm", 1, gap_eV=0.3, energy_eV=-100.1, static_converged_electronic=True),
        _result(C + "__afm2", 1, gap_eV=0.7, energy_eV=-100.5, static_converged_electronic=True),
        _result(
            D,
            2,
            label_ok=False,
            label_reasons="static SCF not converged",
            gap_eV=0.02,
            energy_eV=-150.0,
            static_converged_electronic=False,
            relax_converged_ionic=True,
            relax_converged_electronic=True,
            vol_change_pct=0.5,
            max_angle_change_deg=0.0,
            spin_solution="undetermined",
        ),
        _result(D + "__afmbs", 2, gap_eV=0.6, energy_eV=-149.0, static_converged_electronic=True),
    ]
    pool = [
        _result(
            E,
            3,
            **_accepted(
                0.1,
                -200.0,
                spin_solution="fm-start",
                spin_solutions_dE_eV=0.0,
                gap_fm_start_eV=0.1,
                spin_solutions_gap_range_eV="0.100-0.400",
                mag_sum_abs_metal=3.9,
                total_magnetization=4.0,
            ),
        ),
        _result(
            F,
            3,
            label_ok=False,
            label_reasons="relaxation not converged;static unreadable: FileNotFoundError",
            **unconverged,
        ),
        _result(E + "__afmbs", 3, gap_eV=0.4, energy_eV=-199.0, static_converged_electronic=True),
    ]
    _write_csv(root / "data/dft/dft_results.csv", _RESULT_COLUMNS, results)
    pool_columns = [c for c in _RESULT_COLUMNS if c != "relax_scf_checked_by_static"]
    _write_csv(root / "data/dft/pool_completion_results.csv", pool_columns, pool)

    spin_columns = [
        "name",
        "start",
        "energy_eV",
        "gap_eV",
        "mag_sum_abs_metal",
        "total_magnetization",
        "scf_converged",
    ]

    def solution(name: str, start: str, energy: float, gap: float, converged: bool = True) -> dict[str, Any]:
        return {"name": name, "start": start, "energy_eV": energy, "gap_eV": gap, "scf_converged": converged}

    _write_csv(
        root / "data/dft/spin_solutions.csv",
        spin_columns,
        [
            solution(C, "fm-start", -100.0, 0.2),
            solution(C, "afm-start", -100.1, 0.3),
            solution(C, "afm2-start", -100.5, 0.7),
            solution(D, "fm-start", -150.0, 0.02, converged=False),
            solution(D, "afmbs-start", -149.0, 0.6),
        ],
    )
    _write_csv(
        root / "data/dft/pool_completion_spin_solutions.csv",
        spin_columns,
        [solution(E, "fm-start", -200.0, 0.1), solution(E, "afmbs-start", -199.0, 0.4)],
    )

    log_columns = [
        "iteration",
        "job_id",
        "structure",
        "cluster",
        "cores",
        "start",
        "wall_h",
        "core_h",
        "state",
        "stages",
    ]

    def job(iteration: int, number: int, structure: str, wall: float, core: float, state: str) -> dict:
        return {
            "iteration": iteration,
            "job_id": number,
            "structure": structure,
            "cluster": "Grace",
            "cores": 48,
            "wall_h": wall,
            "core_h": core,
            "state": state,
        }

    _write_csv(
        root / "data/dft/compute_log.csv",
        log_columns,
        [
            job(0, 1, A, 2.08, 100.0, "COMPLETED"),
            job(0, 2, B, 24.0, 1152.0, "TIMEOUT"),
            job(1, 3, C, 12.0, 576.0, "TIMEOUT"),
            job(1, 4, C, 0.5, 24.0, "COMPLETED"),
            job(1, 5, C + "__afm2", 0.23, 11.0, "COMPLETED"),
            job(2, 6, D, 14.58, 700.0, "COMPLETED"),
        ],
    )
    _write_csv(
        root / "data/dft/pool_completion_compute_log.csv",
        log_columns,
        [job(3, 7, E, 6.26, 300.5, "COMPLETED"), job(3, 8, F, 12.0, 576.1, "TIMEOUT")],
    )

    # --- catalogue, batches, outcome categories, CHGNet log
    catalogue_columns = [
        "name",
        "node_family",
        "topology",
        "node_id",
        "metal",
        "metal_ox_state",
        "open_shell",
        "linker_label",
        "edge_id",
        "linker_family",
        "n_rings",
        "substituent",
        "formula",
        "n_atoms",
    ]
    catalogue = []
    for name, (topology, metal, node, family, linker, open_shell) in _DESIGN.items():
        catalogue.append(
            {
                "name": name,
                "node_family": family,
                "topology": topology,
                "node_id": node,
                "metal": metal,
                "metal_ox_state": 2,
                "open_shell": open_shell,
                "linker_label": linker,
                "edge_id": "E1" if linker == "short-H" else "E2",
                "linker_family": "BDC",
                "n_rings": 1,
                "substituent": "H",
                "formula": f"{metal}O3",
                "n_atoms": 4,
            }
        )
    _write_csv(root / "data/catalogue/passed.csv", catalogue_columns, catalogue)
    for folder, names in (("iter0", [A, B]), ("iter1", [C]), ("iter2", [D])):
        rows = [{"name": n, "selection_rank": i} for i, n in enumerate(names, start=1)]
        _write_csv(root / "data/al" / folder / "selected_batch.csv", ["name", "selection_rank"], rows)
    _write_csv(root / "data/al/pool_completion/selected_batch.csv", ["name"], [{"name": E}, {"name": F}])
    ranking = [{"name": n, "acquisition_score": i} for i, n in enumerate((D, E, F))]
    _write_csv(root / "data/al/iter2/acquisition_ranking.csv", ["name", "acquisition_score"], ranking)
    _write_csv(
        root / "results/final/table_excluded.csv",
        ["name", "outcome", "core_h", "label_reasons"],
        [
            {"name": B, "outcome": "collapse/shear", "core_h": 1152.0},
            {"name": D, "outcome": "SCF not converged (static)", "core_h": 700.0},
            {"name": F, "outcome": "relaxation unfinished", "core_h": 576.1},
        ],
    )
    log = []
    for name, atoms in relaxed.items():
        before, after = float(built[name].cell.volume), float(atoms.cell.volume)
        log.append(
            {
                "name": name,
                "n_atoms": 4,
                "source": f"data/catalogue/cifs/{name}.cif",
                "fmax_initial": 5.0,
                "fmax_final": 0.04,
                "steps": 100,
                "converged": True,
                "vol_initial": round(before, 1),
                "vol_final": round(after, 1),
                "vol_change_pct": round(100 * (after / before - 1), 2),
                "seconds": 10.0,
            }
        )
    _write_csv(root / "data/prerelaxed/prerelax_log.csv", list(log[0]), log)
    return root


# ---------------------------------------------------------------------- git
def git(folder: Path, *args: str) -> str:
    """Output of a git command in ``folder`` (never writes to the index on its own account)."""
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    # line ends stay as written, whatever the git settings of the machine (Windows: autocrlf)
    command = ["git", "-c", "core.autocrlf=false", "-C", str(folder), *args]
    done = subprocess.run(command, check=True, capture_output=True, env=env)
    return done.stdout.decode()


def make_git_checkout(root: Path) -> str:
    """Turn a folder into a git checkout with one commit; returns the commit."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    git(root, "init", "-q")
    git(root, "add", "-A")
    identity = ("-c", "user.name=Tester", "-c", "user.email=tester@example.org")
    git(root, *identity, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "synthetic reference tree")
    return git(root, "rev-parse", "HEAD").strip()


def reference_checkout() -> Path:
    """The real reference repository, for the tests marked ``reference``; skips when it is not given."""
    folder = os.environ.get(REFERENCE_ENV)
    if not folder:
        pytest.skip(f"set {REFERENCE_ENV} to a checkout of MOF_3D_Generator to run this test")
    path = Path(folder)
    if not (path / "data" / "dft" / "dft_results.csv").is_file():
        pytest.skip(f"{REFERENCE_ENV}={folder} is not a checkout of MOF_3D_Generator")
    return path
