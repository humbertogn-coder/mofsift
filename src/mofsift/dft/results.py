"""The result tables of the DFT interface and their column dictionary.

Two tables, in ``<workdir>/<dft.out_dir>`` (default ``work/dft``), both CSV with LF line ends
and an empty cell for a value that is missing:

``results.csv``
    One row per run, keyed by ``id`` (the record) and ``run`` (the run label).
``labels.csv``
    One row per record: whether the framework has an accepted gap, and from which run.

These columns are not columns of the pipeline tables: they are not registered with
:mod:`mofsift.io.tables`, are not part of a bundle and are not listed in ``docs/columns.md``.
Their dictionary is :data:`RESULT_COLUMNS` and :data:`LABEL_COLUMNS`, shown in ``docs/dft.md``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from mofsift.columns import ColumnInfo
from mofsift.io.tables import read_csv_exact

RESULTS_NAME = "results.csv"
LABELS_NAME = "labels.csv"
KEY = ("id", "run")

_EV, _MUB, _F, _A3 = "eV", "Bohr magneton", "eV/angstrom", "angstrom^3"


def _c(dtype: str, text: str, unit: str | None = None) -> tuple[str, ColumnInfo]:
    return dtype, ColumnInfo("dft", text, unit)


_RESULTS: dict[str, tuple[str, ColumnInfo]] = {
    "id": _c("string", "Record ID of the structure (the key of the pipeline tables)."),
    "run": _c("string", "Run label: fm (reference start), afm, afmbs, flip_..., or a label of the config."),
    "dft_run_dir": _c("string", "Folder of the run, relative to the DFT folder."),
    "dft_role": _c(
        "string", "reference (the first configuration) or sibling (another start of the same framework)."
    ),
    "dft_preset": _c("string", "Preset that wrote the inputs, as recorded in the run folder."),
    "dft_stages": _c("string", "Stages of the run, joined by + (relax+static)."),
    "dft_source_structure": _c("string", "Structure the run started from: generated or relaxed."),
    "dft_configuration": _c(
        "string", "Kind of the initial moments: ferro, alternating, pairs, enumerate or explicit."
    ),
    "dft_initial_magmom": _c("string", "MAGMOM as written (initial moments in POSCAR order).", _MUB),
    "dft_status": _c(
        "string",
        "ok = every file the run should have was read; skipped = not run yet; failed = a file is missing or "
        "cut short.",
    ),
    "dft_reason": _c("string", "Why dft_status is not ok: one entry per file, separated by ; ."),
    "dft_failure_category": _c(
        "string",
        "For a run that is not accepted: the category, in the vocabulary of the describe stage where it "
        "applies.",
    ),
    # relaxation
    "dft_relax_ionic_steps": _c(
        "Int64", "Finished ionic steps in the OSZICAR of the relaxation (its last round)."
    ),
    "dft_relax_steps_source": _c(
        "string", "File the steps of the relaxation were read from: OSZICAR, or vasprun.xml without one."
    ),
    "dft_relax_energy": _c("Float64", "E0 of the last ionic step of the relaxation, per cell.", _EV),
    "dft_relax_scf_steps": _c("Int64", "Electronic steps of the last ionic step of the relaxation."),
    "dft_relax_nelm": _c("Int64", "NELM of the relaxation (from its INCAR)."),
    "dft_relax_steps_at_nelm": _c(
        "Int64", "Ionic steps of the relaxation whose SCF cycle used all NELM steps."
    ),
    "dft_relax_converged_electronic": _c(
        "boolean", "The last SCF cycle of the relaxation used fewer than NELM steps."
    ),
    "dft_relax_converged_ionic": _c(
        "boolean", "The relaxation reached ionic convergence; empty when no file says."
    ),
    "dft_relax_converged_ionic_source": _c(
        "string",
        "outcar (VASP wrote 'reached required accuracy'), marker (RELAX_DONE of the job script) or nsw (all "
        "NSW steps were used).",
    ),
    "dft_relax_stopped": _c("boolean", "RELAX_DONE starts with 'stopped': the relaxation was ended by hand."),
    "dft_relax_fmax": _c(
        "Float64", "Largest force on an atom in the last ionic step of the relaxation (OUTCAR).", _F
    ),
    "dft_relax_magnetization": _c(
        "Float64", "Total magnetisation at the end of the relaxation (OSZICAR).", _MUB
    ),
    # geometry
    "dft_volume_initial": _c("Float64", "Cell volume of the first POSCAR of the run.", _A3),
    "dft_volume_final": _c("Float64", "Cell volume of the final structure (CONTCAR of the relaxation).", _A3),
    "dft_volume_change": _c(
        "Float64", "Change of the cell volume, final against the first POSCAR.", "percent"
    ),
    "dft_max_angle_change": _c(
        "Float64", "Largest change of a cell angle, final against the first POSCAR.", "degree"
    ),
    "dft_volume_change_generated": _c(
        "Float64", "Change of the cell volume, final against the structure as assembled.", "percent"
    ),
    "dft_max_angle_change_generated": _c(
        "Float64", "Largest change of a cell angle, final against the structure as assembled.", "degree"
    ),
    "dft_structure_check_passed": _c(
        "boolean", "The final structure passes the structural checks of the qc section."
    ),
    "dft_structure_check_reasons": _c("string", "Why it does not, separated by ; ."),
    # final electronic structure (static stage, or the only stage)
    "dft_energy_source": _c(
        "string", "File the energies and SCF counts of the final stage come from: OSZICAR, or vasprun.xml."
    ),
    "dft_energy": _c(
        "Float64", "E0 (energy extrapolated to zero smearing) of the final stage, per cell.", _EV
    ),
    "dft_free_energy": _c("Float64", "F (free energy) of the final stage, per cell.", _EV),
    "dft_scf_steps": _c("Int64", "Electronic steps of the final stage."),
    "dft_nelm": _c("Int64", "NELM of the final stage (from its INCAR)."),
    "dft_converged_electronic": _c("boolean", "The SCF cycle of the final stage used fewer than NELM steps."),
    "dft_total_magnetization": _c(
        "Float64", "Total magnetisation of the cell in the final stage (OSZICAR).", _MUB
    ),
    "dft_n_kpoints": _c("Int64", "k-points in EIGENVAL (the irreducible set VASP used)."),
    "dft_n_bands": _c("Int64", "Bands per k-point and spin channel in EIGENVAL."),
    "dft_n_electrons": _c("Int64", "Electrons, as EIGENVAL states."),
    "dft_gap": _c(
        "Float64",
        "Band gap: lowest empty minus highest occupied state over all k-points and both spins, zero when "
        "negative. Occupation rule in dft_occupation_rule.",
        _EV,
    ),
    "dft_vbm": _c("Float64", "Highest occupied state.", _EV),
    "dft_cbm": _c("Float64", "Lowest empty state.", _EV),
    "dft_gap_direct": _c("boolean", "Both edges are at the same k-point."),
    "dft_gap_up": _c("Float64", "Gap within the spin-up channel.", _EV),
    "dft_gap_down": _c("Float64", "Gap within the spin-down channel.", _EV),
    "dft_vbm_up": _c("Float64", "Highest occupied spin-up state.", _EV),
    "dft_cbm_up": _c("Float64", "Lowest empty spin-up state.", _EV),
    "dft_vbm_down": _c("Float64", "Highest occupied spin-down state.", _EV),
    "dft_cbm_down": _c("Float64", "Lowest empty spin-down state.", _EV),
    "dft_gap_source": _c(
        "string", "File the gap was read from: EIGENVAL, or vasprun.xml when there is no EIGENVAL."
    ),
    "dft_occupation_rule": _c("string", "The rule that decided which states are occupied."),
    "dft_gap_half_occupation": _c("Float64", "The gap with 'occupied' meaning an occupation above 0.5.", _EV),
    "dft_gap_unrounded": _c(
        "Float64", "The gap with the threshold applied to the occupations as printed in EIGENVAL.", _EV
    ),
    "dft_n_fractional_states": _c("Int64", "States whose rounded occupation is neither 0 nor 1."),
    "dft_gap_vasprun": _c(
        "Float64", "The gap as pymatgen reads it from vasprun.xml, when that file is present.", _EV
    ),
    "dft_energy_vasprun": _c(
        "Float64", "final_energy of vasprun.xml (pymatgen), when that file is present.", _EV
    ),
    "dft_fmax": _c("Float64", "Largest force on an atom in the final stage (OUTCAR).", _F),
    "dft_abs_magnetization": _c("Float64", "Sum of the absolute moments of all atoms (OUTCAR).", _MUB),
    "dft_mag_sum_abs_metal": _c("Float64", "Sum of the absolute moments of the metal atoms (OUTCAR).", _MUB),
    "dft_mag_max_abs_nonmetal": _c("Float64", "Largest absolute moment on a non-metal atom (OUTCAR).", _MUB),
    "dft_metal_moments": _c(
        "string", "Final moments of the metal atoms in POSCAR order (OUTCAR), two decimals.", _MUB
    ),
    "dft_moments_uniform": _c(
        "boolean",
        "The metal atoms of each element carry moments of one magnitude (within "
        "dft.acceptance.moment_uniform_tolerance).",
    ),
    "dft_moments_resemble_start": _c(
        "boolean",
        "The final moments keep the sign pattern of the start and no magnetic site lost its moment.",
    ),
    "dft_moments_note": _c("string", "What differs when one of the two columns before is false."),
    "dft_wall_time": _c("Float64", "Elapsed time of the final stage (OUTCAR).", "s"),
    "dft_cores": _c("Int64", "Cores the final stage ran on (OUTCAR)."),
    "dft_core_hours": _c("Float64", "dft_wall_time times dft_cores, final stage only.", "core-hours"),
    # acceptance
    "dft_rule_set": _c("string", "Name of the acceptance rule set that was applied."),
    "dft_accepted": _c(
        "boolean", "The run passes the rule set; empty when a value the decision needs is not in the files."
    ),
    "dft_category": _c("string", "accepted, undetermined, not_run, or the category of the exclusion."),
    "dft_categories": _c("string", "Every exclusion category that applies, separated by ; ."),
    "dft_reasons": _c("string", "The reasons, separated by ; ."),
    "dft_unchecked": _c(
        "string", "Checks that could not be made because a file is not there, separated by ; ."
    ),
    "dft_relax_scf_checked_by_static": _c(
        "boolean",
        "The last SCF cycle of the relaxation did not converge and was accepted through the static forces.",
    ),
    "dft_fragile": _c(
        "boolean",
        "A fragile case applies (dft_fragile_reasons); empty when none was found but a check could not be "
        "made.",
    ),
    "dft_fragile_reasons": _c("string", "Fragile cases found, separated by ; ."),
    "dft_fragile_unchecked": _c("string", "Fragile cases that could not be checked, separated by ; ."),
    # solutions of the framework
    "dft_relative_energy": _c(
        "Float64",
        "Energy above the lowest solution found for this record, per cell. Empty when the SCF did not "
        "converge or the settings differ.",
        _EV,
    ),
    "dft_lowest_found": _c(
        "boolean", "This run is the lowest solution found for the record (not a known ground state)."
    ),
    "dft_gives_label": _c("boolean", "The label of the record takes its gap from this run."),
}

_LABELS: dict[str, tuple[str, ColumnInfo]] = {
    "id": _c("string", "Record ID of the structure."),
    "dft_label_accepted": _c(
        "boolean", "The framework has an accepted gap under the rule set; empty when undetermined."
    ),
    "dft_label_gap": _c("Float64", "The accepted gap. Empty without an accepted label.", _EV),
    "dft_label_run": _c("string", "The run the gap is taken from."),
    "dft_label_category": _c("string", "accepted, undetermined, not_run, or the category of the exclusion."),
    "dft_label_reasons": _c("string", "The reasons, separated by ; ."),
    "dft_label_spin_solution": _c(
        "string",
        "reference (the reference run is the lowest found, or the only one), sibling (another start is "
        "lower by more than the margin), undetermined (the reference run has no converged energy).",
    ),
    "dft_label_energy_gain": _c(
        "Float64", "Energy of the label run minus that of the reference run, per cell.", _EV
    ),
    "dft_label_fragile": _c(
        "boolean", "A fragile case applies to the run that gives the label or to the relaxation behind it."
    ),
    "dft_label_fragile_reasons": _c("string", "Fragile cases, separated by ; ."),
    "dft_n_runs": _c("Int64", "Runs of the record in the table."),
    "dft_n_solutions": _c("Int64", "Runs with a converged SCF and a comparable energy."),
    "dft_lowest_found_run": _c("string", "The run with the lowest such energy: the lowest solution found."),
    "dft_solution_gap_min": _c("Float64", "Smallest gap among those solutions.", _EV),
    "dft_solution_gap_max": _c("Float64", "Largest gap among those solutions.", _EV),
    "dft_runs_not_converged": _c("string", "Runs whose final SCF cycle did not converge, separated by ; ."),
    "dft_label_notes": _c("string", "Notes on the comparison, separated by ; ."),
    "dft_rule_set": _c("string", "Name of the acceptance rule set that was applied."),
}

RESULT_COLUMNS: dict[str, ColumnInfo] = {name: info for name, (_, info) in _RESULTS.items()}
RESULT_TYPES: dict[str, str] = {name: dtype for name, (dtype, _) in _RESULTS.items()}
LABEL_COLUMNS: dict[str, ColumnInfo] = {name: info for name, (_, info) in _LABELS.items()}
LABEL_TYPES: dict[str, str] = {name: dtype for name, (dtype, _) in _LABELS.items()}
STATUSES = ("ok", "skipped", "failed")


def frame(rows: Sequence[Mapping[str, Any]], types: Mapping[str, str]) -> pd.DataFrame:
    """Rows as a table with every column of ``types``, in that order and with those dtypes."""
    unknown = sorted({key for row in rows for key in row} - set(types))
    if unknown:
        raise ValueError(f"not a column of the table: {', '.join(unknown)}")
    data = {
        name: pd.array([_clean(row.get(name)) for row in rows], dtype=dtype) for name, dtype in types.items()
    }
    return pd.DataFrame(data)


def _clean(value: Any) -> Any:
    if value is None:
        return pd.NA
    if isinstance(value, float) and value != value:
        return pd.NA
    if isinstance(value, (list, tuple)):
        return "; ".join(str(v) for v in value) if value else pd.NA
    if isinstance(value, str) and not value:
        return pd.NA
    return value


def write(table: pd.DataFrame, path: str | Path) -> Path:
    """Write a result table atomically (UTF-8, LF, empty cell = missing)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        table.to_csv(handle, index=False, na_rep="", lineterminator="\n")
    os.replace(tmp, path)
    return path


def read(path: str | Path, types: Mapping[str, str]) -> pd.DataFrame:
    """Read a result table back with its dtypes; only empty cells are missing."""
    header = list(pd.read_csv(path, nrows=0, encoding="utf-8").columns)
    dtypes = {c: types[c] for c in header if c in types}
    return read_csv_exact(path, dtypes)


def dictionary_markdown(columns: Mapping[str, ColumnInfo], types: Mapping[str, str]) -> str:
    """The column dictionary as a Markdown table (the one shown in docs/dft.md)."""
    lines = ["| Column | Type | Unit | Meaning |", "|---|---|---|---|"]
    for name, info in columns.items():
        lines.append(f"| `{name}` | {types[name]} | {info.unit or '-'} | {info.description} |")
    return "\n".join(lines) + "\n"
