"""``mofsift dft parse``: from run folders to ``results.csv`` and ``labels.csv``.

A *run* is described by a :class:`RunSpec`: which folder holds which stage. For folders written
by ``mofsift dft prepare`` the spec is read from ``mofsift_dft.json``; a spec can also be built
by hand for folders laid out differently (``benchmarks/mof45/dft_validation.py`` does that for
the archive of the reference study).

What is read from which file (nothing is taken from another file when one is missing):

==================  ==========================================================================
``OSZICAR``         energies of every ionic step, electronic steps of the last one (against
                    NELM of the INCAR next to it), total magnetisation
``EIGENVAL``        band edges and gap, for both spin channels together and for each, number of
                    k-points, fractional occupations (final stage only)
``CONTCAR``         final cell and positions of a relaxation
``POSCAR``          first cell (``POSCAR.start`` when the job script kept one)
``OUTCAR``          when present: ionic convergence, last forces, moments per atom, time, cores
``vasprun.xml``     when present: SCF convergence, energy and gap as pymatgen reads them
``RELAX_DONE``      marker of the job script; text starting with "stopped" = ended by hand
``EXCLUDED``        in the run folder: the run was excluded by hand, with the reason
``slurm-*.out``     in the run folder: whether the scheduler cancelled the job at its time limit
``vasp*.log``       in a stage folder: fatal messages of VASP
==================  ==========================================================================
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from mofsift.chem import is_metal
from mofsift.describe.relax import cell_change
from mofsift.dft import magnetism, outputs, rules
from mofsift.dft.config import DftAcceptanceConfig
from mofsift.dft.inputs import parse_incar
from mofsift.dft.outputs import OutputError
from mofsift.dft.prepare import METADATA_NAME, RUNS_DIR
from mofsift.io.tables import sha256_file

VASP_DEFAULT_NELM = 60
"""NELM when an INCAR does not set it (the default of VASP)."""
SOLUTION_TAGS = frozenset(
    {"SYSTEM", "MAGMOM", "ISYM", "ISTART", "ICHARG", "NUPDOWN", "LCHARG", "KPAR", "NCORE", "NPAR"}
)
"""INCAR tags that may differ between two runs whose energies are compared: the start, and how
the calculation is parallelised (the list of the study's magnetic controls, plus the
parallelisation tags)."""
_TAIL_BYTES = 200_000


@dataclass
class RunSpec:
    """One run: where its stages are and what is known about it beforehand."""

    record_id: str
    label: str
    stages: dict[str, Path]
    """Stage name (``relax``, ``static``) -> folder, in the order the stages ran."""
    run_dir: Path
    role: str = "reference"
    run_dir_text: str = ""
    preset: str | None = None
    source_structure: str | None = None
    configuration: str | None = None
    initial_moments: list[float] | None = None
    generated: Atoms | None = None
    """The structure as assembled, for the collapse rule; None when it is not available."""
    expected_poscar_sha256: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class StageFacts:
    name: str
    folder: Path
    has_output: bool = False
    problems: list[str] = field(default_factory=list)
    incar: dict[str, str] | None = None
    kpoints_text: str | None = None
    nelm: int | None = None
    oszicar: outputs.Oszicar | None = None
    steps_source: str = "OSZICAR"
    """File the ionic steps were read from: vasprun.xml only when there is no OSZICAR."""
    eigenval: outputs.Eigenval | None = None
    start: Atoms | None = None
    start_note: str | None = None
    final: Atoms | None = None
    outcar: outputs.Outcar | None = None
    vasprun: outputs.VasprunSummary | None = None
    done: bool = False
    stopped: bool = False
    fatal_message: str | None = None
    cut_in_first_scf: bool = False
    """The OSZICAR ends inside its first SCF cycle: no ionic step was finished."""

    @property
    def converged_electronic(self) -> bool | None:
        if self.oszicar is None or self.nelm is None:
            return None
        return self.oszicar.last.electronic_steps < self.nelm

    @property
    def interrupted(self) -> bool:
        cut = self.cut_in_first_scf or (self.outcar is not None and not self.outcar.finished)
        return cut or (self.oszicar is not None and self.oszicar.unfinished_electronic_steps > 0)


def _tail(path: Path) -> str:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - _TAIL_BYTES))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def read_stage(folder: Path, name: str, *, final_stage: bool, poscar_sha256: str | None = None) -> StageFacts:
    """Read every output of one stage folder; what cannot be read is listed in ``problems``."""
    facts = StageFacts(name, folder)
    marker = folder / ("RELAX_DONE" if name == "relax" else "STATIC_DONE")
    if marker.is_file():
        facts.done = True
        facts.stopped = (
            marker.read_text(encoding="utf-8", errors="replace").lstrip().lower().startswith("stopped")
        )
    present = {f: (folder / f).is_file() for f in ("OSZICAR", "EIGENVAL", "CONTCAR", "OUTCAR", "vasprun.xml")}
    facts.has_output = any(present[f] for f in ("OSZICAR", "EIGENVAL", "OUTCAR", "vasprun.xml"))
    if (folder / "INCAR").is_file():
        facts.incar = parse_incar((folder / "INCAR").read_text(encoding="utf-8", errors="replace"))
        try:
            facts.nelm = int(facts.incar["NELM"]) if "NELM" in facts.incar else VASP_DEFAULT_NELM
        except ValueError:
            facts.problems.append(f"INCAR: NELM = {facts.incar['NELM']!r} is not a number")
    if (folder / "KPOINTS").is_file():
        facts.kpoints_text = (folder / "KPOINTS").read_text(encoding="utf-8", errors="replace")
    if not facts.has_output:
        return facts

    def attempt(reader: Callable[[], Any]) -> Any:
        try:
            return reader()
        except OutputError as err:
            facts.problems.append(str(err))
            return None

    facts.oszicar = attempt(lambda: outputs.parse_oszicar(folder / "OSZICAR"))
    facts.cut_in_first_scf = any("the run stopped after" in problem for problem in facts.problems)
    if final_stage:
        facts.eigenval = attempt(lambda: outputs.parse_eigenval(folder / "EIGENVAL"))
    if present["OUTCAR"]:
        facts.outcar = attempt(lambda: outputs.parse_outcar(folder / "OUTCAR"))
    if present["vasprun.xml"]:
        facts.vasprun = attempt(lambda: outputs.parse_vasprun(folder / "vasprun.xml"))
        if facts.vasprun is not None:
            facts.problems += facts.vasprun.notes
            if not present["OSZICAR"] and facts.vasprun.steps:
                # The same steps, energies and SCF counts are in vasprun.xml. The row names the source.
                facts.oszicar = outputs.Oszicar(facts.vasprun.steps, 0)
                facts.steps_source = "vasprun.xml"
                facts.problems = [p for p in facts.problems if p != "OSZICAR not found"]
    if facts.nelm is None and facts.incar is None:
        facts.nelm = (facts.outcar.nelm if facts.outcar else None) or (
            facts.vasprun.nelm if facts.vasprun else None
        )
    if name == "relax":
        facts.final = attempt(lambda: outputs.read_poscar(folder / "CONTCAR", "CONTCAR"))
    start = folder / "POSCAR.start"
    if not start.is_file():
        start = folder / "POSCAR"
        if name == "relax" and poscar_sha256 and start.is_file() and sha256_file(start) != poscar_sha256:
            facts.start_note = (
                "relax/POSCAR is not the file mofsift wrote and there is no POSCAR.start: the first "
                "cell of the run is not known"
            )
            start = None  # type: ignore[assignment]
    if start is not None and start.is_file():
        try:
            facts.start = outputs.read_poscar(start, start.name)
        except OutputError as err:
            facts.start_note = str(err)
    for log in sorted(folder.glob("vasp*.log")) + sorted(folder.glob("vasp*.out")):
        text = _tail(log)
        hit = next((m for m in rules.FATAL_MESSAGES if m in text), None)
        if hit:
            facts.fatal_message = hit
    return facts


def _scheduler_timeout(run_dir: Path) -> bool:
    files = [*run_dir.glob("slurm-*.out"), *run_dir.glob("slurm_*.out"), *run_dir.glob("slurm_*.err")]
    return any("DUE TO TIME LIMIT" in _tail(f) for f in files)


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(float(value), digits)


@dataclass
class RunResult:
    spec: RunSpec
    row: dict[str, Any]
    rule_input: rules.RuleInput
    decision: rules.Decision
    stages: dict[str, StageFacts]


def summarise_run(
    spec: RunSpec,
    acceptance: DftAcceptanceConfig | None = None,
    structure_check: Callable[[Atoms], tuple[bool, str]] | None = None,
) -> RunResult:
    """Read the stages of a run, fill its row of ``results.csv`` and apply the acceptance rules."""
    acc = acceptance or DftAcceptanceConfig()
    rule = outputs.OccupationRule(acc.occupation_threshold, acc.occupation_decimals)
    names = list(spec.stages)
    last = names[-1]
    stages = {
        name: read_stage(
            folder,
            name,
            final_stage=name == last,
            poscar_sha256=spec.expected_poscar_sha256 if name == names[0] else None,
        )
        for name, folder in spec.stages.items()
    }
    relax, final = stages.get("relax"), stages[last]
    static = stages.get("static")
    row: dict[str, Any] = {
        "id": spec.record_id,
        "run": spec.label,
        "dft_run_dir": spec.run_dir_text or None,
        "dft_role": spec.role,
        "dft_preset": spec.preset,
        "dft_stages": "+".join(names),
        "dft_source_structure": spec.source_structure,
        "dft_configuration": spec.configuration,
        "dft_rule_set": rules.RULE_SET,
        "dft_occupation_rule": rule.text(),
    }
    initial = spec.initial_moments
    if initial is None and final.incar and "MAGMOM" in final.incar:
        try:
            initial = magnetism.parse_magmom(final.incar["MAGMOM"])
        except ValueError:
            initial = None
    if initial is not None:
        row["dft_initial_magmom"] = magnetism.magmom_text(initial)

    info = rules.RuleInput(has_relax_stage=relax is not None, has_static_stage=static is not None)
    info.not_run = not any(s.has_output for s in stages.values())
    excluded = spec.run_dir / "EXCLUDED"
    if excluded.is_file():
        info.excluded_note = " ".join(excluded.read_text(encoding="utf-8", errors="replace").split())
    problems: list[str] = []
    for name, facts in stages.items():
        if not facts.has_output and not info.not_run:
            problems.append(f"{name}: no output file")
        problems += [f"{name}: {p}" for p in facts.problems]

    # ------------------------------------------------------------------ relaxation
    if relax is not None:
        if not relax.has_output:
            info.relax_problem = "no output file"
        elif relax.oszicar is None:
            info.relax_problem = next(
                (p for p in relax.problems if "OSZICAR" in p), "OSZICAR could not be read"
            )
        else:
            osz = relax.oszicar
            row.update(
                dft_relax_steps_source=relax.steps_source,
                dft_relax_ionic_steps=len(osz.steps),
                dft_relax_energy=osz.last.energy,
                dft_relax_scf_steps=osz.last.electronic_steps,
                dft_relax_nelm=relax.nelm,
                dft_relax_steps_at_nelm=osz.steps_at_limit(relax.nelm) if relax.nelm else None,
                dft_relax_converged_electronic=relax.converged_electronic,
                dft_relax_magnetization=osz.last.magnetization,
            )
            info.relax_converged_electronic = relax.converged_electronic
            info.relax_ionic_steps = len(osz.steps)
            info.relax_steps_at_nelm = row["dft_relax_steps_at_nelm"]
            converged, source = None, None
            nsw = None
            if relax.incar and relax.incar.get("NSW", "").lstrip("-").isdigit():
                nsw = int(relax.incar["NSW"])
            if relax.outcar is not None:
                converged, source = relax.outcar.reached_required_accuracy, "outcar"
            elif relax.done and not relax.stopped:
                converged, source = True, "marker"
            elif nsw is not None and nsw > 0 and len(osz.steps) >= nsw:
                converged, source = False, "nsw"
            row.update(dft_relax_converged_ionic=converged, dft_relax_converged_ionic_source=source)
            info.relax_converged_ionic = converged
        row["dft_relax_stopped"] = relax.stopped
        info.relax_stopped = relax.stopped
        if relax.outcar is not None:
            row["dft_relax_fmax"] = _round(relax.outcar.fmax, 4)
            info.relax_fmax = relax.outcar.fmax

    # -------------------------------------------------------------------- geometry
    first = stages[names[0]]
    final_structure = relax.final if relax is not None else (final.start if final.has_output else None)
    if first.start_note:
        problems.append(f"{names[0]}: {first.start_note}")
    if first.start is not None:
        row["dft_volume_initial"] = _round(float(first.start.cell.volume), 4)
    if final_structure is not None:
        row["dft_volume_final"] = _round(float(final_structure.cell.volume), 4)
        if first.start is not None and relax is not None:
            dv, da = cell_change(first.start, final_structure)
            row.update(dft_volume_change=_round(dv, 4), dft_max_angle_change=_round(da, 4))
        if spec.generated is not None:
            dv, da = cell_change(spec.generated, final_structure)
            row.update(
                dft_volume_change_generated=_round(dv, 4), dft_max_angle_change_generated=_round(da, 4)
            )
        if acc.collapse_reference == "generated":
            info.volume_change = row.get("dft_volume_change_generated")
            info.max_angle_change = row.get("dft_max_angle_change_generated")
            info.collapse_reference = "generated"
        else:
            info.volume_change, info.max_angle_change = (
                row.get("dft_volume_change"),
                row.get("dft_max_angle_change"),
            )
            info.collapse_reference = "first POSCAR"
        if structure_check is not None and final.has_output:
            passed, why = structure_check(final_structure)
            row.update(dft_structure_check_passed=passed, dft_structure_check_reasons=why or None)
            info.structure_check_passed, info.structure_check_reasons = passed, why

    # ----------------------------------------------------------------- final stage
    if final.oszicar is not None:
        osz = final.oszicar
        row.update(
            dft_energy_source=final.steps_source,
            dft_energy=osz.last.energy,
            dft_free_energy=osz.last.free_energy,
            dft_scf_steps=osz.last.electronic_steps,
            dft_nelm=final.nelm,
            dft_converged_electronic=final.converged_electronic,
            dft_total_magnetization=osz.last.magnetization,
        )
    if static is not None:
        if not static.has_output:
            info.static_problem = "no output file"
        elif static.oszicar is None:
            info.static_problem = next(
                (p for p in static.problems if "OSZICAR" in p), "OSZICAR could not be read"
            )
        else:
            info.static_converged_electronic = static.converged_electronic
    if final.eigenval is not None:
        eig = final.eigenval
        row.update(dft_n_kpoints=eig.n_kpoints, dft_n_bands=eig.n_bands, dft_n_electrons=eig.n_electrons)
        try:
            edges = outputs.band_edges(eig, rule)
            row.update(
                dft_gap=_round(edges["all"].gap, 6),
                dft_vbm=edges["all"].vbm,
                dft_cbm=edges["all"].cbm,
                dft_gap_direct=edges["all"].direct,
                dft_gap_source="EIGENVAL",
                dft_gap_half_occupation=_round(outputs.band_edges(eig, outputs.HALF_RULE)["all"].gap, 6),
                dft_gap_unrounded=_round(
                    outputs.band_edges(eig, outputs.OccupationRule(rule.threshold, None))["all"].gap, 6
                ),
                dft_n_fractional_states=outputs.fractional_states(eig, rule),
            )
            for spin in ("up", "down"):
                if spin in edges:
                    row.update(
                        {
                            f"dft_gap_{spin}": _round(edges[spin].gap, 6),
                            f"dft_vbm_{spin}": edges[spin].vbm,
                            f"dft_cbm_{spin}": edges[spin].cbm,
                        }
                    )
            if edges["all"].gap is None:
                problems.append(f"{last}: EIGENVAL has no occupied or no empty state; no gap")
        except OutputError as err:
            problems.append(f"{last}: {err}")
    if final.vasprun is not None:
        row.update(dft_gap_vasprun=final.vasprun.gap, dft_energy_vasprun=final.vasprun.energy)
        if final.eigenval is None and final.vasprun.gap is not None:
            row.update(
                dft_gap=final.vasprun.gap,
                dft_vbm=final.vasprun.vbm,
                dft_cbm=final.vasprun.cbm,
                dft_gap_direct=final.vasprun.direct,
                dft_gap_source="vasprun.xml",
                dft_occupation_rule=f"occupied when the occupation of vasprun.xml is above "
                f"{acc.occupation_threshold:g}",
            )
        if final.converged_electronic is None:
            row["dft_converged_electronic"] = final.vasprun.converged_electronic
            if final is static:
                info.static_converged_electronic = final.vasprun.converged_electronic
        elif final.converged_electronic != final.vasprun.converged_electronic:
            problems.append(f"{last}: OSZICAR and vasprun.xml disagree on the convergence of the SCF cycle")
    info.gap = row.get("dft_gap")
    info.gap_half = row.get("dft_gap_half_occupation")
    info.gap_unrounded = row.get("dft_gap_unrounded")
    info.n_fractional = row.get("dft_n_fractional_states")
    if final.outcar is not None:
        out = final.outcar
        row.update(dft_fmax=_round(out.fmax, 4), dft_wall_time=out.elapsed_seconds, dft_cores=out.cores)
        if out.elapsed_seconds is not None and out.cores is not None:
            row["dft_core_hours"] = round(out.elapsed_seconds * out.cores / 3600.0, 2)
        if final is static:
            info.static_fmax = out.fmax
        symbols = final_structure.get_chemical_symbols() if final_structure is not None else None
        if out.site_moments is not None and symbols is not None and len(symbols) == len(out.site_moments):
            summary = outputs.moment_summary(symbols, out.site_moments, is_metal)
            row.update(
                dft_abs_magnetization=round(summary["sum_abs"], 3),
                dft_mag_sum_abs_metal=round(summary["sum_abs_metal"], 3),
                dft_mag_max_abs_nonmetal=round(summary["max_abs_nonmetal"], 3),
                dft_metal_moments=" ".join(f"{m:+.2f}" for m in summary["metal_moments"]) or None,
            )
            info.max_abs_nonmetal_moment = summary["max_abs_nonmetal"]
            uniform, why_uniform = magnetism.moments_uniform(
                symbols, out.site_moments, acc.moment_uniform_tolerance
            )
            notes = [why_uniform] if uniform is False else []
            row["dft_moments_uniform"] = uniform
            info.moments_uniform = uniform
            info.moments_uniform_detail = why_uniform if uniform is not True else ""
            if uniform is None:
                info.moments_uniform_detail = why_uniform
            if initial is not None:
                same, why_same = magnetism.resembles_start(initial, out.site_moments, acc.moment_min)
                row["dft_moments_resemble_start"] = same
                notes += [why_same] if why_same else []
            row["dft_moments_note"] = "; ".join(n for n in notes if n) or None
        elif out.site_moments is not None:
            problems.append(f"{last}: the moments of OUTCAR do not match the atoms of the structure")
    info.timeout = _scheduler_timeout(spec.run_dir)
    info.backend_error = next((s.fatal_message for s in stages.values() if s.fatal_message), None)
    info.interrupted = any(
        s.interrupted and not (s.name == "relax" and s.done) for s in stages.values() if s.has_output
    )

    decision = rules.decide(info, acc)
    row.update(
        dft_status="skipped" if info.not_run else ("failed" if problems else "ok"),
        dft_reason="not run yet: no output file" if info.not_run else ("; ".join(problems) or None),
        dft_accepted=decision.accepted,
        dft_category=decision.category,
        dft_categories="; ".join(decision.categories) or None,
        dft_failure_category=decision.category if decision.accepted is False else None,
        dft_reasons="; ".join(decision.reasons) or None,
        dft_unchecked="; ".join(decision.unchecked) or None,
        dft_relax_scf_checked_by_static=decision.relax_scf_checked_by_static if relax is not None else None,
        dft_fragile=None if info.not_run else decision.fragile,
        dft_fragile_reasons="; ".join(decision.fragile_reasons) or None,
        dft_fragile_unchecked=None if info.not_run else ("; ".join(decision.fragile_unchecked) or None),
    )
    return RunResult(spec, row, info, decision, stages)


# ------------------------------------------------------------------ framework level
def _comparable(run: RunResult, reference: RunResult) -> tuple[bool, str]:
    """Whether the energy of ``run`` can be compared with that of the reference run."""
    a = next(reversed(run.stages.values()))
    b = next(reversed(reference.stages.values()))
    if a.incar is None or b.incar is None:
        return True, "settings not compared (an INCAR is missing)"
    differing = sorted(
        tag for tag in (set(a.incar) | set(b.incar)) - SOLUTION_TAGS if a.incar.get(tag) != b.incar.get(tag)
    )
    if differing:
        return False, f"INCAR differs from the reference run in {', '.join(differing)}"
    if (
        a.kpoints_text is not None
        and b.kpoints_text is not None
        and a.kpoints_text.split() != b.kpoints_text.split()
    ):
        return False, "KPOINTS differs from the reference run"
    return True, ""


def label_rows(
    results: Sequence[RunResult], acceptance: DftAcceptanceConfig | None = None
) -> list[dict[str, Any]]:
    """One row of ``labels.csv`` per record; also fills the solution columns of the run rows."""
    acc = acceptance or DftAcceptanceConfig()
    by_record: dict[str, list[RunResult]] = {}
    for result in results:
        by_record.setdefault(result.spec.record_id, []).append(result)
    rows = []
    for record_id, runs in by_record.items():
        references = [r for r in runs if r.spec.role == "reference"]
        base: dict[str, Any] = {"id": record_id, "dft_n_runs": len(runs), "dft_rule_set": rules.RULE_SET}
        if len(references) != 1:
            base.update(
                dft_label_category=rules.UNDETERMINED,
                dft_label_reasons=f"{len(references)} reference runs for this record; a label needs exactly "
                f"one",
            )
            rows.append(base)
            continue
        ref = references[0]
        solutions, notes = [], []
        for r in runs:
            comparable, note = (True, "") if r is ref else _comparable(r, ref)
            if note:
                notes.append(f"{r.spec.label}: {note}")
            solutions.append(
                rules.Solution(
                    run=r.spec.label,
                    role=r.spec.role,
                    energy=r.row.get("dft_energy"),
                    converged=r.row.get("dft_converged_electronic"),
                    accepted=r.decision.accepted,
                    category=r.decision.category,
                    reasons=r.decision.reasons,
                    gap=r.row.get("dft_gap"),
                    max_abs_nonmetal_moment=r.rule_input.max_abs_nonmetal_moment,
                    comparable=comparable,
                )
            )
        label = rules.choose_label(solutions, acc)
        giver = next((r for r in runs if r.spec.label == label.run), None)
        fragile_reasons = list(giver.decision.fragile_reasons) if giver is not None else []
        if giver is not None and giver is not ref:
            fragile_reasons += [
                x
                for x in ref.decision.fragile_reasons
                if x.startswith(("relaxation", "last SCF")) and x not in fragile_reasons
            ]
        fragile: bool | None = None
        if giver is not None:
            fragile = True if fragile_reasons else giver.decision.fragile
        for r in runs:
            energy = label.relative_energy.get(r.spec.label)
            r.row.update(
                dft_relative_energy=_round(energy, 6),
                dft_lowest_found=(r.spec.label == label.lowest_found) if label.lowest_found else None,
                dft_gives_label=(r.spec.label == label.run) if label.run else False,
            )
        base.update(
            dft_label_accepted=label.accepted,
            dft_label_gap=label.gap,
            dft_label_run=label.run,
            dft_label_category=label.category,
            dft_label_reasons="; ".join(label.reasons) or None,
            dft_label_spin_solution=label.spin_solution or None,
            dft_label_energy_gain=_round(label.energy_gain, 6),
            dft_label_fragile=fragile,
            dft_label_fragile_reasons="; ".join(fragile_reasons) or None,
            dft_n_solutions=label.n_solutions,
            dft_lowest_found_run=label.lowest_found,
            dft_solution_gap_min=label.gap_min,
            dft_solution_gap_max=label.gap_max,
            dft_runs_not_converged="; ".join(label.not_converged) or None,
            dft_label_notes="; ".join(notes + label.notes) or None,
        )
        rows.append(base)
    return rows


# ------------------------------------------------------------------- prepared folders
def find_runs(dft_dir: Path, workdir: Path | None = None) -> tuple[list[RunSpec], list[str]]:
    """The runs under ``<dft_dir>/runs`` that ``mofsift dft prepare`` wrote, sorted by record and label.

    The reference run of a record comes first. A folder whose metadata cannot be read is named in
    the notes and left out.
    """
    specs: list[RunSpec] = []
    notes: list[str] = []
    root = dft_dir / RUNS_DIR
    for meta_path in sorted(root.glob(f"*/*/{METADATA_NAME}")):
        run_dir = meta_path.parent
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            stages = {s["name"]: run_dir / s["name"] for s in meta["stages"]}
            spec = RunSpec(
                record_id=str(meta["record_id"]),
                label=str(meta["run"]),
                stages=stages,
                run_dir=run_dir,
                role=str(meta["role"]),
                run_dir_text=run_dir.relative_to(dft_dir).as_posix(),
                preset=(meta.get("preset") or {}).get("name"),
                source_structure=(meta.get("source_structure") or {}).get("kind"),
                configuration=(meta.get("magnetic_configuration") or {}).get("kind"),
                initial_moments=[float(m) for m in meta["initial_moments"]],
                expected_poscar_sha256=(meta.get("poscar") or {}).get("sha256"),
            )
        except (OSError, ValueError, KeyError, TypeError) as err:
            notes.append(
                f"{run_dir.relative_to(dft_dir).as_posix()}: {METADATA_NAME} cannot be used "
                f"({type(err).__name__}: {err})"
            )
            continue
        generated = meta.get("generated_structure") or {}
        if workdir is not None and generated.get("path"):
            path = workdir / str(generated["path"])
            if not path.is_file():
                notes.append(
                    f"{spec.run_dir_text}: generated structure {generated['path']} not found; cell not "
                    f"compared with it"
                )
            elif sha256_file(path) != generated.get("sha256"):
                notes.append(
                    f"{spec.run_dir_text}: generated structure {generated['path']} changed since the run "
                    f"was prepared; "
                    "cell not compared with it"
                )
            else:
                from mofsift.io.structures import StructureError, read_structure

                try:
                    spec.generated = read_structure(path)
                except StructureError as err:
                    notes.append(f"{spec.run_dir_text}: generated structure cannot be read ({err})")
        specs.append(spec)
    specs.sort(key=lambda s: (s.record_id, s.role != "reference", s.label))
    return specs, notes


def parse_runs(
    specs: Sequence[RunSpec],
    acceptance: DftAcceptanceConfig | None = None,
    structure_check: Callable[[Atoms], tuple[bool, str]] | None = None,
) -> tuple[list[RunResult], list[dict[str, Any]]]:
    """Results of every run and the label rows of their records."""
    results = [summarise_run(spec, acceptance, structure_check) for spec in specs]
    return results, label_rows(results, acceptance)


def qc_structure_check(qc_config: Any) -> Callable[[Atoms], tuple[bool, str]]:
    """The structural checks of the qc stage as a function of a structure.

    Without a bond list and without an expected composition: the checks that need them are not run.
    """
    from mofsift.qc.checks import check_atoms

    def check(atoms: Atoms) -> tuple[bool, str]:
        result = check_atoms(atoms, qc_config)
        return bool(result.passed), "; ".join(result.reasons)

    return check


def status_counts(rows: Sequence[Mapping[str, Any]], column: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        key = row.get(column)
        key = "(empty)" if key is None or (isinstance(key, float) and np.isnan(key)) else str(key)
        out[key] = out.get(key, 0) + 1
    return out
