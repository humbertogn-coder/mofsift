"""Acceptance of a run, as a named and versioned rule set, and the flag for fragile results.

Rule set ``mofal_labels_v1`` reproduces the rules of the reference study
(``scripts/08_parse_dft.py`` of MOF_3D_Generator at ``3cadf19``; line numbers refer to that
file). Its thresholds are the defaults of ``dft.acceptance`` and can be changed there.

A run is **accepted** when none of the following holds; every one that holds is recorded as a
reason, and the first in the order of :data:`CATEGORY_PRIORITY` gives the category.

``excluded_by_user``
    The run folder holds a file ``EXCLUDED``; its text is the reason (line 90).
``geometry_nonconvergence``
    The relaxation did not reach ionic convergence (line 106): VASP did not write "reached
    required accuracy" in the last round, and the run is not a relaxation stopped by hand
    (``relax/RELAX_DONE`` starting with "stopped") whose last largest force is at most
    ``stopped_max_force`` (0.25 eV/angstrom).
``electronic_nonconvergence``
    The last SCF cycle of the relaxation used all NELM steps, unless the relaxation is
    ionically converged and the converged static calculation on its geometry has no force above
    ``static_force_limit`` (0.05 eV/angstrom; lines 125-128); or the SCF cycle of the static
    calculation used all NELM steps (line 123). A relaxation that reached neither ionic nor
    electronic convergence gets both categories (the study records one reason, "relaxation not
    converged", for the two).
``incomplete``
    A stage of the run left no readable output (lines 109-111, 136-137), or the run has no
    static stage and so no gap.
``structure_check_failed``
    The final structure does not pass the structural checks (line 129). mofsift applies its
    own checks (``qc`` section of the config), which are not the same code as the study's.
``ligand_moment``
    A non-metal atom carries more than ``max_ligand_moment`` (0.3 Bohr magneton; line 131).
``collapse_or_shear``
    The cell volume changed by more than ``max_volume_change`` (20 %) or a cell angle by more
    than ``max_angle_change`` (10 degrees) against the structure as assembled (lines 140-148).

Three further categories say why a run is incomplete, when the folder shows it: ``timeout``
(a Slurm output file in the run folder says the job was cancelled at its time limit),
``backend_failure`` (a VASP log holds one of the fatal messages of :data:`FATAL_MESSAGES`) and
``interrupted`` (the OUTCAR has no timing summary, or the OSZICAR ends inside an SCF cycle).
The names ``timeout``, ``electronic_nonconvergence``, ``geometry_nonconvergence``,
``backend_failure`` and ``interrupted`` are those of the describe stage
(:mod:`mofsift.describe.failures`).

A quantity that the files do not hold is never assumed. When the decision depends on it, the
run is ``undetermined`` (``dft_accepted`` empty) and the reason names what is missing; a
recorded exclusion still excludes. A check that could not be made without changing the
decision of the study's parser (ligand moments, structural check) is listed in
``dft_unchecked``.

The **fragile** flag is separate from acceptance: it never accepts or rejects. Reasons:
fractional occupations, a gap below ``fragile_gap_margin``, a gap that moves by more than
``fragile_gap_shift`` between occupation rules, a relaxation without ionic convergence, a
relaxation whose SCF was accepted through the static force, metal moments of one element that
differ by ``moment_uniform_tolerance`` or more.

The **label of a framework** (lines 174-210) comes from the reference run when that run is
accepted; when sibling runs at the same geometry exist, the solution of lowest energy among the
runs with a converged SCF gives the gap, provided it lies more than ``solution_energy_margin``
(1e-3 eV) below the reference run. It is the lowest solution found, not a known ground state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from mofsift.dft.config import DftAcceptanceConfig

RULE_SET = "mofal_labels_v1"
RULE_SET_VERSION = 1
RULE_SET_SOURCE = "MOF_3D_Generator, scripts/08_parse_dft.py at commit 3cadf19"

ACCEPTED = "accepted"
UNDETERMINED = "undetermined"
NOT_RUN = "not_run"
COLLAPSE = "collapse_or_shear"
TIMEOUT = "timeout"
BACKEND_FAILURE = "backend_failure"
ELECTRONIC = "electronic_nonconvergence"
GEOMETRY = "geometry_nonconvergence"
STRUCTURE = "structure_check_failed"
LIGAND_MOMENT = "ligand_moment"
INTERRUPTED = "interrupted"
INCOMPLETE = "incomplete"
EXCLUDED = "excluded_by_user"

CATEGORY_PRIORITY = (
    COLLAPSE,
    TIMEOUT,
    BACKEND_FAILURE,
    ELECTRONIC,
    GEOMETRY,
    STRUCTURE,
    LIGAND_MOMENT,
    INTERRUPTED,
    INCOMPLETE,
    EXCLUDED,
)
"""Exclusion categories; when several apply, the first in this order is the category of the run."""
CATEGORIES = (ACCEPTED, *CATEGORY_PRIORITY, UNDETERMINED, NOT_RUN)

FATAL_MESSAGES = (
    "ZBRENT: fatal",
    "VERY BAD NEWS! internal error",
    "Error EDDDAV: Call to ZHEGV failed",
    "LAPACK: Routine ZPOTRF failed",
)
"""Messages of VASP looked for in the log of a stage that did not finish. Not checked against
real logs in this repository (the reference keeps none)."""


@dataclass
class RuleInput:
    """What the rules need to know about one run. ``None`` always means "not known"."""

    has_relax_stage: bool = True
    has_static_stage: bool = True
    not_run: bool = False
    excluded_note: str | None = None
    relax_problem: str | None = None
    """Why the relaxation outputs could not be read; None when they were read."""
    relax_converged_ionic: bool | None = None
    relax_stopped: bool = False
    relax_fmax: float | None = None
    relax_converged_electronic: bool | None = None
    relax_steps_at_nelm: int | None = None
    relax_ionic_steps: int | None = None
    static_problem: str | None = None
    static_converged_electronic: bool | None = None
    static_fmax: float | None = None
    volume_change: float | None = None
    max_angle_change: float | None = None
    collapse_reference: str | None = None
    structure_check_passed: bool | None = None
    structure_check_reasons: str = ""
    max_abs_nonmetal_moment: float | None = None
    timeout: bool = False
    backend_error: str | None = None
    interrupted: bool = False
    gap: float | None = None
    gap_half: float | None = None
    gap_unrounded: float | None = None
    n_fractional: int | None = None
    moments_uniform: bool | None = None
    moments_uniform_detail: str = ""


@dataclass
class Decision:
    accepted: bool | None
    category: str
    reasons: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    """Every exclusion category that applies, in priority order."""
    unchecked: list[str] = field(default_factory=list)
    relax_scf_checked_by_static: bool = False
    fragile: bool | None = None
    fragile_reasons: list[str] = field(default_factory=list)
    fragile_unchecked: list[str] = field(default_factory=list)


def _beyond(value: float, limit: float) -> bool:
    return math.isfinite(value) and abs(value) > limit


def decide(run: RuleInput, cfg: DftAcceptanceConfig | None = None) -> Decision:
    """Apply the rule set to one run (see the module docstring for the rules)."""
    cfg = cfg or DftAcceptanceConfig()
    if run.not_run:
        return Decision(None, NOT_RUN, ["no output file in the run folder"])
    found: list[tuple[str, str]] = []
    unknown: list[str] = []
    unchecked: list[str] = []
    checked_by_static = False
    if run.excluded_note is not None:
        found.append((EXCLUDED, f"excluded: {run.excluded_note}".rstrip(": ")))

    ionic_ok: bool | None = None
    if run.has_relax_stage:
        if run.relax_problem is not None:
            found.append((INCOMPLETE, f"relaxation unreadable: {run.relax_problem}"))
        else:
            if run.relax_converged_ionic is True:
                ionic_ok = True
            elif run.relax_stopped:
                if run.relax_fmax is None:
                    unknown.append(
                        "the last forces of the relaxation stopped by hand (OUTCAR of the relaxation)"
                    )
                else:
                    ionic_ok = run.relax_fmax <= cfg.stopped_max_force
            elif run.relax_converged_ionic is False:
                ionic_ok = False
            else:
                unknown.append("whether the relaxation reached ionic convergence (OUTCAR or RELAX_DONE)")
            scf_ok = run.relax_converged_electronic
            if scf_ok is None:
                unknown.append("whether the last SCF cycle of the relaxation converged (OSZICAR and NELM)")
            elif scf_ok is False and ionic_ok is True and run.static_converged_electronic is True:
                if run.static_fmax is None:
                    unknown.append(
                        "the forces of the static calculation, which decide whether the unconverged "
                        "last SCF cycle of the relaxation is accepted (OUTCAR of the static stage)"
                    )
                    scf_ok = None
                elif run.static_fmax <= cfg.static_force_limit:
                    scf_ok, checked_by_static = True, True
            if ionic_ok is False:
                why = "no ionic convergence"
                if run.relax_stopped and run.relax_fmax is not None:
                    why = (
                        f"stopped by hand with a largest force of {run.relax_fmax:.3f} eV/angstrom, "
                        f"above {cfg.stopped_max_force:g}"
                    )
                found.append((GEOMETRY, f"relaxation not converged ({why})"))
            if scf_ok is False:
                found.append(
                    (ELECTRONIC, "relaxation not converged (the last SCF cycle used all NELM steps)")
                )
            if (
                (ionic_ok is not True or scf_ok is False)
                and run.relax_steps_at_nelm
                and run.relax_ionic_steps
            ):
                found.append(
                    (
                        "",
                        f"the SCF cycle used all NELM steps in {run.relax_steps_at_nelm} of "
                        f"{run.relax_ionic_steps} ionic steps",
                    )
                )

    if run.has_static_stage:
        if run.static_problem is not None:
            found.append((INCOMPLETE, f"static unreadable: {run.static_problem}"))
        elif run.static_converged_electronic is False:
            found.append((ELECTRONIC, "static SCF not converged"))
        elif run.static_converged_electronic is None:
            unknown.append("whether the SCF cycle of the static calculation converged (OSZICAR and NELM)")
        if run.static_problem is None and run.gap is None:
            unknown.append("the gap (EIGENVAL)")
        if run.static_problem is None:
            if run.structure_check_passed is False:
                found.append(
                    (STRUCTURE, f"final structure fails the structural checks: {run.structure_check_reasons}")
                )
            elif run.structure_check_passed is None:
                unchecked.append("structural checks of the final structure")
            if run.max_abs_nonmetal_moment is None:
                unchecked.append("magnetic moments on non-metal atoms (OUTCAR)")
            elif run.max_abs_nonmetal_moment > cfg.max_ligand_moment:
                found.append(
                    (
                        LIGAND_MOMENT,
                        f"a non-metal atom carries {run.max_abs_nonmetal_moment:.3f} muB "
                        f"(limit {cfg.max_ligand_moment:g})",
                    )
                )
    else:
        found.append((INCOMPLETE, "the run has no static stage, so it gives no gap"))

    if run.volume_change is not None and run.max_angle_change is not None:
        if _beyond(run.volume_change, cfg.max_volume_change) or _beyond(
            run.max_angle_change, cfg.max_angle_change
        ):
            found.append(
                (
                    COLLAPSE,
                    f"framework collapse or shear: volume {run.volume_change:+.1f} %, largest angle change "
                    f"{run.max_angle_change:.1f} degrees against the {run.collapse_reference or 'reference'} "
                    f"structure (limits {cfg.max_volume_change:g} % and {cfg.max_angle_change:g} degrees)",
                )
            )
    elif run.has_relax_stage:
        unchecked.append("change of the cell against the reference structure")

    stage_missing = any(c in (INCOMPLETE, GEOMETRY) for c, _ in found) or bool(unknown)
    if run.timeout and stage_missing:
        found.append((TIMEOUT, "the scheduler stopped the job at its time limit"))
    if run.backend_error and stage_missing:
        found.append((BACKEND_FAILURE, f"VASP stopped with: {run.backend_error}"))
    if run.interrupted and stage_missing and not run.timeout:
        found.append((INTERRUPTED, "a calculation was stopped before it ended"))

    categories = [c for c in CATEGORY_PRIORITY if any(c == got for got, _ in found)]
    reasons = [text for _, text in found]
    decision = Decision(None, UNDETERMINED, reasons, categories, unchecked, checked_by_static)
    if categories:
        decision.accepted, decision.category = False, categories[0]
    elif unknown:
        decision.reasons = reasons + [f"not known: {text}" for text in unknown]
    else:
        decision.accepted, decision.category = True, ACCEPTED
    if categories and unknown:
        decision.unchecked = unchecked + [f"not known: {text}" for text in unknown]
    _fragile(run, cfg, decision, ionic_ok)
    return decision


def _fragile(run: RuleInput, cfg: DftAcceptanceConfig, decision: Decision, ionic_ok: bool | None) -> None:
    reasons, unchecked = decision.fragile_reasons, decision.fragile_unchecked
    if run.gap is None:
        if run.has_static_stage:
            unchecked.append("gap and occupations (EIGENVAL)")
    else:
        if run.n_fractional is None:
            unchecked.append("fractional occupations")
        elif run.n_fractional > 0:
            reasons.append(f"{run.n_fractional} state(s) with a fractional occupation")
        if run.gap < cfg.fragile_gap_margin:
            reasons.append(f"gap of {run.gap:.4f} eV, below {cfg.fragile_gap_margin:g} eV")
        for name, other in (
            ("a threshold of 0.5", run.gap_half),
            ("unrounded occupations", run.gap_unrounded),
        ):
            if other is not None and abs(other - run.gap) > cfg.fragile_gap_shift:
                reasons.append(f"the gap is {other:.4f} eV with {name}")
    if run.has_relax_stage and run.relax_problem is None:
        if run.relax_converged_ionic is False or (run.relax_converged_ionic is None and run.relax_stopped):
            how = "stopped by hand" if run.relax_stopped else "not converged"
            reasons.append(f"relaxation without ionic convergence ({how})")
        elif run.relax_converged_ionic is None:
            unchecked.append("ionic convergence of the relaxation")
    if decision.relax_scf_checked_by_static:
        reasons.append("last SCF cycle of the relaxation not converged; accepted through the static forces")
    if run.moments_uniform is False:
        reasons.append(f"spin state not uniform over the metal atoms ({run.moments_uniform_detail})")
    elif run.moments_uniform is None and run.has_static_stage and not run.moments_uniform_detail:
        unchecked.append("uniformity of the metal moments (OUTCAR)")
    decision.fragile = True if reasons else (None if unchecked else False)


# ------------------------------------------------------------------- label of a framework
@dataclass
class Solution:
    """One run of a framework, as the choice of the label sees it."""

    run: str
    role: str
    energy: float | None
    converged: bool | None
    accepted: bool | None
    category: str
    reasons: Sequence[str] = ()
    gap: float | None = None
    max_abs_nonmetal_moment: float | None = None
    comparable: bool = True
    """False when the settings of this run differ from the reference run in more than the start."""


@dataclass
class Label:
    accepted: bool | None
    run: str | None
    """The run that gives the gap."""
    category: str
    reasons: list[str]
    gap: float | None
    spin_solution: str
    """``reference``, ``sibling`` (a sibling run is lower in energy), ``undetermined`` or empty."""
    energy_gain: float | None
    """Energy of the label run minus that of the reference run, eV per cell (zero or negative)."""
    n_solutions: int
    gap_min: float | None
    gap_max: float | None
    not_converged: list[str]
    relative_energy: dict[str, float | None]
    lowest_found: str | None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def choose_label(solutions: Sequence[Solution], cfg: DftAcceptanceConfig | None = None) -> Label:
    """The label of one framework from its runs, by the rule of the study (lines 174-210).

    Exactly one run must have the role ``reference``. The decision whether the framework has
    a label is that of the reference run; which run gives the gap is decided by the energies of
    the runs with a converged SCF. Relative energies are given against the lowest of them, and
    are left empty for a run whose energy cannot be compared.
    """
    cfg = cfg or DftAcceptanceConfig()
    references = [s for s in solutions if s.role == "reference"]
    if len(references) != 1:
        raise ValueError(f"a framework needs exactly one reference run, found {len(references)}")
    ref = references[0]
    usable = [s for s in solutions if s.converged is True and s.energy is not None and s.comparable]
    lowest = min(usable, key=lambda s: s.energy) if usable else None  # type: ignore[arg-type, return-value]
    relative: dict[str, float | None] = {
        s.run: (s.energy - lowest.energy if lowest is not None and s in usable else None)  # type: ignore[operator]
        for s in solutions
    }
    gaps = [s.gap for s in usable if s.gap is not None]
    label = Label(
        accepted=ref.accepted,
        run=ref.run if ref.accepted else None,
        category=ref.category,
        reasons=list(ref.reasons),
        gap=ref.gap if ref.accepted else None,
        spin_solution="",
        energy_gain=None,
        n_solutions=len(usable),
        gap_min=min(gaps) if gaps else None,
        gap_max=max(gaps) if gaps else None,
        not_converged=[s.run for s in solutions if s.converged is False],
        relative_energy=relative,
        lowest_found=lowest.run if lowest is not None else None,
    )
    for s in solutions:
        if not s.comparable:
            label.notes.append(f"{s.run}: settings differ from the reference run; its energy is not compared")
    if len(solutions) == 1 or ref.category == NOT_RUN:
        return label
    if ref.converged is not True or ref.energy is None:
        label.spin_solution = "undetermined"
        if ref.accepted:
            label.accepted, label.run, label.gap, label.category = None, None, None, UNDETERMINED
        label.notes.append("the reference run has no converged energy, so the solutions cannot be compared")
        return label
    best = lowest if lowest is not None else ref
    if best is not ref and best.energy < ref.energy - cfg.solution_energy_margin:  # type: ignore[operator]
        label.spin_solution = "sibling"
        label.energy_gain = best.energy - ref.energy  # type: ignore[operator]
        if ref.accepted:
            label.run, label.gap = best.run, best.gap
            moment = best.max_abs_nonmetal_moment
            if moment is not None and moment > cfg.max_ligand_moment:
                label.accepted, label.category, label.run, label.gap = False, LIGAND_MOMENT, None, None
                label.reasons = [
                    f"the lowest solution found ({best.run}) has {moment:.3f} muB on a non-metal atom "
                    f"(limit {cfg.max_ligand_moment:g})"
                ]
            elif label.gap is None:
                label.accepted, label.category, label.run = None, UNDETERMINED, None
                label.reasons = [f"not known: the gap of the lowest solution found ({best.run})"]
    else:
        label.spin_solution = "reference"
        label.energy_gain = 0.0
    return label
