"""The acceptance rule set ``mofal_labels_v1``, the fragile flag and the choice of the label.

Each test states the rule it exercises with its threshold; the numbers are chosen by hand.
"""

from __future__ import annotations

import pytest

from mofsift.describe import failures
from mofsift.dft import rules
from mofsift.dft.config import DftAcceptanceConfig
from mofsift.dft.rules import RuleInput, Solution, choose_label, decide


def good(**changes) -> RuleInput:
    """A run that passes every rule: converged relaxation and static, small change of the cell."""
    values = dict(
        relax_converged_ionic=True,
        relax_converged_electronic=True,
        relax_ionic_steps=12,
        relax_steps_at_nelm=0,
        static_converged_electronic=True,
        static_fmax=0.03,
        relax_fmax=0.04,
        volume_change=-5.0,
        max_angle_change=1.0,
        collapse_reference="generated",
        structure_check_passed=True,
        max_abs_nonmetal_moment=0.05,
        gap=1.2,
        gap_half=1.2,
        gap_unrounded=1.2,
        n_fractional=0,
        moments_uniform=True,
    )
    values.update(changes)
    return RuleInput(**values)


def test_the_rule_set_is_named_and_versioned():
    assert rules.RULE_SET == "mofal_labels_v1" and rules.RULE_SET_VERSION == 1
    assert DftAcceptanceConfig().rule_set == rules.RULE_SET
    assert "scripts/08_parse_dft.py" in rules.RULE_SET_SOURCE
    defaults = DftAcceptanceConfig()
    assert (defaults.max_volume_change, defaults.max_angle_change) == (20.0, 10.0)
    assert (defaults.stopped_max_force, defaults.static_force_limit) == (0.25, 0.05)
    assert (defaults.max_ligand_moment, defaults.solution_energy_margin) == (0.3, 1e-3)
    assert (defaults.occupation_threshold, defaults.occupation_decimals) == (1e-8, 4)


def test_categories_shared_with_the_describe_stage_have_the_same_names():
    shared = {rules.TIMEOUT, rules.ELECTRONIC, rules.GEOMETRY, rules.BACKEND_FAILURE, rules.INTERRUPTED}
    assert shared <= set(failures.CATEGORIES)
    assert set(rules.CATEGORY_PRIORITY) < set(rules.CATEGORIES) and rules.ACCEPTED in rules.CATEGORIES


def test_a_clean_run_is_accepted_and_not_fragile():
    decision = decide(good())
    assert decision.accepted is True and decision.category == "accepted"
    assert decision.reasons == [] and decision.unchecked == [] and decision.categories == []
    assert decision.fragile is False and decision.fragile_reasons == []


def test_a_run_without_output_is_not_run():
    decision = decide(RuleInput(not_run=True))
    assert decision.accepted is None and decision.category == "not_run" and decision.fragile is None


# --------------------------------------------------------------------------- collapse
@pytest.mark.parametrize(
    ("dv", "angle", "excluded"),
    [(-20.0, 10.0, False), (-20.01, 0.0, True), (20.01, 0.0, True), (0.0, 10.01, True), (19.9, 9.9, False)],
)
def test_collapse_or_shear_thresholds(dv, angle, excluded):
    decision = decide(good(volume_change=dv, max_angle_change=angle))
    assert (decision.category == "collapse_or_shear") is excluded
    assert decision.accepted is (not excluded)


def test_collapse_reason_and_adjustable_threshold():
    decision = decide(good(volume_change=-14.8, max_angle_change=24.8))
    assert decision.reasons == [
        "framework collapse or shear: volume -14.8 %, largest angle change 24.8 degrees against the "
        "generated structure (limits 20 % and 10 degrees)"
    ]
    assert (
        decide(good(volume_change=-14.8), DftAcceptanceConfig(max_volume_change=10)).category
        == "collapse_or_shear"
    )
    assert decide(good(volume_change=-14.8), DftAcceptanceConfig(max_volume_change=15)).accepted is True


def test_an_unknown_change_of_the_cell_is_reported_not_assumed():
    decision = decide(good(volume_change=None, max_angle_change=None))
    assert decision.accepted is True  # the parser of the study applies the rule only when it can
    assert decision.unchecked == ["change of the cell against the reference structure"]


# ------------------------------------------------------------------------- relaxation
def test_relaxation_without_ionic_convergence():
    decision = decide(good(relax_converged_ionic=False))
    assert decision.accepted is False and decision.category == "geometry_nonconvergence"
    assert decision.reasons == ["relaxation not converged (no ionic convergence)"]
    assert "relaxation without ionic convergence (not converged)" in decision.fragile_reasons


@pytest.mark.parametrize(("fmax", "accepted"), [(0.25, True), (0.251, False), (0.082, True)])
def test_a_relaxation_stopped_by_hand_is_judged_by_its_last_force(fmax, accepted):
    decision = decide(good(relax_converged_ionic=False, relax_stopped=True, relax_fmax=fmax))
    assert decision.accepted is accepted
    assert "relaxation without ionic convergence (stopped by hand)" in decision.fragile_reasons
    if not accepted:
        assert "stopped by hand with a largest force of 0.251 eV/angstrom, above 0.25" in decision.reasons[0]


def test_a_stopped_relaxation_without_forces_is_undetermined():
    decision = decide(good(relax_converged_ionic=None, relax_stopped=True, relax_fmax=None))
    assert decision.accepted is None and decision.category == "undetermined"
    assert decision.reasons == [
        "not known: the last forces of the relaxation stopped by hand (OUTCAR of the relaxation)"
    ]
    assert decision.fragile is True  # stopped by hand is known, whatever the forces were


def test_ionic_convergence_that_no_file_states_is_undetermined():
    decision = decide(good(relax_converged_ionic=None))
    assert decision.accepted is None and "OUTCAR or RELAX_DONE" in decision.reasons[0]
    assert decision.fragile is None and decision.fragile_unchecked == ["ionic convergence of the relaxation"]


def test_unconverged_last_scf_of_a_relaxation_and_its_exception():
    # accepted when the converged static calculation has no force above 0.05 eV/angstrom
    ok = decide(good(relax_converged_electronic=False, static_fmax=0.048))
    assert ok.accepted is True and ok.relax_scf_checked_by_static
    assert "accepted through the static forces" in ok.fragile_reasons[0] and ok.fragile is True
    assert decide(good(relax_converged_electronic=False, static_fmax=0.05)).accepted is True
    bad = decide(
        good(relax_converged_electronic=False, static_fmax=0.051, relax_steps_at_nelm=1, relax_ionic_steps=1)
    )
    assert bad.accepted is False and bad.category == "electronic_nonconvergence"
    assert bad.reasons == [
        "relaxation not converged (the last SCF cycle used all NELM steps)",
        "the SCF cycle used all NELM steps in 1 of 1 ionic steps",
    ]
    unknown = decide(good(relax_converged_electronic=False, static_fmax=None))
    assert unknown.accepted is None and "forces of the static calculation" in unknown.reasons[0]
    # the exception needs a converged static calculation and an ionically converged relaxation
    assert decide(good(relax_converged_electronic=False, static_converged_electronic=False)).accepted is False
    both = decide(good(relax_converged_electronic=False, relax_converged_ionic=False))
    assert both.categories == ["electronic_nonconvergence", "geometry_nonconvergence"]
    assert both.category == "electronic_nonconvergence"


def test_unreadable_stages():
    decision = decide(
        good(relax_problem="OSZICAR holds no finished ionic step", static_problem="no output file")
    )
    assert decision.accepted is False and decision.category == "incomplete"
    assert decision.reasons == [
        "relaxation unreadable: OSZICAR holds no finished ionic step",
        "static unreadable: no output file",
    ]
    only_relax = decide(good(has_static_stage=False))
    assert only_relax.category == "incomplete" and "no static stage" in only_relax.reasons[0]


# ----------------------------------------------------------------------------- static
def test_static_scf_structure_and_ligand_moment():
    scf = decide(good(static_converged_electronic=False))
    assert scf.category == "electronic_nonconvergence" and scf.reasons == ["static SCF not converged"]
    assert decide(good(static_converged_electronic=None)).accepted is None
    broken = decide(good(structure_check_passed=False, structure_check_reasons="2 connected components"))
    assert broken.category == "structure_check_failed" and "2 connected components" in broken.reasons[0]
    radical = decide(good(max_abs_nonmetal_moment=0.31))
    assert radical.category == "ligand_moment" and "0.310 muB (limit 0.3)" in radical.reasons[0]
    assert decide(good(max_abs_nonmetal_moment=0.30)).accepted is True
    assert (
        decide(good(max_abs_nonmetal_moment=0.31), DftAcceptanceConfig(max_ligand_moment=0.5)).accepted
        is True
    )


def test_checks_that_could_not_be_made_are_listed():
    decision = decide(good(structure_check_passed=None, max_abs_nonmetal_moment=None, moments_uniform=None))
    assert decision.accepted is True
    assert decision.unchecked == [
        "structural checks of the final structure",
        "magnetic moments on non-metal atoms (OUTCAR)",
    ]
    assert decision.fragile is None and decision.fragile_unchecked == [
        "uniformity of the metal moments (OUTCAR)"
    ]


def test_a_sibling_run_is_judged_on_its_static_stage():
    decision = decide(
        good(has_relax_stage=False, relax_converged_ionic=None, relax_converged_electronic=None)
    )
    assert decision.accepted is True and decision.fragile is False


# ---------------------------------------------------- why incomplete, and the priority
def test_timeout_backend_failure_and_interruption_explain_an_unfinished_run():
    unfinished = dict(relax_converged_ionic=None, static_problem="no output file")
    timeout = decide(good(timeout=True, interrupted=True, **unfinished))
    assert timeout.category == "timeout" and timeout.categories == ["timeout", "incomplete"]
    assert "the scheduler stopped the job at its time limit" in timeout.reasons
    crash = decide(good(backend_error="ZBRENT: fatal", **unfinished))
    assert crash.category == "backend_failure" and "VASP stopped with: ZBRENT: fatal" in crash.reasons
    cut = decide(good(interrupted=True, **unfinished))
    assert cut.category == "interrupted"
    # a finished, accepted run is not excluded because an old log mentions a time limit
    assert decide(good(timeout=True, interrupted=True)).accepted is True


def test_priority_and_the_note_of_an_exclusion_by_hand():
    decision = decide(
        good(
            excluded_note="framework shear in DFT relaxation",
            relax_converged_ionic=False,
            static_problem="no output file",
            volume_change=-14.8,
            max_angle_change=24.8,
        )
    )
    assert decision.accepted is False and decision.category == "collapse_or_shear"
    assert decision.categories == [
        "collapse_or_shear",
        "geometry_nonconvergence",
        "incomplete",
        "excluded_by_user",
    ]
    assert decision.reasons[0] == "excluded: framework shear in DFT relaxation"
    only_note = decide(good(excluded_note="not needed"))
    assert only_note.accepted is False and only_note.category == "excluded_by_user"
    assert (
        rules.CATEGORY_PRIORITY[0] == "collapse_or_shear"
        and rules.CATEGORY_PRIORITY[-1] == "excluded_by_user"
    )


# ----------------------------------------------------------------------------- fragile
def test_fragile_cases_are_flagged_and_change_no_decision():
    decision = decide(
        good(
            gap=0.0647,
            gap_half=0.0647,
            gap_unrounded=0.0023,
            n_fractional=0,
            moments_uniform=False,
            moments_uniform_detail="Co: 1.03 to 2.57 muB",
        )
    )
    assert decision.accepted is True and decision.fragile is True
    assert decision.fragile_reasons == [
        "gap of 0.0647 eV, below 0.1 eV",
        "the gap is 0.0023 eV with unrounded occupations",
        "spin state not uniform over the metal atoms (Co: 1.03 to 2.57 muB)",
    ]
    partly = decide(good(gap=0.5, gap_half=0.35, gap_unrounded=0.5, n_fractional=11))
    assert partly.fragile_reasons == [
        "11 state(s) with a fractional occupation",
        "the gap is 0.3500 eV with a threshold of 0.5",
    ]
    assert decide(good(gap=0.1, gap_half=0.1, gap_unrounded=0.1)).fragile is False  # "below 0.1 eV"
    wide = DftAcceptanceConfig(fragile_gap_margin=0.5)
    assert decide(good(gap=0.3, gap_half=0.3, gap_unrounded=0.3), wide).fragile is True
    assert decide(good(gap=1.2, gap_half=1.2009)).fragile is False  # within 1 meV
    assert decide(good(gap=1.2, gap_half=1.2011)).fragile is True
    rejected = decide(good(gap=0.01, static_converged_electronic=False))
    assert rejected.accepted is False and rejected.fragile is True
    no_gap = decide(good(gap=None))
    assert no_gap.fragile is None and no_gap.fragile_unchecked == ["gap and occupations (EIGENVAL)"]


# ------------------------------------------------------------- the label of a framework
def _solution(run, energy, gap, role="sibling", converged=True, accepted=True, **more):
    category = "accepted" if accepted else "electronic_nonconvergence"
    return Solution(
        run=run,
        role=role,
        energy=energy,
        converged=converged,
        accepted=accepted,
        category=category,
        gap=gap,
        **more,
    )


def test_the_lowest_converged_solution_gives_the_gap():
    label = choose_label(
        [
            _solution("fm", -522.64069, 0.2264, role="reference"),
            _solution("afm", -522.64069, 0.2263),
            _solution("afmbs", -523.07225, 0.6866),
        ]
    )
    assert label.accepted is True and label.run == "afmbs" and label.gap == 0.6866
    assert label.spin_solution == "sibling" and label.energy_gain == pytest.approx(-0.43156)
    assert label.lowest_found == "afmbs" and label.n_solutions == 3
    assert label.relative_energy["fm"] == pytest.approx(0.43156) and label.relative_energy["afmbs"] == 0.0
    assert (label.gap_min, label.gap_max) == (0.2263, 0.6866)


def test_a_solution_must_be_lower_by_more_than_the_margin():
    runs = [_solution("fm", -100.0, 0.76, role="reference"), _solution("afmbs", -100.001, 0.80)]
    kept = choose_label(runs)  # lower by exactly 1e-3: not "more than"
    assert kept.run == "fm" and kept.spin_solution == "reference" and kept.energy_gain == 0.0
    assert kept.lowest_found == "afmbs"  # reported all the same
    runs[1] = _solution("afmbs", -100.0011, 0.80)
    assert choose_label(runs).run == "afmbs"
    assert choose_label(runs, DftAcceptanceConfig(solution_energy_margin=0.01)).run == "fm"


def test_unconverged_and_incomparable_runs_do_not_give_the_label():
    label = choose_label(
        [
            _solution("fm", -474.07331, 0.0351, role="reference"),
            _solution("afmbs", -480.0, 0.0579, converged=False, accepted=False),
            _solution("flip_1", -490.0, 0.2, comparable=False),
        ]
    )
    assert label.run == "fm" and label.not_converged == ["afmbs"] and label.n_solutions == 1
    assert label.relative_energy == {"fm": 0.0, "afmbs": None, "flip_1": None}
    assert label.notes == ["flip_1: settings differ from the reference run; its energy is not compared"]


def test_no_label_without_a_converged_reference_run():
    label = choose_label(
        [
            _solution("fm", -745.66394, 0.0219, role="reference", converged=False, accepted=False),
            _solution("afmbs", -731.76847, 0.6232),
        ]
    )
    assert label.accepted is False and label.run is None and label.gap is None
    assert label.spin_solution == "undetermined" and label.category == "electronic_nonconvergence"
    assert label.lowest_found == "afmbs"  # the only converged solution, and not a label


def test_ligand_moment_in_the_lowest_solution_removes_the_label():
    label = choose_label(
        [
            _solution("fm", -10.0, 0.5, role="reference"),
            _solution("afm", -10.5, 0.9, max_abs_nonmetal_moment=0.45),
        ]
    )
    assert label.accepted is False and label.category == "ligand_moment" and label.gap is None
    assert "the lowest solution found (afm) has 0.450 muB on a non-metal atom" in label.reasons[0]


def test_one_run_and_bad_input():
    single = choose_label([_solution("fm", -1.0, 2.0, role="reference")])
    assert single.run == "fm" and single.gap == 2.0 and single.spin_solution == ""
    rejected = choose_label([_solution("fm", -1.0, 2.0, role="reference", accepted=False)])
    assert rejected.accepted is False and rejected.run is None and rejected.gap is None
    with pytest.raises(ValueError, match="exactly one reference run"):
        choose_label([_solution("a", -1.0, 1.0), _solution("b", -1.0, 1.0)])


def test_a_static_run_without_a_gap_gives_no_label():
    decision = decide(good(gap=None))
    assert decision.accepted is None and decision.category == "undetermined"
    assert decision.reasons == ["not known: the gap (EIGENVAL)"]


def test_the_lowest_solution_without_a_gap_leaves_the_label_undetermined():
    ref = Solution("fm", "reference", -10.0, True, True, "accepted", gap=0.5)
    low = Solution("afm", "sibling", -10.5, True, None, "undetermined", gap=None)
    label = choose_label([ref, low])
    assert label.accepted is None and label.gap is None and label.category == "undetermined"
    assert "the gap of the lowest solution found (afm)" in label.reasons[0]
