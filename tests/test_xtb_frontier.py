"""xTB frontier descriptors: the legacy rule, the occupation classes and stored results.

No tblite here: the functions under test take the level energies and occupations of one
calculation. The numbers can be checked by hand: the regression levels are -0.2, -0.19, -0.1
and 0.0 hartree, that is -5.4423, -5.1702, -2.7211 and 0.0 eV (1 hartree = 27.211386 eV).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mofsift import runner  # noqa: F401  (importing the stages registers their columns)
from mofsift.columns import COLUMN_INFO, STATUS_COLUMNS
from mofsift.describe import xtb
from mofsift.export.bundle import notices
from mofsift.io.tables import column_types

LEVELS = [-0.2, -0.19, -0.1, 0.0]  # hartree
A = [2.0, 1.0, 1.0, 0.0]
B = [2.0, 1.00001, 0.99999, 0.0]  # A with occupation noise of 1e-5
CLASS_COLUMNS = [c for c in xtb.OPTIONAL_COLUMNS if c != "xtb_occupation_sensitivity"]
TOL = xtb.OCCUPATION_TOLERANCE


def _legacy_reference(energies, occupations):
    """Algorithm 1 of mofsift, written out again: what stored tables and the reference study hold."""
    e = np.atleast_2d(np.asarray(energies, dtype=float))
    occ = np.atleast_2d(np.asarray(occupations, dtype=float)).reshape(e.shape)
    filled = occ > 0.5 * occ.max()
    homo = max(ei[fi].max() for ei, fi in zip(e, filled, strict=True) if fi.any())
    lumo = min(ei[~fi].min() for ei, fi in zip(e, filled, strict=True) if (~fi).any())
    ev = 27.211386245988
    return round(float((lumo - homo) * ev), 4), round(float(homo * ev), 4), round(float(lumo * ev), 4)


def _describe(occupations, unpaired, energies=LEVELS, spin="high_spin", symbols=("C", "H")):
    values = xtb.descriptors(energies, occupations, symbols=symbols, unpaired=unpaired, spin=spin)
    return values, values.pop("stored_extra")


def _aufbau(rng, n=30, smear=0.0):
    """Sorted random levels with occupations that fall with the energy (filled, then singly, then empty)."""
    energies = np.sort(rng.uniform(-1.0, 0.5, n))
    n_filled, n_singly = int(rng.integers(1, n - 6)), int(rng.integers(0, 5))
    occ = np.array([2.0] * n_filled + [1.0] * n_singly + [0.0] * (n - n_filled - n_singly))
    if smear:
        occ = np.clip(occ + rng.uniform(-smear, smear, n), 0.0, 2.0)
    return energies, occ, n_singly


# ------------------------------------------------------------ the legacy rule
def test_regression_vectors_of_the_legacy_gap():
    # A and B differ by 1e-5 in two occupations and by 2.18 eV in the legacy gap
    assert xtb.frontier_levels(LEVELS, A) == (0.27211386245988023, -5.4422772491976, -5.17016338673772)
    assert xtb.frontier_levels(LEVELS, B) == (2.4490247621389196, -5.17016338673772, -2.7211386245988)
    a, _ = _describe(A, 2)
    b, _ = _describe(B, 2)
    assert (a["xtb_gap"], a["xtb_homo"], a["xtb_lumo"]) == (0.2721, -5.4423, -5.1702)
    assert (b["xtb_gap"], b["xtb_homo"], b["xtb_lumo"]) == (2.449, -5.1702, -2.7211)


def test_the_occupation_classes_do_not_see_that_noise():
    a, _ = _describe(A, 2)
    b, _ = _describe(B, 2)
    assert {c: a[c] for c in CLASS_COLUMNS} == {c: b[c] for c in CLASS_COLUMNS}
    assert a["xtb_frontier_separation"] == 5.4423  # 0.0 - (-5.4423): doubly occupied to empty
    assert a["xtb_filled_to_singly_separation"] == 0.2721  # -5.1702 - (-5.4423)
    assert a["xtb_singly_to_empty_separation"] == 2.7211  # 0.0 - (-2.7211)
    assert a["xtb_gap_closed_shell"] is None and a["xtb_fractional_occupation_flag"] is False
    assert a["xtb_reliability"] == "limited"
    assert a["xtb_reliability_reason"] == (
        "2 unpaired electrons imposed in 2 singly occupied levels: "
        "xtb_gap is a spacing set by its occupation threshold, not a HOMO-LUMO gap"
    )
    # the legacy gap with its threshold at 0.95 is 2.7211 (singly occupied to empty) and at 1.05
    # it is 0.2721 (doubly to singly occupied); the reported one lies 2.4490 (A) or 2.1770 (B) away
    assert a["xtb_occupation_sensitivity"] == 2.449
    assert b["xtb_occupation_sensitivity"] == 2.177


@pytest.mark.parametrize(
    ("occupations", "unpaired", "expected"),
    [
        # closed shell: every column is the same separation, -2.7211 - (-5.1702)
        ([2, 2, 0, 0], 0, ("ok", 2.4491, 2.4491, None, None, False, 0.0)),
        # two levels share two electrons through smearing: no closed-shell gap; the legacy
        # threshold still separates the two sides of the Fermi level
        ([2, 1.6, 0.4, 0], 0, ("limited", None, 5.4423, None, None, True, 0.0)),
        # two half-filled levels without imposed unpaired electrons
        ([2, 1.01, 0.99, 0], 0, ("unreliable", None, 5.4423, 0.2721, 2.7211, False, 2.177)),
        # one unpaired electron shared by two levels (the pi* pair of NO)
        ([2, 2, 0.5, 0.5], 1, ("unreliable", None, None, None, None, True, 0.0)),
        # occupations of a spin-polarised kind: at most one electron per level
        ([1, 1, 0, 0], 2, ("limited", None, None, None, 2.4491, False, 0.0)),
        # more unpaired electrons imposed than levels hold one electron
        ([2, 1.5, 1.5, 0], 3, ("unreliable", None, 5.4423, None, None, True, 0.0)),
    ],
)
def test_synthetic_occupation_patterns(occupations, unpaired, expected):
    values, _ = _describe(occupations, unpaired)
    assert (
        values["xtb_reliability"],
        values["xtb_gap_closed_shell"],
        values["xtb_frontier_separation"],
        values["xtb_filled_to_singly_separation"],
        values["xtb_singly_to_empty_separation"],
        values["xtb_fractional_occupation_flag"],
        values["xtb_occupation_sensitivity"],
    ) == expected
    legacy = (values["xtb_gap"], values["xtb_homo"], values["xtb_lumo"])
    assert legacy == _legacy_reference(LEVELS, occupations)


def test_reasons_say_what_was_found():
    assert _describe([2, 2, 0, 0], 0)[0]["xtb_reliability_reason"] == (
        "closed shell: no unpaired electrons, every level filled or empty within 0.05 electron"
    )
    assert _describe([2, 1.6, 0.4, 0], 0)[0]["xtb_reliability_reason"] == (
        "2 levels with fractional occupation (0.400 to 1.600): the frontier depends on the electronic "
        "temperature; xtb_gap separates the levels on either side of the Fermi level"
    )
    assert _describe([2, 1.01, 0.99, 0], 0)[0]["xtb_reliability_reason"] == (
        "2 levels with one electron for 0 imposed unpaired electrons"
    )
    assert _describe([2, 2, 0.5, 0.5], 1)[0]["xtb_reliability_reason"] == (
        "2 levels with fractional occupation (0.500 to 0.500): the frontier depends on the electronic "
        "temperature; no empty level; 1 unpaired electron imposed: xtb_gap is not a HOMO-LUMO gap"
    )


def test_legacy_values_are_those_of_algorithm_1():
    rng = np.random.default_rng(7)
    for _ in range(300):
        energies, occ, n_singly = _aufbau(rng, smear=float(rng.choice([0.0, 1e-5, 0.3])))
        values, _ = _describe(occ, n_singly, energies=energies)
        assert (values["xtb_gap"], values["xtb_homo"], values["xtb_lumo"]) == _legacy_reference(energies, occ)
        assert values["xtb_unpaired_electrons"] == n_singly
    # the legacy rule also takes two spin channels; the classes do not, and say so
    two = xtb.descriptors(
        [[-0.3, -0.2, 0.1], [-0.25, -0.1, 0.2]],
        [[1, 1, 0], [1, 0, 0]],
        symbols=["O", "O"],
        unpaired=1,
        spin="low_spin",
    )
    assert (two["xtb_gap"], two["xtb_homo"], two["xtb_lumo"]) == _legacy_reference(
        [[-0.3, -0.2, 0.1], [-0.25, -0.1, 0.2]], [[1, 1, 0], [1, 0, 0]]
    )
    assert two["xtb_reliability"] == "not_assessed" and two["xtb_frontier_separation"] is None
    assert "not one spin-restricted set" in two["xtb_reliability_reason"]


def test_new_gaps_are_differences_of_the_reported_edges():
    """Audit 5d: a gap rounded on its own can differ by 0.0001 eV from the difference of the rounded edges."""
    rng = np.random.default_rng(11)
    differ = 0
    for _ in range(2000):
        energies = np.sort(rng.uniform(-0.6, 0.1, 6))
        values, _ = _describe([2, 2, 2, 0, 0, 0], 0, energies=energies)
        gap = round(values["xtb_lumo"] - values["xtb_homo"], 4)
        assert values["xtb_gap_closed_shell"] == gap == values["xtb_frontier_separation"]
        assert abs(values["xtb_gap"] - gap) <= 1.0001e-4  # the legacy gap is left as it was
        differ += values["xtb_gap"] != gap
    assert 300 < differ < 700  # about a quarter of the cases, as measured in the audit


# ------------------------------------------------------- failure modes
@pytest.mark.parametrize("occupations", [[2, 2, 2, 2], [0, 0, 0, 0], [1, 1, 1, 1]])
def test_levels_that_cannot_be_separated_fail_as_before(occupations):
    with pytest.raises(ValueError, match="cannot separate occupied from empty levels"):
        _describe(occupations, 0)
    with pytest.raises(ValueError, match="cannot separate occupied from empty levels"):
        xtb.descriptors([-0.2], occupations[:1], symbols=["He"], unpaired=0, spin="low_spin")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_levels_are_rejected(bad):
    with pytest.raises(ValueError, match="non-finite orbital energies"):
        _describe(A, 2, energies=[-0.2, bad, -0.1, 0.0])
    with pytest.raises(ValueError, match="non-finite orbital occupations"):
        _describe([2.0, bad, 1.0, 0.0], 2)
    with pytest.raises(ValueError, match="non-finite"):
        xtb.frontier_descriptors([-5.0, bad], [2, 0], unpaired=0, legacy_homo=-5.0, legacy_lumo=0.0)


def test_occupations_that_are_not_spin_restricted_are_not_classified():
    with pytest.raises(ValueError, match="outside 0 to 2"):
        xtb.occupation_classes([2.0, 2.2, 0.0])
    with pytest.raises(ValueError, match="outside 0 to 2"):
        xtb.occupation_classes([2.0, -0.1, 0.0])
    for tolerance in (0.0, 0.5, -0.1):
        with pytest.raises(ValueError, match="tolerance"):
            xtb.occupation_classes([2.0, 0.0], tolerance)
    with pytest.raises(ValueError, match="one set of levels"):
        xtb.frontier_descriptors([[-5.0, 0.0]], [[2, 0]], unpaired=0, legacy_homo=-5.0, legacy_lumo=0.0)
    # the row keeps its legacy values and says why nothing else was derived
    values, extra = _describe([2.4, 1.0, 0.0, 0.0], 0)
    assert values["xtb_gap"] == _legacy_reference(LEVELS, [2.4, 1.0, 0.0, 0.0])[0]
    assert values["xtb_reliability"] == "not_assessed"
    assert "outside 0 to 2" in values["xtb_reliability_reason"]
    assert values["xtb_frontier_separation"] is None and extra["occupations"] == [2.4, 1.0, 0.0, 0.0]


# ----------------------------------------------- properties of the classes
def test_degenerate_cases_of_the_classification():
    def counts(occupations):
        return tuple(xtb.occupation_classes(occupations).counts().values())

    # (filled, singly occupied, fractional, empty)
    assert counts([2, 2, 2]) == (3, 0, 0, 0)
    assert counts([0, 0]) == (0, 0, 0, 2)
    assert counts([1, 1, 1]) == (0, 3, 0, 0)
    assert counts([1.5]) == (0, 0, 1, 0)
    assert counts([]) == (0, 0, 0, 0)
    # the limits are inclusive
    assert counts([2 - TOL, TOL, 1 + TOL, 1 - TOL, 1.5]) == (1, 2, 1, 1)
    # without a filled or an empty level there is no separation, and nothing is invented
    for occupations in ([2, 2, 2], [0, 0, 0], [1, 1, 1], [2]):
        energies = [-9.0, -8.0, -7.0][: len(occupations)]
        out = xtb.frontier_descriptors(energies, occupations, unpaired=0, legacy_homo=-8.0, legacy_lumo=-7.0)
        assert out["xtb_frontier_separation"] is None and out["xtb_gap_closed_shell"] is None
        assert out["xtb_occupation_sensitivity"] is None and out["xtb_reliability"] == "unreliable"
        assert (
            "xtb_gap is undefined when its occupation threshold moves by 0.05"
            in (out["xtb_reliability_reason"])
        )


def test_every_level_is_in_exactly_one_class_and_the_classes_grow_with_the_tolerance():
    rng = np.random.default_rng(3)
    tolerances = [1e-6, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.49]
    for _ in range(200):
        spread = rng.choice([1e-6, 0.01, 0.2])
        occ = np.clip(rng.choice([0.0, 1.0, 2.0], 40) + rng.normal(0, spread, 40), 0, 2)
        previous = None
        for tolerance in tolerances:
            cls = xtb.occupation_classes(occ, tolerance)
            masks = np.array([cls.filled, cls.singly, cls.fractional, cls.empty])
            assert (masks.sum(axis=0) == 1).all()
            if previous is not None:  # filled, singly occupied and empty only gain levels
                assert (previous.filled <= cls.filled).all() and (previous.empty <= cls.empty).all()
                assert (previous.singly <= cls.singly).all() and (cls.fractional <= previous.fractional).all()
            previous = cls


def test_the_frontier_separation_never_grows_with_the_tolerance():
    rng = np.random.default_rng(5)
    for _ in range(200):
        energies, occ, n_singly = _aufbau(rng, smear=0.3)
        occ = np.sort(occ)[::-1]  # occupied in order of energy
        previous = None
        for tolerance in (1e-4, 1e-3, 0.01, 0.05, 0.1, 0.3):
            out = xtb.frontier_descriptors(
                energies, occ, unpaired=n_singly, legacy_homo=-1.0, legacy_lumo=0.0, tolerance=tolerance
            )
            sep = out["xtb_frontier_separation"]
            if previous is not None:
                assert sep is not None and sep <= previous
            if sep is not None:
                previous = sep


def test_the_order_of_the_levels_does_not_matter():
    rng = np.random.default_rng(9)
    for _ in range(100):
        energies, occ, n_singly = _aufbau(rng, smear=float(rng.choice([0.0, 1e-5, 0.2])))
        shuffled = rng.permutation(len(occ))
        assert _describe(occ, n_singly, energies=energies) == _describe(
            occ[shuffled], n_singly, energies=energies[shuffled]
        )
        kwargs = {"unpaired": n_singly, "legacy_homo": -3.0, "legacy_lumo": -1.0}
        assert xtb.frontier_descriptors(energies * 27.2, occ, **kwargs) == xtb.frontier_descriptors(
            energies[shuffled] * 27.2, occ[shuffled], **kwargs
        )


def test_noise_below_the_tolerance_changes_nothing_but_the_legacy_gap():
    rng = np.random.default_rng(13)
    noise = 1e-3  # fifty times below the tolerance, ten thousand times above the measured noise
    legacy_moved = 0
    for _ in range(200):
        energies, occ, n_singly = _aufbau(rng)
        noisy = occ + rng.uniform(-noise, noise, len(occ))
        noisy[occ == 2.0] = np.minimum(noisy[occ == 2.0], 2.0)  # an occupation cannot exceed 2
        noisy[occ == 0.0] = np.abs(noisy[occ == 0.0])
        clean, _ = _describe(occ, n_singly, energies=energies)
        moved, _ = _describe(noisy, n_singly, energies=energies)
        assert {c: clean[c] for c in CLASS_COLUMNS} == {c: moved[c] for c in CLASS_COLUMNS}
        legacy_moved += clean["xtb_gap"] != moved["xtb_gap"]
        if n_singly == 0:  # closed shell: the legacy gap does not move either, and says so
            assert clean["xtb_gap"] == moved["xtb_gap"] and moved["xtb_occupation_sensitivity"] == 0.0
        else:
            assert moved["xtb_occupation_sensitivity"] > 0.0
    assert legacy_moved > 50  # with singly occupied levels the legacy gap follows the noise


def test_the_sensitivity_is_zero_exactly_when_no_occupation_is_near_the_threshold():
    rng = np.random.default_rng(17)
    for _ in range(200):
        energies, occ, n_singly = _aufbau(rng, n=20)
        occ = occ.copy()
        if rng.random() < 0.5 and n_singly:  # move the singly occupied levels out of the band
            occ[occ == 1.0] = rng.choice([1.3, 0.7])
        values, _ = _describe(occ, n_singly, energies=energies)
        near = bool(((occ > 1 - TOL) & (occ <= 1 + TOL)).any())
        assert (values["xtb_occupation_sensitivity"] > 0.0) == near


def test_levels_not_occupied_in_order_of_energy_give_no_separation():
    # a filled level above a singly occupied one
    out = xtb.frontier_descriptors(
        [-9.0, -8.0, -7.0, -6.0], [1, 2, 0, 0], unpaired=1, legacy_homo=-8.0, legacy_lumo=-9.0
    )
    assert out["xtb_frontier_separation"] is None and out["xtb_filled_to_singly_separation"] is None
    assert out["xtb_reliability"] == "unreliable"
    assert "the levels are not occupied in order of energy" in out["xtb_reliability_reason"]


# ------------------------------------------------------- spin assumption
def test_spin_assumption_names_the_metals_without_a_rule():
    assert xtb.metals_without_spin_rule(["Zn", "O", "C", "H", "Mg", "Al", "Cd"]) == ()
    assert xtb.metals_without_spin_rule(["Cu", "Fe", "Mn", "Co", "Ni"]) == ()
    assert xtb.metals_without_spin_rule(["Zr", "Cr", "Cr", "Gd", "Cu", "O"]) == ("Cr", "Gd", "Zr")
    assert xtb.spin_assumption("high_spin", ["Zn", "O"]) == "high_spin"
    assert xtb.spin_assumption("high_spin", ["Zr", "Cr", "Cu", "O"]) == "high_spin; no rule for Cr+Zr"
    assert xtb.spin_assumption("low_spin", ["Cr", "O"]) == "low_spin"
    with pytest.raises(ValueError):
        xtb.spin_assumption("sideways", ["H"])
    # the rule counts such metals with zero unpaired electrons; the row says so
    assert xtb.unpaired_electrons(["Cr", "Cr", "O"], [24, 24, 8], "high_spin") == 0
    values, extra = _describe([2, 2, 0, 0], 0, symbols=["Cr", "Cr", "O"])
    assert values["xtb_spin_assumption"] == "high_spin; no rule for Cr"
    assert values["xtb_reliability"] == "ok" and values["xtb_reliability_reason"].endswith(
        "; no spin rule for Cr (zero unpaired electrons assumed for these metals)"
    )
    assert extra["metals_without_spin_rule"] == ["Cr"] and extra["spin"] == "high_spin"
    low, _ = _describe([2, 2, 0, 0], 0, spin="low_spin", symbols=["Cr", "O"])
    assert low["xtb_spin_assumption"] == "low_spin"


# ------------------------------------------------------- stored results
def test_stored_extra_is_enough_to_derive_the_columns_again():
    rng = np.random.default_rng(21)
    for _ in range(100):
        energies, occ, n_singly = _aufbau(rng, n=80, smear=float(rng.choice([0.0, 1e-5, 1e-3, 0.2])))
        occ = np.sort(occ)[::-1]
        values, extra = _describe(occ, n_singly, energies=energies)
        assert json.loads(json.dumps(extra)) == extra and json.loads(json.dumps(values)) == values
        again = xtb.recompute_from_stored(values, extra)
        assert again == {c: values[c] for c in xtb.OPTIONAL_COLUMNS}
        # the window leaves out only levels with occupation 2 below it and 0 above it
        start, n_stored = extra["window_start"], len(extra["occupations"])
        rounded = np.round(occ, 6)
        assert (rounded[:start] == 2.0).all() and (rounded[start + n_stored :] == 0.0).all()
        assert extra["n_levels"] == 80 and extra["n_electrons"] == round(float(occ.sum()), 6)
        assert extra["energies_ev"] == sorted(extra["energies_ev"])
        # so another tolerance can be applied to the stored levels later
        for tolerance in (1e-4, 0.01, 0.2):
            kwargs = {
                "unpaired": n_singly,
                "legacy_homo": values["xtb_homo"],
                "legacy_lumo": values["xtb_lumo"],
                "max_occupation": extra["max_occupation"],
                "tolerance": tolerance,
            }
            assert xtb.frontier_descriptors(extra["energies_ev"], extra["occupations"], **kwargs) == (
                xtb.frontier_descriptors(np.sort(energies) * xtb.HARTREE_TO_EV, rounded, **kwargs)
            )


def test_stored_extra_of_the_regression_vector():
    _, extra = _describe(B, 2)
    assert extra == {
        "algorithm_version": 3,
        "occupation_tolerance": 0.05,
        "spin": "high_spin",
        "metals_without_spin_rule": [],
        "n_levels": 4,
        "n_electrons": 4.0,
        "max_occupation": 2.0,
        "window_start": 0,
        "energies_ev": [-5.4423, -5.1702, -2.7211, 0.0],
        "occupations": [2.0, 1.00001, 0.99999, 0.0],
    }


def test_the_stored_window_is_bounded():
    n = 400
    energies = np.linspace(-1.0, 0.5, n)
    occ = np.array([2.0] * 50 + [1.0] * 300 + [0.0] * 50)  # 300 singly occupied levels
    values, extra = _describe(occ, 300, energies=energies)
    assert extra["energies_ev"] is None and extra["occupations"] is None and extra["window_start"] is None
    assert extra["levels_not_stored"] == "more than 256 levels are neither full nor empty"
    # the columns are still computed, from all levels
    assert values["xtb_reliability"] == "limited" and values["xtb_frontier_separation"] is not None
    with pytest.raises(ValueError, match="were not stored: more than 256 levels"):
        xtb.recompute_from_stored(values, extra)
    # an ordinary case stores a handful of levels around the frontier
    occ = np.array([2.0] * 190 + [1.0] * 12 + [0.0] * 198)
    _, extra = _describe(occ, 12, energies=energies)
    assert extra["window_start"] == 186 and len(extra["occupations"]) == 20 <= xtb.MAX_STORED_LEVELS


def test_upgrade_of_a_result_stored_by_algorithm_1():
    settings = xtb.settings("GFN1-xTB", True, "high_spin", 500.0, 500)
    legacy = {"xtb_gap": 0.0253, "xtb_homo": -10.1668, "xtb_lumo": -10.1415, "xtb_unpaired_electrons": 12}
    stored = {"key": "k", "status": "ok", "values": dict(legacy), "settings": settings, "seconds": 14.5}
    before = json.dumps(stored, sort_keys=True)
    out = xtb.upgrade_stored(stored["values"], stored)
    assert json.dumps(stored, sort_keys=True) == before  # the record is not changed
    assert set(out) == {*xtb.COLUMNS, *xtb.OPTIONAL_COLUMNS}
    assert {c: out[c] for c in xtb.COLUMNS} == legacy  # legacy values untouched
    assert out["xtb_spin_assumption"] == "high_spin; metals without a rule were not recorded"
    assert out["xtb_reliability"] == "not_assessed"
    assert out["xtb_reliability_reason"] == (
        "computed by an earlier version of the xTB sub-stage (algorithm 1): the level occupations "
        "were not stored; 12 unpaired electrons imposed: xtb_gap is not a HOMO-LUMO gap"
    )
    needs_levels = [
        "xtb_gap_closed_shell",
        "xtb_frontier_separation",
        "xtb_filled_to_singly_separation",
        "xtb_singly_to_empty_separation",
        "xtb_fractional_occupation_flag",
        "xtb_occupation_sensitivity",
    ]
    assert all(out[c] is None for c in needs_levels)  # missing, never zero
    assert xtb.upgrade_stored(out, stored) == out  # upgrading twice changes nothing

    closed = {"xtb_gap": 2.8622, "xtb_homo": -12.3987, "xtb_lumo": -9.5365, "xtb_unpaired_electrons": 0}
    low = {**stored, "values": closed, "settings": {**settings, "spin": "low_spin"}}
    out = xtb.upgrade_stored(closed, low)
    assert out["xtb_spin_assumption"] == "low_spin" and out["xtb_gap_closed_shell"] is None
    assert out["xtb_reliability_reason"] == (
        "computed by an earlier version of the xTB sub-stage (algorithm 1): "
        "the level occupations were not stored"
    )
    # a record without settings: the rule is not known either
    assert xtb.upgrade_stored(closed, {"values": closed})["xtb_spin_assumption"] is None
    # a failed result keeps what it has and gets nothing new
    partial = {"xtb_gap": 1.0}
    assert xtb.upgrade_stored(partial, {**stored, "status": "failed", "values": partial}) == partial


def test_upgrade_uses_the_stored_levels_when_the_record_has_them():
    values, extra = _describe(B, 2)
    legacy = {c: values[c] for c in xtb.COLUMNS}
    record = {"status": "ok", "values": legacy, "settings": {"spin": "high_spin"}, "stored_extra": extra}
    assert xtb.upgrade_stored(legacy, record) == values
    # values that are already there are kept
    kept = xtb.upgrade_stored({**legacy, "xtb_reliability": "limited"}, record)
    assert kept == values
    assert xtb.ALGORITHM_VERSION == 3 and xtb.COMPATIBLE_ALGORITHM_VERSIONS == (1, 2)


# ------------------------------------------------------ columns and notices
def test_the_new_columns_are_declared_and_described():
    types = column_types()
    for name, dtype in xtb.OPTIONAL_COLUMNS.items():
        assert types[name] == dtype and COLUMN_INFO[name].group == "describe.xtb", name
        assert name not in STATUS_COLUMNS and not name.endswith("_status"), name
    assert not set(xtb.COLUMNS) & set(xtb.OPTIONAL_COLUMNS)
    assert list(xtb.COLUMNS) == ["xtb_gap", "xtb_homo", "xtb_lumo", "xtb_unpaired_electrons"]
    text = {name: COLUMN_INFO[name].description for name in (*xtb.COLUMNS, *xtb.OPTIONAL_COLUMNS)}
    for name in ("xtb_gap", "xtb_homo", "xtb_lumo"):
        assert text[name].startswith("Legacy quantity"), name
    assert "proxy" in text["xtb_gap"] and "not a gap" in text["xtb_gap"]
    for name in (
        "xtb_frontier_separation",
        "xtb_filled_to_singly_separation",
        "xtb_singly_to_empty_separation",
    ):
        assert "not a band gap" in text[name] and COLUMN_INFO[name].unit == "eV", name
    assert "not conductivity" in text["xtb_gap_closed_shell"]
    for name in ("xtb_unpaired_electrons", "xtb_spin_assumption"):
        assert "ot a magnetic configuration" in text[name], name
    for level in xtb.RELIABILITY_VALUES:
        assert level in text["xtb_reliability"]
    # the tolerance quoted in the dictionary is the one the code uses
    quoted = [name for name in text if f"{TOL:g}" in text[name]]
    assert len(quoted) >= 5 and not any("0.01 electron" in t for t in text.values())


def _table(unpaired, **columns):
    index = pd.Index([f"r{i}" for i in range(len(unpaired))], name="id")
    data = {"xtb_unpaired_electrons": pd.array(unpaired, dtype="Int64")}
    return pd.DataFrame({**data, **columns}, index=index)


def test_a_table_with_open_shell_rows_gets_a_notice():
    assert xtb.table_notices(_table([0, 0, pd.NA])) == []
    assert xtb.table_notices(pd.DataFrame({"lcd": [1.0]})) == []
    (plain,) = xtb.table_notices(_table([0, 12, pd.NA, 4]))
    assert plain.startswith("2 row(s) were computed with unpaired electrons (xtb_unpaired_electrons > 0). ")
    assert "xtb_gap is not a HOMO-LUMO gap" in plain
    assert "the separation between doubly and singly occupied levels is not a band gap" in plain
    assert "they are not magnetic configurations" in plain
    assert "can be compared: xtb_gap between rows with xtb_unpaired_electrons equal to 0." in plain
    full = _table(
        [0, 12, 1],
        n_transition_metal_atoms=pd.array([4, 12, 0], dtype="Int64"),
        xtb_gap_closed_shell=pd.array([2.86, pd.NA, pd.NA], dtype="Float64"),
        xtb_frontier_separation=pd.array([2.86, 2.14, 10.7], dtype="Float64"),
    )
    (text,) = xtb.table_notices(full)
    assert "2 row(s) were computed with unpaired electrons" in text
    assert "1 of them with transition metals" in text
    assert "xtb_gap_closed_shell between closed-shell rows; xtb_frontier_separation between rows" in text


def test_bundle_notices_carry_the_open_shell_warning():
    columns = ["qc_pass", "xtb_gap", "xtb_unpaired_electrons"]
    without = notices(columns)
    assert not any("unpaired electrons (xtb_unpaired_electrons > 0)" in n for n in without)
    assert any("xTB orbital energies are not experimental observables" in n for n in without)
    table = _table([0, 12], xtb_gap=pd.array([2.86, 0.03], dtype="Float64"), qc_pass=[True, True])
    with_rows = notices(list(table.columns), table)
    assert [n for n in with_rows if n not in without] == xtb.table_notices(table)
    assert with_rows[-1] == "A band gap, from any method, is not electrical conductivity."
    assert notices(columns, _table([0, 0])) == without  # nothing to warn about
