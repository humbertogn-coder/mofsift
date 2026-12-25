"""Orbital character of level sets: the population arithmetic on matrices small enough to check by hand.

No xTB calculation runs here; the checks of the conventions of tblite are in
``test_xtb_orbitals_external.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mofsift.columns import COLUMN_INFO
from mofsift.describe import cache, xtb
from mofsift.describe import xtb_orbitals as orb

STORED = Path(__file__).parent / "data" / "stored_f18e8aa"


def two_orbitals(s):
    """Overlap matrix of two normalised atomic orbitals with overlap ``s``."""
    return np.array([[1.0, s], [s, 1.0]])


# ------------------------------------------------------ Mulliken populations
def test_a_homonuclear_bond_is_shared_equally_whatever_the_overlap():
    """Bonding (1, 1)/sqrt(2 + 2s) and antibonding (1, -1)/sqrt(2 - 2s): half on each atom."""
    for s in (0.0, 0.25, 0.6):
        overlap = two_orbitals(s)
        c = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt([2 + 2 * s, 2 - 2 * s])
        assert np.allclose(c.T @ overlap @ c, np.eye(2))  # orthonormal in the metric of the overlap
        q = orb.mulliken_populations(c, overlap, [0, 1])
        assert q.shape == (2, 2) and np.allclose(q, 0.5) and np.allclose(q.sum(axis=0), 1.0)
    # only the levels asked for are returned, in the order asked for
    assert orb.mulliken_populations(c, overlap, [1]).shape == (2, 1)


def test_a_polar_bond_by_hand():
    """c = (0.8, b) with overlap 0.25: b^2 + 0.4 b - 0.36 = 0, so b = 0.4324555.

    q1 = 0.8^2 + 0.8 b 0.25 = 0.7264911 and q2 = b^2 + 0.8 b 0.25 = 0.2735089.
    """
    b = (-0.4 + math.sqrt(0.16 + 1.44)) / 2
    assert b == pytest.approx(0.4324555, abs=1e-7)
    q = orb.mulliken_populations(np.array([[0.8, 0.0], [b, 1.0]]), two_orbitals(0.25), [0])
    assert q[:, 0] == pytest.approx([0.7264911, 0.2735089], abs=1e-7) and q.sum() == pytest.approx(1.0)


def test_populations_can_be_negative_or_above_one_and_are_not_clipped():
    """c = a (1, -0.2) with overlap 0.5: a^2 = 1/0.84; q1 = 0.9 a^2 = 1.0714, q2 = -0.06 a^2 = -0.0714."""
    a = math.sqrt(1 / 0.84)
    c = np.array([[a, 0.0], [-0.2 * a, 1.0]])
    q = orb.mulliken_populations(c, two_orbitals(0.5), [0])
    assert q[:, 0] == pytest.approx([1.0714286, -0.0714286], abs=1e-7)
    basis = orb.Basis(atom_of_orbital=[0, 1], l_of_orbital=[2, 1], symbols=["Cu", "O"])
    found = orb.set_character(q, basis)
    assert found["metal_fraction"] == 1.0714 and found["oxygen_fraction"] == -0.0714
    assert found["metal_d_fraction"] == 1.0714 and found["negative_population"] == 0.0714
    fractions = [found[f"{name}_fraction"] for name in orb.CLASSES]
    assert sum(fractions) == pytest.approx(1.0, abs=1e-4)  # the classes still sum to one
    assert found["dominant_element"] == "Cu" and found["ipr"] == round(1.0714286**2 + 0.0714286**2, 4)


def test_inputs_that_are_not_matrices_of_one_size_are_refused():
    with pytest.raises(ValueError, match="square matrices of one size"):
        orb.mulliken_populations(np.eye(3), np.eye(2), [0])
    with pytest.raises(ValueError, match="square matrices of one size"):
        orb.mulliken_populations(np.ones((2, 3)), np.ones((2, 3)), [0])
    with pytest.raises(ValueError, match="non-finite"):
        orb.mulliken_populations(np.array([[1.0, np.nan], [0.0, 1.0]]), np.eye(2), [0])


# ------------------------------------------------------ character of a set
def _basis():
    """Cu (one s, one d orbital), O (one p), C (one p), H (one s), N (one p): six orbitals, five atoms."""
    return orb.Basis(
        atom_of_orbital=[0, 0, 1, 2, 3, 4],
        l_of_orbital=[0, 2, 1, 1, 0, 1],
        symbols=["Cu", "O", "C", "H", "N"],
    )


def test_fractions_shells_dominant_element_and_ipr_of_one_level():
    q = np.array([[0.10], [0.40], [0.25], [0.15], [0.04], [0.06]])
    found = orb.set_character(q, _basis())
    assert found["n_averaged"] == 1
    assert found["metal_fraction"] == 0.5 and found["metal_d_fraction"] == 0.4
    assert found["oxygen_fraction"] == 0.25 and found["carbon_fraction"] == 0.15
    assert found["nitrogen_fraction"] == 0.06 and found["other_fraction"] == 0.04  # hydrogen
    assert found["dominant_element"] == "Cu"
    # sum of squared atomic populations: 0.5^2 + 0.25^2 + 0.15^2 + 0.04^2 + 0.06^2
    assert found["ipr"] == round(0.25 + 0.0625 + 0.0225 + 0.0016 + 0.0036, 4) == 0.3402
    assert found["by_element"] == {"C": 0.15, "Cu": 0.5, "H": 0.04, "N": 0.06, "O": 0.25}
    assert found["by_shell"] == {"C p": 0.15, "Cu d": 0.4, "Cu s": 0.1, "H s": 0.04, "N p": 0.06, "O p": 0.25}
    assert found["negative_population"] == 0.0
    json.dumps(found)


def test_the_limits_of_the_ipr_and_equal_shares():
    one_atom = np.array([[0.0], [1.0], [0.0], [0.0], [0.0], [0.0]])
    assert orb.set_character(one_atom, _basis())["ipr"] == 1.0
    basis = orb.Basis(atom_of_orbital=[0, 1, 2, 3], l_of_orbital=[1] * 4, symbols=["C", "C", "N", "N"])
    shared = orb.set_character(np.full((4, 1), 0.25), basis)
    assert shared["ipr"] == 0.25  # 1/N for N atoms
    assert shared["carbon_fraction"] == 0.5 and shared["nitrogen_fraction"] == 0.5
    assert shared["dominant_element"] == "C"  # equal shares: the first in alphabetical order
    assert shared["metal_fraction"] == 0.0 and shared["metal_d_fraction"] == 0.0
    # two atoms of one element are one element, and two atoms for the ipr
    assert orb.set_character(np.full((4, 1), 0.25), basis)["by_element"] == {"C": 0.5, "N": 0.5}


def test_a_degenerate_set_is_averaged_and_the_average_does_not_depend_on_the_mixing():
    """Two degenerate levels on two atoms each; any rotation of the pair gives the same set."""
    basis = orb.Basis(atom_of_orbital=[0, 1, 2, 3], l_of_orbital=[1] * 4, symbols=["C", "C", "O", "O"])
    overlap = np.eye(4)
    c = np.zeros((4, 4))
    c[:, 0] = [math.sqrt(0.9), 0.0, math.sqrt(0.1), 0.0]  # mostly on the first carbon
    c[:, 1] = [0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)]  # half on the second carbon
    c[:, 2] = [math.sqrt(0.1), 0.0, -math.sqrt(0.9), 0.0]
    c[:, 3] = [0.0, math.sqrt(0.5), 0.0, -math.sqrt(0.5)]
    assert np.allclose(c.T @ c, np.eye(4))
    reference = orb.set_character(orb.mulliken_populations(c, overlap, [0, 1]), basis)
    assert reference["n_averaged"] == 2
    assert reference["carbon_fraction"] == 0.7 and reference["oxygen_fraction"] == 0.3  # (0.9 + 0.5) / 2
    assert reference["ipr"] == round(0.45**2 + 0.25**2 + 0.05**2 + 0.25**2, 4)
    alone = orb.set_character(orb.mulliken_populations(c, overlap, [0]), basis)
    assert alone["carbon_fraction"] == 0.9  # one level of the pair alone is a different number
    for angle in (0.3, 1.1, 2.5):
        mixed = c.copy()
        mixed[:, 0] = math.cos(angle) * c[:, 0] + math.sin(angle) * c[:, 1]
        mixed[:, 1] = -math.sin(angle) * c[:, 0] + math.cos(angle) * c[:, 1]
        assert orb.set_character(orb.mulliken_populations(mixed, overlap, [0, 1]), basis) == reference
        one = orb.set_character(orb.mulliken_populations(mixed, overlap, [0]), basis)
        assert one["carbon_fraction"] != alone["carbon_fraction"]


def test_populations_that_do_not_sum_to_one_are_a_broken_convention():
    with pytest.raises(ValueError, match=r"sum to 0\.900000, not 1"):
        orb.set_character(np.array([[0.5], [0.4], [0.0], [0.0], [0.0], [0.0]]), _basis())
    # rows instead of columns: C^T handed over in place of C
    overlap = two_orbitals(0.25)
    c = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt([2.5, 1.5])
    basis = orb.Basis([0, 1], [0, 0], ["H", "H"])
    orb.set_character(orb.mulliken_populations(c, overlap, [0, 1]), basis)
    with pytest.raises(ValueError, match="do not follow the expected convention"):
        orb.set_character(orb.mulliken_populations(c.T, overlap, [0, 1]), basis)
    with pytest.raises(ValueError, match="one row per atomic orbital"):
        orb.set_character(np.full((3, 1), 1 / 3), basis)
    with pytest.raises(ValueError, match="an atom that the structure does not have"):
        orb.set_character(np.full((2, 1), 0.5), orb.Basis([0, 5], [0, 0], ["H", "H"]))


def test_element_classes():
    assert [orb.element_class(s) for s in ("Cu", "Zn", "Zr", "Al", "Ge")] == ["metal"] * 5
    assert [orb.element_class(s) for s in ("C", "N", "O")] == ["carbon", "nitrogen", "oxygen"]
    assert [orb.element_class(s) for s in ("H", "B", "F", "Si", "P", "S", "Cl", "Br", "I")] == ["other"] * 9
    assert set(orb.CLASSES) == {orb.element_class(s) for s in ("Cu", "C", "N", "O", "H")}


# ------------------------------------------------------------ the level sets
def _classes(occupations):
    cls = xtb.occupation_classes(np.asarray(occupations, dtype=float))
    return cls.filled, cls.singly, cls.fractional, cls.empty


def test_the_window_decides_which_levels_are_averaged():
    #          filled: -8.2, -8.0501, -8.05, -8.0 | empty: -5.0, -4.95, -4.9499, -3.0
    energies = [-8.2, -8.0501, -8.05, -8.0, -5.0, -4.95, -4.9499, -3.0]
    sets = orb.level_sets(energies, *_classes([2, 2, 2, 2, 0, 0, 0, 0]))
    assert sets["filled"].tolist() == [2, 3]  # 0.05 eV below the edge is inside, 0.0501 is not
    assert sets["empty"].tolist() == [4, 5]
    assert sets["singly"] is None  # a closed shell has no such set
    wide = orb.level_sets(energies, *_classes([2, 2, 2, 2, 0, 0, 0, 0]), window=0.25)
    assert wide["filled"].tolist() == [0, 1, 2, 3] and wide["empty"].tolist() == [4, 5, 6]
    assert orb.WINDOW_EV == 0.05


def test_the_singly_occupied_set_is_all_of_it_or_nothing():
    energies = [-9.0, -8.0, -7.0, -6.2, -3.0, -2.99]
    sets = orb.level_sets(energies, *_classes([2, 2, 1, 1, 0, 0]))
    assert sets["singly"].tolist() == [2, 3]  # both, although they are 0.8 eV apart
    assert sets["filled"].tolist() == [1] and sets["empty"].tolist() == [4, 5]
    # a fractional level among the partially occupied ones: the set is not defined
    smeared = orb.level_sets(energies, *_classes([2, 2, 1.4, 0.6, 0, 0]))
    assert smeared["singly"] is None and smeared["filled"].tolist() == [1]
    # no filled level, no empty level
    assert orb.level_sets([-1.0, 0.0], *_classes([1, 0]))["filled"] is None
    assert orb.level_sets([-1.0, 0.0], *_classes([2, 1]))["empty"] is None
    with pytest.raises(ValueError, match="not occupied in order of energy"):
        orb.level_sets([-9.0, -8.0, -7.0], *_classes([2, 0, 2]))
    with pytest.raises(ValueError, match="not occupied in order of energy"):
        orb.level_sets([-9.0, -8.0, -7.0], *_classes([1, 2, 0]))


# ---------------------------------------------- one calculation -> the columns
def _orthonormal(n, seed):
    """Random orthonormal levels for an identity overlap, with the basis of a small 'CuO2C2H' cell."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))
    return q


SYMBOLS = ["Cu", "O", "O", "C", "C", "H"]
ATOM_OF = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]  # twelve orbitals
L_OF = [0, 2, 2, 0, 1, 0, 1, 0, 1, 0, 1, 0]
ENERGIES_HARTREE = [-0.9, -0.8, -0.7, -0.6, -0.5, -0.45, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2]
OCCUPATIONS = [2, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0]


def _orbitals(c, overlap=None):
    return {
        "coefficients": c,
        "overlap": np.eye(len(c)) if overlap is None else overlap,
        "atom_of_orbital": ATOM_OF,
        "l_of_orbital": L_OF,
    }


def _values(orbitals=None, note=None, occupations=OCCUPATIONS, energies=ENERGIES_HARTREE, unpaired=1):
    values = xtb.descriptors(
        energies,
        occupations,
        symbols=SYMBOLS,
        unpaired=unpaired,
        spin="high_spin",
        orbitals=orbitals,
        orbital_note=note,
    )
    return values, values.pop("stored_extra")


def test_the_columns_of_a_calculation_follow_the_levels_and_the_coefficients():
    c = _orthonormal(12, 3)
    values, extra = _values(_orbitals(c))
    assert set(values) == {*xtb.COLUMNS, *xtb.OPTIONAL_COLUMNS}
    assert values["xtb_orbital_analysis"] == "ok" and values["xtb_orbital_analysis_reason"] is None
    assert (
        values["xtb_filled_n_averaged"],
        values["xtb_singly_n_averaged"],
        values["xtb_empty_n_averaged"],
    ) == (
        1,
        1,
        1,
    )
    # level 4 is the highest filled one, 5 the singly occupied one, 6 the lowest empty one
    for name, level in (("filled", 4), ("singly", 5), ("empty", 6)):
        squared = c[:, level] ** 2  # identity overlap: the populations are the squared coefficients
        per_atom = np.bincount(ATOM_OF, weights=squared, minlength=6)
        assert values[f"xtb_{name}_metal_fraction"] == round(float(per_atom[0]), 4)
        assert values[f"xtb_{name}_metal_d_fraction"] == round(float(squared[1] + squared[2]), 4)
        assert values[f"xtb_{name}_oxygen_fraction"] == round(float(per_atom[1] + per_atom[2]), 4)
        assert values[f"xtb_{name}_carbon_fraction"] == round(float(per_atom[3] + per_atom[4]), 4)
        assert values[f"xtb_{name}_other_fraction"] == round(float(per_atom[5]), 4)
        assert values[f"xtb_{name}_nitrogen_fraction"] == 0.0
        assert values[f"xtb_{name}_ipr"] == round(float((per_atom**2).sum()), 4)
        assert extra["orbital_character"]["sets"][name]["levels"] == [level]
    assert values["xtb_orbital_negative_population"] == 0.0
    assert extra["orbital_character"]["definition"] == "mulliken_gross"
    assert extra["orbital_character"]["window_ev"] == 0.05
    assert json.loads(json.dumps(extra)) == extra and json.loads(json.dumps(values)) == values

    # the levels may come in any order: the columns of the coefficients go with the energies
    shuffled = np.random.default_rng(5).permutation(12)
    again, _ = _values(
        _orbitals(c[:, shuffled]),
        occupations=np.asarray(OCCUPATIONS)[shuffled],
        energies=np.asarray(ENERGIES_HARTREE)[shuffled],
    )
    assert again == values


def test_the_analysis_does_not_touch_the_other_columns():
    plain, plain_extra = _values()
    with_orbitals, extra = _values(_orbitals(_orthonormal(12, 3)))
    others = [*xtb.COLUMNS, *xtb.CLASS_COLUMNS]
    assert {c: plain[c] for c in others} == {c: with_orbitals[c] for c in others}
    assert {k: v for k, v in extra.items() if k != "orbital_character"} == plain_extra
    # without coefficients and without a note nothing is said about the analysis
    assert all(plain[c] is None for c in xtb.ORBITAL_COLUMNS)
    off, off_extra = _values(note=("off", "switched off (describe.xtb.orbital_character: false)"))
    assert (
        off["xtb_orbital_analysis"] == "off"
        and "orbital_character: false" in off["xtb_orbital_analysis_reason"]
    )
    assert all(off[c] is None for c in xtb.ORBITAL_COLUMNS if not c.startswith("xtb_orbital_analysis"))
    assert "orbital_character" not in off_extra
    assert set(xtb.CLASS_COLUMNS) | set(xtb.ORBITAL_COLUMNS) == set(xtb.OPTIONAL_COLUMNS)
    assert tuple(list(xtb.OPTIONAL_COLUMNS)[:9]) == xtb.CLASS_COLUMNS  # the columns of algorithm 2, in place


def test_a_set_whose_precondition_is_not_met_stays_empty():
    c = _orthonormal(12, 3)
    closed, _ = _values(_orbitals(c), occupations=[2] * 6 + [0] * 6, unpaired=0)
    assert closed["xtb_orbital_analysis"] == "ok"
    assert closed["xtb_filled_n_averaged"] == 1 and closed["xtb_empty_n_averaged"] == 1
    singly = [name for name in xtb.ORBITAL_COLUMNS if name.startswith("xtb_singly_")]
    assert len(singly) == 9 and all(closed[name] is None for name in singly)  # missing, not zero
    # a fractional occupation: the two edges are characterised, the singly occupied set is not
    smeared, _ = _values(_orbitals(c), occupations=[2, 2, 2, 2, 2, 0.7, 0.3, 0, 0, 0, 0, 0], unpaired=1)
    assert smeared["xtb_orbital_analysis"] == "ok" and smeared["xtb_reliability"] == "unreliable"
    assert smeared["xtb_filled_n_averaged"] == 1 and smeared["xtb_empty_n_averaged"] == 1
    assert all(smeared[name] is None for name in singly)
    # near-degenerate levels at the edge are averaged, and the count says so
    energies = [-0.9, -0.8, -0.7, -0.5010, -0.5, -0.45, -0.3, -0.2995, -0.1, 0.0, 0.1, 0.2]
    near, extra = _values(_orbitals(c), energies=energies)
    assert near["xtb_filled_n_averaged"] == 2 and near["xtb_empty_n_averaged"] == 2  # 0.027 and 0.014 eV
    assert extra["orbital_character"]["sets"]["filled"]["levels"] == [3, 4]
    squared = (c[:, 3] ** 2 + c[:, 4] ** 2) / 2
    assert near["xtb_filled_metal_fraction"] == round(float(squared[:3].sum()), 4)


def test_an_analysis_that_cannot_be_made_has_a_state_and_a_reason_and_costs_nothing_else():
    c = _orthonormal(12, 3)
    plain, _ = _values()
    others = [*xtb.COLUMNS, *xtb.CLASS_COLUMNS]

    def state(orbitals, **keys):
        values, extra = _values(orbitals, **keys)
        if not keys:  # the same levels: every other column is what it is without the analysis
            assert {k: values[k] for k in others} == {k: plain[k] for k in others}
        assert values["xtb_gap"] is not None and "orbital_character" not in extra
        empty = [k for k in xtb.ORBITAL_COLUMNS if not k.startswith("xtb_orbital_analysis")]
        assert all(values[k] is None for k in empty)
        return values["xtb_orbital_analysis"], values["xtb_orbital_analysis_reason"]

    # matrices of another size than the number of levels
    kind, reason = state(_orbitals(c[:11, :11]))
    assert kind == "not_available" and "12 levels" in reason and "(11, 11)" in reason
    # coefficients that are not orthonormal for this overlap matrix
    kind, reason = state(_orbitals(c, overlap=two_big(12)))
    assert kind == "failed" and "do not follow the expected convention" in reason
    # a basis that is not that of the structure, or an incomplete hand-over
    kind, reason = state({**_orbitals(c), "atom_of_orbital": [9] * 12})
    assert kind == "failed" and "an atom that the structure does not have" in reason
    kind, reason = state({"coefficients": c, "overlap": np.eye(12)})
    assert kind == "failed" and reason == "KeyError: 'atom_of_orbital'"
    # levels that are not occupied in order of energy have no edges
    kind, reason = state(_orbitals(c), occupations=[2, 2, 2, 2, 0, 2, 1, 0, 0, 0, 0, 0])
    assert kind == "not_available" and reason == "the levels are not occupied in order of energy"


def two_big(n):
    """An overlap matrix that the orthonormal test levels do not belong to."""
    overlap = np.eye(n)
    overlap[0, 1] = overlap[1, 0] = 0.4
    return overlap


def test_what_is_stored_stays_small_whatever_the_size_of_the_calculation():
    """600 levels with 100 singly occupied ones: the stored part holds a few numbers per element."""
    n = 600
    rng = np.random.default_rng(11)
    c, _ = np.linalg.qr(rng.normal(size=(n, n)))
    symbols = ["Cu"] * 20 + ["O"] * 80 + ["C"] * 100
    atom_of = np.repeat(np.arange(200), 3)
    orbitals = {
        "coefficients": c,
        "overlap": np.eye(n),
        "atom_of_orbital": atom_of,
        "l_of_orbital": [0, 1, 2] * 200,
    }
    energies = np.sort(rng.uniform(-1.0, 0.5, n))
    occupations = [2.0] * 250 + [1.0] * 100 + [0.0] * 250
    values = xtb.descriptors(
        energies, occupations, symbols=symbols, unpaired=100, spin="high_spin", orbitals=orbitals
    )
    kept = values["stored_extra"]["orbital_character"]
    assert values["xtb_orbital_analysis"] == "ok" and values["xtb_singly_n_averaged"] == 100
    assert kept["sets"]["singly"]["levels"] is None  # more than 64 indices are not listed
    assert set(kept["sets"]["singly"]["by_element"]) == {"C", "Cu", "O"}
    assert len(json.dumps(kept)) < 1500
    assert len(kept["sets"]["filled"]["levels"]) == values["xtb_filled_n_averaged"] <= orb.MAX_STORED_INDICES


# ------------------------------------------------------------ stored results
def test_the_settings_of_a_config_without_the_new_key_are_those_of_today():
    today = {
        "method": "GFN1-xTB",
        "periodic": True,
        "spin": "high_spin",
        "electronic_temperature": 500.0,
        "max_iterations": 500,
    }
    assert xtb.settings("GFN1-xTB", True, "high_spin", 500.0, 500) == today
    assert xtb.settings("GFN1-xTB", True, "high_spin", 500.0, 500, True) == today
    assert xtb.settings("GFN1-xTB", True, "high_spin", 500.0, 500, False) == {
        **today,
        "orbital_character": False,
    }
    # the key of an xTB result that mofsift stored at f18e8aa (algorithm version 2) is still found
    stored = json.loads(next((STORED / "work" / "describe" / "xtb").glob("*.json")).read_text("utf-8"))
    assert stored["settings"] == today and stored["provenance"]["algorithm_version"] == 2
    assert stored["key"] == cache.cache_key("xtb", today, stored["structure_sha256"], 2)
    assert cache.key_matches(
        stored, "xtb", xtb.settings("GFN1-xTB", True, "high_spin", 500.0, 500), stored["structure_sha256"]
    )


def test_older_results_keep_their_values_and_get_no_orbital_character():
    assert xtb.ALGORITHM_VERSION == 3 and xtb.COMPATIBLE_ALGORITHM_VERSIONS == (1, 2)
    # algorithm 2: the record of the stored work folder, as it is
    stored = json.loads(next((STORED / "work" / "describe" / "xtb").glob("*.json")).read_text("utf-8"))
    before = json.dumps(stored, sort_keys=True)
    out = xtb.upgrade_stored(dict(stored["values"]), stored)
    assert json.dumps(stored, sort_keys=True) == before
    assert set(out) == {*xtb.COLUMNS, *xtb.OPTIONAL_COLUMNS}
    kept = [*xtb.COLUMNS, *xtb.CLASS_COLUMNS]
    assert {c: out[c] for c in kept} == {c: stored["values"][c] for c in kept}  # nothing moved
    assert (
        out["xtb_reliability"] == "ok"
        and out["xtb_gap_closed_shell"] == stored["values"]["xtb_gap_closed_shell"]
    )
    assert all(out[c] is None for c in xtb.ORBITAL_COLUMNS)  # missing, the state of the analysis included
    assert xtb.upgrade_stored(out, stored) == out
    # algorithm 1: the four legacy values only
    legacy = {"xtb_gap": 0.0253, "xtb_homo": -10.1668, "xtb_lumo": -10.1415, "xtb_unpaired_electrons": 12}
    first = xtb.upgrade_stored(
        dict(legacy), {"status": "ok", "values": legacy, "settings": {"spin": "high_spin"}}
    )
    assert {c: first[c] for c in xtb.COLUMNS} == legacy and first["xtb_reliability"] == "not_assessed"
    assert all(first[c] is None for c in xtb.ORBITAL_COLUMNS)
    # the stored levels give the class columns again and pass the orbital columns through
    values, extra = _values(_orbitals(_orthonormal(12, 3)))
    assert xtb.recompute_from_stored(values, extra) == {c: values[c] for c in xtb.OPTIONAL_COLUMNS}


def test_the_orbital_columns_are_described_and_change_no_notice():
    assert len(xtb.ORBITAL_COLUMNS) == 30 and len(set(xtb.ORBITAL_COLUMNS)) == 30
    for name in xtb.ORBITAL_COLUMNS:
        info = COLUMN_INFO[name]
        assert info.group == "describe.xtb" and info.unit is None, name
        if name.endswith("_fraction"):
            assert "Mulliken" in info.description and "not an observable" in info.description, name
    assert "not clipped" in COLUMN_INFO["xtb_filled_metal_fraction"].description.lower()
    assert set(orb.ANALYSIS_VALUES) == {"ok", "off", "not_available", "failed"}
    for value in orb.ANALYSIS_VALUES:
        assert value in COLUMN_INFO["xtb_orbital_analysis"].description
    # the notice about open-shell rows is the one it was, with the new columns in the table or not
    table = pd.DataFrame({"xtb_unpaired_electrons": pd.array([0, 2], dtype="Int64")})
    wide = table.assign(**{name: pd.NA for name in xtb.ORBITAL_COLUMNS})
    assert xtb.table_notices(wide) == xtb.table_notices(table) and len(xtb.table_notices(table)) == 1
