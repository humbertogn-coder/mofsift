"""Initial moments, configurations and their enumeration, and final moments against the start.

All expectations are small enough to count by hand; the structures are the toys of ``dft_fixtures``.
"""

from __future__ import annotations

import pytest
from ase import Atoms

from dft_fixtures import square_of_metals, two_dimers
from mofsift.dft import inputs, magnetism
from mofsift.dft.presets import MOFAL_V2

MOMENTS = magnetism.element_moments(MOFAL_V2)


def _ordered(atoms):
    ordered = inputs.sorted_structure(atoms)
    return ordered, magnetism.site_moments(ordered.get_chemical_symbols(), MOMENTS, MOFAL_V2)


def test_initial_moments_per_element_in_poscar_order():
    _, base = _ordered(two_dimers("Fe"))
    assert base == [4.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0]
    assert magnetism.magnetic_sites(base) == [0, 1, 2, 3]
    assert magnetism.magmom_text(base) == "4*4 4*0"
    # a closed-shell metal of the preset has moment 0 and is not a magnetic site
    assert magnetism.site_moments(["Zn", "O"], MOMENTS, MOFAL_V2) == [0.0, 0.0]
    # the user's value wins
    assert magnetism.site_moments(["Fe"], magnetism.element_moments(MOFAL_V2, {"Fe": 5}), MOFAL_V2) == [5.0]


def test_a_metal_without_a_moment_is_an_error_not_a_zero():
    with pytest.raises(magnetism.MagnetismError, match="no initial magnetic moment for V, Cr"):
        magnetism.site_moments(["V", "O", "Cr", "V"], MOMENTS, MOFAL_V2)
    assert magnetism.site_moments(["V", "S"], {**MOMENTS, "V": 3.0}, MOFAL_V2) == [3.0, 0.0]


def test_magmom_text_and_back():
    values = [2.0, -2.0, 2.0, -2.0, 0.0, 0.0, 0.0]
    assert magnetism.magmom_text(values) == "2 -2 2 -2 3*0"
    assert magnetism.parse_magmom("2 -2 2 -2 3*0") == values
    assert magnetism.parse_magmom("4*1 72*0") == [1.0] * 4 + [0.0] * 72
    assert magnetism.magmom_text([0.5, 0.5, -0.0]) == "2*0.5 0"
    assert magnetism.magmom_text([]) == ""


def test_ferro_and_alternating():
    _, base = _ordered(two_dimers("Cu"))
    fm = magnetism.ferro(base)
    assert fm.label == "fm" and fm.moments[:4] == (1.0, 1.0, 1.0, 1.0) and not fm.isym_zero
    afm = magnetism.alternating(base)
    assert afm.label == "afm" and afm.moments[:4] == (1.0, -1.0, 1.0, -1.0) and afm.moments[4:] == (0.0,) * 4
    assert afm.flipped == (1, 3) and not afm.isym_zero  # the study's --afm runs did not set ISYM
    assert magnetism.alternating([1.0, 0.0, 0.0]) is None  # one magnetic site: nothing to alternate
    assert magnetism.alternating([0.0, 0.0]) is None


def test_pairs_puts_plus_and_minus_on_each_isolated_pair():
    ordered, base = _ordered(two_dimers("Cu", separation=2.6))
    assert magnetism.isolated_pairs(ordered, [0, 1, 2, 3], 4.5, 1.5) == [(0, 1), (2, 3)]
    conf = magnetism.pairs(ordered, base, MOFAL_V2)
    # m = max(1, 2) = 2 for Cu; the lower index of a pair gets +m
    assert conf.label == "afmbs" and conf.moments == (2.0, -2.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0)
    assert conf.isym_zero and conf.flipped == (1, 3)
    assert magnetism.magmom_text(conf.moments) == "2 -2 2 -2 4*0"
    fe = magnetism.pairs(*_ordered(two_dimers("Fe")), MOFAL_V2)
    assert fe.moments[:4] == (4.0, -4.0, 4.0, -4.0)  # max(4, 2) = 4


def test_pairs_is_not_defined_without_isolated_pairs():
    ordered, base = _ordered(two_dimers("Cu", separation=4.6))  # farther than 4.5 angstrom
    assert magnetism.pairs(ordered, base, MOFAL_V2) is None
    ordered, base = _ordered(two_dimers("Cu", separation=4.4))  # next metal at 6.0 < 1.5 x 4.4
    assert magnetism.pairs(ordered, base, MOFAL_V2) is None
    square, moments = _ordered(square_of_metals("Fe"))  # every atom has two nearest neighbours
    assert magnetism.pairs(square, moments, MOFAL_V2) is None
    trimer = Atoms("Mn3", positions=[(0, 0, 0), (2.5, 0, 0), (1.25, 2.2, 0)], cell=[15, 15, 15], pbc=True)
    assert magnetism.pairs(trimer, [5.0, 5.0, 5.0], MOFAL_V2) is None
    assert (
        magnetism.pairs(
            *_ordered(Atoms("ZnO", positions=[(0, 0, 0), (2, 0, 0)], cell=[9] * 3, pbc=True)), MOFAL_V2
        )
        is None
    )


def test_explicit_moments_go_to_the_magnetic_sites():
    _, base = _ordered(two_dimers("Cu"))
    conf = magnetism.explicit("ud_du", base, [1, -1, -1, 1])
    assert conf.moments == (1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0) and conf.kind == "explicit"
    assert magnetism.explicit("three", base, [1, -1, 1]) is None  # four magnetic sites


# -------------------------------------------------------------------------- enumeration
def test_enumeration_of_four_sites_counted_by_hand():
    found = magnetism.enumerate_flips(4, max_configurations=64)
    # 2**3 = 8 patterns up to a global inversion: none flipped, 4 single flips, 3 pairs without site 0
    assert found.flips == [(), (0,), (1,), (2,), (3,), (1, 2), (1, 3), (2, 3)]
    assert (
        found.n_distinct_without_symmetry == 8 and not found.truncated and found.exhausted and not found.notes
    )
    assert [magnetism.flip_label(f) for f in found.flips[:3]] == ["fm", "flip_1", "flip_2"]
    assert magnetism.flip_label((1, 2)) == "flip_2_3"


@pytest.mark.parametrize(("n", "total"), [(0, 1), (1, 1), (2, 2), (3, 4), (5, 16), (6, 32)])
def test_enumeration_finds_two_to_the_n_minus_one(n, total):
    found = magnetism.enumerate_flips(n, max_configurations=64)
    assert len(found.flips) == total == found.n_distinct_without_symmetry
    assert len(set(found.flips)) == total and found.flips[0] == ()
    # no pattern is the inversion of another
    everything = set(range(n))
    assert all(
        tuple(sorted(everything - set(f))) not in found.flips or 2 * len(f) != n for f in found.flips[1:]
    )


def test_the_cap_cuts_the_list_and_says_so():
    found = magnetism.enumerate_flips(4, max_configurations=3)
    assert found.flips == [(), (0,), (1,)] and found.truncated and not found.exhausted
    assert found.notes == [
        "the cap of 3 configuration(s) cut the list for 4 magnetic sites: 8 exist that differ by more "
        "than a global spin inversion; the 3 with the fewest flipped sites were kept"
    ]
    exact = magnetism.enumerate_flips(4, max_configurations=8)
    assert len(exact.flips) == 8 and not exact.truncated  # a cap that is just enough cuts nothing
    assert magnetism.enumerate_flips(40, max_configurations=2).flips == [(), (0,)]  # 2**39 are not listed
    with pytest.raises(ValueError):
        magnetism.enumerate_flips(4, max_configurations=0)


def test_symmetry_reduces_a_square_to_four_patterns():
    square = square_of_metals("Fe")
    perms = magnetism.site_permutations(square, [0, 1, 2, 3], tolerance=0.01)
    assert perms[0] == (0, 1, 2, 3) and len(perms) == 8  # the eight operations of a square
    assert (1, 2, 3, 0) in perms and (1, 0, 3, 2) in perms
    found = magnetism.enumerate_flips(4, 64, perms)
    # ferromagnetic; one corner flipped; two neighbours flipped; two opposite corners flipped
    assert found.flips == [(), (0,), (1, 2), (1, 3)] and found.symmetry_operations == 8
    cut = magnetism.enumerate_flips(4, 2, perms)
    assert cut.flips == [(), (0,)] and "more exist that are not equivalent by symmetry" in cut.notes[0]


def test_a_distorted_square_keeps_only_the_symmetry_it_has():
    square = square_of_metals("Fe")
    square.positions[0] += (0.3, 0.1, 0.0)  # far beyond the tolerance of 0.01 angstrom
    perms = magnetism.site_permutations(square, [0, 1, 2, 3], tolerance=0.01)
    assert len(perms) < 8 and perms[0] == (0, 1, 2, 3)
    assert len(magnetism.enumerate_flips(4, 64, perms).flips) > 4


def test_enumerated_configurations_carry_their_moments():
    base = [4.0, 4.0, 4.0, 4.0, 0.0]
    conf = magnetism.enumerated(base, (1, 2))
    assert conf.label == "flip_2_3" and conf.moments == (4.0, -4.0, -4.0, 4.0, 0.0) and conf.isym_zero
    assert magnetism.enumerated(base, ()).label == "fm"
    described = conf.as_dict(magnetism.magnetic_sites(base))
    assert described["magmom"] == "4 2*-4 4 0" and described["flipped_magnetic_sites"] == [2, 3]
    assert described["total_initial_moment"] == 0.0 and described["magnetic_sites"] == [1, 2, 3, 4]


# ------------------------------------------------------------------ final against start
def test_resembles_start():
    start = [2.0, -2.0, 2.0, -2.0, 0.0]
    assert magnetism.resembles_start(start, [0.5, -0.5, 0.6, -0.5, 0.01], 0.15) == (True, "")
    assert magnetism.resembles_start(start, [-0.5, 0.5, -0.6, 0.5, 0.0], 0.15) == (True, "")  # all inverted
    lost = magnetism.resembles_start(start, [0.5, -0.5, 0.0, 0.0, 0.0], 0.15)
    assert lost == (False, "2 of 4 magnetic sites ended below 0.15 muB")
    flipped = magnetism.resembles_start(start, [0.5, 0.5, 0.6, -0.5, 0.0], 0.15)
    assert flipped == (False, "the sign pattern changed on 1 of 4 magnetic sites")
    assert magnetism.resembles_start([0.0, 0.0], [0.01, -0.02], 0.15) == (True, "")
    assert magnetism.resembles_start([0.0, 0.0], [0.9, 0.0], 0.15)[0] is False
    assert magnetism.resembles_start(start, [0.5, -0.5], 0.15)[0] is None


def test_moments_uniform_within_one_element():
    symbols = ["Co"] * 4 + ["O", "O"]
    assert magnetism.moments_uniform(symbols, [2.5, 2.5, -2.6, 2.5, 0.1, 0.0], 0.5) == (True, "")
    uneven = magnetism.moments_uniform(symbols, [2.5, 2.5, 2.5, 1.0, 0.1, 0.0], 0.5)
    assert uneven == (False, "Co: 1.00 to 2.50 muB")
    assert (
        magnetism.moments_uniform(symbols, [0.54, -0.54, 0.0, 0.0, 0.0, 0.0], 0.5)[0] is False
    )  # one unit lost
    assert magnetism.moments_uniform(["Fe", "Cu", "O"], [3.5, 0.5, 0.0], 0.5) == (True, "")  # two elements
    assert magnetism.moments_uniform(["C", "O"], [0.0, 0.0], 0.5)[0] is None
    assert magnetism.moments_uniform(["Co"], [1.0, 2.0], 0.5)[0] is None
