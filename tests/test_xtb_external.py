"""Real tblite calculations that pin the xTB frontier descriptors (GFN1-xTB, 500 K, periodic box).

Small molecules in a box and an idealised copper formate paddlewheel, each through the worker
process the describe stage uses. About fifteen seconds in total.

Tolerances. Relations inside one result (a closed-shell gap equals the difference of its edges,
the three separations add up) are exact and tested with ``==``. Numbers compared with the values
measured for ``docs/electronic-descriptors.md`` (tblite 0.8.0) are allowed 0.05 eV: between
tblite 0.4 and 0.8 the gap of one closed-shell framework moved by 0.01 eV (2.871 to 2.862 eV,
audit of the reference study), and the levels move by up to 2e-4 eV when the atoms are moved by
1e-6 angstrom (SCF convergence). 0.05 eV is far below every difference the tests are about
(0.4 to 17 eV).
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from conftest import write_cif
from mofsift.describe import xtb

pytestmark = [
    pytest.mark.external,
    pytest.mark.skipif(importlib.util.find_spec("tblite") is None, reason="needs tblite"),
]

EV = 0.05  # see the module docstring


def _boxed(atoms, length):
    atoms = atoms.copy()
    atoms.set_cell([length] * 3)
    atoms.center()
    atoms.set_pbc(True)
    return atoms


def copper_formate():
    """Cu2(HCOO)4, an idealised D4h paddlewheel: Cu-Cu 2.60, Cu-O 1.96, C-O 1.25 angstrom."""
    symbols, positions = ["Cu", "Cu"], [(0.0, 0.0, 1.3), (0.0, 0.0, -1.3)]
    for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        symbols += ["O", "O", "C", "H"]
        positions += [(1.95 * x, 1.95 * y, 1.12), (1.95 * x, 1.95 * y, -1.12)]
        positions += [(2.5 * x, 2.5 * y, 0.0), (3.6 * x, 3.6 * y, 0.0)]
    return Atoms(symbols, positions=positions)


def _compute(tmp_path, name, atoms, length=12.0, spin="high_spin"):
    cif = write_cif(tmp_path / f"{name}.cif", _boxed(atoms, length))
    values = xtb.compute_tblite(cif, xtb.settings("GFN1-xTB", True, spin, 500.0, 500))
    extra = values.pop("stored_extra")
    assert set(values) == {*xtb.COLUMNS, *xtb.OPTIONAL_COLUMNS}
    # the stored levels give the same columns again, without a calculation
    assert xtb.recompute_from_stored(values, extra) == {c: values[c] for c in xtb.OPTIONAL_COLUMNS}
    return values, extra


def test_water_is_a_closed_shell(tmp_path):
    values, extra = _compute(tmp_path, "h2o", molecule("H2O"))
    assert values["xtb_unpaired_electrons"] == 0 and values["xtb_reliability"] == "ok"
    assert values["xtb_gap"] == pytest.approx(9.261, abs=EV)
    # one quantity under three names, and the new ones are the difference of the reported edges
    assert values["xtb_gap_closed_shell"] == values["xtb_frontier_separation"]
    assert values["xtb_gap_closed_shell"] == round(values["xtb_lumo"] - values["xtb_homo"], 4)
    assert abs(values["xtb_gap_closed_shell"] - values["xtb_gap"]) <= 1.0001e-4
    assert (
        values["xtb_filled_to_singly_separation"] is None and values["xtb_singly_to_empty_separation"] is None
    )
    assert values["xtb_fractional_occupation_flag"] is False and values["xtb_occupation_sensitivity"] == 0.0
    assert values["xtb_spin_assumption"] == "high_spin"
    assert extra["n_electrons"] == 8.0 and extra["occupations"].count(2.0) == 4  # valence electrons only


def test_methyl_has_one_singly_occupied_level(tmp_path):
    values, extra = _compute(tmp_path, "ch3", molecule("CH3"))
    assert values["xtb_unpaired_electrons"] == 1  # nine electrons: the rule raises 0 to 1
    assert values["xtb_reliability"] == "limited" and values["xtb_gap_closed_shell"] is None
    assert sorted(extra["occupations"], reverse=True)[:4] == [2.0, 2.0, 2.0, 1.0]
    below, above = values["xtb_filled_to_singly_separation"], values["xtb_singly_to_empty_separation"]
    assert below == pytest.approx(4.3355, abs=EV) and above == pytest.approx(6.4121, abs=EV)
    assert values["xtb_frontier_separation"] == pytest.approx(
        below + above, abs=1.0001e-4
    )  # one level in between
    # the occupation is exactly 1, so the legacy rule puts the level on the empty side:
    # here xtb_gap is the doubly-to-singly occupied separation, which is not a band gap
    assert values["xtb_gap"] == pytest.approx(below, abs=1.0001e-4)
    assert values["xtb_occupation_sensitivity"] == pytest.approx(above - below, abs=2e-4)


def test_nitric_oxide_shares_its_unpaired_electron_between_two_degenerate_levels(tmp_path):
    values, extra = _compute(tmp_path, "no", molecule("NO"))
    assert values["xtb_unpaired_electrons"] == 1 and values["xtb_fractional_occupation_flag"] is True
    assert [o for o in extra["occupations"] if 0 < o < 2] == [0.5, 0.5]
    assert values["xtb_reliability"] == "unreliable"
    assert values["xtb_reliability_reason"].startswith("2 levels with fractional occupation (0.500 to 0.500)")
    assert values["xtb_filled_to_singly_separation"] is None and values["xtb_gap_closed_shell"] is None
    assert values["xtb_gap"] == pytest.approx(6.0619, abs=EV)  # doubly occupied to the half-filled pair
    assert values["xtb_frontier_separation"] == pytest.approx(33.195, abs=EV)  # it brackets that pair


def test_dioxygen_without_imposed_unpaired_electrons_is_flagged(tmp_path):
    # sixteen electrons and no metal: the high_spin rule gives 0, although O2 is a triplet
    values, extra = _compute(tmp_path, "o2", molecule("O2"))
    assert values["xtb_unpaired_electrons"] == 0
    assert [o for o in extra["occupations"] if 0 < o < 2] == [1.0, 1.0]
    assert values["xtb_reliability"] == "unreliable"
    assert values["xtb_reliability_reason"] == "2 levels with one electron for 0 imposed unpaired electrons"
    assert values["xtb_gap_closed_shell"] is None  # the legacy 5.31 eV is not a HOMO-LUMO gap
    assert values["xtb_gap"] == pytest.approx(5.3078, abs=EV)
    assert values["xtb_filled_to_singly_separation"] == pytest.approx(5.3078, abs=EV)
    assert values["xtb_singly_to_empty_separation"] == pytest.approx(16.9926, abs=EV)
    assert values["xtb_occupation_sensitivity"] == pytest.approx(11.685, abs=2 * EV)


def test_unpaired_electrons_move_occupations_and_not_levels():
    """The Hamiltonian has no spin polarisation: 'high spin' is a constraint, not a magnetic state."""
    from tblite.interface import Calculator

    o2 = molecule("O2")
    levels = {}
    for uhf in (0, 2):
        calc = Calculator("GFN1-xTB", o2.numbers, o2.positions * xtb.ANGSTROM_TO_BOHR, uhf=uhf)
        calc.set("temperature", 500.0 * xtb.KELVIN_TO_HARTREE)
        calc.set("verbosity", 0)
        result = calc.singlepoint()
        levels[uhf] = (
            np.asarray(result.get("orbital-energies")),
            np.asarray(result.get("orbital-occupations")),
            float(result.get("energy")),
        )
    # identical levels to 1e-9 hartree (measured: 2e-14) and identical occupations
    assert np.abs(levels[0][0] - levels[2][0]).max() < 1e-9
    assert np.abs(levels[0][1] - levels[2][1]).max() < 1e-9
    # the two "spin states" differ by the electronic entropy of the smearing only: 4 ln(2) kT
    entropy = 4 * np.log(2) * 500.0 * xtb.KELVIN_TO_HARTREE
    assert levels[2][2] - levels[0][2] == pytest.approx(entropy, rel=1e-3)


def test_copper_paddlewheel_high_spin_and_low_spin(tmp_path):
    high, extra = _compute(tmp_path, "cu_high", copper_formate(), length=14.0)
    assert high["xtb_unpaired_electrons"] == 2 and high["xtb_spin_assumption"] == "high_spin"
    assert high["xtb_reliability"] == "limited" and high["xtb_gap_closed_shell"] is None
    singly = [o for o in extra["occupations"] if 0.5 < o < 1.5]
    assert len(singly) == 2 and max(abs(o - 1) for o in singly) < 1e-3  # one electron each, to 3e-5
    below, above = high["xtb_filled_to_singly_separation"], high["xtb_singly_to_empty_separation"]
    assert below == pytest.approx(0.9027, abs=EV) and above == pytest.approx(2.6970, abs=EV)
    assert high["xtb_frontier_separation"] == pytest.approx(3.9908, abs=EV)
    width = round(high["xtb_frontier_separation"] - below - above, 4)
    assert width == pytest.approx(0.3911, abs=EV)  # the two singly occupied levels
    # which of the three spacings the legacy gap is depends on occupations that differ from 1
    # by less than 1e-4: it is one of them, and none of them is a band gap
    assert min(abs(high["xtb_gap"] - s) for s in (below, width, above)) <= 2e-4
    assert high["xtb_occupation_sensitivity"] > 0.3

    low, _ = _compute(tmp_path, "cu_low", copper_formate(), length=14.0, spin="low_spin")
    assert low["xtb_unpaired_electrons"] == 0 and low["xtb_spin_assumption"] == "low_spin"
    assert low["xtb_reliability"] == "ok" and low["xtb_occupation_sensitivity"] == 0.0
    assert low["xtb_gap_closed_shell"] == pytest.approx(0.3696, abs=EV)
    # two constraints on one spin-restricted model give different frontiers; neither number
    # is a property of a magnetic configuration, and they are not to be compared as such
    assert low["xtb_frontier_separation"] < 0.2 * high["xtb_frontier_separation"]
