"""The conventions of tblite behind the orbital-character columns, on molecules whose answer is known.

Real tblite calculations (GFN1-xTB, 500 K, molecule in a periodic 12 angstrom box, Gamma point),
about fifteen seconds in total. What is checked, and why it is known:

* the levels are the columns of the coefficient matrix and are orthonormal in the metric of the
  overlap matrix; the density matrix is ``C n C^T`` and ``tr(P S)`` is the electron count;
* ethylene: the highest filled level is the pi bond and the lowest empty one pi*, both made of
  the two carbon p orbitals perpendicular to the plane only (symmetry), half on each carbon;
* benzene: both frontier levels are doubly degenerate, and the pair, not each partner, is
  spread evenly over the six carbon atoms (inverse participation ratio 1/6);
* water: the highest filled level is the oxygen p lone pair, perpendicular to the plane;
* a copper atom: 3d filled, 4s singly occupied, 4p empty;
* copper formate: the two singly occupied levels are mostly copper d.

Numbers fixed by symmetry are compared to 1e-4 (the rounding of the columns). The numbers of
copper formate and carbon monoxide are not known answers: they are the values of tblite 0.8.0,
kept as regression values with a tolerance of 0.02, next to the qualitative statement they support.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from conftest import write_cif
from mofsift.describe import xtb
from mofsift.describe import xtb_orbitals as orb

pytestmark = [
    pytest.mark.external,
    pytest.mark.skipif(importlib.util.find_spec("tblite") is None, reason="needs tblite"),
]

EXACT = 1.0001e-4  # fixed by symmetry; the columns are rounded to 1e-4
MEASURED = 0.02


def _boxed(atoms, length=12.0):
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


def _compute(tmp_path, name, atoms, orbital_character=True):
    cif = write_cif(tmp_path / f"{name}.cif", _boxed(atoms))
    settings = xtb.settings("GFN1-xTB", True, "high_spin", 500.0, 500, orbital_character)
    values = xtb.compute_tblite(cif, settings)
    extra = values.pop("stored_extra")
    assert set(values) == {*xtb.COLUMNS, *xtb.OPTIONAL_COLUMNS}
    return values, extra


def _fractions(values, name):
    return {key: values[f"xtb_{name}_{key}_fraction"] for key in (*orb.CLASSES, "metal_d")}


def test_the_conventions_of_tblite_on_ethylene():
    """What ``xtb_orbitals`` assumes about the matrices, asked of tblite directly."""
    from tblite.interface import Calculator

    atoms = _boxed(molecule("C2H4"))
    calc = Calculator(
        "GFN1-xTB",
        atoms.numbers,
        atoms.positions * xtb.ANGSTROM_TO_BOHR,
        lattice=atoms.cell.array * xtb.ANGSTROM_TO_BOHR,
        periodic=np.array([True, True, True]),
    )
    calc.set("temperature", 500.0 * xtb.KELVIN_TO_HARTREE)
    calc.set("verbosity", 0)
    calc.set("save-integrals", 1)
    result = calc.singlepoint()
    energies, occupations = result.get("orbital-energies"), result.get("orbital-occupations")
    c, s, p = (result.get(k) for k in ("orbital-coefficients", "overlap-matrix", "density-matrix"))
    n = len(energies)
    assert n == 16 and c.shape == s.shape == p.shape == (16, 16)  # C: 2s 2p; H: 1s 2s (GFN1-xTB)
    # symmetric, with normalised orbitals; the periodic images of the box add 1.6e-10 to the diagonal
    assert np.abs(s - s.T).max() < 1e-12 and np.abs(np.diag(s) - 1).max() < 1e-8
    # levels in columns, orthonormal in the metric of the overlap; rows are not
    assert np.abs(c.T @ s @ c - np.eye(n)).max() < 1e-10
    assert np.abs(c @ s @ c.T - np.eye(n)).max() > 0.1
    # the density matrix is C n C^T, and it holds the twelve valence electrons
    assert np.abs(p - (c * occupations) @ c.T).max() < 1e-10
    assert np.trace(p @ s) == pytest.approx(12.0, abs=1e-8) and occupations.sum() == pytest.approx(12.0)
    assert (np.diff(energies) >= 0).all()
    # which atom and which shell an orbital belongs to
    orbital_map = np.asarray(calc.get("orbital-map"), dtype=int)
    atom_of = np.asarray(calc.get("shell-map"), dtype=int)[orbital_map]
    l_of = np.asarray(calc.get("angular-momenta"), dtype=int)[orbital_map]
    assert atom_of.tolist() == [0] * 4 + [1] * 4 + [2, 2, 3, 3, 4, 4, 5, 5]
    assert l_of.tolist() == [0, 1, 1, 1] * 2 + [0] * 8
    # the pi and pi* levels: half on each carbon, p only, nothing on hydrogen
    basis = orb.Basis(atom_of, l_of, atoms.get_chemical_symbols())
    for level in (5, 6):  # six filled levels
        q = orb.mulliken_populations(c, s, [level])
        assert q.sum() == pytest.approx(1.0, abs=1e-10)
        per_atom = np.bincount(atom_of, weights=q[:, 0], minlength=6)
        assert per_atom == pytest.approx([0.5, 0.5, 0, 0, 0, 0], abs=1e-8)
        found = orb.set_character(q, basis)
        assert found["by_shell"] == {"C p": 1.0, "C s": 0.0, "H s": 0.0} and found["ipr"] == 0.5


def test_ethylene_pi_and_pi_star_through_the_worker(tmp_path):
    values, extra = _compute(tmp_path, "c2h4", molecule("C2H4"))
    assert values["xtb_orbital_analysis"] == "ok" and values["xtb_reliability"] == "ok"
    for name in ("filled", "empty"):
        assert values[f"xtb_{name}_n_averaged"] == 1
        assert _fractions(values, name) == pytest.approx(
            {"metal": 0, "carbon": 1, "nitrogen": 0, "oxygen": 0, "other": 0, "metal_d": 0}, abs=EXACT
        )
        assert values[f"xtb_{name}_dominant_element"] == "C"
        assert values[f"xtb_{name}_ipr"] == pytest.approx(0.5, abs=EXACT)
        assert extra["orbital_character"]["sets"][name]["by_shell"]["C p"] == pytest.approx(1.0, abs=EXACT)
    assert extra["orbital_character"]["sets"]["filled"]["levels"] == [5]
    assert extra["orbital_character"]["sets"]["empty"]["levels"] == [6]
    assert all(values[c] is None for c in xtb.ORBITAL_COLUMNS if c.startswith("xtb_singly_"))
    assert values["xtb_orbital_negative_population"] == pytest.approx(0.0, abs=EXACT)


def test_the_degenerate_frontier_pairs_of_benzene_are_averaged(tmp_path):
    values, _ = _compute(tmp_path, "c6h6", molecule("C6H6"))
    for name in ("filled", "empty"):
        assert values[f"xtb_{name}_n_averaged"] == 2  # e1g and e2u
        assert values[f"xtb_{name}_carbon_fraction"] == pytest.approx(1.0, abs=EXACT)
        # one partner alone is not spread evenly; the pair is: six atoms with 1/6 each
        assert values[f"xtb_{name}_ipr"] == pytest.approx(1 / 6, abs=EXACT)


def test_water_and_carbon_monoxide(tmp_path):
    water, extra = _compute(tmp_path, "h2o", molecule("H2O"))
    assert water["xtb_filled_oxygen_fraction"] == pytest.approx(1.0, abs=EXACT)  # the 1b1 lone pair
    assert extra["orbital_character"]["sets"]["filled"]["by_shell"]["O p"] == pytest.approx(1.0, abs=EXACT)
    assert water["xtb_filled_ipr"] == pytest.approx(1.0, abs=EXACT)
    assert water["xtb_empty_dominant_element"] == "H" and water["xtb_empty_other_fraction"] > 0.9
    carbon_monoxide, _ = _compute(tmp_path, "co", molecule("CO"))
    # the 5 sigma lone pair on carbon and the degenerate 2 pi* pair, larger on carbon
    assert carbon_monoxide["xtb_filled_n_averaged"] == 1 and carbon_monoxide["xtb_empty_n_averaged"] == 2
    assert carbon_monoxide["xtb_filled_carbon_fraction"] == pytest.approx(0.8955, abs=MEASURED)
    assert carbon_monoxide["xtb_empty_carbon_fraction"] == pytest.approx(0.7517, abs=MEASURED)
    total = carbon_monoxide["xtb_empty_carbon_fraction"] + carbon_monoxide["xtb_empty_oxygen_fraction"]
    assert total == pytest.approx(1.0, abs=2 * EXACT)


def test_the_shells_of_a_copper_atom(tmp_path):
    """3d10 4s1: five filled d levels, one singly occupied s level, three empty p levels."""
    values, extra = _compute(tmp_path, "cu", Atoms("Cu", positions=[[0.0, 0.0, 0.0]]))
    assert values["xtb_unpaired_electrons"] == 1 and values["xtb_reliability"] == "limited"
    counts = [values[f"xtb_{name}_n_averaged"] for name in ("filled", "singly", "empty")]
    assert counts == [5, 1, 3]
    assert values["xtb_filled_metal_d_fraction"] == pytest.approx(1.0, abs=EXACT)
    assert values["xtb_singly_metal_d_fraction"] == pytest.approx(0.0, abs=EXACT)
    assert values["xtb_empty_metal_d_fraction"] == pytest.approx(0.0, abs=EXACT)
    sets = extra["orbital_character"]["sets"]
    assert sets["singly"]["by_shell"]["Cu s"] == pytest.approx(1.0, abs=EXACT)
    assert sets["empty"]["by_shell"]["Cu p"] == pytest.approx(1.0, abs=EXACT)
    for name in ("filled", "singly", "empty"):
        assert values[f"xtb_{name}_metal_fraction"] == pytest.approx(1.0, abs=EXACT)
        assert values[f"xtb_{name}_ipr"] == pytest.approx(1.0, abs=EXACT)
        assert values[f"xtb_{name}_dominant_element"] == "Cu"


def test_the_unpaired_electrons_of_copper_formate_sit_on_the_copper_d_shells(tmp_path):
    values, _ = _compute(tmp_path, "cu2", copper_formate())
    assert values["xtb_unpaired_electrons"] == 2 and values["xtb_singly_n_averaged"] == 2
    singly = _fractions(values, "singly")
    assert singly["metal_d"] == pytest.approx(0.7669, abs=MEASURED)  # Cu d(x2-y2), antibonding with O
    assert singly["oxygen"] == pytest.approx(0.19, abs=MEASURED)
    assert singly["metal"] == pytest.approx(singly["metal_d"], abs=0.01)
    assert sum(singly[name] for name in orb.CLASSES) == pytest.approx(1.0, abs=5 * EXACT)
    assert values["xtb_singly_dominant_element"] == "Cu"
    # two copper atoms with 0.38 each, the rest on eight oxygen atoms: 0.2989 measured
    assert 0.25 < values["xtb_singly_ipr"] < 0.35
    assert values["xtb_filled_metal_d_fraction"] > 0.9  # the highest filled level is a copper d level
    assert values["xtb_empty_dominant_element"] == "C"  # the lowest empty levels are on the formates
    assert values["xtb_empty_metal_fraction"] < 0.05

    # switching the analysis off changes nothing else, and says why the columns are empty
    off, _ = _compute(tmp_path, "cu2", copper_formate(), orbital_character=False)
    others = [*xtb.COLUMNS, *xtb.CLASS_COLUMNS]
    assert {c: off[c] for c in others} == {c: values[c] for c in others}
    assert off["xtb_orbital_analysis"] == "off"
    assert off["xtb_orbital_analysis_reason"] == "switched off (describe.xtb.orbital_character: false)"
    assert all(off[c] is None for c in xtb.ORBITAL_COLUMNS if not c.startswith("xtb_orbital_analysis"))


def test_the_columns_reach_the_table_and_the_record_through_the_stage(tmp_path):
    import json

    from mofsift import describe, generate, qc
    from mofsift.config import parse_config
    from mofsift.describe import cache
    from mofsift.plan import plan_stages

    write_cif(tmp_path / "cifs" / "cu2.cif", _boxed(copper_formate()))

    def run(**xtb_keys):
        data = {
            "project": "t",
            "generate": {"source": "cifs", "cif_dir": str(tmp_path / "cifs")},
            "describe": {
                "only_qc_passed": False,  # a molecule in a box, described whatever qc says
                "geometry": {"enabled": False},
                "xtb": {"enabled": True, **xtb_keys},
            },
        }
        cfg = parse_config(data)
        work = tmp_path / "work"
        table = qc.run(generate.run(cfg, work).table, cfg, work)
        plans = {p.stage: p for p in plan_stages(cfg, {"tblite": True, "pyzeo": False, "chgnet": False})}
        result = describe.run(table, cfg, work, plans=plans)
        record = json.loads(cache.cache_path(work, "xtb", str(table.index[0])).read_text("utf-8"))
        return result, record

    result, record = run()
    row = result.table.iloc[0]
    assert row["describe_xtb_status"] == "ok", row["describe_xtb_skip_reason"]
    assert row["describe_xtb_origin"] == "current" and record["provenance"]["algorithm_version"] == 3
    types = {c: str(result.table[c].dtype) for c in xtb.ORBITAL_COLUMNS}
    assert types == {c: xtb.OPTIONAL_COLUMNS[c] for c in xtb.ORBITAL_COLUMNS}
    assert row["xtb_orbital_analysis"] == "ok" and row["xtb_singly_n_averaged"] == 2
    assert row["xtb_singly_metal_d_fraction"] == pytest.approx(0.7669, abs=MEASURED)
    assert row["xtb_singly_dominant_element"] == "Cu"
    assert record["settings"] == xtb.settings("GFN1-xTB", True, "high_spin", 500.0, 500)
    assert "orbital_character" not in record["settings"]  # the settings of a config without the key
    kept = record["stored_extra"]["orbital_character"]
    assert set(kept["sets"]) == {"filled", "empty", "singly"} and len(json.dumps(kept)) < 1500
    assert kept["sets"]["singly"]["by_shell"]["Cu d"] == row["xtb_singly_metal_d_fraction"]
    assert result.reports["xtb"].reuse["new"] == 1 and run()[0].reports["xtb"].reuse["compatible"] == 1
    # switched off: other settings, so a result of its own, with the reason in the row
    off, off_record = run(orbital_character=False)
    assert off.reports["xtb"].reuse["new"] == 1 and off_record["settings"]["orbital_character"] is False
    off_row = off.table.iloc[0]
    assert off_row["xtb_orbital_analysis"] == "off" and off_row["xtb_gap"] == row["xtb_gap"]
    assert off_row["xtb_reliability"] == row["xtb_reliability"]
    assert off.table[[c for c in xtb.ORBITAL_COLUMNS if "analysis" not in c]].isna().all().all()
