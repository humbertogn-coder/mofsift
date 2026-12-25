"""SBU families and linker strain: small hand-built structures, no optional tool."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from ase import Atoms

from bench_helpers import git, reference_checkout
from chem_fixtures import aqua, oxo_cluster, zinc_acetate, zinc_pyridine_chloride
from mofsift import score
from mofsift.config import parse_config
from mofsift.score import sbu, strain
from periodic_structures import reordered, supercell

ACID = "O=C(O)c1ccc(C(=O)O)cc1"


# --------------------------------------------------------------------- sbu
def paddlewheel(metal="Zn"):
    """Two metals 2.95 A apart, bridged by four formates turned by 90 degrees."""
    symbols, xyz = [metal, metal], [[0, 0, -1.475], [0, 0, 1.475]]
    for angle in range(4):
        c, s = np.cos(angle * np.pi / 2), np.sin(angle * np.pi / 2)
        for symbol, r, z in (("O", 1.95, -1.12), ("O", 1.95, 1.12), ("C", 2.52, 0.0), ("C", 4.02, 0.0)):
            symbols.append(symbol)
            xyz.append([r * c, r * s, z])
    return Atoms(symbols, positions=np.array(xyz) + 8.0, cell=[16, 16, 16], pbc=True)


def test_a_paddlewheel_is_one_unit_of_two_metals():
    found = sbu.describe(paddlewheel())
    assert found["sbu_family"] == "Zn2(O2C)4 CN4,4 0-c"
    assert (found["sbu_nuclearity_max"], found["sbu_connectivity_max"], found["sbu_infinite"]) == (
        2,
        0,
        False,
    )
    assert sbu.describe(paddlewheel("Cu"))["sbu_family"] == "Cu2(O2C)4 CN4,4 0-c"


def test_the_connectivity_counts_linkers_and_not_terminal_ligands():
    # the third carbon of two opposite acids is joined to its counterpart in the next cell
    atoms = paddlewheel()
    atoms.set_cell([2 * 4.02 + 1.5, 16, 16])
    assert sbu.describe(atoms)["sbu_family"] == "Zn2(O2C)4 CN4,4 2-c"


def test_the_same_metal_in_other_surroundings_is_another_family():
    families = {
        sbu.describe(atoms)["sbu_family"]
        for atoms in (paddlewheel(), zinc_acetate(), zinc_pyridine_chloride(), aqua(), oxo_cluster())
    }
    assert len(families) == 5
    assert "(H2O)" not in " ".join(families)  # water is written as OH2, the atom that binds first
    assert any("OH2" in f for f in families)


def test_the_family_does_not_depend_on_the_cell_or_the_order_of_the_atoms():
    atoms = paddlewheel()
    one = sbu.describe(atoms)
    for other in (reordered(atoms), supercell(atoms)):
        found = sbu.describe(other)
        assert found["sbu_family"] == one["sbu_family"]
        assert found["sbu_n_units"] == round(len(other) / len(atoms))


def test_a_rod_has_no_nuclearity():
    # Zn-Cl-Zn-Cl along x: the unit is bonded to its own image
    rod = Atoms("ZnCl", positions=[[0, 5, 5], [2.2, 5, 5]], cell=[4.4, 10, 10], pbc=True)
    found = sbu.describe(rod)
    assert found["sbu_infinite"] and found["sbu_nuclearity_max"] is None
    assert found["sbu_family"].startswith("[Zn]inf-1D") and "periodic" in found["sbu_reason"]


def test_a_structure_without_metal_has_a_reason_and_no_family():
    found = sbu.describe(Atoms("CO", positions=[[0, 0, 0], [1.13, 0, 0]], cell=[8, 8, 8], pbc=True))
    assert found["sbu_family"] is None and found["sbu_reason"] == "no metal atom"


@pytest.mark.reference
def test_the_families_agree_with_the_node_descriptions_of_the_reference_catalogue(tmp_path):
    """Metal, nuclearity, central oxide and carboxylates, against the text the study wrote per node."""
    import subprocess
    import tarfile

    from mofsift.io.structures import read_structure

    checkout = reference_checkout()
    archive = tmp_path / "c.tar"
    with archive.open("wb") as handle:
        subprocess.run(
            ["git", "-C", str(checkout), "archive", "v1.1", "data/catalogue"], stdout=handle, check=True
        )
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path, filter="data")
    folder = tmp_path / "data" / "catalogue"
    table = pd.read_csv(folder / "catalogue.csv")
    table = table[table["passed"]]
    differ = []
    for row in table.itertuples():
        family = sbu.describe(read_structure(folder / "cifs" / f"{row.name}.cif"))["sbu_family"]
        want = re.match(r"([A-Z][a-z]?)(\d+)(O?)\(CO2\)(\d+)", row.node_desc).groups()
        have = re.match(r"([A-Z][a-z]?)(\d+)(?:\(mu4-(O)\))?\(O2C\)(\d+) CN", family)
        if have is None or tuple(g or "" for g in have.groups()) != want:
            differ.append((row.name, family))
    assert len(table) == 131
    # the fluorine atoms of this linker lie within the bond cutoff of the outer magnesium atoms
    assert differ == [("pcu__Mg-N406__long-F8", "Mg3(F)2(O2C)6 CN6,5,5 8-c")]
    assert git(checkout, "status", "--short") == ""


# ------------------------------------------------------------------ strain
def linker_in_a_box(stretch=0.0, smiles=ACID):
    """The free minimum of the linker as a dianion, with one carboxylate moved out by ``stretch``."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(strain.template(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=5000)
    xyz = mol.GetConformer().GetPositions()
    group = mol.GetSubstructMatch(Chem.MolFromSmarts("[#6;R][CX3](=O)[O-]"))
    ring, carbon = xyz[group[0]], xyz[group[1]]
    for i in group[1:]:
        xyz[i] = xyz[i] + stretch * (carbon - ring) / np.linalg.norm(carbon - ring)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    return Atoms(symbols, positions=xyz - xyz.mean(axis=0) + 10, cell=[20, 20, 20], pbc=True)


def test_a_linker_at_its_own_minimum_has_no_strain_and_a_stretched_one_has():
    values = [strain.describe(linker_in_a_box(d), ACID) for d in (0.0, 0.05, 0.10)]
    assert [v["linker_strain_category"] for v in values] == ["ok"] * 3
    none, some, more = (v["linker_strain"] for v in values)
    assert none == pytest.approx(0.0, abs=0.2)
    # a harmonic bond: twice the stretch is about four times the energy
    assert 2.5 < (more - none) / (some - none) < 4.5


def test_the_strain_does_not_depend_on_the_description_of_the_crystal():
    atoms = linker_in_a_box(0.08)
    shifted = atoms.copy()
    shifted.positions += [10, 10, 10]  # the molecule now crosses the cell faces
    shifted.wrap()
    one = strain.describe(atoms, ACID)["linker_strain"]
    assert strain.describe(shifted, ACID)["linker_strain"] == pytest.approx(one, abs=0.1)
    assert strain.describe(reordered(atoms), ACID)["linker_strain"] == pytest.approx(one, abs=0.1)
    two = strain.describe(atoms.repeat((2, 1, 1)), ACID)
    assert two["linker_strain_n"] == 2 and two["linker_strain"] == pytest.approx(one, abs=0.1)


def test_a_substituted_ring_is_mapped_by_its_hydrogen_atoms():
    smiles = "Nc1cc(C(=O)O)ccc1C(=O)O"
    found = strain.describe(linker_in_a_box(0.0, smiles), smiles)
    assert found["linker_strain_category"] == "ok" and abs(found["linker_strain"]) < 0.5


@pytest.mark.parametrize("smiles", ["O=C(O)/C=C\\C(=O)O", "O=C(O)[C@H]1CC[C@@H](C(=O)O)CC1"])
def test_another_isomer_is_not_the_relaxed_linker(smiles):
    """The SMILES of a row often has no stereochemistry; the structure decides which isomer it is."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(strain.template(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    # the lowest conformer of this isomer, found in the same way as by the module
    held = Chem.Mol(mol)
    AllChem.EmbedMultipleConfs(held, 20, randomSeed=5)
    energies = [e for _, e in AllChem.MMFFOptimizeMoleculeConfs(held, maxIters=9000, mmffVariant="MMFF94s")]
    best = int(np.argmin(energies))
    atoms = Atoms(
        [a.GetSymbol() for a in held.GetAtoms()],
        positions=held.GetConformer(best).GetPositions() + 10,
        cell=[25, 25, 25],
        pbc=True,
    )
    flat = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(flat)
    found = strain.describe(atoms, Chem.MolToSmiles(flat))
    assert found["linker_strain_category"] == "ok" and abs(found["linker_strain"]) < 1.0


@pytest.mark.parametrize(
    ("change", "smiles", "reason"),
    [
        (lambda a: a, None, "no linker SMILES"),
        (lambda a: a, "[*]c1ccc([*])cc1", "explicit connection points"),
        (lambda a: a, f"{ACID};{ACID}", "2 different linkers"),
        (lambda a: a, "O=C(O)CCC(=O)O", "is not the linker of the SMILES"),
        (lambda a: a[[k for k in range(len(a)) if k != len(a) - 1]], ACID, "the protonation differs"),
    ],
)
def test_what_cannot_be_told_is_indeterminate_with_its_reason(change, smiles, reason):
    found = strain.describe(change(linker_in_a_box()), smiles)
    assert found["linker_strain"] is None and found["linker_strain_category"] == "indeterminate"
    assert reason in found["linker_strain_reason"]


def test_a_periodic_organic_part_is_indeterminate():
    from periodic_structures import polyethylene

    found = strain.describe(polyethylene(), "CC")
    assert found["linker_strain_category"] == "indeterminate" and "periodic" in found["linker_strain_reason"]


# ------------------------------------------------------------------- stage
def test_the_stage_writes_both_and_changes_nothing_when_they_are_off(tmp_path, minimal_dict):
    from conftest import write_cif

    write_cif(tmp_path / "structures" / "a.cif", linker_in_a_box(0.05))
    write_cif(tmp_path / "structures" / "b.cif", paddlewheel())
    table = pd.DataFrame(
        {
            "formula": pd.array(["C8H4O4", "Zn2C8O8", "ZnO"], dtype="string"),
            "linker_smiles": pd.array([ACID, pd.NA, ACID], dtype="string"),
            "cif_path": pd.array(
                ["structures/a.cif", "structures/b.cif", "structures/no.cif"], dtype="string"
            ),
        },
        index=pd.Index(["a", "b", "c"], name="id"),
    )
    off = parse_config({**minimal_dict, "score": {"components": ["linker_size"]}})
    plain = score.run(table, off, tmp_path).table
    assert not [c for c in plain if c.startswith(("sbu_", "linker_strain"))]
    both = {"components": ["linker_size"], "sbu": {"enabled": True}, "strain": {"enabled": True}}
    out = score.run(table, parse_config({**minimal_dict, "score": both}), tmp_path).table
    pd.testing.assert_frame_equal(out[plain.columns], plain)
    assert out.loc["b", "sbu_family"] == "Zn2(O2C)4 CN4,4 0-c"
    assert out.loc["a", "linker_strain"] > 0 and out.loc["a", "linker_strain_structure"] == "generated"
    assert out.loc["b", "linker_strain_category"] == "indeterminate" and pd.isna(
        out.loc["b", "linker_strain"]
    )
    assert (
        "cannot be read" in out.loc["c", "sbu_reason"]
        and "cannot be read" in out.loc["c", "linker_strain_reason"]
    )
    with pytest.raises(ValueError, match="need the work folder"):
        score.run(table, parse_config({**minimal_dict, "score": both}))
