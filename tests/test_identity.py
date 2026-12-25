"""Structure identity: the geometry hash, groups of duplicates, and what the CIF reader decided."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from ase import Atoms

import periodic_structures as ps
from conftest import methane, write_cif
from mofsift import generate, qc
from mofsift.config import ConfigError, DuplicatesConfig, parse_config
from mofsift.io.structures import read_structure, read_structure_with_notes
from mofsift.io.tables import sha256_file
from mofsift.qc import identity
from mofsift.qc.identity import (
    Entry,
    bond_fingerprint,
    coordination_sequences,
    find_groups,
    geometry_hash,
    reduced_formula,
)

ON = DuplicatesConfig(enabled=True)


def bent(atoms: Atoms, by: float = 0.5) -> Atoms:
    """The cyanide framework with every nitrogen moved sideways: the same bonds, another geometry."""
    out = atoms.copy()
    for atom in out:
        if atom.symbol == "N":
            axis = int(np.argmax(np.abs(atom.position)))
            atom.position[(axis + 1) % 3] += by
    return out


# ------------------------------------------------------------------ geometry hash
def test_the_hash_is_what_the_documentation_says():
    # one carbon at (1/4, 1/2, 3/4) of a cubic cell of 4 angstrom; every number in units of 2^-20
    atoms = Atoms("C", scaled_positions=[[0.25, 0.5, 0.75]], cell=[4.0, 4.0, 4.0], pbc=True)
    unit = 2**20
    payload = {
        "cell": [4 * unit, 4 * unit, 4 * unit, 90 * unit, 90 * unit, 90 * unit],
        "right_handed": True,
        "sites": [[6, unit // 4, unit // 2, 3 * unit // 4]],
        "version": 1,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    assert geometry_hash(atoms) == "g1-" + hashlib.sha256(text.encode("ascii")).hexdigest()[:16]
    assert unit == identity.GRID and identity.GEOMETRY_HASH_VERSION == 1


@pytest.mark.parametrize("build", [ps.diamond, ps.graphite, ps.cyanide_framework, ps.framework_with_guest])
def test_the_hash_ignores_atom_order_lattice_vectors_and_orientation(build):
    atoms = build()
    reference = geometry_hash(atoms)
    assert reference.startswith("g1-") and len(reference) == 19
    for seed in range(5):
        assert geometry_hash(ps.reordered(atoms, seed)) == reference
        assert geometry_hash(ps.lattice_shifted(atoms, seed)) == reference
        assert geometry_hash(ps.lattice_shifted(ps.reordered(atoms, seed), seed + 7)) == reference
    wrapped = ps.lattice_shifted(atoms)
    wrapped.wrap()
    assert geometry_hash(wrapped) == reference
    turned = atoms.copy()
    turned.rotate(33.0, (1.0, 2.0, 3.0), rotate_cell=True)  # the crystal as a whole
    assert geometry_hash(turned) == reference


@pytest.mark.parametrize("build", [ps.diamond, ps.cyanide_framework])
def test_the_hash_changes_with_everything_else(build):
    atoms = build()
    reference = geometry_hash(atoms)
    moved = atoms.copy()
    moved.positions += [0.1, 0.0, 0.0]  # another origin
    nudged = atoms.copy()
    nudged.positions[0] += [1e-4, 0.0, 0.0]  # one atom, by more than the rounding
    stretched = atoms.copy()
    stretched.set_cell(atoms.cell.array * 1.0001, scale_atoms=True)
    other_element = atoms.copy()
    other_element.numbers[0] = 14
    mirrored = atoms.copy()
    mirrored.set_cell(atoms.cell.array * [-1.0, 1.0, 1.0], scale_atoms=True)  # the other hand
    different = [moved, nudged, stretched, other_element, mirrored]
    different += [ps.sheared(atoms), ps.supercell(atoms), atoms.repeat((2, 1, 1)), atoms[:-1]]
    hashes = [geometry_hash(other) for other in different]
    assert reference not in hashes and len(set(hashes)) == len(hashes)
    # below the rounding (2^-20 of a cell edge, about 5e-6 angstrom here) nothing changes
    same = atoms.copy()
    same.positions += 1e-9
    assert geometry_hash(same) == reference


def test_decimal_coordinates_never_sit_on_a_rounding_boundary():
    # Coordinates as a CIF gives them: a fixed number of decimals, many of them ending in 5.
    # Moving atoms by lattice vectors changes the last bits of every number and must not change the hash.
    rng = np.random.default_rng(5)
    cell = [[11.3, 0.0, 0.0], [2.1, 9.7, 0.0], [-1.3, 0.4, 13.9]]
    for decimals in range(1, 9):
        scaled = (rng.integers(0, 10**decimals, (40, 3)) // 5 * 5 + 5) / 10**decimals
        atoms = Atoms("C40", scaled_positions=scaled, cell=cell, pbc=True)
        reference = geometry_hash(atoms)
        for seed in range(4):
            assert geometry_hash(ps.lattice_shifted(atoms, seed)) == reference, decimals
            assert geometry_hash(ps.reordered(ps.lattice_shifted(atoms, seed), seed)) == reference
    # atoms on a cell face: 0, 1 and a value that is 1 within the rounding are the same position
    for value in (0.0, 1.0, 1.0 - 1e-12, -1e-12):
        face = Atoms("C", scaled_positions=[[value, 0.5, 0.5]], cell=[5, 5, 5], pbc=True)
        assert geometry_hash(face) == geometry_hash(
            Atoms("C", scaled_positions=[[0, 0.5, 0.5]], cell=[5] * 3)
        )


def test_the_hash_does_not_depend_on_the_text_of_the_file(tmp_path):
    # PORMAKE writes "Type (np.int64(0), np.int64(0))" or "Type (0, 0)" into the header of its CIFs,
    # depending on the NumPy version: the checksum of the file changes, the structure does not.
    body = """data_x
_cell_length_a 5.06
_cell_length_b 5.06
_cell_length_c 5.06
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Fe0 Fe 0.00000 0.00000 0.00000
C1 C 0.37549 0.00000 0.00000
N2 N 0.60474 0.00000 0.00000
"""
    first = tmp_path / "numpy2.cif"
    first.write_text(
        "# Edge 2, Type (np.int64(0), np.int64(0)), BuildingBlock: E14\n" + body, encoding="utf-8"
    )
    second = tmp_path / "numpy1.cif"
    relabelled = body.replace("Fe0 Fe", "Fe1 Fe").replace("data_x", "data_other")
    second.write_text("# Edge 2, Type (0, 0), BuildingBlock: E14\n" + relabelled, encoding="utf-8")
    assert sha256_file(first) != sha256_file(second)
    assert geometry_hash(read_structure(first)) == geometry_hash(read_structure(second))


def test_reduced_formula():
    assert reduced_formula(ps.diamond()) == "C" and reduced_formula(ps.cyanide_framework()) == "C3FeN3"
    assert reduced_formula(ps.interpenetrated()) == "C3FeN3"
    assert reduced_formula(ps.framework_with_guest()) == "C4H4FeN3"
    assert reduced_formula(ps.benzene_box()) == "CH"


# ------------------------------------------------------------- bonds around an atom
def test_coordination_sequences_of_known_nets():
    assert set(coordination_sequences(ps.diamond())) == {(4, 12, 24, 42, 64, 92)}
    assert set(coordination_sequences(ps.lonsdaleite())) == {(4, 12, 25, 44, 67, 96)}
    assert set(coordination_sequences(ps.graphene_sheet())) == {(3, 6, 9, 12, 15, 18)}
    assert set(coordination_sequences(ps.copper_slab(), shells=1)) == {
        (9,),
        (12,),
    }  # surface and middle layer
    assert coordination_sequences(ps.benzene_box(), shells=4)[0] == (3, 4, 3, 1)  # a carbon of benzene
    assert coordination_sequences(methane(), shells=3) == [
        (4, 0, 0),
        (1, 3, 0),
        (1, 3, 0),
        (1, 3, 0),
        (1, 3, 0),
    ]


def test_the_bond_fingerprint_follows_the_bonds_and_nothing_else():
    atoms = ps.cyanide_framework()
    reference = bond_fingerprint(atoms)
    for other in (ps.reordered(atoms), ps.sheared(atoms), ps.supercell(atoms), atoms.repeat(2), bent(atoms)):
        assert bond_fingerprint(other) == reference
    assert bond_fingerprint(ps.interpenetrated()) == reference  # two copies of the same net
    assert bond_fingerprint(ps.framework_with_guest()) != reference
    # diamond and lonsdaleite differ from the third bond on
    assert bond_fingerprint(ps.diamond()) != bond_fingerprint(ps.lonsdaleite())
    assert bond_fingerprint(ps.diamond(), shells=2) == bond_fingerprint(ps.lonsdaleite(), shells=2)


# ------------------------------------------------------------------------ groups
def _entries(structures, design=None):
    return [
        Entry(name, geometry_hash(atoms), reduced_formula(atoms), len(atoms), design)
        for name, atoms in structures.items()
    ]


def _noisy(atoms, amplitude, seed=1):
    """Every coordinate moved by a random amount of at most ``amplitude`` angstrom."""
    out = atoms.copy()
    out.positions += np.random.default_rng(seed).uniform(-amplitude, amplitude, (len(atoms), 3))
    return out


def test_duplicates_are_found_whatever_the_representation():
    base = ps.cyanide_framework()
    shifted_origin = base.copy()
    shifted_origin.positions += [0.7, -0.2, 1.1]
    structures = {
        "a-base": base,
        "b-reordered": ps.reordered(base),
        "c-lattice-vectors": ps.lattice_shifted(base),
        "d-origin": shifted_origin,
        "e-other-cell": ps.sheared(base),
        "f-supercell": ps.supercell(base),
        "g-diagonal-supercell": base.repeat((2, 1, 1)),
        "h-noise-inside": _noisy(base, 0.05),
        "i-noise-outside": _noisy(base, 0.6),
    }
    found = find_groups(_entries(structures), structures.__getitem__, ON)
    assert {name: found[name].duplicate_kind for name in structures} == {
        "a-base": None,
        "b-reordered": "exact",
        "c-lattice-vectors": "exact",
        "d-origin": "same_cell",
        "e-other-cell": "other_cell",
        "f-supercell": "supercell",
        "g-diagonal-supercell": "supercell",
        "h-noise-inside": "same_cell",
        "i-noise-outside": None,
    }
    for name in structures:
        group = "i-noise-outside" if name == "i-noise-outside" else "a-base"
        assert found[name].structure_id == group
        assert found[name].duplicate_of == (None if name == group else group)
        assert found[name].notes == []
        # one composition, two structures that do not match: a group, and nothing more is claimed
        assert found[name].composition_group == "a-base" and found[name].conformation_group is None


def test_the_tolerances_decide_what_matches():
    base = ps.cyanide_framework()
    # (volume / atoms)^(1/3) is 2.646 angstrom here: stol 0.1 accepts displacements up to 0.26 angstrom
    assert (base.cell.volume / len(base)) ** (1 / 3) == pytest.approx(2.646, abs=1e-3)
    one_atom = base.copy()
    one_atom.positions[3] += [0.0, 0.0, 0.20]
    far = base.copy()
    far.positions[3] += [0.0, 0.0, 0.40]
    structures = {"a": base, "b": one_atom, "c": far}

    def kinds(**keys):
        found = find_groups(
            _entries(structures), structures.__getitem__, DuplicatesConfig(enabled=True, **keys)
        )
        return [found[name].duplicate_kind for name in "abc"]

    assert kinds() == [None, "same_cell", None]
    assert kinds(stol=0.05) == [None, None, None]
    assert kinds(stol=0.2) == [None, "same_cell", "same_cell"]
    # the cell: 3 % longer along x is inside ltol 0.05 and outside 0.02
    longer = base.copy()
    longer.set_cell(base.cell.array * [1.03, 1.0, 1.0], scale_atoms=True)
    structures = {"a": base, "b": longer, "c": far}
    assert kinds()[1] == "same_cell" and kinds(ltol=0.02)[1] is None
    # the angles: a shear of 1.5 degrees is inside angle_tol 2 and outside 1
    leaning = base.copy()
    cell = base.cell.array.copy()
    cell[0, 1] = cell[0, 0] * np.tan(np.radians(1.5))
    leaning.set_cell(cell, scale_atoms=True)
    structures = {"a": base, "b": leaning, "c": far}
    assert kinds()[1] == "same_cell" and kinds(angle_tol=1.0)[1] is None


def test_polymorphs_and_conformations_are_groups_not_verdicts():
    # diamond and lonsdaleite: one composition, two nets
    structures = {"dia": ps.diamond(), "lon": ps.lonsdaleite(), "dia-2": ps.supercell(ps.diamond())}
    found = find_groups(_entries(structures), structures.__getitem__, ON)
    assert [found[n].structure_id for n in ("dia", "dia-2", "lon")] == ["dia", "dia", "lon"]
    assert {found[n].composition_group for n in structures} == {"dia"}
    assert {found[n].conformation_group for n in structures} == {None}  # no design is known for files
    # two geometries of one design (same net, same nodes, same bonds): conformations
    base = ps.cyanide_framework()
    structures = {"x1": base, "x2": bent(base), "x3": ps.reordered(bent(base))}
    same_design = find_groups(_entries(structures, design="pcu N1"), structures.__getitem__, ON)
    assert [same_design[n].structure_id for n in structures] == ["x1", "x2", "x2"]
    assert {same_design[n].composition_group for n in structures} == {"x1"}
    assert {same_design[n].conformation_group for n in structures} == {"x1"}
    # the same structures built on different nets are potential polymorphs only
    entries = _entries(structures)
    designs = {"x1": "pcu N1", "x2": "acs N1", "x3": "acs N1"}
    entries = [Entry(e.id, e.geometry_hash, e.formula, e.n_atoms, designs[e.id]) for e in entries]
    other_design = find_groups(entries, structures.__getitem__, ON)
    assert {other_design[n].composition_group for n in structures} == {"x1"}
    assert {other_design[n].conformation_group for n in structures} == {None}
    # one design, other bonds (a guest in the cavity changes the composition; a broken bond does not)
    broken = base.copy()
    broken.positions[2] += [0.0, 2.0, 0.0]  # the nitrogen along x leaves its carbon and its iron
    structures = {"x1": base, "x2": broken}
    assert bond_fingerprint(base) != bond_fingerprint(broken)
    found = find_groups(_entries(structures, design="pcu N1"), structures.__getitem__, ON)
    assert found["x2"].composition_group == "x1" and found["x2"].conformation_group is None


def test_groups_do_not_depend_on_the_order_of_the_rows():
    base = ps.cyanide_framework()
    structures = {
        "m3": base,
        "m1": ps.sheared(base),
        "m2": ps.reordered(base),
        "m7": bent(base),
        "m4": ps.supercell(bent(base)),
        "m9": ps.diamond(),
        "m5": ps.lonsdaleite(),
        "m6": ps.graphene_sheet(),
        "m8": ps.diamond().repeat((1, 1, 2)),
    }
    entries = _entries(structures, design="pcu N1")
    reference = find_groups(entries, structures.__getitem__, ON)
    rng = np.random.default_rng(11)
    for _ in range(5):
        shuffled = [entries[k] for k in rng.permutation(len(entries))]
        assert find_groups(shuffled, structures.__getitem__, ON) == reference
    # a group is named by its smallest ID, wherever that row stands in the table
    assert reference["m3"].structure_id == "m1" and reference["m3"].duplicate_kind == "other_cell"
    assert reference["m2"].structure_id == "m1" and reference["m2"].duplicate_kind == "other_cell"
    assert reference["m7"].structure_id == "m4" and reference["m7"].duplicate_kind == "supercell"
    assert reference["m9"].structure_id == "m8" and reference["m6"].structure_id == "m6"
    assert reference["m1"].composition_group == "m1" and reference["m5"].composition_group == "m5"
    assert reference["m6"].composition_group == "m5"  # graphene: carbon as well, another structure
    with pytest.raises(ValueError, match="different IDs"):
        find_groups([entries[0], entries[0]], structures.__getitem__, ON)


def test_structures_are_read_only_when_they_have_to_be_compared():
    structures = {"a": ps.diamond(), "b": ps.reordered(ps.diamond()), "c": ps.cyanide_framework()}
    asked = []

    def load(name):
        asked.append(name)
        return structures[name]

    found = find_groups(_entries(structures), load, ON)
    assert asked == []  # equal hashes and different compositions decide without any structure
    assert found["b"].duplicate_kind == "exact" and found["c"].structure_id == "c"
    assert found["c"].composition_group is None and found["a"].composition_group is None
    structures["d"] = ps.lonsdaleite()
    find_groups(_entries(structures), load, ON)
    assert sorted(asked) == ["a", "d"]  # one comparison: diamond against lonsdaleite


def test_limits_on_the_cost_are_recorded_with_the_rows():
    base = ps.cyanide_framework()
    structures = {"a": base, "b": ps.reordered(base), "c": ps.supercell(base), "d": ps.sheared(base)}
    small = DuplicatesConfig(enabled=True, max_atoms=10)
    found = find_groups(_entries(structures), structures.__getitem__, small)
    # the supercell (28 atoms) is above the limit: it is compared by its hash only, and says so
    assert found["c"].structure_id == "c" and found["c"].duplicate_of is None
    assert found["c"].notes == ["28 atoms (qc.duplicates.max_atoms is 10): compared by geometry hash only"]
    assert found["b"].duplicate_kind == "exact" and found["d"].duplicate_kind == "other_cell"
    assert found["a"].notes == [] and found["a"].composition_group == "a"
    # more different structures of one composition than max_group_size: none of them is matched
    crowded = DuplicatesConfig(enabled=True, max_group_size=2)
    found = find_groups(_entries(structures), structures.__getitem__, crowded)
    note = (
        "3 different structures of this composition (qc.duplicates.max_group_size is 2): "
        "compared by geometry hash only"
    )
    assert [found[n].structure_id for n in "abcd"] == ["a", "a", "c", "d"]
    assert all(found[n].notes == [note] for n in "abcd")
    assert found["b"].duplicate_kind == "exact"  # equal hashes are still found


def test_a_comparison_that_fails_is_recorded_and_costs_one_pair(monkeypatch):
    structures = {"a": ps.diamond(), "b": ps.lonsdaleite(), "c": ps.supercell(ps.diamond())}
    real = identity._relation

    def flaky(matcher, first, second, cfg):
        if second.n_atoms == 4:  # lonsdaleite
            raise RuntimeError("no  lattice\nmapping")
        return real(matcher, first, second, cfg)

    monkeypatch.setattr(identity, "_relation", flaky)
    found = find_groups(_entries(structures), structures.__getitem__, ON)
    assert found["b"].structure_id == "b"
    assert found["b"].notes == ["comparison with a failed: RuntimeError: no lattice mapping"]
    assert found["c"].structure_id == "a" and found["c"].notes == []

    def unreadable(name):
        raise OSError("gone")

    found = find_groups(_entries(structures), unreadable, ON)
    assert found["b"].notes == ["comparison with a failed: OSError: gone"]
    assert [found[n].structure_id for n in "abc"] == ["a", "b", "c"]


def test_config_keys_are_validated(minimal_dict):
    cfg = parse_config(minimal_dict).qc.duplicates
    assert (cfg.enabled, cfg.ltol, cfg.stol, cfg.angle_tol) == (False, 0.05, 0.1, 2.0)
    assert (cfg.max_atoms, cfg.max_group_size) == (500, 100)
    for key, value in (
        ("ltol", 0),
        ("stol", -0.1),
        ("angle_tol", 0),
        ("max_atoms", 0),
        ("max_group_size", 1),
    ):
        minimal_dict["qc"] = {"duplicates": {key: value}}
        with pytest.raises(ConfigError, match=rf"qc\.duplicates\.{key}"):
            parse_config(minimal_dict)
    minimal_dict["qc"] = {"duplicates": {"tolerance": 0.1}}
    with pytest.raises(ConfigError, match="unknown key"):
        parse_config(minimal_dict)


# --------------------------------------------------------------------- the stage
@pytest.fixture
def copies(tmp_path):
    folder = tmp_path / "cifs"
    base = ps.cyanide_framework()
    write_cif(folder / "base.cif", base)
    write_cif(folder / "reordered.cif", ps.reordered(base))
    write_cif(folder / "supercell.cif", ps.supercell(base))
    write_cif(folder / "bent.cif", bent(base))
    write_cif(folder / "diamond.cif", ps.diamond())
    return folder


def _qc_table(folder, workdir, **qc_keys):
    cfg = parse_config(
        {"project": "t", "generate": {"source": "cifs", "cif_dir": str(folder)}, "qc": qc_keys}
    )
    table = generate.run(cfg, workdir).table
    return cfg, table, qc.run(table, cfg, workdir)


GROUP_COLUMNS = [
    "structure_id",
    "duplicate_of",
    "duplicate_kind",
    "composition_group",
    "conformation_group",
    "duplicate_note",
]


def test_the_hash_is_always_written_and_the_groups_only_on_request(tmp_path, copies):
    _, _, table = _qc_table(copies, tmp_path / "work")
    t = table.set_index("name")
    assert t["geometry_hash"].str.fullmatch(r"g1-[0-9a-f]{16}").all()
    assert t.loc["base", "geometry_hash"] == t.loc["reordered", "geometry_hash"]
    assert t["geometry_hash"].nunique() == 4
    assert t[GROUP_COLUMNS].isna().all().all()  # the comparison did not run: nothing is claimed
    assert t["qc_pass"].all()  # identity never changes a verdict


def test_the_stage_writes_the_groups(tmp_path, copies):
    _, _, table = _qc_table(copies, tmp_path / "work", duplicates={"enabled": True})
    t = table.set_index("name")
    ids = {name: rid for rid, name in table["name"].items()}
    first = min(ids["base"], ids["reordered"], ids["supercell"])
    assert set(t.loc[["base", "reordered", "supercell"], "structure_id"]) == {first}
    kinds = t["duplicate_kind"].fillna("").to_dict()
    assert kinds["bent"] == "" and kinds["diamond"] == ""
    assert sorted(kinds[n] for n in ("base", "reordered", "supercell")) in (
        ["", "exact", "supercell"],  # the base or its reordered copy names the group
        ["", "supercell", "supercell"],  # the supercell names the group
    )
    assert (
        t["duplicate_of"].isna() == (t["structure_id"] == pd.Series(t.index.map(ids), index=t.index))
    ).all()
    assert t.loc["bent", "structure_id"] == ids["bent"]
    framework = ["base", "reordered", "supercell", "bent"]
    assert set(t.loc[framework, "composition_group"]) == {min(ids[n] for n in framework)}
    assert (
        pd.isna(t.loc["diamond", "composition_group"]) and t.loc["diamond", "structure_id"] == ids["diamond"]
    )
    assert t["conformation_group"].isna().all() and t["duplicate_note"].isna().all()
    assert t["qc_pass"].all()


def test_the_groups_are_the_same_for_another_order_of_the_table(tmp_path, copies):
    cfg, table, checked = _qc_table(copies, tmp_path / "work", duplicates={"enabled": True})
    again = qc.run(table.iloc[::-1], cfg, tmp_path / "work")
    pd.testing.assert_frame_equal(again.loc[checked.index], checked)
    shuffled = table.sample(frac=1.0, random_state=3)
    pd.testing.assert_frame_equal(qc.run(shuffled, cfg, tmp_path / "work").loc[checked.index], checked)


def test_assembled_rows_of_one_design_are_reported_as_conformations(tmp_path, fake_adapter):
    # two edges that give the same net, nodes and composition (the fake build returns one geometry)
    cfg = parse_config(
        {
            "project": "t",
            "generate": {"source": "pormake", "topologies": ["one"], "nodes": ["A4"], "edges": ["L", "M"]},
            # in a box of 1000 A3 with five atoms, stol 0.02 accepts displacements up to 0.12 angstrom
            "qc": {
                "dimensionality": {"accepted_dimensions": [0]},
                "duplicates": {"enabled": True, "stol": 0.02},
            },
        }
    )
    table = generate.run(cfg, tmp_path, adapter=fake_adapter).table
    checked = qc.run(table, cfg, tmp_path)
    first = min(checked.index)
    assert set(checked["structure_id"]) == {first} and set(checked["geometry_hash"].unique()) != set()
    assert checked.loc[checked.index != first, "duplicate_kind"].tolist() == ["exact"]
    assert checked["composition_group"].isna().all()  # one structure: nothing to group
    # give the second design another geometry of the same bonds: one composition, two conformations
    second = max(checked.index)
    moved = methane()
    moved.positions[1:] += 0.14 * (moved.positions[1:] - moved.positions[0])  # C-H 1.24 instead of 1.09
    write_cif(tmp_path / table.loc[second, "cif_path"], moved)
    checked = qc.run(table, cfg, tmp_path)
    assert checked["structure_id"].tolist() == list(checked.index)
    assert set(checked["composition_group"]) == {first} and set(checked["conformation_group"]) == {first}


# ----------------------------------------------------------- what the reader decided
TWO_BLOCKS = """data_first
_cell_length_a 5
_cell_length_b 5
_cell_length_c 5
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cu1 Cu 0 0 0
Cu2 Cu 0.5 0.5 0
Cu3 Cu 0.5 0 0.5
Cu4 Cu 0 0.5 0.5
data_second
_cell_length_a 3.567
_cell_length_b 3.567
_cell_length_c 3.567
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F d -3 m'
_symmetry_Int_Tables_number 227
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0 0 0
"""

DISORDERED = """data_global
_journal_name_full 'no atoms in this block'
data_disordered
_cell_length_a 5
_cell_length_b 5
_cell_length_c 5
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Zn1 Zn 0 0 0 0.5
Cu1 Cu 0 0 0 0.5
O1 O 0.5 0.5 0.5 0.25(2)
O2 O 0.25 0.25 0.25 1.0
O3 O 0.75 0.75 0.75 0.9999
C1 C 0.75 0.25 0.25 1
"""


def test_the_reader_says_what_it_decided(tmp_path):
    two = tmp_path / "two.cif"
    two.write_text(TWO_BLOCKS, encoding="utf-8")
    atoms, notes = read_structure_with_notes(two)
    assert atoms.get_chemical_formula() == "C8"  # the last block, expanded by its symmetry
    assert notes == ["2 data blocks with atoms: the last one was read"]
    disordered = tmp_path / "disordered.cif"
    disordered.write_text(DISORDERED, encoding="utf-8")
    atoms, notes = read_structure_with_notes(disordered)
    assert (
        atoms.get_chemical_formula() == "CCuO3"
    )  # Zn and Cu on one site became one Cu; every O is a full atom
    assert notes == [  # a block without atoms does not count; an occupancy of 0.9999 is full
        "1 site(s) shared by several elements: one element was kept per site",
        "1 site(s) with partial occupancy were read as full atoms",
    ]
    # an ordered file has no notes, and read_structure returns the same structure in every case
    plain = write_cif(tmp_path / "plain.cif", ps.diamond())
    assert read_structure_with_notes(plain)[1] == []
    for path in (two, disordered, plain):
        with_notes = read_structure_with_notes(path)[0]
        assert read_structure(path).get_chemical_formula() == with_notes.get_chemical_formula()
        assert np.array_equal(read_structure(path).positions, with_notes.positions)


def test_the_stages_record_what_the_reader_decided(tmp_path):
    folder = tmp_path / "cifs"
    folder.mkdir()
    (folder / "two.cif").write_text(TWO_BLOCKS, encoding="utf-8")
    (folder / "disordered.cif").write_text(DISORDERED, encoding="utf-8")
    write_cif(folder / "plain.cif", ps.diamond())
    cfg = parse_config({"project": "t", "generate": {"source": "cifs", "cif_dir": str(folder)}})
    result = generate.run(cfg, tmp_path / "work")
    assert result.notes == [
        "disordered.cif: 1 site(s) shared by several elements: one element was kept per site",
        "disordered.cif: 1 site(s) with partial occupancy were read as full atoms",
        "two.cif: 2 data blocks with atoms: the last one was read",
    ]
    t = qc.run(result.table, cfg, tmp_path / "work").set_index("name")
    assert t.loc["two", "qc_structure_notes"] == "2 data blocks with atoms: the last one was read"
    assert t.loc["disordered", "qc_structure_notes"] == (
        "1 site(s) shared by several elements: one element was kept per site; "
        "1 site(s) with partial occupancy were read as full atoms"
    )
    assert pd.isna(t.loc["plain", "qc_structure_notes"])
    assert (t["qc_status"] == "ok").all()  # a note is not a failure of the reader
    assert t.loc["two", "geometry_hash"] == t.loc["plain", "geometry_hash"]  # both are diamond
