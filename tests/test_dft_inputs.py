"""Input text of the DFT interface: preset, INCAR, KPOINTS, POSCAR, ``POTCAR.spec``, the POTCAR check.

Expected values are written out by hand from the preset (``mofsift.dft.presets``) and from the
formulas of the docstrings. No file of the reference study is used.
"""

from __future__ import annotations

import pytest
from ase import Atoms
from pydantic import ValidationError

from dft_fixtures import potcar_titles_text, two_dimers
from mofsift.config import parse_config
from mofsift.dft import inputs, magnetism
from mofsift.dft.config import DftConfig, DftIncarConfig, DftKpointsConfig
from mofsift.dft.presets import MOFAL_V2, get_preset, preset_table


def _incar(stage="relax", symbols=("Cu", "O"), magmom="1 0", nk=1, isym=False, user=None):
    return inputs.build_incar(
        system="x (test)",
        stage=stage,
        symbols=list(symbols),
        magmom=magmom,
        isym_zero=isym,
        n_kpoints=nk,
        preset=MOFAL_V2,
        user=user or DftIncarConfig(),
    )


# ---------------------------------------------------------------------------- preset
def test_the_preset_holds_the_values_of_the_study():
    relax = {t.name: t.value for t in MOFAL_V2.stage_tags["relax"]}
    static = {t.name: t.value for t in MOFAL_V2.stage_tags["static"]}
    assert relax == {
        "PREC": "Accurate", "ENCUT": "520", "LASPH": ".TRUE.", "ISPIN": "2", "IVDW": "12", "LREAL": "Auto",
        "NCORE": "4", "LWAVE": ".FALSE.", "LMAXMIX": "4", "EDIFF": "1E-5", "NELM": "120", "ALGO": "Normal",
        "ISMEAR": "0", "SIGMA": "0.01", "IBRION": "2", "ISIF": "3", "NSW": "300", "EDIFFG": "-0.05",
        "LCHARG": ".FALSE.", "LORBIT": "11",
    }  # fmt: skip
    assert {k: static[k] for k in ("EDIFF", "NELM", "IBRION", "NSW", "NEDOS")} == {
        "EDIFF": "1E-6", "NELM": "300", "IBRION": "-1", "NSW": "0", "NEDOS": "3001",
    }  # fmt: skip
    assert "EDIFFG" not in static and "ISIF" not in static
    assert MOFAL_V2.initial_moments == {
        "Mn": 5,
        "Fe": 4,
        "Co": 3,
        "Ni": 2,
        "Cu": 1,
        "Zn": 0,
        "Mg": 0,
        "Zr": 0,
    }
    assert MOFAL_V2.potcar_datasets["Cu"] == "Cu_pv" and MOFAL_V2.potcar_datasets["Co"] == "Co"
    assert (MOFAL_V2.k_length, MOFAL_V2.gamma_relax_min_length, MOFAL_V2.max_relax_rounds) == (25.0, 12.0, 6)
    assert "LDAU" not in relax and "LDAU" not in static  # the study used no Hubbard U


def test_every_value_of_the_preset_names_its_source():
    rows = preset_table(MOFAL_V2)
    assert len(rows) == 9 + 11 + 10 + 4  # common, relax, static, rules
    for row in rows:
        assert row["source"] and ("src/mofal/vasp.py:" in row["source"] or "scripts/" in row["source"])
    for source in (
        MOFAL_V2.k_length_source,
        MOFAL_V2.initial_moments_source,
        MOFAL_V2.potcar_source,
        MOFAL_V2.relax_rounds_source,
        MOFAL_V2.pair_source,
    ):
        assert ":" in source
    with pytest.raises(ValueError, match="unknown DFT preset"):
        get_preset("recommended")


# ------------------------------------------------------------------------------ INCAR
def test_incar_of_a_relaxation_line_by_line():
    text = _incar(magmom="4*1 72*0").text()
    assert text.splitlines() == [
        "SYSTEM = x (test)", "PREC = Accurate", "ENCUT = 520", "LASPH = .TRUE.", "ISPIN = 2", "IVDW = 12",
        "LREAL = Auto", "NCORE = 4", "LWAVE = .FALSE.", "LMAXMIX = 4", "EDIFF = 1E-5", "NELM = 120",
        "ALGO = Normal", "ISMEAR = 0", "SIGMA = 0.01", "IBRION = 2", "ISIF = 3", "NSW = 300",
        "EDIFFG = -0.05", "LCHARG = .FALSE.", "LORBIT = 11", "MAGMOM = 4*1 72*0",
    ]  # fmt: skip
    assert text.endswith("\n") and "\r" not in text


def test_rules_of_the_preset():
    # Fe, Co or Ni: ALGO = All, written where ALGO stands
    fe = _incar(symbols=("Fe", "O"))
    assert fe.tags["ALGO"] == "All" and list(fe.tags).index("ALGO") == 11
    assert "rule algo_all" in fe.origin["ALGO"]
    assert _incar(symbols=("Cu", "Zn", "Mn")).tags["ALGO"] == "Normal"
    # two or more k-points: KPAR = 2, appended
    assert "KPAR" not in _incar(nk=1).tags
    assert list(_incar(nk=2).tags)[-1] == "KPAR" and _incar(nk=2).tags["KPAR"] == "2"
    # static, four or more k-points, not ALGO = All: tetrahedron method, no SIGMA
    tetra = _incar(stage="static", nk=4)
    assert tetra.tags["ISMEAR"] == "-5" and "SIGMA" not in tetra.tags and "SIGMA" in tetra.removed
    assert _incar(stage="static", nk=3).tags["ISMEAR"] == "0"
    assert _incar(stage="static", nk=8, symbols=("Co",)).tags["SIGMA"] == "0.01"  # ALGO = All
    assert _incar(stage="relax", nk=8).tags["ISMEAR"] == "0"  # relaxations keep Gaussian smearing
    # broken-symmetry starts: ISYM = 0 after MAGMOM, before KPAR
    bs = _incar(stage="static", nk=4, isym=True, magmom="2 -2")
    assert list(bs.tags)[-3:] == ["MAGMOM", "ISYM", "KPAR"] and bs.tags["ISYM"] == "0"
    assert "ISYM" not in _incar().tags


def test_user_tags_replace_append_and_remove():
    user = DftIncarConfig(
        all={"ENCUT": 600, "NCORE": None}, relax={"EDIFFG": -0.02, "LWAVE": True, "SYMPREC": 1e-6}
    )
    incar = _incar(user=user)
    assert incar.tags["ENCUT"] == "600" and incar.origin["ENCUT"] == "user (dft.incar)"
    assert list(incar.tags).index("ENCUT") == 1  # in place
    assert "NCORE" not in incar.tags and "VASP default" in incar.removed["NCORE"]
    assert incar.tags["EDIFFG"] == "-0.02" and incar.tags["LWAVE"] == ".TRUE."
    assert list(incar.tags)[-1] == "SYMPREC" and incar.tags["SYMPREC"] == "1e-06"
    assert _incar(stage="static", user=user).tags["EDIFF"] == "1E-6"  # 'relax' tags stay in the relaxation
    assert incar.origin["PREC"].startswith("preset mofal_v2 (src/mofal/vasp.py:29-32)")
    assert incar.as_dict()["left_to_vasp_default"] == {
        "NCORE": "removed by the user (dft.incar): VASP default"
    }


def test_a_rule_does_not_undo_a_choice_of_the_user():
    assert _incar(symbols=("Fe",), user=DftIncarConfig(all={"ALGO": "Fast"})).tags["ALGO"] == "Fast"
    assert "KPAR" not in _incar(nk=8, user=DftIncarConfig(all={"KPAR": None})).tags
    kept = _incar(stage="static", nk=8, user=DftIncarConfig(static={"SIGMA": 0.05}))
    assert kept.tags["ISMEAR"] == "0" and kept.tags["SIGMA"] == "0.05"
    assert _incar(isym=True, user=DftIncarConfig(all={"ISYM": 2})).tags["ISYM"] == "2"


@pytest.mark.parametrize(
    ("section", "tags", "message"),
    [
        (
            "all",
            {"MAGMOM": "1 1"},
            "MAGMOM cannot be set in dft.incar.all: mofsift writes it itself from dft.magnetism",
        ),
        ("static", {"SYSTEM": "mine"}, "SYSTEM cannot be set"),
        ("static", {"NSW": 10}, "NSW cannot be set in dft.incar.static"),
        ("static", {"IBRION": 2}, "IBRION cannot be set in dft.incar.static"),
        ("relax", {"NSW": 0}, "NSW = 0 would make the relaxation a static calculation"),
        ("all", {"encut": 500}, "is not an INCAR tag"),
    ],
)
def test_tags_that_contradict_what_mofsift_writes_are_refused(section, tags, message):
    with pytest.raises(ValidationError, match=message):
        DftIncarConfig(**{section: tags})


def test_a_misspelt_tag_is_refused_when_inputs_are_planned():
    with pytest.raises(
        inputs.InputError, match="ENCUTT is not an INCAR tag known to pymatgen; did you mean ENCUT"
    ):
        inputs.check_user_tags(DftIncarConfig(all={"ENCUTT": 500}))
    inputs.check_user_tags(DftIncarConfig(all={"ENCUTT": 500}, allow_unknown_tags=["ENCUTT"]))
    inputs.check_user_tags(DftIncarConfig(all={"ENCUT": 500, "LDAU": True}))
    assert "ENCUT" in inputs.known_incar_tags() and len(inputs.known_incar_tags()) > 200


def test_ispin_1_with_moments_is_refused():
    with pytest.raises(inputs.InputError, match="ISPIN = 1 contradicts the initial moments"):
        _incar(user=DftIncarConfig(all={"ISPIN": 1}))
    assert _incar(magmom="2*0", user=DftIncarConfig(all={"ISPIN": 1})).tags["ISPIN"] == "1"


def test_parse_incar_reads_what_was_written():
    incar = _incar(nk=4)
    assert inputs.parse_incar(incar.text()) == {"SYSTEM": "x (test)", **incar.tags}
    assert inputs.parse_incar("ENCUT = 520 ! cutoff\n# a comment\nnelm=60; ISPIN = 2\n") == {
        "ENCUT": "520",
        "NELM": "60",
        "ISPIN": "2",
    }


# ---------------------------------------------------------------------------- KPOINTS
def test_density_mesh_formula_with_ties_to_even():
    # n_i = max(1, round(L / a_i)); Python's round: 2.5 -> 2, 3.5 -> 4
    assert inputs.density_mesh([10.0, 7.0, 50.0], 25.0) == (2, 4, 1)  # 2.5 -> 2; 3.571 -> 4; 0.5 -> 0 -> 1
    assert inputs.density_mesh([7.142857, 5.0, 16.6], 25.0) == (4, 5, 2)  # 3.5000001 -> 4; 5; 1.506 -> 2
    assert inputs.density_mesh([20.0, 20.0, 20.0], 40.0) == (2, 2, 2)


def test_meshes_of_the_preset_and_of_the_other_modes():
    def cell(a, b, c):
        return Atoms("H", cell=[a, b, c], pbc=True)

    preset = DftKpointsConfig()
    big, flat = cell(12.0, 13.0, 21.0), cell(10.9, 10.8, 21.8)
    assert inputs.kpoint_mesh(big, "relax", preset, MOFAL_V2).grid == (1, 1, 1)  # every vector >= 12
    assert inputs.kpoint_mesh(big, "static", preset, MOFAL_V2).grid == (2, 2, 1)  # 2.08, 1.92, 1.19
    assert inputs.kpoint_mesh(flat, "relax", preset, MOFAL_V2).grid == (2, 2, 1)  # 10.8 < 12: no Gamma rule
    assert inputs.kpoint_mesh(flat, "static", preset, MOFAL_V2).n_points == 4
    gamma = DftKpointsConfig(mode="gamma")
    assert inputs.kpoint_mesh(flat, "static", gamma, MOFAL_V2).grid == (1, 1, 1)
    dense = DftKpointsConfig(mode="density", length=40.0)
    mesh = inputs.kpoint_mesh(flat, "relax", dense, MOFAL_V2)
    assert mesh.grid == (4, 4, 2) and "round(40 / a_i)" in mesh.rule  # 3.67, 3.70, 1.83
    assert inputs.kpoints_text((2, 2, 1)) == "Automatic kpoint scheme\n0\nGamma\n2 2 1\n"
    with pytest.raises(ValidationError, match="mode: density needs 'length'"):
        DftKpointsConfig(mode="density")
    with pytest.raises(ValidationError, match="only used with mode: density"):
        DftKpointsConfig(mode="gamma", length=30)


# ----------------------------------------------------------------------------- POSCAR
def test_atoms_are_grouped_by_electronegativity_and_keep_their_order_inside():
    atoms = two_dimers()  # O Cu Cu H Cu Cu O C
    ordered = inputs.sorted_structure(atoms)
    # Pauling: Cu 1.90 < H 2.20 < C 2.55 < O 3.44
    assert ordered.get_chemical_symbols() == ["Cu", "Cu", "Cu", "Cu", "H", "C", "O", "O"]
    assert ordered.positions[:4].tolist() == atoms.positions[[1, 2, 4, 5]].tolist()
    assert inputs.element_order(ordered.get_chemical_symbols()) == ["Cu", "H", "C", "O"]
    lines = inputs.poscar_text(ordered).splitlines()
    assert lines[5].split() == ["Cu", "H", "C", "O"] and lines[6].split() == ["4", "1", "1", "2"]
    assert lines[7].strip().lower() == "direct" and len(lines) == 8 + 8
    assert inputs.poscar_text(ordered) == inputs.poscar_text(inputs.sorted_structure(two_dimers()))
    with pytest.raises(inputs.InputError, match="not grouped by element"):
        inputs.poscar_text(atoms)


# ------------------------------------------------------------------------ POTCAR.spec
def test_potcar_spec_names_one_dataset_per_element_in_order():
    datasets = inputs.potcar_datasets(["Cu", "H", "C", "O"], MOFAL_V2, {})
    assert [(e, d) for e, d, _ in datasets] == [("Cu", "Cu_pv"), ("H", "H"), ("C", "C"), ("O", "O")]
    assert "hpc/make_potcar.sh" in datasets[0][2]
    text = inputs.potcar_spec_text(datasets, MOFAL_V2.potcar_library)
    body = [line for line in text.splitlines() if not line.startswith("#")]
    assert body == ["Cu Cu_pv", "H H", "C C", "O O"]
    assert "This is not a POTCAR" in text and "potpaw_PBE.52" in text
    assert "your licensed copy of the VASP PAW library" in " ".join(text.split())
    assert inputs.parse_potcar_spec(text) == [("Cu", "Cu_pv"), ("H", "H"), ("C", "C"), ("O", "O")]
    assert inputs.parse_potcar_spec("Cu\nC\n") == [("Cu", "Cu"), ("C", "C")]  # the format of the study


def test_a_dataset_is_never_guessed():
    with pytest.raises(
        inputs.InputError, match=r"no pseudopotential dataset is named for V, S.*does not guess"
    ):
        inputs.potcar_datasets(["V", "O", "S"], MOFAL_V2, {})
    chosen = inputs.potcar_datasets(["V", "O", "Cu"], MOFAL_V2, {"V": "V_sv", "Cu": "Cu"})
    assert [(e, d, w.split(" ")[0]) for e, d, w in chosen] == [
        ("V", "V_sv", "user"),
        ("O", "O", "preset"),
        ("Cu", "Cu", "user"),
    ]
    with pytest.raises(ValidationError, match="a dataset name starts with the element symbol"):
        DftConfig(potcar={"datasets": {"V": "Nb_sv"}})


def test_check_potcar_compares_titles_and_order_only(tmp_path):
    spec = tmp_path / "POTCAR.spec"
    spec.write_text(
        inputs.potcar_spec_text(inputs.potcar_datasets(["Cu", "C", "O"], MOFAL_V2, {}), "x"), newline="\n"
    )
    potcar = tmp_path / "POTCAR"
    potcar.write_text(potcar_titles_text(["Cu_pv", "C", "O"]), newline="\n")
    good = inputs.check_potcar(potcar, spec)
    assert good.ok and good.found == ["Cu_pv", "C", "O"] and good.problems == []
    potcar.write_text(potcar_titles_text(["Cu", "O", "C"]), newline="\n")
    bad = inputs.check_potcar(potcar, spec)
    assert not bad.ok and len(bad.problems) == 3
    assert (
        "position 1: the spec names Cu_pv for Cu, the POTCAR holds Cu (another dataset of the element)"
        in bad.problems
    )
    assert "position 2: the spec names C for C, the POTCAR holds O (another element)" in bad.problems
    potcar.write_text(potcar_titles_text(["Cu_pv", "C"]), newline="\n")
    assert inputs.check_potcar(potcar, spec).problems == [
        "2 dataset(s) in the POTCAR, 3 element(s) in the spec"
    ]
    potcar.write_text("not a potcar\n", newline="\n")
    assert "holds no TITEL line" in inputs.check_potcar(potcar, spec).problems[0]
    # the result holds names only, never a line of the file
    assert set(bad.as_dict()) == {"ok", "expected", "found", "problems"}


# ----------------------------------------------------------------------------- config
def test_the_dft_section_is_optional_and_strict():
    cfg = parse_config({"project": "x", "generate": {"source": "cifs", "cif_dir": "c"}})
    assert cfg.dft.preset == "mofal_v2" and cfg.dft.stages == ["relax", "static"]
    assert cfg.dft.magnetism.configurations == ["ferro"] and cfg.dft.structure == "descriptor"
    for bad, message in (
        ({"presett": "mofal_v2"}, "Extra inputs are not permitted"),
        ({"preset": "recommended"}, "mofal_v2"),
        ({"stages": ["static", "relax"]}, "stages is"),
        ({"out_dir": "../elsewhere"}, "inside the work folder"),
        ({"magnetism": {"configurations": ["enumerate"]}}, "cannot be the first entry"),
        ({"magnetism": {"configurations": ["ferro", "spiral"]}}, "neither one of"),
        ({"magnetism": {"configurations": ["ferro", "ferro"]}}, "listed twice"),
        ({"magnetism": {"explicit": {"afm": [1, -1]}}}, "is used by mofsift"),
        ({"magnetism": {"initial_moments": {"Fe": 40}}}, "not between -10 and 10"),
        ({"stages": ["relax"], "magnetism": {"configurations": ["ferro", "pairs"]}}, "needs a static stage"),
        ({"job": {"variables": {"account": "123"}}}, "an account is not stored"),
    ):
        with pytest.raises(ValidationError, match=message):
            DftConfig(**bad)
    assert magnetism.element_moments(MOFAL_V2, {"Fe": 5.0})["Fe"] == 5.0


def test_the_commented_block_of_the_init_template_holds_the_defaults():
    """Uncommented, the `dft:` block of `mofsift init` is a valid section and changes nothing."""
    import yaml

    from mofsift.templates import EXAMPLE_CONFIG

    start, end = EXAMPLE_CONFIG.index("# dft:"), EXAMPLE_CONFIG.index("# tools:")
    block = "\n".join(
        line[2:] if line.startswith("# ") else line.lstrip("#")
        for line in EXAMPLE_CONFIG[start:end].splitlines()
    )
    data = yaml.safe_load(EXAMPLE_CONFIG[:start] + block + "\n" + EXAMPLE_CONFIG[end:])
    assert set(data["dft"]) == set(DftConfig.model_fields)
    assert parse_config(data).dft == DftConfig()
