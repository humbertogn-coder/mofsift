"""The chemistry checks inside the qc stage: inert when off, never dropping a row, never rejecting
a structure for what could not be determined."""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest

from chem_fixtures import TETRAHEDRON as T
from chem_fixtures import aqua, complex_, oxo_cluster, zinc_acetate, zinc_pyridine_chloride
from conftest import MOLECULE_QC, write_cif
from mofsift import generate, qc
from mofsift.chemistry import CATEGORIES, CHECKS, COLUMNS, CheckResult, ChemistryConfig
from mofsift.chemistry import stage as chemistry_stage
from mofsift.chemistry.checks import ChemistryResult, method_text
from mofsift.config import ConfigError, parse_config
from mofsift.generate import structure_path
from mofsift.io.tables import read_table, write_table
from mofsift.stages import check_contract

CATEGORY_COLUMNS = ["chem_overall", *[f"chem_{name}" for name in CHECKS]]


@pytest.fixture
def folder(tmp_path):
    """Four readable structures: clean, with acetates, with a free acetate, and without metal."""
    cifs = tmp_path / "cifs"
    write_cif(cifs / "clean.cif", zinc_pyridine_chloride())
    write_cif(cifs / "acetate.cif", zinc_acetate())
    write_cif(cifs / "dangling.cif", zinc_acetate(extra=[("acetate_mono", (1, 0, 0), 2.0)]))
    write_cif(cifs / "oxide.cif", oxo_cluster())
    return cifs


def _cfg(folder, chemistry=None, **qc_keys):
    # the stand-in structures are complexes in a box: see MOLECULE_QC
    qc_section = {**MOLECULE_QC, **qc_keys, **({"chemistry": chemistry} if chemistry is not None else {})}
    return parse_config(
        {"project": "t", "generate": {"source": "cifs", "cif_dir": str(folder)}, "qc": qc_section}
    )


def _run(folder, workdir, chemistry=None, **qc_keys):
    cfg = _cfg(folder, chemistry, **qc_keys)
    table = generate.run(cfg, workdir).table
    return table, qc.run(table, cfg, workdir)


# ------------------------------------------------------------------------ switched off
def test_disabled_by_default_and_then_nothing_is_added(tmp_path, folder):
    assert ChemistryConfig().enabled is False and _cfg(folder).qc.chemistry == ChemistryConfig()
    before, plain = _run(folder, tmp_path / "a")
    assert set(plain.columns) - set(before.columns) == set(qc.COLUMNS)
    assert not [c for c in plain.columns if c.startswith("chem_") or c.startswith("qc_chemistry")]
    # every other key of the section is ignored while enabled is false
    settings = {
        "enabled": False,
        "oxidation_states": {"Zn": 5},
        "affects_qc_pass": {"charge_balance": "fail"},
    }
    _, with_settings = _run(folder, tmp_path / "b", chemistry=settings)
    pd.testing.assert_frame_equal(with_settings, plain)


def test_a_disabled_run_does_not_load_the_checks():
    """Costs nothing when off: neither the checks nor pymatgen's ChemEnv are imported."""
    code = (
        "import sys, tempfile, pathlib\n"
        "from ase import Atoms\n"
        "from ase.io import write\n"
        "from mofsift import generate, qc\n"
        "from mofsift.config import parse_config\n"
        "root = pathlib.Path(tempfile.mkdtemp())\n"
        "(root / 'cifs').mkdir()\n"
        "d = 0.63\n"
        "atoms = Atoms('CH4', positions=[[5, 5, 5], [5 + d, 5 + d, 5 + d], [5 - d, 5 - d, 5 + d],\n"
        "    [5 - d, 5 + d, 5 - d], [5 + d, 5 - d, 5 - d]], cell=[10, 10, 10], pbc=True)\n"
        "write(str(root / 'cifs' / 'a.cif'), atoms, format='cif')\n"
        "source = {'source': 'cifs', 'cif_dir': str(root / 'cifs')}\n"
        "qc_section = {'dimensionality': {'accepted_dimensions': [0]}}  # a molecule in a box\n"
        "cfg = parse_config({'project': 't', 'generate': source, 'qc': qc_section})\n"
        "table = qc.run(generate.run(cfg, root / 'work').table, cfg, root / 'work')\n"
        "assert table['qc_pass'].all()\n"
        "heavy = ('mofsift.chemistry.', 'pymatgen.analysis.chemenv')\n"
        "loaded = [m for m in sys.modules if m.startswith(heavy)]\n"
        "print(sorted(loaded))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == str(
        ["mofsift.chemistry.categories", "mofsift.chemistry.columns", "mofsift.chemistry.config"]
    )


# ------------------------------------------------------------------------- switched on
def test_enabled_adds_the_columns_and_leaves_the_structural_checks_alone(tmp_path, folder):
    before, plain = _run(folder, tmp_path / "a")
    _, checked = _run(folder, tmp_path / "b", chemistry={"enabled": True})
    check_contract(before, checked, "qc")
    assert list(checked.columns) == [*plain.columns, *COLUMNS]
    pd.testing.assert_frame_equal(checked[plain.columns], plain)  # qc_pass and qc_reasons included
    assert {str(checked[c].dtype) for c in COLUMNS} <= {"string", "Int64", "Float64"}
    t = checked.set_index("name")
    assert (t["qc_chemistry_status"] == "ok").all() and t["qc_chemistry_skip_reason"].isna().all()
    assert (t["chem_method"] == method_text()).all() and method_text().startswith(
        "mofsift chemistry checks 1, "
    )
    for column in CATEGORY_COLUMNS:
        assert set(t[column]) <= set(CATEGORIES), column
        assert t[column + "_reason"].notna().all(), column
    assert t["chem_overall"].to_dict() == {
        "acetate": "pass",
        "clean": "pass",
        "dangling": "warning",
        "oxide": "warning",
    }
    assert t.loc["acetate", "chem_metal_oxidation_states"] == "Zn:2"
    assert t.loc["acetate", "chem_n_carboxylates"] == 2 and t.loc["clean", "chem_n_carboxylates"] == 0
    # user CIFs carry no linker and no expected formula: those checks do not apply and the number is missing
    assert set(t["chem_carboxylate_count"]) == set(t["chem_composition"]) == {"not_applicable"}
    assert t["chem_n_carboxylates_expected"].isna().all()
    assert chemistry_stage.category_counts(checked) == {
        "pass": 2,
        "warning": 2,
        "fail": 0,
        "indeterminate": 0,
        "not_applicable": 0,
    }


def test_the_table_survives_a_round_trip_and_a_second_run(tmp_path, folder):
    _, first = _run(folder, tmp_path / "a", chemistry={"enabled": True})
    pd.testing.assert_frame_equal(read_table(write_table(first, tmp_path / "02.csv")), first)
    _, second = _run(folder, tmp_path / "b", chemistry={"enabled": True})
    pd.testing.assert_frame_equal(second, first)


def test_information_of_the_table_reaches_the_checks(tmp_path, folder):
    cfg = _cfg(folder, {"enabled": True})
    table = generate.run(cfg, tmp_path).table
    table["linker_smiles"] = pd.array(
        ["CC(=O)O" if n == "acetate" else pd.NA for n in table["name"]], dtype="string"
    )
    table["expected_formula"] = pd.array(
        ["C4H10O6Zn" if n == "acetate" else "C10H9Cl2N2Zn" if n == "clean" else pd.NA for n in table["name"]],
        dtype="string",
    )
    t = qc.run(table, cfg, tmp_path).set_index("name")
    assert (
        t.loc["acetate", "chem_carboxylate_count"] == "pass"
        and t.loc["acetate", "chem_composition"] == "pass"
    )
    assert (
        t.loc["acetate", "chem_functional_groups"] == "pass"
        and t.loc["acetate", "chem_n_carboxylates_expected"] == 2
    )
    # one hydrogen short of the building blocks: qc fails the row, and the chemistry check repeats it
    assert t.loc["clean", "qc_composition_ok"] == False and t.loc["clean", "chem_composition"] == "fail"  # noqa: E712
    assert t.loc["clean", "chem_overall"] == "fail" and t.loc["oxide", "chem_composition"] == "not_applicable"


# ------------------------------------------------------------- rows that cannot be checked
def test_rows_are_never_dropped_and_every_row_has_a_status(tmp_path, folder, monkeypatch):
    (folder / "broken.cif").write_text("data_x\nthis is not a structure\n", encoding="utf-8")
    cfg = _cfg(folder, {"enabled": True})
    table = generate.run(cfg, tmp_path).table
    gone = table.index[table["name"] == "oxide"][0]
    structure_path(tmp_path, gone).unlink()  # qc cannot read it any more
    real = chemistry_stage.check_structure

    def sometimes_raising(atoms, *args, **kwargs):
        if "Cl" in atoms.get_chemical_symbols():
            raise RuntimeError("no parameters\nfor this one")
        return real(atoms, *args, **kwargs)

    monkeypatch.setattr(chemistry_stage, "check_structure", sometimes_raising)
    checked = qc.run(table, cfg, tmp_path)
    check_contract(table, checked, "qc")
    assert checked.index.equals(table.index)
    t = checked.set_index("name")
    status = t["qc_chemistry_status"].to_dict()
    assert status == {
        "acetate": "ok",
        "broken": "skipped",
        "clean": "failed",
        "dangling": "ok",
        "oxide": "skipped",
    }
    assert t.loc["clean", "qc_chemistry_skip_reason"] == (
        "the chemistry checks raised RuntimeError: no parameters for this one"
    )
    assert t.loc["oxide", "qc_chemistry_skip_reason"] == "qc did not check the structure (qc: failed)"
    # nothing was computed for these rows: every value is missing, not zero and not a category
    for name in ("broken", "clean", "oxide"):
        assert t.loc[name, [c for c in COLUMNS if c.startswith("chem_")]].isna().all()
    # the failure of the chemistry checks does not touch the result of the structural checks
    assert t.loc["clean", "qc_status"] == "ok" and t.loc["clean", "qc_pass"] == True  # noqa: E712


def test_input_errors_are_explicit(tmp_path, folder):
    cfg = _cfg(folder, {"enabled": True})
    table = generate.run(cfg, tmp_path).table
    done = qc.run(table, cfg, tmp_path)
    with pytest.raises(ValueError, match="already has columns written by the chemistry checks"):
        chemistry_stage.add_columns(done, cfg, tmp_path)
    with pytest.raises(ValueError, match="need the column 'qc_status'"):
        chemistry_stage.add_columns(table, cfg, tmp_path)
    with pytest.raises(ValueError, match="no column 'chem_overall'"):
        chemistry_stage.category_counts(table)


# ---------------------------------------------------------------------------- qc_pass
def test_by_default_no_category_changes_qc_pass(tmp_path, folder):
    _, plain = _run(folder, tmp_path / "a")
    _, checked = _run(folder, tmp_path / "b", chemistry={"enabled": True, "oxidation_states": {"Zn": 5}})
    assert (checked["chem_overall"] == "fail").all()  # Zn(V) is outside what is known, and nothing balances
    pd.testing.assert_series_equal(checked["qc_pass"], plain["qc_pass"])
    pd.testing.assert_series_equal(checked["qc_reasons"], plain["qc_reasons"])
    assert sorted(plain["qc_pass"]) == [False, True, True, True]  # the free acetate is a second fragment


def test_chosen_checks_count_for_qc_pass_with_the_reason(tmp_path, folder):
    chemistry = {"enabled": True, "affects_qc_pass": {"carboxylates": "warning", "charge_balance": "fail"}}
    # the free acetate of 'dangling' is a second fragment; without that structural rule only chemistry counts
    _, checked = _run(folder, tmp_path / "a", chemistry=chemistry, require_single_framework=False)
    t = checked.set_index("name")
    assert t["qc_pass"].to_dict() == {"acetate": True, "clean": True, "dangling": False, "oxide": True}
    assert t.loc["dangling", "qc_reasons"] == (
        "chemistry: carboxylates is warning (of 3 carboxylate group(s): 1 dangling "
        "(neither bonded to a metal nor protonated))"
    )
    assert t.loc["acetate", "qc_reasons"] is pd.NA or pd.isna(t.loc["acetate", "qc_reasons"])
    # at the level 'fail' a warning does not count
    only_fail = {"enabled": True, "affects_qc_pass": {"carboxylates": "fail"}}
    _, lenient = _run(folder, tmp_path / "b", chemistry=only_fail, require_single_framework=False)
    assert lenient["qc_pass"].all() and lenient["qc_reasons"].isna().all()
    # a fail counts at both levels, and joins the reasons of the structural checks
    strict = {
        "enabled": True,
        "oxidation_states": {"Zn": 1},
        "affects_qc_pass": {"charge_balance": "warning"},
    }
    _, both = _run(folder, tmp_path / "c", chemistry=strict, min_distance_heavy=1.3)
    row = both.set_index("name").loc["acetate"]
    assert row["qc_pass"] == False  # noqa: E712
    structural, chemical = row["qc_reasons"].split("; ")
    assert structural.endswith("heavy-heavy or H-H pair(s) closer than 1.3 A")
    assert chemical == (
        "chemistry: charge_balance is fail "
        "(not neutral with the user-specified Zn +1: metals +1, ligands -2, net -1)"
    )


@pytest.mark.parametrize("level", ["fail", "warning"])
def test_indeterminate_and_not_applicable_never_change_qc_pass(tmp_path, folder, monkeypatch, level):
    """Whatever the user makes count: what could not be determined rejects nothing."""
    for name in CHECKS:
        for undecided in ("indeterminate", "not_applicable", "pass"):
            cfg = ChemistryConfig(affects_qc_pass=dict.fromkeys(CHECKS, level))
            assert chemistry_stage.counts_for_qc(cfg, name, undecided) is False
        assert chemistry_stage.counts_for_qc(ChemistryConfig(), name, "fail") is False

    def undecided(atoms, *args, **kwargs):
        checks = {name: CheckResult("indeterminate", "nothing to go on") for name in CHECKS}
        checks["composition"] = CheckResult("not_applicable", "no building blocks")
        return ChemistryResult(checks, CheckResult("indeterminate", "all"), {})

    monkeypatch.setattr(chemistry_stage, "check_structure", undecided)
    _, plain = _run(folder, tmp_path / "a")
    everything = {"enabled": True, "affects_qc_pass": dict.fromkeys(CHECKS, level)}
    _, checked = _run(folder, tmp_path / "b", chemistry=everything)
    assert (checked["chem_charge_balance"] == "indeterminate").all()
    pd.testing.assert_series_equal(checked["qc_pass"], plain["qc_pass"])
    pd.testing.assert_series_equal(checked["qc_reasons"], plain["qc_reasons"])


def test_a_real_indeterminate_check_does_not_reject(tmp_path):
    cifs = tmp_path / "cifs"
    write_cif(
        cifs / "thiolate.cif", complex_("Zn", [("thiolate", d, 2.3) for d in T])
    )  # charge not recognised
    write_cif(cifs / "no_h.cif", oxo_cluster())  # no hydrogen: protonation cannot be judged
    counted = {"charge_balance": "warning", "protonation": "warning"}
    _, checked = _run(cifs, tmp_path / "w", chemistry={"enabled": True, "affects_qc_pass": counted})
    t = checked.set_index("name")
    assert t.loc["thiolate", "chem_charge_balance"] == "indeterminate"
    assert t.loc["thiolate", "qc_pass"] == True  # noqa: E712
    assert t.loc["no_h", "chem_protonation"] == "indeterminate"
    assert t.loc["no_h", "chem_charge_balance"] == "warning" and t.loc["no_h", "qc_pass"] == False  # noqa: E712
    assert t.loc["no_h", "qc_reasons"].startswith("chemistry: charge_balance is warning (")


def test_user_states_override_the_estimate_in_the_table(tmp_path, folder):
    _, estimated = _run(folder, tmp_path / "a", chemistry={"enabled": True})
    _, given = _run(folder, tmp_path / "b", chemistry={"enabled": True, "oxidation_states": {"Zn": 1}})
    e, g = estimated.set_index("name").loc["acetate"], given.set_index("name").loc["acetate"]
    assert (e["chem_metal_oxidation_states"], e["chem_oxidation_state_source"]) == (
        "Zn:2",
        "Zn:charge_counting",
    )
    assert (g["chem_metal_oxidation_states"], g["chem_oxidation_state_source"]) == ("Zn:1", "Zn:user")
    assert e["chem_charge_balance"] == "pass" and g["chem_charge_balance"] == "fail"
    assert e["chem_bond_valence_states"] == g["chem_bond_valence_states"]  # the estimate is still reported


def test_the_bond_factor_of_qc_defines_the_bonds_of_the_checks(tmp_path):
    cifs = tmp_path / "cifs"
    write_cif(cifs / "long.cif", aqua(d=2.3))  # Zn-O 2.30 A: 1.22 of the covalent radii (1.88 A)
    default = _run(cifs, tmp_path / "a", chemistry={"enabled": True})[1].iloc[0]
    assert default["chem_coordination_numbers"] == "Zn:0x1" and default["chem_n_near_contacts"] == 4
    assert default["chem_coordination_number"] == "fail"
    wider = _run(cifs, tmp_path / "b", chemistry={"enabled": True}, bond_factor=1.3)[1].iloc[0]
    assert wider["chem_coordination_numbers"] == "Zn:4x1" and wider["chem_n_near_contacts"] == 0
    assert wider["chem_ml_ratio_max"] == round(2.3 / 1.88, 3)


# ----------------------------------------------------------------------------- config
def test_config_validation(folder):
    good = _cfg(
        folder, {"enabled": True, "oxidation_states": {"Zn": 2, "Cu": 1}, "formal_charges": {"O": -1}}
    )
    assert good.qc.chemistry.oxidation_states == {"Cu": 1, "Zn": 2}
    bad = {
        "O is not a metal: oxidation_states is for metals": {"oxidation_states": {"O": -2}},
        "Zn is not a non-metal": {"formal_charges": {"Zn": 2}},
        "not an element symbol": {"oxidation_states": {"Xx": 2}},
        "affects_qc_pass": {"affects_qc_pass": {"charge": "fail"}},
        "'fail' or 'warning'": {"affects_qc_pass": {"charge_balance": "indeterminate"}},
        "unknown key": {"oxidation_state": {"Zn": 2}},
        "less than or equal to 100": {"max_csm": 200},
        "greater than 1": {"near_contact_factor": 1.0},
    }
    for message, chemistry in bad.items():
        with pytest.raises(ConfigError, match=message):
            _cfg(folder, chemistry)
    # the new section changes nothing for a config that does not use it
    assert "chemistry" in _cfg(folder).model_dump()["qc"]
