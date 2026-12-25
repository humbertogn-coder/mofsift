"""The CHGNet validation of MOF45 (``benchmarks/mof45/chgnet_validation.py``) and its statistics.

The metric code is tested on values worked out by hand and on the synthetic tree of
``bench_helpers``. The page ``docs/relaxation-validation.md`` is compared with the committed
result file; the run on the real data is behind the marker ``reference``.
"""

from __future__ import annotations

import inspect
import json

import pytest

from bench_helpers import (
    ROOT,
    SYNTHETIC_EXPECTED,
    chgnet_validation,
    git,
    import_mof45,
    mof45_stats,
    reference_checkout,
    scaled,
    toy_framework,
    write_reference,
)
from bench_helpers import A as ZN
from bench_helpers import B as MN
from bench_helpers import C as CU
from bench_helpers import E as CO
from bench_helpers import F as FE_LONG

PAGE = ROOT / "docs" / "relaxation-validation.md"
RESULT = ROOT / "docs" / "data" / chgnet_validation.RESULT_NAME


# --------------------------------------------------------------- statistics
def test_clopper_pearson_against_closed_forms():
    """With no success, or only successes, the exact interval has a closed form."""
    low, high = mof45_stats.clopper_pearson(0, 5)
    assert low == 0.0 and high == pytest.approx(1 - 0.025 ** (1 / 5))  # 0.5218
    low, high = mof45_stats.clopper_pearson(5, 5)
    assert high == 1.0 and low == pytest.approx(0.025 ** (1 / 5))  # 0.4782
    low, high = mof45_stats.clopper_pearson(4, 5)
    assert (low, high) == pytest.approx((0.2836, 0.9949), abs=1e-4)
    low, high = mof45_stats.clopper_pearson(1, 2)
    assert (low, high) == pytest.approx((0.0126, 0.9874), abs=1e-4)
    assert mof45_stats.clopper_pearson(0, 0) is None
    with pytest.raises(ValueError):
        mof45_stats.clopper_pearson(3, 2)


def test_a_proportion_without_trials_has_no_value():
    assert mof45_stats.proportion(0, 0) == {"k": 0, "n": 0, "value": None, "ci_low": None, "ci_high": None}
    assert mof45_stats.proportion(2, 35)["value"] == 0.0571


def test_binary_metrics_of_a_known_matrix():
    found = mof45_stats.binary_metrics(tp=4, fp=2, fn=1, tn=33)
    assert found["recall"]["value"] == 0.8 and found["n_positive"] == 5 and found["n_negative"] == 35
    assert found["precision"]["value"] == pytest.approx(4 / 6, abs=1e-4)
    assert found["false_rejection_rate"]["value"] == pytest.approx(2 / 35, abs=1e-4)
    assert found["specificity"]["value"] == pytest.approx(33 / 35, abs=1e-4)
    balanced = found["balanced_accuracy"]
    assert balanced["value"] == pytest.approx(0.5 * (0.8 + 33 / 35), abs=1e-4)
    # the interval is conservative: it contains the value and is wider than the recall interval is narrow
    assert balanced["ci_low"] < balanced["value"] < balanced["ci_high"] <= 1.0

    nothing_flagged = mof45_stats.binary_metrics(tp=0, fp=0, fn=5, tn=35)
    assert nothing_flagged["precision"]["value"] is None  # not zero: there is nothing to be precise about
    assert nothing_flagged["recall"]["value"] == 0.0 and nothing_flagged["balanced_accuracy"]["value"] == 0.5
    no_positive = mof45_stats.binary_metrics(tp=0, fp=1, fn=0, tn=3)
    assert no_positive["recall"]["value"] is None and no_positive["balanced_accuracy"]["value"] is None


def test_roc_auc_is_the_probability_that_a_positive_scores_higher():
    assert mof45_stats.roc_auc([3, 4], [1, 2]) == 1.0
    assert mof45_stats.roc_auc([1, 2], [3, 4]) == 0.0
    assert mof45_stats.roc_auc([1, 1], [1, 1]) == 0.5
    assert mof45_stats.roc_auc([2, 0], [1, 1, 1]) == 0.5
    assert mof45_stats.roc_auc([], [1.0]) is None


def test_confusion_counts():
    counts = mof45_stats.confusion([True, True, False, False, False], [True, False, True, False, False])
    assert counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 2}


# ------------------------------------------------------------------ screen
def test_the_screen_cannot_read_a_dft_result(tmp_path):
    tree = import_mof45.open_source(write_reference(tmp_path / "reference"), worktree=True)
    inputs = chgnet_validation.ScreenInputs(tree)
    assert inputs.exists(f"data/catalogue/cifs/{CU}.cif") and inputs.exists(f"data/prerelaxed/{CU}.vasp")
    assert "_cell_length_a" in inputs.read_text(f"data/catalogue/cifs/{CU}.cif")
    for path in (
        f"runs/iter1/{CU}/relax/CONTCAR",
        f"runs/iter1/{CU}/relax/POSCAR",
        "data/dft/dft_results.csv",
        "results/final/table_excluded.csv",
        "data/catalogue/passed.csv",
    ):
        for read in (inputs.exists, inputs.read_text, inputs.read_bytes):
            with pytest.raises(chgnet_validation.LeakError, match="not available before DFT"):
                read(path)


def test_the_screening_functions_take_no_dft_argument():
    """The guarantee in the signatures: a criterion sees the screen of a framework and nothing else."""
    assert list(inspect.signature(chgnet_validation.screen_framework).parameters) == [
        "inputs",
        "name",
        "log_row",
    ]
    assert list(inspect.signature(chgnet_validation.screen_all).parameters) == ["inputs", "names"]
    for _, flag in chgnet_validation.CRITERIA.values():
        assert len(inspect.signature(flag).parameters) == 1


def test_bond_graph_and_metal_coordination_of_a_small_net():
    start = toy_framework("Mn")
    same = chgnet_validation.graph_comparison(start, scaled(start, 1.05))
    assert same["n_bonds_added"] == same["n_bonds_removed"] == same["n_metal_cn_changed"] == 0
    assert same["n_metal_atoms"] == 1 and not same["environments_changed"]
    # each oxygen is bonded to the metal twice, once through a neighbouring cell: six bonds
    assert sum(chgnet_validation.bond_counter(start).values()) == 12

    moved = scaled(start, 1.01)
    moved.positions[1, 0] -= 0.5  # 1.5 and 2.5 angstrom from its two metals; the limit for Mn-O is 2.46
    found = chgnet_validation.graph_comparison(start, moved)
    assert (found["n_bonds_added"], found["n_bonds_removed"]) == (0, 1)
    assert found["n_metal_cn_changed"] == 1 and found["n_metal_ligand_cn_changed"] == 1
    assert found["environments_changed"] and found["metal_cn_multiset_changed"]
    # a larger bond factor keeps the stretched bond: the criterion depends on the definition of a bond
    assert chgnet_validation.graph_comparison(start, moved, 1.30)["n_bonds_removed"] == 0
    with pytest.raises(ValueError, match="same atoms in the same order"):
        chgnet_validation.graph_comparison(start, toy_framework("Mn", grouped=False))


def test_the_bond_list_of_a_pormake_cif_is_read():
    text = """data_x
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
_cell_length_a     10.000
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Zn0 Zn 0.0 0.0 0.0
O1 O 0.2 0.0 0.0
C2 C 0.3 0.0 0.0
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_distance
_geom_bond_site_symmetry_2
_ccdc_geom_bond_type
Zn0 O1 2.000 . S
C2 O1 1.300 . A
"""
    assert chgnet_validation.cif_bond_list(text) == [(0, 1), (2, 1)]
    assert chgnet_validation.cif_bond_list(text.split("loop_\n_geom_bond")[0]) is None  # no loop: not run
    assert chgnet_validation.cif_bond_list(text.replace("C2 O1", "C9 O1")) is None  # unknown label


def test_the_relax_pass_rule_is_the_rule_of_mofsift():
    """The script restates ``relax_pass``; this keeps the restatement equal to the original."""
    relax = pytest.importorskip("mofsift.describe.relax")
    from mofsift.config import QCConfig, RelaxConfig

    wanted = {
        "volume_change",
        "max_angle_change",
        "relaxed",
        "max_volume_change",
        "max_angle_change_allowed",
        "qc",
    }
    if not hasattr(relax, "assess") or not wanted <= set(inspect.signature(relax.assess).parameters):
        pytest.skip(
            "mofsift.describe.relax.assess has changed: compare benchmarks/mof45/chgnet_validation.py again"
        )
    defaults = RelaxConfig()
    assert defaults.max_volume_change == chgnet_validation.MAX_VOLUME_CHANGE
    assert defaults.max_angle_change == chgnet_validation.MAX_ANGLE_CHANGE
    qc = QCConfig()
    for key, value in chgnet_validation.QC_SETTINGS.items():
        assert getattr(qc, key) == value, key

    broken = toy_framework("Zn")
    broken.positions[1] = [2.0, 1.6, 0.0]  # an oxygen out of reach of every metal
    cases = [(0.0, 0.0, toy_framework("Zn")), (-31.4, 2.0, toy_framework("Zn")), (3.0, 12.5, broken)]
    for volume, angle, atoms in cases:
        original = relax.assess(
            volume, angle, atoms, max_volume_change=20.0, max_angle_change_allowed=10.0, qc=qc, bonds=None
        )
        assert chgnet_validation.relax_reasons(volume, angle, atoms, None) == original
    assert chgnet_validation.relax_reasons(0.0, 0.0, toy_framework("Zn"), None) == []
    assert len(chgnet_validation.relax_reasons(3.0, 12.5, broken, None)) >= 2


def test_the_screen_of_the_synthetic_frameworks(tmp_path):
    tree = import_mof45.open_source(write_reference(tmp_path / "reference"), worktree=True)
    screens = chgnet_validation.screen_all(chgnet_validation.ScreenInputs(tree), [ZN, MN, CU, CO, FE_LONG])
    assert screens[ZN] is None  # no CHGNet archive: not screened, and not counted as passed
    assert screens[CU]["volume_change_pct"] == 3.0 and screens[CU]["relax_pass"] is True
    assert screens[CU]["n_bonds_added"] == 0 and screens[CU]["log_converged"] is True
    assert screens[CO]["volume_change_pct"] == 25.0 and screens[CO]["relax_pass"] is False
    assert screens[CO]["relax_reasons"] == "volume changed by +25.0 % (limit 20 %)"
    assert screens[FE_LONG]["max_angle_change_deg"] == 12.0 and screens[FE_LONG]["relax_pass"] is False
    assert screens[MN]["relax_pass"] is True and screens[MN]["n_bonds_removed"] == 1
    assert screens[MN]["n_metal_cn_changed"] == 1 and screens[MN]["max_displacement_A"] == pytest.approx(
        0.5, abs=0.02
    )
    assert screens[MN]["n_nonbonded_contacts"] is None  # the CIF has no bond list: the check did not run


# ----------------------------------------------------------------- outcome
def _framework(name, kind, start="prerelaxed", gap=None, core_h=100.0):
    failure = None if kind == "accepted" else {"class": kind}
    return {
        "id": name,
        "label": {"accepted": kind == "accepted", "gap_eV": gap},
        "failure": failure,
        "geometry": {"dft_start": {"started_from": start}, "dft_earlier_attempts": []},
        "cost": {"core_h": core_h},
    }


def test_evaluate_keeps_the_classes_apart():
    frameworks = [
        _framework("p1", "structural", "as_assembled", core_h=1000.0),
        _framework("p2", "structural", core_h=500.0),
        _framework("n1", "accepted", gap=0.3, core_h=200.0),
        _framework("n2", "accepted", gap=0.8, core_h=300.0),
        _framework("n3", "accepted", "as_assembled", gap=3.0, core_h=50.0),
        _framework("n4", "accepted", gap=0.2, core_h=70.0),
        _framework("e1", "electronic", core_h=2000.0),
        _framework("w1", "walltime_or_budget", core_h=700.0),
    ]
    flags = {
        "p1": True,
        "p2": False,
        "n1": True,
        "n2": False,
        "n3": False,
        "n4": None,
        "e1": True,
        "w1": False,
    }
    found = chgnet_validation.evaluate(flags, frameworks)
    assert found["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 2}
    assert found["n_evaluated"] == 7 and found["not_evaluated"] == ["n4"] and found["n_flagged"] == 3
    assert found["recall"]["k"] == 1 and found["recall"]["n"] == 2
    assert found["false_rejection_rate"]["k"] == 1 and found["false_rejection_rate"]["n"] == 3
    assert found["retention"]["k"] == 4 and found["retention"]["n"] == 7
    # electronic failures and wall-time exclusions are neither positives nor negatives
    assert found["other_classes"]["electronic_failure"] == {"n_flagged": 1, "n_evaluated": 1}
    assert found["other_classes"]["walltime_or_budget"] == {"n_flagged": 0, "n_evaluated": 1}
    assert found["flagged"]["electronic_failure"] == ["e1"] and found["flagged"]["accepted"] == ["n1"]
    assert (
        found["by_dft_start"]["as_assembled"]["tp"] == 1 and found["by_dft_start"]["as_assembled"]["tn"] == 1
    )
    assert found["by_dft_start"]["prerelaxed"]["fn"] == 1 and found["by_dft_start"]["prerelaxed"]["fp"] == 1
    cost = found["cost"]
    assert cost["avoided_on_structural_failures"] == 1000.0 and cost["all_structural_failures"] == 1500.0
    assert cost["of_flagged_accepted_frameworks"] == 200.0 and cost["of_flagged_other_classes"] == 2000.0
    assert cost["all_frameworks"] == 4820.0  # failed runs and the unscreened framework included
    # low-gap labels among the screened accepted frameworks: n1 (0.3) and n2 (0.8); n4 was not screened
    assert found["low_gap_removed"]["0.5"] == {
        "threshold_eV": 0.5,
        "n_labels_below": 1,
        "n_removed": 1,
        "removed": ["n1"],
    }
    assert (
        found["low_gap_removed"]["1"]["n_labels_below"] == 2
        and found["low_gap_removed"]["1"]["n_removed"] == 1
    )


def test_descriptor_summary_reports_both_classes():
    frameworks = [_framework("p1", "structural"), _framework("n1", "accepted"), _framework("n2", "accepted")]
    found = chgnet_validation.descriptor_summary({"p1": 1.0, "n1": 4.0, "n2": None}, frameworks)
    assert found["roc_auc"] == 0.0 and found["structural_failure"]["n"] == 1 and found["accepted"]["n"] == 1
    assert found["largest_negative_exceeds_every_positive"] is True
    empty = chgnet_validation.descriptor_summary({}, frameworks)
    assert empty["roc_auc"] is None and empty["accepted"] == {
        "n": 0,
        "min": None,
        "median": None,
        "max": None,
    }


def test_the_analysis_of_the_synthetic_tree(tmp_path):
    tree = import_mof45.open_source(write_reference(tmp_path / "reference"), worktree=True)
    result, table = chgnet_validation.analyse(tree, SYNTHETIC_EXPECTED)
    population = result["population"]
    assert population["primary_frameworks"] == 6 and population["with_chgnet_archive"] == 5
    assert population["without_chgnet_archive"] == [{"id": ZN, "class": "accepted"}]
    assert population["classes"] == {
        "structural_failure": 1,
        "accepted": 3,
        "electronic_failure": 1,
        "walltime_or_budget": 1,
        "other": 0,
    }
    assert population["earlier_dft_attempt_as_assembled"]["accepted"] == 1
    assert population["nonbonded_contact_check_run"] == 0

    rule = result["criteria"]["relax_pass_false"]
    assert rule["confusion"] == {"tp": 0, "fp": 1, "fn": 1, "tn": 1} and rule["not_evaluated"] == [ZN]
    assert rule["flagged"]["accepted"] == [CO] and rule["flagged"]["walltime_or_budget"] == [FE_LONG]
    assert (
        rule["low_gap_removed"]["0.5"]["removed"] == [CO]
        and rule["cost"]["avoided_on_structural_failures"] == 0.0
    )
    graph = result["criteria"]["bond_graph_changed"]
    assert graph["confusion"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 2} and graph["flagged"][
        "structural_failure"
    ] == [MN]
    assert graph["cost"]["avoided_on_structural_failures"] == 1152.0
    assert result["criteria"]["not_converged"]["n_flagged"] == 0
    assert result["settings"]["prerelaxation"]["optimizer"] == "FIRE"
    assert result["settings"]["prerelaxation"]["fmax_eV_per_A"] == 0.05
    assert result["settings"]["prerelaxation"]["max_steps"] == 1500
    assert result["settings"]["prerelaxation"]["chgnet_version"] == "0.4.2"
    (failure,) = result["structural_failures"]
    assert failure["id"] == MN and failure["chgnet"]["relax_pass"] is True
    assert failure["dft_final_vs_as_assembled"]["max_angle_change_deg"] == 20.0
    assert len(result["bond_factor_sensitivity"]) == 3 * len(chgnet_validation.BOND_FACTORS)

    assert table[0]["id"] == ZN and "relax_pass" not in table[0]  # not screened: no values
    assert {row["id"]: row.get("relax_pass_false") for row in table}[CO] is True
    tables = chgnet_validation.markdown_tables(result)
    assert set(tables) >= {"population", "criteria", "consequences", "structural_failures", "summary"}
    assert "| `relax_pass_false` | 2/5 | 0 | 1 | 1 | 1 |" in tables["criteria"]
    # the same tree gives the same bytes
    again, _ = chgnet_validation.analyse(tree, SYNTHETIC_EXPECTED)
    assert import_mof45.to_json(again) == import_mof45.to_json(result)


def test_the_command_writes_the_result_and_the_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(import_mof45, "EXPECTED", SYNTHETIC_EXPECTED)
    root, out = write_reference(tmp_path / "reference"), tmp_path / "out"
    assert chgnet_validation.main(["--source", str(root), "--worktree", "--out", str(out), "--markdown"]) == 0
    printed = capsys.readouterr().out
    assert "<!-- table:criteria -->" in printed and "commit read: None (working tree)" in printed
    result = json.loads((out / chgnet_validation.RESULT_NAME).read_text(encoding="utf-8"))
    assert result["population"]["primary_frameworks"] == 6
    lines = (out / chgnet_validation.CRITERIA_TABLE_NAME).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 7 and lines[0].startswith("id,dft_outcome,dft_started_from,")
    monkeypatch.setattr(import_mof45, "EXPECTED", import_mof45.EXPECTED | {"primary_frameworks": 45})
    assert chgnet_validation.main(["--source", str(root), "--worktree"]) == 1


# ---------------------------------------------------- the committed result
def test_the_page_shows_the_numbers_of_the_committed_result():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    page = PAGE.read_text(encoding="utf-8")
    for name, table in chgnet_validation.markdown_tables(result).items():
        assert f"<!-- table:{name} -->\n{table}\n" in page, f"docs/relaxation-validation.md: table {name}"

    # the numbers of the hand-written answer
    rule, metal = result["criteria"]["relax_pass_false"], result["criteria"]["metal_coordination_changed"]
    answer = " ".join(page.split("**Answer for this data set.**")[1].split("## Data")[0].split())
    assert rule["n_flagged"] == 0 and f"passed all {rule['n_evaluated']} archived CHGNet structures" in answer
    recall = rule["recall"]
    assert f"anticipated {recall['k']} of {recall['n']}" in answer
    assert f"{recall['ci_low']:.2f} to {recall['ci_high']:.2f}" in answer
    hit = metal["recall"]
    assert f"in {hit['k']} of the {hit['n']} failures ({hit['ci_low']:.2f} to {hit['ci_high']:.2f})" in answer
    rejected = metal["false_rejection_rate"]
    assert f"in {rejected['k']} of {rejected['n']} accepted frameworks" in answer
    low = metal["low_gap_removed"]["0.5"]
    assert low["n_removed"] == rejected["k"] and "gap below 0.5 eV" in answer
    assert len({row["node_block"] for row in result["structural_failures"]}) == 4
    flagged = {
        r["node_block"]
        for r in result["structural_failures"]
        if r["id"] in metal["flagged"]["structural_failure"]
    }
    assert len(flagged) == 3 and "come from three node building blocks" in answer
    # counts the text states in words
    assert result["population"]["classes_by_dft_start"]["as_assembled"]["structural_failure"] == 3
    assert result["population"]["earlier_dft_attempt_as_assembled"] == {
        "structural_failure": 0,
        "accepted": 4,
        "electronic_failure": 2,
        "walltime_or_budget": 0,
        "other": 0,
    }
    largest = max(abs(r["chgnet"]["volume_change_pct"]) for r in result["structural_failures"])
    assert largest <= 3.3 and "at most 3.3 %" in page
    settings = result["settings"]["prerelaxation"]
    assert (settings["optimizer"], settings["fmax_eV_per_A"], settings["max_steps"]) == ("FIRE", 0.05, 1500)
    assert settings["chgnet_version"] == "0.4.2" and "pins chgnet 0.4.2" in page


def test_the_committed_result_is_consistent_with_the_committed_manifest():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    manifest = import_mof45.load_manifest()
    assert result["source"] == manifest["source"]
    assert result["population"]["primary_frameworks"] == manifest["counts"]["primary_frameworks"] == 45
    assert (
        result["population"]["with_chgnet_archive"] == manifest["counts"]["with_prerelaxed_structure"] == 44
    )
    assert (
        result["population"]["classes"]["structural_failure"]
        == manifest["counts"]["failure_classes"]["structural"]
    )
    assert result["cost"]["all_frameworks"] == manifest["cost_totals"]["all_frameworks"]
    assert (
        result["cost"]["by_class"]["structural_failure"]
        == manifest["cost_totals"]["by_failure_class"]["structural"]
    )
    assert import_mof45.to_json(result) == RESULT.read_text(encoding="utf-8")
    for found in result["criteria"].values():
        c = found["confusion"]
        assert c["tp"] + c["fn"] == 5 and c["fp"] + c["tn"] == 35 and found["n_evaluated"] == 44
        assert found["recall"]["n"] == 5  # five positives: every interval of a recall is wide


@pytest.mark.reference
def test_the_analysis_of_the_reference_reproduces_the_committed_result(tmp_path):
    checkout = reference_checkout()
    code = chgnet_validation.main(["--source", str(checkout), "--out", str(tmp_path)])
    assert code == 0
    assert (tmp_path / chgnet_validation.RESULT_NAME).read_bytes() == RESULT.read_bytes()
    assert git(checkout, "status", "--short") == ""
