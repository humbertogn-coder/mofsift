"""The electronic benchmark of MOF45: statistics, the join with a mofsift table, and its preparation.

Everything here runs on synthetic values. The benchmark itself (xTB on the 45 structures) is not
run by the tests; the tests marked ``reference`` only prepare its input from a real checkout.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bench_helpers import (
    SYNTHETIC_EXPECTED,
    git,
    import_mof45,
    mof45_stats,
    prepare_xtb_benchmark,
    reference_checkout,
    write_reference,
    xtb_benchmark,
)
from bench_helpers import A as ZN
from bench_helpers import C as CU

Settings = xtb_benchmark.Settings
FAST = Settings(n_bootstrap=200)


# --------------------------------------------------------------- statistics
def test_error_statistics_of_values_worked_out_by_hand():
    predicted, reference = [1.0, 2.0, 4.0], [1.0, 1.0, 5.0]
    assert mof45_stats.mean_absolute_error(predicted, reference) == pytest.approx(2 / 3)
    assert mof45_stats.root_mean_square_error(predicted, reference) == pytest.approx(math.sqrt(2 / 3))
    assert mof45_stats.mean_signed_error(predicted, reference) == pytest.approx(0.0)  # +1 and -1 cancel
    assert mof45_stats.mean_signed_error([2.0, 3.0], [1.0, 1.0]) == pytest.approx(
        1.5
    )  # xTB too large: positive
    assert mof45_stats.mean_absolute_error([], []) is None


def test_correlations_and_their_undefined_cases():
    x = [1.0, 2.0, 3.0, 4.0]
    assert mof45_stats.spearman(x, [1.0, 8.0, 27.0, 64.0]) == pytest.approx(1.0)  # monotone, not linear
    assert mof45_stats.pearson(x, [1.0, 8.0, 27.0, 64.0]) < 1.0
    assert mof45_stats.pearson(x, [2.0, 4.0, 6.0, 8.0]) == pytest.approx(1.0)
    assert mof45_stats.spearman(x, [4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert mof45_stats.spearman([1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0]) == pytest.approx(1.0)  # ties
    assert mof45_stats.pearson(x, [5.0, 5.0, 5.0, 5.0]) is None  # a constant has no correlation
    assert mof45_stats.spearman([1.0], [2.0]) is None


def test_the_bootstrap_is_seeded_and_gives_up_when_the_statistic_is_rarely_defined():
    rng = np.random.default_rng(1)
    x = rng.normal(size=30)
    y = x + rng.normal(scale=0.3, size=30)
    first = mof45_stats.bootstrap_interval(mof45_stats.mean_absolute_error, x, y, n_resamples=300, seed=7)
    again = mof45_stats.bootstrap_interval(mof45_stats.mean_absolute_error, x, y, n_resamples=300, seed=7)
    other = mof45_stats.bootstrap_interval(mof45_stats.mean_absolute_error, x, y, n_resamples=300, seed=8)
    assert first == again != other
    assert first[0] < mof45_stats.mean_absolute_error(x, y) < first[1]
    # two distinct x values: many resamples are constant, the correlation is then undefined
    few = mof45_stats.bootstrap_interval(
        mof45_stats.pearson, [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 2.0, 3.0], n_resamples=300
    )
    assert few is None
    assert mof45_stats.bootstrap_interval(mof45_stats.pearson, [1.0], [1.0]) is None


def test_enrichment_among_the_smallest_values():
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hit = [True, True, True, False, False, False, False, False, False, False]
    found = mof45_stats.top_k_enrichment(scores, hit, 3)
    assert found["hits_in_top_k"] == 3 and found["hits_total"] == 3 and found["expected_at_random"] == 0.9
    assert found["enrichment_factor"] == pytest.approx(3 / 0.9, abs=1e-4)
    assert found["p_random_at_least"] == pytest.approx(1 / 120, abs=1e-4)  # one of the C(10, 3) triples
    assert found["ties_at_cut"] is False
    none = mof45_stats.top_k_enrichment(scores, [False] * 10, 3)
    assert none["enrichment_factor"] is None and none["p_random_at_least"] == 1.0
    assert mof45_stats.top_k_enrichment([1.0, 1.0, 2.0], [True, False, False], 1)["ties_at_cut"] is True
    assert mof45_stats.top_k_enrichment(scores, hit, 11) is None


# ------------------------------------------------------- synthetic inputs
def _framework(name, metal, gap, *, kind="primary", n_converged=0, gap_range=None):
    open_shell = metal != "Zn"
    return {
        "id": name,
        "metal": metal,
        "node_family": "Zn4O(CO2)6" if metal == "Zn" else "M2(CO2)4-paddlewheel",
        "topology": "pcu" if metal == "Zn" else "cds",
        "open_shell_metal": open_shell,
        "label": {"accepted": gap is not None, "gap_eV": gap, "run_kind": kind if gap is not None else None},
        "spin": {"n_converged": n_converged, "gap_range_eV": gap_range},
    }


def synthetic_inputs(n_closed=10, n_open=12):
    """Invented frameworks, a mofsift-like table and the mapping between them."""
    frameworks, rows, mapping = [], [], []
    for i in range(n_closed):
        gap = 2.5 + 0.1 * i
        frameworks.append(_framework(f"zn{i}", "Zn", gap))
        rows.append({"id": f"rec-zn{i}", "xtb_gap": gap - 0.2, "xtb_unpaired_electrons": 0})
    for i in range(n_open):
        gap = 0.05 + 0.08 * i
        sibling = i % 3 == 0
        frameworks.append(
            _framework(
                f"co{i}",
                "Co",
                gap,
                kind="sibling" if sibling else "primary",
                n_converged=2 if i % 2 == 0 else 1,
                gap_range=0.5 if sibling else 0.01,
            )
        )
        rows.append({"id": f"rec-co{i}", "xtb_gap": 1.5 - gap, "xtb_unpaired_electrons": 12})
    frameworks.append(_framework("fe_failed", "Fe", None))  # no label: a failed DFT calculation
    rows.append({"id": "rec-fe_failed", "xtb_gap": 0.4, "xtb_unpaired_electrons": 16})
    table = pd.DataFrame(rows)
    table["describe_xtb_status"] = "ok"
    for framework in frameworks:
        mapping.append(
            {
                "record_id": f"rec-{framework['id']}",
                "benchmark_id": framework["id"],
                "geometry": "as_assembled",
            }
        )
    manifest = {
        "source": {"commit": None},
        "counts": {"accepted_labels": n_closed + n_open, "primary_frameworks": len(frameworks)},
        "frameworks": frameworks,
    }
    return table, mapping, manifest


def run(table, mapping, manifest, columns=("xtb_gap",), settings=FAST):
    return xtb_benchmark.benchmark([table], mapping, manifest, list(columns), settings)


# ------------------------------------------------------------------- join
def test_a_framework_counts_once_and_only_primary_frameworks_count():
    table, mapping, manifest = synthetic_inputs()
    rows = xtb_benchmark.join([table], mapping, manifest, ["xtb_gap"], FAST)
    assert len(rows) == 23 and len({(r["id"], r["geometry"]) for r in rows}) == 23
    with pytest.raises(xtb_benchmark.InputError, match="appears twice for the geometry as_assembled"):
        xtb_benchmark.join([table], [*mapping, mapping[0]], manifest, ["xtb_gap"], FAST)
    spin_run = {"record_id": "rec-x", "benchmark_id": "co0__afmbs", "geometry": "as_assembled"}
    with pytest.raises(xtb_benchmark.InputError, match="not a primary framework"):
        xtb_benchmark.join([table], [*mapping, spin_run], manifest, ["xtb_gap"], FAST)
    with pytest.raises(xtb_benchmark.InputError, match="more than one table"):
        xtb_benchmark.join([table, table], mapping, manifest, ["xtb_gap"], FAST)


def test_a_wrong_column_name_is_an_error_not_a_column_of_missing_values():
    table, mapping, manifest = synthetic_inputs()
    with pytest.raises(xtb_benchmark.InputError, match=r"no table has the column\(s\): xtb_gapp"):
        run(table, mapping, manifest, ["xtb_gapp"])
    with pytest.raises(xtb_benchmark.InputError, match="xtb_unpaired_electrons"):
        run(table.drop(columns="xtb_unpaired_electrons"), mapping, manifest)
    with pytest.raises(xtb_benchmark.InputError, match="at least one"):
        run(table, mapping, manifest, [])
    with pytest.raises(xtb_benchmark.InputError, match="named twice"):
        run(table, mapping, manifest, ["xtb_gap", "xtb_gap"])


def test_missing_values_lower_the_coverage_and_are_never_filled_in():
    table, mapping, manifest = synthetic_inputs()
    table.loc[table["id"] == "rec-zn0", ["xtb_gap", "xtb_unpaired_electrons"]] = np.nan
    table.loc[table["id"] == "rec-zn0", "describe_xtb_status"] = "failed"
    table = table[table["id"] != "rec-co1"]  # a structure that was never computed
    found = run(table, mapping, manifest)["columns"]["xtb_gap"]["as_assembled"]
    assert found["runs"]["status"] == {
        "ok": 21,
        "failed": 1,
        "skipped": 0,
        "not_in_table": 1,
        "status_missing": 0,
    }
    assert found["runs"]["failure_rate"]["k"] == 1 and found["runs"]["failure_rate"]["n"] == 22
    assert found["label_coverage"]["k"] == 20 and found["label_coverage"]["n"] == 22
    closed = found["shell_classes"]["closed_shell"]["all"]["all"]
    assert closed["n"] == 9 and closed["n_labels"] == 9
    # the two labels without a value are counted, in a class of their own, and enter no statistic
    lost = found["shell_classes"]["unpaired_electrons_missing"]
    assert list(lost) == ["all"] and lost["all"]["all"]["n"] == 0 and lost["all"]["all"]["n_labels"] == 2
    assert lost["all"]["all"]["errors"]["computed"] is False


# ------------------------------------------------------------- statistics
def test_quantities_of_different_meaning_are_not_pooled():
    table, mapping, manifest = synthetic_inputs()
    found = run(table, mapping, manifest)["columns"]["xtb_gap"]["as_assembled"]
    assert set(found["shell_classes"]) == {"closed_shell", "open_shell"}
    assert found["pooled_over_shell_classes"].startswith("not computed")
    closed = found["shell_classes"]["closed_shell"]["all"]["all"]
    open_shell = found["shell_classes"]["open_shell"]["all"]["all"]
    assert (closed["n"], open_shell["n"]) == (10, 12)  # the framework without a label is in neither
    assert closed["errors"]["mae"]["value"] == 0.2 and closed["errors"]["mean_signed_error"]["value"] == -0.2
    assert closed["errors"]["rmse"]["value"] == 0.2 and closed["errors"]["unit"] == "eV"
    assert closed["correlation"]["spearman"]["value"] == 1.0
    assert (
        open_shell["correlation"]["spearman"]["value"] == -1.0
        and open_shell["correlation"]["pearson"]["value"] == -1.0
    )
    interval = open_shell["errors"]["mae"]
    assert interval["ci_low"] < interval["value"] < interval["ci_high"]

    pooled = run(table, mapping, manifest, settings=Settings(n_bootstrap=200, pool_shells=True))
    shells = pooled["columns"]["xtb_gap"]["as_assembled"]["shell_classes"]
    assert shells["pooled"]["all"]["all"]["n"] == 22 and pooled["settings"]["pool_shells"] is True


def test_strata_and_the_minimum_number_of_rows():
    table, mapping, manifest = synthetic_inputs(n_closed=6, n_open=12)
    found = run(table, mapping, manifest)["columns"]["xtb_gap"]["as_assembled"]["shell_classes"]
    closed = found["closed_shell"]["all"]["all"]
    assert closed["n"] == 6 and closed["errors"]["computed"] is True  # six rows: enough for an error
    assert closed["correlation"] == {
        "computed": False,
        "reason": "n = 6 is below the minimum of 8 for correlation, classification and enrichment",
    }
    assert closed["low_gap"]["computed"] is False and closed["enrichment"]["computed"] is False
    open_shell = found["open_shell"]
    assert set(open_shell) == set(xtb_benchmark.STRATA)
    assert set(open_shell["metal"]) == {"Co"} and set(open_shell["topology"]) == {"cds"}
    assert set(open_shell["label_source"]) == {"own_run", "spin_sensitivity_run"}
    sibling = open_shell["label_source"]["spin_sensitivity_run"]
    assert sibling["n"] == 4 and sibling["errors"] == {
        "computed": False,
        "reason": "n = 4 is below the minimum of 5 for error statistics",
    }
    # a label from a spin run, or solutions that disagree by more than the range given, is 'sensitive'
    assert {k: v["n"] for k, v in open_shell["magnetic_sensitivity"].items()} == {
        "sensitive": 4,
        "not_sensitive": 4,
        "single_solution": 4,
    }
    assert {k: v["n"] for k, v in open_shell["spin_solutions"].items()} == {
        "disagree": 2,
        "agree": 4,
        "single_solution": 6,
    }
    strict = Settings(n_bootstrap=200, min_n=7, min_n_rank=13)
    again = run(table, mapping, manifest, settings=strict)["columns"]["xtb_gap"]["as_assembled"][
        "shell_classes"
    ]
    assert again["closed_shell"]["all"]["all"]["errors"]["computed"] is False
    assert again["open_shell"]["all"]["all"]["correlation"]["computed"] is False


def test_low_gap_classification_and_enrichment_use_the_thresholds_given():
    table, mapping, manifest = synthetic_inputs()
    # make the xTB value of the open-shell rows follow the DFT gap, so that the expected counts are plain
    open_rows = table["id"].str.startswith("rec-co")
    table.loc[open_rows, "xtb_gap"] = [0.05 + 0.08 * i + 0.3 for i in range(12)]
    settings = Settings(n_bootstrap=200, low_gap_thresholds=(0.5,), xtb_thresholds=(0.8,), top_k=(3,))
    found = run(table, mapping, manifest, settings=settings)["columns"]["xtb_gap"]["as_assembled"]
    block = found["shell_classes"]["open_shell"]["all"]["all"]
    (low,) = block["low_gap"]["thresholds"]
    # DFT gaps 0.05 ... 0.93: six below 0.5 eV; xTB = DFT + 0.3 is below 0.8 for the same six
    assert low["confusion"] == {"tp": 6, "fp": 0, "fn": 0, "tn": 6} and low["roc_auc"] == 1.0
    assert low["dft_threshold_eV"] == 0.5 and low["xtb_threshold"] == 0.8 and low["recall"]["value"] == 1.0
    (top,) = block["enrichment"]["top_k"]
    assert top["k"] == 3 and top["hits_in_top_k"] == 3 and top["expected_at_random"] == 1.5
    with pytest.raises(xtb_benchmark.InputError, match="one xTB threshold for every DFT threshold"):
        run(table, mapping, manifest, settings=Settings(low_gap_thresholds=(0.5, 1.0), xtb_thresholds=(0.8,)))
    # closed-shell rows: no low gap at all; recall is not defined rather than zero
    (closed,) = found["shell_classes"]["closed_shell"]["all"]["all"]["low_gap"]["thresholds"]
    assert closed["recall"]["value"] is None and closed["roc_auc"] is None


def test_geometries_are_separate_and_columns_are_evaluated_one_by_one():
    table, mapping, manifest = synthetic_inputs()
    relaxed = table.assign(id=table["id"] + "-relaxed", xtb_gap=table["xtb_gap"] + 0.1)
    both = pd.concat([table, relaxed], ignore_index=True)
    both["xtb_other"] = both["xtb_gap"] * 2
    mapping2 = [
        {**m, "record_id": m["record_id"] + "-relaxed", "geometry": "prerelaxed_chgnet"} for m in mapping
    ]
    result = run(both, [*mapping, *mapping2], manifest, ["xtb_gap", "xtb_other"])
    assert list(result["columns"]) == ["xtb_gap", "xtb_other"] and result["n_rows"] == 46
    gap = result["columns"]["xtb_gap"]
    assert set(gap) == {"as_assembled", "prerelaxed_chgnet"}
    first = gap["as_assembled"]["shell_classes"]["closed_shell"]["all"]["all"]
    second = gap["prerelaxed_chgnet"]["shell_classes"]["closed_shell"]["all"]["all"]
    assert first["n"] == second["n"] == 10  # ten frameworks in each, never twenty in one statistic
    assert first["errors"]["mae"]["value"] == 0.2 and second["errors"]["mae"]["value"] == 0.1
    other = result["columns"]["xtb_other"]["as_assembled"]["shell_classes"]["closed_shell"]["all"]["all"]
    assert other["errors"]["mae"]["value"] != first["errors"]["mae"]["value"]
    # same input, same bytes
    assert import_mof45.to_json(run(both, [*mapping, *mapping2], manifest, ["xtb_gap", "xtb_other"])) == (
        import_mof45.to_json(result)
    )
    text = xtb_benchmark.text_report(result)
    assert "xtb_gap on geometry prerelaxed_chgnet: 23 structures (ok 23)" in text
    assert all("n=" in line for line in text.splitlines() if " / " in line)  # a sample size on every line


# ---------------------------------------------------------- command line
def test_the_command_reads_files_and_refuses_bad_input(tmp_path, capsys, monkeypatch):
    table, mapping, manifest = synthetic_inputs()
    table_path, mapping_path, manifest_path = (
        tmp_path / n for n in ("03_describe.csv", "id_map.csv", "m.json")
    )
    table.to_csv(table_path, index=False)
    pd.DataFrame(mapping).to_csv(mapping_path, index=False)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        import_mof45, "validate_manifest", lambda manifest: None
    )  # invented rows, not a full manifest
    base = ["--table", str(table_path), "--mapping", str(mapping_path), "--manifest", str(manifest_path)]
    out = tmp_path / "report.json"
    assert xtb_benchmark.main([*base, "--columns", "xtb_gap", "--bootstrap", "100", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert (
        report["settings"]["columns"] == ["xtb_gap"] and report["settings"]["bootstrap"]["n_resamples"] == 100
    )
    assert "closed_shell / all=all" in capsys.readouterr().out
    assert xtb_benchmark.main([*base, "--columns", "nope"]) == 1
    assert "no table has the column(s): nope" in capsys.readouterr().err
    bad = tmp_path / "bad_map.csv"
    bad.write_text("record_id,benchmark\nrec-zn0,zn0\n", encoding="utf-8")
    assert xtb_benchmark.main(["--table", str(table_path), "--mapping", str(bad), "--columns", "x"]) == 1
    assert "missing column(s) benchmark_id, geometry" in capsys.readouterr().err


# ------------------------------------------------------------ preparation
def test_the_preparation_writes_structures_a_valid_config_and_the_mapping(tmp_path):
    from mofsift.config import parse_config
    from mofsift.ids import file_record_id

    root = write_reference(tmp_path / "reference")
    tree = import_mof45.open_source(root, worktree=True)
    out = tmp_path / "run"
    written = prepare_xtb_benchmark.prepare(
        tree, out, ["as_assembled", "prerelaxed_chgnet"], expected=SYNTHETIC_EXPECTED
    )
    assert [len(written[g]) for g in ("as_assembled", "prerelaxed_chgnet")] == [6, 5]
    assert ZN not in {row["benchmark_id"] for row in written["prerelaxed_chgnet"]}  # no archive: absent
    for geometry, rows in written.items():
        folder = out / geometry
        config = parse_config(yaml.safe_load((folder / "mofsift.yaml").read_text(encoding="utf-8")))
        assert config.generate.source == "cifs" and config.describe.only_qc_passed is False
        assert config.describe.xtb.enabled is True and config.describe.relax.enabled is False
        assert config.describe.xtb.max_atoms == 4  # the largest structure: nothing is skipped for its size
        mapping = xtb_benchmark.read_mapping(folder / "id_map.csv")
        assert [m["benchmark_id"] for m in mapping] == [row["benchmark_id"] for row in rows]
        for entry in mapping:
            content = (folder / "cifs" / f"{entry['benchmark_id']}.cif").read_bytes()
            assert entry["record_id"] == file_record_id(content) and entry["geometry"] == geometry
    original = (root / "data/catalogue/cifs" / f"{CU}.cif").read_bytes()
    assert (out / "as_assembled/cifs" / f"{CU}.cif").read_bytes() == original  # byte for byte
    converted = import_mof45.read_structure(tree, f"data/prerelaxed/{CU}.vasp")
    from ase.io import read

    assert read(out / "prerelaxed_chgnet/cifs" / f"{CU}.cif").cell.volume == pytest.approx(
        converted.cell.volume
    )
    with pytest.raises(import_mof45.BenchmarkError, match="unknown geometry"):
        prepare_xtb_benchmark.prepare(tree, out, ["dft"], expected=SYNTHETIC_EXPECTED)


def test_the_documented_config_of_the_benchmark_is_the_one_the_helper_writes():
    from bench_helpers import ROOT

    page = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    text = prepare_xtb_benchmark.config_text(
        "as_assembled", import_mof45.DEFAULT_COMMIT, method="GFN1-xTB", spin="high_spin", max_atoms=304
    )
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    assert body in page


@pytest.mark.reference
def test_the_input_of_the_electronic_benchmark_is_prepared_from_the_reference(tmp_path):
    from mofsift.ids import file_record_id

    checkout = reference_checkout()
    tree = import_mof45.open_source(checkout, import_mof45.DEFAULT_COMMIT)
    written = prepare_xtb_benchmark.prepare(tree, tmp_path, ["as_assembled", "prerelaxed_chgnet"])
    assert len(written["as_assembled"]) == 45 and len(written["prerelaxed_chgnet"]) == 44
    manifest = import_mof45.load_manifest()
    for row, framework in zip(written["as_assembled"], manifest["frameworks"], strict=True):
        content = (tmp_path / "as_assembled/cifs" / f"{framework['id']}.cif").read_bytes()
        assert row["benchmark_id"] == framework["id"] and row["record_id"] == file_record_id(content)
        assert row["source_sha256"] == framework["geometry"]["as_assembled"]["sha256"]
    config = yaml.safe_load((tmp_path / "as_assembled/mofsift.yaml").read_text(encoding="utf-8"))
    assert config["describe"]["xtb"]["max_atoms"] == max(f["n_atoms"] for f in manifest["frameworks"]) == 304
    assert git(checkout, "status", "--short") == ""


def test_the_constant_baseline_leaves_the_row_out():
    # labels 0, 1, 5: the others' means are 3, 2.5, 0.5, so the errors are 3, 1.5, 4.5
    assert xtb_benchmark.leave_one_out_mean_mae(np.array([0.0, 1.0, 5.0])) == pytest.approx(3.0)


def test_the_numbers_of_the_benchmark_page_are_those_of_the_result_file():
    root = Path(__file__).parents[1]
    page = (root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    result = json.loads((root / "docs" / "data" / "xtb_benchmark_mof45.json").read_text(encoding="utf-8"))
    names = {"as assembled": "as_assembled", "CHGNet-relaxed": "prerelaxed_chgnet"}
    checked = 0
    for line in page.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 7 or cells[1] not in names:
            continue
        column = cells[0].split("`")[1]
        shell = "closed_shell" if column == "xtb_gap_closed_shell" else "open_shell"
        stats = result["columns"][column][names[cells[1]]]["shell_classes"][shell]["all"]["all"]
        errors = stats["errors"]
        assert int(cells[2]) == stats["n"], line
        mae = errors["mae"]
        found = [float(x) for x in re.findall(r"-?\d+\.\d+", cells[3])]
        assert found == pytest.approx([mae["value"], mae["ci_low"], mae["ci_high"]], abs=0.0051), line
        assert float(cells[4]) == pytest.approx(errors["baseline_mae"], abs=0.0051), line
        assert float(cells[5]) == pytest.approx(errors["mean_signed_error"]["value"], abs=0.0051), line
        if stats["correlation"]["computed"]:
            rho = stats["correlation"]["spearman"]
            found = [float(x) for x in re.findall(r"-?\d+\.\d+", cells[6])]
            assert found == pytest.approx([rho["value"], rho["ci_low"], rho["ci_high"]], abs=0.0051), line
        else:
            assert cells[6] == "not computed", line
        checked += 1
    assert checked == 10
