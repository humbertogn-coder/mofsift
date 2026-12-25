"""The select stage through the command line: 'mofsift select', 'mofsift run' and the export."""

from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

import mofsift.cli as cli
from conftest import MOLECULE_QC, methane, write_cif
from mofsift.config import parse_config
from mofsift.export import validate_bundle
from mofsift.io.tables import read_table, sha256_file
from mofsift.plan import plan_stages
from mofsift.select import COLUMNS

runner = CliRunner()

SELECT = {
    "enabled": True,
    "strategy": "greedy",
    "column": "density",
    "direction": "maximise",
    "batch_size": 2,
    "cost": {"source": "power_law", "coefficient": 0.5, "exponent": 2, "unit": "core_h"},
}


def _write(path, select=None, **extra):
    data = {
        "project": "sel",
        "generate": {"source": "cifs", "cif_dir": "cifs"},
        "qc": MOLECULE_QC,
        "describe": {"geometry": {"enabled": False}, "xtb": {"enabled": False}},
        "filter": ["density > 0.013"],
        **extra,
    }
    if select is not None:
        data["select"] = select
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture
def project(tmp_path):
    """Four molecules in boxes of growing size (so of falling density) and a config that selects two."""
    for i, cell in enumerate([10.0, 11.0, 12.0, 13.0]):
        write_cif(tmp_path / "cifs" / f"m{i}.cif", methane(cell=cell))
    return _write(tmp_path / "run.yaml", SELECT)


def test_run_selects_after_the_filter_and_the_bundle_carries_the_choice(project):
    res = runner.invoke(cli.app, ["run", str(project), "-q"])
    assert res.exit_code == 0, res.output
    assert "filter: 4 row(s): 3 satisfy every filter, 1 do not" in res.output
    assert "select: 4 row(s): 2 of 2 selected for batch-1" in res.output
    assert "    strategy greedy (maximise); 3 eligible, 3 ranked, 0 forced" in res.output
    assert "    passed over: 0 by a cap, 0 by the budget; 1 left when the batch was full" in res.output
    assert "    not considered: 1 not eligible, 0 with a missing value" in res.output
    assert (
        "    cost of the batch: 25 core_h; from 0.5 * n_atoms ** 2 (coefficients of the config)" in res.output
    )
    assert res.output.index("filter:") < res.output.index("select:") < res.output.index("export:")
    assert "export: 3 of 4 row(s), 3 structure file(s)" in res.output  # the exported rows are unchanged

    work = project.parent / "work"
    table = read_table(work / "06_select.csv").set_index("name")
    assert table["select_selected"].to_dict() == {"m0": True, "m1": True, "m2": False, "m3": False}
    assert table.loc["m3", "select_reason"] == "not eligible: did not pass the filters"
    assert table.loc["m2", "select_reason"] == "not selected: the batch was full (2 of 2); rank 3 of 3"
    assert table.loc["m0", "select_cost"] == 12.5 and table.loc["m0", "select_cost_unit"] == "core_h"
    meta = json.loads((work / "06_select.meta.json").read_text(encoding="utf-8"))
    assert meta["stage"] == "select" and meta["status_counts"] == {"ok": 3, "skipped": 1, "failed": 0}
    assert meta["details"]["input_sha256"] == sha256_file(work / "05_filter.csv")
    assert meta["details"]["selected"] == 2 and meta["details"]["cost"]["batch_total"] == 25.0
    assert meta["table_sha256"] == sha256_file(work / "06_select.csv")
    assert "select: 4 rows; 2 of 2 selected for batch-1" in (work / "run.log").read_text(encoding="utf-8")

    bundle = project.parent / "export" / "sel"
    assert validate_bundle(bundle).ok
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0.0"  # additive columns: readers of 1.x keep working
    assert [s["stage"] for s in manifest["stages"]][-2:] == ["filter", "select"]
    described = {c["name"]: c for c in manifest["columns"]}
    assert set(COLUMNS) <= set(described) and described["select_selected"]["group"] == "select"
    assert described["select_selected"]["type"] == "boolean" and described["select_cost"]["type"] == "number"
    records = json.loads((bundle / "candidates.json").read_text(encoding="utf-8"))["records"]
    assert sorted(r["select_selected"] for r in records) == [False, True, True]
    assert manifest["warnings"] == [] and manifest["config"]["select"]["batch_size"] == 2


def test_the_selection_is_the_same_on_a_second_run(project):
    work = project.parent / "work"
    assert runner.invoke(cli.app, ["run", str(project), "-q"]).exit_code == 0
    first = sha256_file(work / "06_select.csv")
    again = runner.invoke(cli.app, ["select", str(project)])
    assert again.exit_code == 0 and f"  table: {work / '06_select.csv'}" in again.output
    assert sha256_file(work / "06_select.csv") == first


def test_without_the_section_nothing_changes(project):
    _write(project)  # the same config without 'select'
    res = runner.invoke(cli.app, ["run", str(project), "-q"])
    assert res.exit_code == 0 and "select" not in res.output
    work = project.parent / "work"
    assert not (work / "06_select.csv").exists()
    bundle = project.parent / "export" / "sel"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert [s["stage"] for s in manifest["stages"]][-1] == "filter"
    assert not any(c["name"].startswith("select_") for c in manifest["columns"])
    # asked for by name, the disabled stage decides nothing and says so
    alone = runner.invoke(cli.app, ["select", str(project)])
    assert alone.exit_code == 0
    assert "select: disabled in the config (select.enabled: false); no row of 4 was chosen" in alone.output
    table = read_table(work / "06_select.csv")
    assert table["select_selected"].isna().all() and (table["select_status"] == "skipped").all()
    # and the export keeps reading the filter table
    assert runner.invoke(cli.app, ["export", str(project)]).exit_code == 0
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert not any(c["name"].startswith("select_") for c in manifest["columns"])


def test_select_needs_the_filter_table_and_export_the_select_table(project):
    early = runner.invoke(cli.app, ["select", str(project)])
    assert early.exit_code == 1 and "select cannot run" in early.output
    assert "05_filter.csv does not exist; run 'mofsift filter" in early.output
    for stage in ("generate", "qc", "describe", "score", "filter"):
        assert runner.invoke(cli.app, [stage, str(project)]).exit_code == 0
    no_table = runner.invoke(cli.app, ["export", str(project)])
    assert no_table.exit_code == 1 and "06_select.csv does not exist; run 'mofsift select" in no_table.output
    assert runner.invoke(cli.app, ["select", str(project)]).exit_code == 0
    assert runner.invoke(cli.app, ["export", str(project)]).exit_code == 0


def test_a_column_or_a_row_that_does_not_exist_exits_2(project):
    for stage in ("generate", "qc", "describe", "score", "filter"):
        assert runner.invoke(cli.app, [stage, str(project)]).exit_code == 0
    work = project.parent / "work"
    cases = [
        ({"column": "prediction"}, "select.strategy greedy: the table has no column 'prediction'"),
        ({"caps": {"metal": 1}}, "select.caps: the table has no column 'metal'"),
        ({"forced": ["nobody"]}, "select.forced: no row with the record ID nobody"),
        (
            {"eligible": ["n_atom < 9"]},
            "select.eligible: filter 'n_atom < 9': the table has no column 'n_atom'",
        ),
    ]
    for change, message in cases:
        _write(project, {**SELECT, **change})
        res = runner.invoke(cli.app, ["select", str(project)])
        assert res.exit_code == 2 and message in res.output, res.output
        assert not (work / "06_select.csv").exists()
    invalid = _write(project, {**SELECT, "batch_size": 0})
    res = runner.invoke(cli.app, ["select", str(invalid)])
    assert res.exit_code == 2 and "select.batch_size" in res.output


def test_a_short_batch_is_a_warning_not_a_silence(project):
    _write(project, {**SELECT, "caps": {"formula": 1}})
    res = runner.invoke(cli.app, ["run", str(project), "-q"])
    assert res.exit_code == 0
    assert "select: 4 row(s): 1 of 2 selected for batch-1" in res.output
    assert "WARNING: the batch has 1 of 2 rows: the constraints leave no further eligible row" in res.output
    table = read_table(project.parent / "work" / "06_select.csv").set_index("name")
    assert (
        table.loc["m1", "select_reason"] == "not selected: cap reached (formula = CH4: 1 of 1); rank 2 of 3"
    )


def test_the_export_warns_when_the_selection_is_older_than_its_settings(project):
    assert runner.invoke(cli.app, ["run", str(project), "-q"]).exit_code == 0
    _write(project, {**SELECT, "batch_size": 1})
    res = runner.invoke(cli.app, ["export", str(project)])
    assert res.exit_code == 0
    assert "06_select.csv was made before 'select' in the config was changed" in res.output
    assert "05_filter.csv was made before" not in res.output  # the other stages are not affected


def test_the_plan_lists_the_stage_only_when_it_is_enabled(project, minimal_dict):
    available = {"pormake": True}
    assert "select" not in [p.stage for p in plan_stages(parse_config(minimal_dict), available)]
    minimal_dict["select"] = {"enabled": True, "strategy": "lcb", "batch_size": 8}
    plans = plan_stages(parse_config(minimal_dict), available)
    names = [p.stage for p in plans]
    assert names.index("filter") + 1 == names.index("select") == names.index("export") - 1
    plan = plans[names.index("select")]
    assert plan.action == "run" and plan.reason == "strategy lcb, batch of 8"
    shown = runner.invoke(cli.app, ["doctor", str(project)])
    assert "select" in shown.output and "strategy greedy, batch of 2" in shown.output


def test_a_filter_cannot_name_a_column_the_selection_writes_later(minimal_dict):
    minimal_dict["filter"] = ["select_selected == True"]
    plan = {p.stage: p for p in plan_stages(parse_config(minimal_dict), {"pormake": True})}
    assert plan["filter"].action == "error" and "select_selected" in plan["filter"].reason
