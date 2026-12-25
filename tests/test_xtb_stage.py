"""The xTB columns on their way through the describe stage, the command line and a bundle.

The describe stage owns the table. Until it carries ``xtb.OPTIONAL_COLUMNS`` (see the contract
in ``mofsift.describe.xtb``) a result still gives an ``ok`` row with the legacy columns, and the
tests that need the new columns in the table skip themselves; they run as soon as
``describe.VALUE_COLUMNS["xtb"]`` holds those columns.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

import mofsift.cli as cli
from conftest import MOLECULE_QC
from mofsift import describe, generate, qc
from mofsift.config import parse_config
from mofsift.describe import cache, xtb
from mofsift.export import read_bundle
from mofsift.io.tables import read_table, sha256_file
from mofsift.plan import plan_stages

CARRIED = set(xtb.OPTIONAL_COLUMNS) <= set(describe.VALUE_COLUMNS["xtb"])
needs_carried = pytest.mark.skipif(
    not CARRIED,
    reason="the describe stage does not carry xtb.OPTIONAL_COLUMNS yet (integration with P1-STORE)",
)
LEVELS = [-0.2, -0.19, -0.1, 0.0]  # hartree


def _result(occupations, unpaired):
    """What the worker returns for these levels: every column and ``stored_extra``."""
    return xtb.descriptors(LEVELS, occupations, symbols=["C", "H"], unpaired=unpaired, spin="high_spin")


class Backend:
    def __init__(self, values):
        self.values, self.calls = values, 0

    def __call__(self, cif, options, timeout):
        self.calls += 1
        return json.loads(json.dumps(self.values))  # as it arrives from the worker process


@pytest.fixture
def project(tmp_path, cif_dir):
    cfg = parse_config(
        {
            "project": "t",
            "generate": {"source": "cifs", "cif_dir": str(cif_dir)},
            "qc": {**MOLECULE_QC, "check_valence": False},
            "describe": {"geometry": {"enabled": False}},
        }
    )
    work = tmp_path / "work"
    table = qc.run(generate.run(cfg, work).table, cfg, work)
    plans = {p.stage: p for p in plan_stages(cfg, {"tblite": True, "pyzeo": False})}
    return cfg, work, table, plans


def _good(result):
    return result.table.set_index("name").loc["good"]


def test_a_full_result_gives_an_ok_row_with_unchanged_legacy_values(project):
    cfg, work, table, plans = project
    backend = Backend(_result([2.0, 1.00001, 0.99999, 0.0], 2))  # open shell: several columns are null
    row = _good(describe.run(table, cfg, work, plans=plans, backends={"xtb": backend}))
    assert row["describe_xtb_status"] == "ok" and pd.isna(row["describe_xtb_skip_reason"])
    assert (row["xtb_gap"], row["xtb_homo"], row["xtb_lumo"]) == (2.449, -5.1702, -2.7211)
    assert row["xtb_unpaired_electrons"] == 2 and backend.calls == 1


@needs_carried
def test_optional_columns_reach_the_table_and_missing_stays_missing(project):
    cfg, work, table, plans = project
    backend = Backend(_result([2.0, 1.00001, 0.99999, 0.0], 2))
    result = describe.run(table, cfg, work, plans=plans, backends={"xtb": backend})
    row = _good(result)
    assert row["describe_xtb_status"] == "ok"
    assert pd.isna(row["xtb_gap_closed_shell"])  # not a closed shell: missing, not zero
    assert row["xtb_frontier_separation"] == 5.4423 and row["xtb_filled_to_singly_separation"] == 0.2721
    assert row["xtb_singly_to_empty_separation"] == 2.7211 and row["xtb_occupation_sensitivity"] == 2.177
    assert pd.notna(row["xtb_fractional_occupation_flag"]) and not row["xtb_fractional_occupation_flag"]
    assert row["xtb_spin_assumption"] == "high_spin" and row["xtb_reliability"] == "limited"
    types = {c: str(result.table[c].dtype) for c in xtb.OPTIONAL_COLUMNS}
    assert types == dict(xtb.OPTIONAL_COLUMNS)
    # rows without a calculation have no value in any xTB column
    clash = result.table.set_index("name").loc["clash"]
    assert all(pd.isna(clash[c]) for c in (*xtb.COLUMNS, *xtb.OPTIONAL_COLUMNS))
    # the record keeps what is needed to derive the columns again, and a second call reuses it
    record_id = result.table.index[result.table["name"] == "good"][0]
    stored = json.loads(cache.cache_path(work, "xtb", record_id).read_text(encoding="utf-8"))
    assert stored["stored_extra"]["occupations"] == [2.0, 1.00001, 0.99999, 0.0]
    assert stored["values"]["xtb_gap_closed_shell"] is None
    assert xtb.recompute_from_stored(stored["values"], stored["stored_extra"]) == {
        c: stored["values"][c] for c in xtb.OPTIONAL_COLUMNS
    }
    again = describe.run(table, cfg, work, plans=plans, backends={"xtb": backend})
    assert backend.calls == 1
    pd.testing.assert_frame_equal(again.table, result.table)


@needs_carried
def test_a_closed_shell_result_has_its_gap_in_every_gap_column(project):
    cfg, work, table, plans = project
    row = _good(
        describe.run(table, cfg, work, plans=plans, backends={"xtb": Backend(_result([2, 2, 0, 0], 0))})
    )
    assert row["xtb_gap"] == 2.449  # rounded on its own, as before
    assert row["xtb_gap_closed_shell"] == row["xtb_frontier_separation"] == 2.4491
    assert row["xtb_gap_closed_shell"] == round(row["xtb_lumo"] - row["xtb_homo"], 4)
    assert row["xtb_reliability"] == "ok" and row["xtb_occupation_sensitivity"] == 0.0


@needs_carried
def test_a_result_stored_by_algorithm_1_is_reused_and_upgraded(project):
    cfg, work, table, plans = project
    xt = cfg.describe.xtb
    options = xtb.settings(xt.method, xt.periodic, xt.spin, xt.electronic_temperature, xt.max_iterations)
    record_id = table.index[table["name"] == "good"][0]
    cif = work / table.loc[record_id, "cif_path"]
    legacy = {"xtb_gap": 0.0253, "xtb_homo": -10.1668, "xtb_lumo": -10.1415, "xtb_unpaired_electrons": 12}
    cache.store(
        cache.cache_path(work, "xtb", record_id),
        cache.cache_key("xtb", options, sha256_file(cif)),
        "ok",
        dict(legacy),
        settings=options,
        seconds=14.5,
    )
    backend = Backend(_result([2, 2, 0, 0], 0))
    result = describe.run(table, cfg, work, plans=plans, backends={"xtb": backend})
    row = _good(result)
    assert backend.calls == 0 and result.reports["xtb"].from_cache == 1
    assert {c: row[c] for c in legacy} == legacy  # the stored legacy values, bit for bit
    assert row["describe_xtb_status"] == "ok" and row["xtb_reliability"] == "not_assessed"
    assert row["xtb_reliability_reason"].startswith("computed by an earlier version of the xTB sub-stage")
    assert row["xtb_spin_assumption"] == "high_spin; metals without a rule were not recorded"
    assert pd.isna(row["xtb_gap_closed_shell"]) and pd.isna(row["xtb_frontier_separation"])
    assert pd.isna(row["xtb_fractional_occupation_flag"]) and pd.isna(row["xtb_occupation_sensitivity"])


# ------------------------------------------------- command line and bundle
@pytest.fixture
def cli_project(tmp_path, cif_dir, monkeypatch):
    """A config whose xTB sub-stage is answered by a stand-in for the worker."""
    real = cli.default_tools

    def tools(cfg=None):
        found = real(cfg)
        for tool in found:
            if tool.name in ("pyzeo", "zeo++ (network)"):
                tool.check = lambda: (False, "not installed")
            if tool.name == "tblite":
                tool.check = lambda: (True, None)
        return found

    monkeypatch.setattr(cli, "default_tools", tools)
    config = tmp_path / "run.yaml"
    data = {
        "project": "open",
        "generate": {"source": "cifs", "cif_dir": "cifs"},
        "qc": MOLECULE_QC,
        "filter": ["qc_pass == True"],
    }
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return config


def test_describe_and_the_bundle_warn_about_open_shell_rows(cli_project, monkeypatch):
    monkeypatch.setattr(xtb, "compute_tblite", Backend(_result([2.0, 1.00001, 0.99999, 0.0], 2)))
    res = CliRunner().invoke(cli.app, ["run", str(cli_project), "--quiet"])
    assert res.exit_code == 0, res.output
    assert "describe.xtb: 3 row(s): 1 ok, 2 skipped, 0 failed (computed 1, reused 0)" in res.output
    note = "  note: 1 row(s) were computed with unpaired electrons (xtb_unpaired_electrons > 0), 0 of them"
    assert note in res.output
    for phrase in (
        "xtb_gap is not a HOMO-LUMO gap",
        "the separation between doubly and singly occupied levels is not a band gap",
        "Columns that can be compared:",
        "they are not magnetic configurations",
    ):
        assert phrase in res.output, phrase
    work = cli_project.parent / "work"
    meta = json.loads((work / "03_describe.meta.json").read_text(encoding="utf-8"))
    assert len(meta["notes"]) == 1 and meta["notes"][0].startswith("1 row(s) were computed with unpaired")
    assert "describe: note: 1 row(s) were computed with unpaired electrons" in (work / "run.log").read_text()
    bundle = read_bundle(cli_project.parent / "export" / "open")
    manifest, exported = bundle.manifest, bundle.table
    assert meta["notes"][0] in manifest["notices"]
    assert exported["xtb_unpaired_electrons"].tolist() == [2]
    if CARRIED:
        assert "xtb_frontier_separation between rows with the same xtb_spin_assumption" in meta["notes"][0]
        assert exported["xtb_reliability"].tolist() == ["limited"]
        described = {c["name"]: c for c in manifest["columns"]}
        assert "not a band gap" in described["xtb_frontier_separation"]["description"]


def test_a_closed_shell_table_gets_no_note(cli_project, monkeypatch):
    monkeypatch.setattr(xtb, "compute_tblite", Backend(_result([2, 2, 0, 0], 0)))
    res = CliRunner().invoke(cli.app, ["run", str(cli_project), "--quiet"])
    assert res.exit_code == 0, res.output
    assert "describe.xtb: 3 row(s): 1 ok, 2 skipped, 0 failed" in res.output and "note:" not in res.output
    work = cli_project.parent / "work"
    assert json.loads((work / "03_describe.meta.json").read_text(encoding="utf-8"))["notes"] == []
    assert read_table(work / "03_describe.csv").set_index("name").loc["good", "xtb_gap"] == 2.449
    manifest = read_bundle(cli_project.parent / "export" / "open").manifest
    assert not any("were computed with unpaired electrons" in notice for notice in manifest["notices"])
