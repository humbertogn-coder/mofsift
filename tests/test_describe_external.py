"""The describe stage with the real tools (pyzeo, tblite). Skipped when they are not installed."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pandas as pd
import pytest

from mofsift import describe, generate, qc
from mofsift.config import parse_config
from mofsift.io.tables import read_table, sha256_file
from mofsift.plan import plan_stages

needed = ("pormake", "pyzeo", "tblite")
pytestmark = [
    pytest.mark.external,
    pytest.mark.skipif(
        any(importlib.util.find_spec(m) is None for m in needed), reason="needs PORMAKE, pyzeo and tblite"
    ),
]
AVAILABLE = {"pormake": True, "pyzeo": True, "tblite": True}


def _cfg(**generate_keys):
    base = {"source": "pormake", "topologies": ["pcu"], "nodes": ["N16"], "edges": ["E14"]}
    return parse_config({"project": "t", "generate": {**base, **generate_keys}})


def _describe(cfg, work, **kwargs):
    table = qc.run(generate.run(cfg, work).table, cfg, work)
    plans = {p.stage: p for p in plan_stages(cfg, AVAILABLE)}
    return describe.run(table, cfg, work, plans=plans, **kwargs)


def test_mof5_descriptors(tmp_path):
    result = _describe(_cfg(), tmp_path)
    row = result.table.iloc[0]
    assert row["describe_geometry_status"] == row["describe_xtb_status"] == "ok"
    # Zn4O(BDC)3 as assembled by PORMAKE (cell 13.246 A): a large open pore. How PORMAKE turns the
    # phenyl rings about their axis varies with its numerical libraries, and the cavity varies with
    # it. The bounds cover every orientation: the centre of the pore is 9.37 A from the axis of a
    # linker (half the face diagonal); a ring hydrogen sits 2.15 A off that axis and has a radius of
    # 1.09 A in Zeo++, which leaves a sphere of 12.3 A when the rings point into the pore and 13.8 A
    # when they lie in the cell faces. Which accuracy setting gave the numbers is recorded.
    assert 12.0 < row["lcd"] < 14.0 and row["pld"] == pytest.approx(9.94, abs=0.1)
    assert row["zeo_high_accuracy"] in ("OCC", "DEF", "off")
    assert row["lcd"] >= row["lcd_free_path"] >= row["pld"]
    assert 3000 < row["accessible_surface_m2_g"] < 4500 and 0.3 < row["accessible_volume_fraction"] < 0.5
    # periodic GFN1-xTB, closed shell
    assert row["xtb_gap"] == pytest.approx(2.86, abs=0.05) and row["xtb_unpaired_electrons"] == 0
    assert row["xtb_lumo"] - row["xtb_homo"] == pytest.approx(row["xtb_gap"], abs=1e-3)
    assert row["primary_metal"] == "Zn"
    assert result.reports["xtb"].computed == 1
    # nothing is computed twice
    plans = {p.stage: p for p in plan_stages(_cfg(), AVAILABLE)}
    again = describe.run(read_table_for(tmp_path, result), _cfg(), tmp_path, plans=plans)
    assert again.reports["xtb"].computed == 0 and again.reports["geometry"].from_cache == 1
    assert again.table.iloc[0]["xtb_gap"] == row["xtb_gap"]


def read_table_for(work, result):
    """The qc part of a described table (what describe takes as input)."""
    own = [c for cols in describe.VALUE_COLUMNS.values() for c in cols]
    own += [c for c in result.table.columns if c.startswith("describe_")]
    return result.table.drop(columns=own)


def test_xtb_settings_reach_the_calculation(tmp_path):
    cfg = parse_config(
        {
            "project": "t",
            "generate": {"source": "pormake", "topologies": ["pcu"], "nodes": ["N16"], "edges": ["E14"]},
            "describe": {"geometry": {"enabled": False}, "xtb": {"max_iterations": 2}},
        }
    )
    row = _describe(cfg, tmp_path).table.iloc[0]
    assert row["describe_xtb_status"] == "failed"
    assert row["describe_xtb_skip_reason"] == "xTB failed: SCF not converged in 2 cycles"
    assert row["describe_geometry_skip_reason"] == "disabled in the config"


def test_a_zeopp_crash_costs_one_row_not_the_run(tmp_path):
    # With the OCC setting Zeo++ ends the process on some structures; which ones depends on the
    # orientation PORMAKE gives the rings, and so on its numerical libraries. Whichever they are
    # here, each must cost one row and never the run.
    names = ("pcu__N16__E14", "pcu__N16__ndc")
    cfg = parse_config(
        {
            "project": "t",
            "seed": 42,
            "generate": {
                "source": "pormake",
                "topologies": ["pcu"],
                "nodes": ["N16"],
                "edges": ["E14"],
                "linkers": {"smiles": {"ndc": "OC(=O)c1ccc2cc(ccc2c1)C(=O)O"}},
            },
            "describe": {"xtb": {"enabled": False}},
        }
    )
    assert cfg.describe.geometry.high_accuracy == "OCC" and list(cfg.describe.geometry.fallback)
    table = _describe(cfg, tmp_path).table.set_index("name")
    # with the default fallback every structure gets its numbers, and the setting that gave them is recorded
    for name in names:
        assert table.loc[name, "describe_geometry_status"] == "ok", name
        assert table.loc[name, "zeo_high_accuracy"] in ("OCC", "DEF", "off"), name
    assert table.loc["pcu__N16__ndc", "lcd"] > 10
    first = table["zeo_high_accuracy"].to_dict()
    # without a fallback, a structure on which OCC had stopped is one failed row; the others are unchanged
    cfg = parse_config(
        {**cfg.model_dump(mode="json"), "describe": {"xtb": {"enabled": False}, "geometry": {"fallback": []}}}
    )
    strict = _describe(cfg, tmp_path).table.set_index("name")
    for name in names:
        status = strict.loc[name, "describe_geometry_status"]
        if first[name] == "OCC":
            assert status == "ok" and strict.loc[name, "lcd"] == table.loc[name, "lcd"], name
        else:
            assert status == "failed", name
            assert strict.loc[name, "describe_geometry_skip_reason"].startswith("the calculation stopped")
            assert pd.isna(strict.loc[name, "lcd"])  # no number from a calculation that stopped


def test_command_line_blocks_give_the_same_table_as_one_run(tmp_path):
    env = {**os.environ, "PYTHONWARNINGS": "default"}

    def mofsift(*args, cwd):
        res = subprocess.run(
            [sys.executable, "-m", "mofsift.cli", *args], cwd=cwd, capture_output=True, text=True, env=env
        )
        assert res.returncode == 0, res.stdout + res.stderr
        return res

    one, two = tmp_path / "one", tmp_path / "two"
    for folder in (one, two):
        folder.mkdir()
        mofsift("init", cwd=folder)
    direct = mofsift("run", "mofsift.yaml", cwd=one)
    assert "WARNING" not in direct.stderr and "describe.xtb: 2 row(s): 2 ok" in direct.stdout
    mofsift("generate", "mofsift.yaml", "-q", cwd=two)
    mofsift("qc", "mofsift.yaml", cwd=two)
    for block in ("1/2", "2/2"):
        res = mofsift("describe", "mofsift.yaml", "--block", block, cwd=two)
        assert "computed 1" in res.stdout and not (two / "work" / "03_describe.csv").exists()
    assembled = mofsift("describe", "mofsift.yaml", cwd=two)
    assert "computed 0, reused 2" in assembled.stdout
    assert sha256_file(one / "work" / "03_describe.csv") == sha256_file(two / "work" / "03_describe.csv")
    table = read_table(one / "work" / "03_describe.csv")
    assert table["xtb_gap"].notna().all() and table["lcd"].notna().all()
    assert sorted(p.name for p in one.iterdir()) == ["export", "mofsift.yaml", "work"]


def test_a_real_run_ends_with_a_valid_bundle(tmp_path):
    import json

    import yaml
    from typer.testing import CliRunner

    import mofsift.cli as cli
    from mofsift.export import read_bundle, validate_bundle

    config = tmp_path / "c.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "project": "real",
                "generate": {
                    "source": "pormake",
                    "topologies": ["pcu", "dia"],
                    "nodes": ["N16", "N409"],  # the paddlewheel on dia fails the checks
                    "edges": ["E14"],
                },
                "filter": ["qc_pass == True", "xtb_gap > 1 and xtb_unpaired_electrons == 0"],
            }
        ),
        encoding="utf-8",
    )
    res = CliRunner().invoke(cli.app, ["run", str(config), "-q"])
    assert res.exit_code == 0, res.output
    assert "filter: 2 row(s): 1 satisfy every filter, 1 do not" in res.output
    # the rejected row had no xTB calculation: the second filter could not be decided for it
    assert "xtb_gap > 1 and xtb_unpaired_electrons == 0: 1 true, 0 false, 1 undecided" in res.output
    bundle = tmp_path / "export" / "real"
    check = validate_bundle(bundle)
    assert check.ok and check.notes == [], check.problems
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {"enumerated": 2, "selected": 1, "structures": 1}
    assert {"pormake", "pyzeo", "tblite", "rdkit"} <= set(manifest["tools"])
    assert manifest["third_party"][0]["licence"].startswith("CC BY 4.0")
    row = read_bundle(bundle).table.iloc[0]
    assert row["name"] == "pcu__N16__E14" and row["xtb_gap"] == pytest.approx(2.86, abs=0.02)
    assert row["lcd"] == pytest.approx(13.26, abs=0.6) and row["precedent_linker"] > 100
    # the structure in the bundle is the file the descriptors were computed on
    work_cif = tmp_path / "work" / "structures" / f"{row.name}.cif"
    assert sha256_file(bundle / row["cif_path"]) == sha256_file(work_cif)
