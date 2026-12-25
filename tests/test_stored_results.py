"""A work folder written by mofsift at ``f18e8aa`` keeps working: same values, nothing computed.

``tests/data/stored_f18e8aa`` holds what the unchanged code stored for one structure with real
CHGNet and tblite (see its README): a relaxation of algorithm version 1 and an xTB result of
algorithm version 2. The table is assembled from a copy of it, once on a machine that has the
tools and once on one that has not.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from mofsift import describe
from mofsift.config import load_config, parse_config
from mofsift.describe import relax, xtb
from mofsift.io.tables import read_table, sha256_file
from mofsift.plan import plan_stages

STORED = Path(__file__).parent / "data" / "stored_f18e8aa"
CHECKPOINT = "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1"
WITH_TOOLS = {
    "relax": {
        "name": "chgnet",
        "version": "0.4.2",
        "models": [{"name": "CHGNet", "version": "0.3.0", "checksum": CHECKPOINT}],
    },
    "geometry": None,
    "xtb": {"name": "tblite", "version": "0.8.0"},
}
WITHOUT_TOOLS = {"relax": None, "geometry": None, "xtb": None}


def _never(*args, **kwargs):
    raise AssertionError("a stored result was computed again")


@pytest.fixture
def folder(tmp_path):
    shutil.copytree(STORED, tmp_path / "project")
    return tmp_path / "project"


def _assemble(folder, installed, tools, **describe_keys):
    cfg = load_config(folder / "config.yaml")
    if describe_keys:
        data = cfg.model_dump(mode="json")
        data["describe"].update(describe_keys)
        cfg = parse_config(data)
    work = folder / "work"
    plans = {
        p.stage: p
        for p in plan_stages(cfg, {"pormake": True, "pyzeo": tools, "chgnet": tools, "tblite": tools})
    }
    return describe.run(
        read_table(work / "02_qc.csv"),
        cfg,
        work,
        plans=plans,
        backends={"relax": _never, "geometry": _never, "xtb": _never},
        installed=installed,
        config_dir=folder,
    )


@pytest.mark.parametrize("tools", [True, False], ids=["tools installed", "no tool installed"])
def test_the_stored_work_folder_gives_the_same_table_with_nothing_computed(folder, tools):
    work = folder / "work"
    files = {p: sha256_file(p) for p in sorted((work / "describe").rglob("*")) if p.is_file()}
    assert len(files) == 4
    old = read_table(work / "03_describe.csv")
    result = _assemble(folder, WITH_TOOLS if tools else WITHOUT_TOOLS, tools)
    new = result.table

    for name in ("relax", "xtb"):
        report = result.reports[name]
        assert report.computed == 0 and report.from_cache == 1, name
        assert report.counts == {"ok": 1, "skipped": 0, "failed": 0}, name
    # the relaxation is a result of the present algorithm version; the xTB result is an older one
    assert result.reports["relax"].reuse["compatible"] == 1
    assert result.reports["xtb"].reuse["archived"] == 1
    assert result.reports["xtb"].reuse_details["archived: algorithm version 2, now 3"] == 1
    # no stored file was touched
    assert {p: sha256_file(p) for p in files} == files

    # every column of the old table is in the new one, in the same order ...
    assert [c for c in new.columns if c in old.columns] == list(old.columns)
    # ... with the same values and types; one cell says that the xTB result is an archived one
    assert old.loc[old.index[0], "describe_xtb_origin"] == "current"
    assert new.loc[new.index[0], "describe_xtb_origin"] == "archived"
    unchanged = [c for c in old.columns if c != "describe_xtb_origin"]
    pd.testing.assert_frame_equal(new[unchanged], old[unchanged])
    row = new.iloc[0]
    assert row["relax_model"] == "CHGNet 0.3.0" and row["describe_relax_origin"] == "current"
    assert row["xtb_gap"] == 9.984 and row["relax_n_steps"] == 28  # the stored numbers, literally
    assert row["xtb_reliability"] == "ok" and row["xtb_gap_closed_shell"] == row["xtb_frontier_separation"]

    # what the new version adds: read from the record where it tells, empty where it does not
    added = [c for c in new.columns if c not in old.columns]
    assert added == [*relax.RECORDED, *relax.REPORTED, *xtb.ORBITAL_COLUMNS]
    assert row["relax_backend"] == "chgnet" and row["relax_model_checksum"] == CHECKPOINT
    assert pd.isna(row["relax_n_metal_coordination_changed"])  # methane has no metal atom
    assert new[list(xtb.ORBITAL_COLUMNS)].isna().all().all()  # not computed is missing, never zero


def test_the_archived_xtb_result_is_computed_again_only_when_asked(folder):
    """``algorithm_changed: recompute`` is a decision of the user; the default repeats nothing."""
    with pytest.raises(AssertionError, match="computed again"):
        _assemble(folder, WITH_TOOLS, True, reuse={"algorithm_changed": "recompute"})
    # without the tool the same setting still shows the archived result
    shown = _assemble(folder, WITHOUT_TOOLS, False, reuse={"algorithm_changed": "recompute"})
    assert shown.reports["xtb"].reuse["archived"] == 1 and shown.table.iloc[0]["xtb_reliability"] == "ok"
    # the relaxation is not affected by that setting: it is a result of the present version
    assert shown.reports["relax"].reuse["compatible"] == 1
