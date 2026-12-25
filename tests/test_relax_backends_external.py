"""The chgnet backend behind the common interface, with the real CHGNet model.

Skipped when chgnet is not installed; select with ``pytest -m relax``. Two relaxations of a
methane molecule, about half a minute. The mace backend has no test with a real model: mace-torch
could not be imported with the PyTorch of the development machine (see ``docs/relax.md``).
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from mofsift import describe
from mofsift.config import load_config, parse_config
from mofsift.describe import cache, relax
from mofsift.io.tables import read_table, sha256_file
from mofsift.plan import plan_stages

pytestmark = [
    pytest.mark.external,
    pytest.mark.relax,
    pytest.mark.skipif(importlib.util.find_spec("chgnet") is None, reason="needs chgnet"),
]
STORED = Path(__file__).parent / "data" / "stored_f18e8aa"


@pytest.fixture
def folder(tmp_path):
    shutil.copytree(STORED, tmp_path / "project")
    return tmp_path / "project"


def _run(folder, force=False, **relax_keys):
    cfg = load_config(folder / "config.yaml")
    data = cfg.model_dump(mode="json")
    data["describe"]["relax"].update(relax_keys)
    data["describe"]["xtb"]["enabled"] = False
    cfg = parse_config(data)
    work = folder / "work"
    plans = {p.stage: p for p in plan_stages(cfg, {"pormake": True, "chgnet": True})}
    table = read_table(work / "02_qc.csv")
    result = describe.run(table, cfg, work, plans=plans, only=("relax",), force=force, config_dir=folder)
    record = json.loads(cache.cache_path(work, "relax", str(table.index[0])).read_text("utf-8"))
    return result, record


def test_the_chgnet_backend_gives_what_mofsift_stored_before_the_backends_existed(folder):
    """The stored relaxation is reused as it is; computed again, it comes out the same."""
    stored_file = next((folder / "work" / "describe" / "relax").glob("*.json"))
    stored = json.loads(stored_file.read_text("utf-8"))
    before = sha256_file(stored_file)
    reused, record = _run(folder)
    assert reused.reports["relax"].computed == 0 and reused.reports["relax"].reuse["compatible"] == 1
    assert sha256_file(stored_file) == before and record == stored
    row = reused.table.iloc[0]
    assert row["relax_backend"] == "chgnet" and row["relax_model"] == "CHGNet 0.3.0"
    assert row["relax_model_checksum"] == stored["provenance"]["model"]["checksum"]

    forced, record = _run(folder, force=True)
    assert forced.reports["relax"].reuse["forced"] == 1
    assert record["key"] == stored["key"] and record["settings"] == stored["settings"]
    assert record["provenance"]["algorithm_version"] == stored["provenance"]["algorithm_version"] == 1
    assert record["provenance"]["backend"]["name"] == "chgnet" and record["provenance"]["device"] == "cpu"
    assert record["values"]["relax_model"] == stored["values"]["relax_model"]
    assert record["values"]["relax_converged"] is True
    # the same model on another machine or PyTorch can take a slightly different path
    assert record["values"]["relax_n_steps"] == pytest.approx(stored["values"]["relax_n_steps"], abs=5)
    for column, tolerance in (
        ("relax_fmax_initial", 0.01),
        ("relax_fmax_final", 0.02),
        ("relax_energy_change", 0.001),
        ("relax_volume", 0.001),
        ("relax_density", 1e-5),
        ("relax_volume_change", 0.0),
        ("relax_max_angle_change", 0.0),
    ):
        assert record["values"][column] == pytest.approx(stored["values"][column], abs=tolerance), column
    assert set(record["values"]) == set(relax.COLUMNS)  # nothing new is stored among the values


def test_a_named_version_of_the_chgnet_model_is_a_setting_and_is_recorded(folder):
    installed = {m["version"]: m for m in relax.installed_models() or []}
    if "0.2.0" not in installed:
        pytest.skip("the installed chgnet does not ship the 0.2.0 model")
    result, record = _run(folder, model_version="0.2.0")
    row = result.table.iloc[0]
    assert row["describe_relax_status"] == "ok", row["describe_relax_skip_reason"]
    # other settings than the stored relaxation: a new calculation, not a reuse
    assert result.reports["relax"].reuse["new"] == 1
    assert record["settings"]["model_version"] == "0.2.0" and record["settings"]["model"] == "chgnet"
    assert row["relax_model"] == "CHGNet 0.2.0" and row["relax_backend"] == "chgnet"
    assert record["provenance"]["model"] == installed["0.2.0"]
    assert row["relax_model_checksum"] == installed["0.2.0"]["checksum"] != installed["0.3.0"]["checksum"]
    assert bool(row["relax_converged"]) and row["relax_fmax_final"] < 0.05
    # an unknown version is a failed row with the reason of the package, not a crash
    failed, _ = _run(folder, model_version="9.9.9")
    row = failed.table.iloc[0]
    assert row["describe_relax_status"] == "failed" and "9.9.9" in row["describe_relax_skip_reason"]
    assert row["describe_relax_failure_category"] == "backend_failure"
