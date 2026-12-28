"""The advanced example of the repository: it runs, its data say SYNTHETIC, and its parts agree."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mofsift.export import read_bundle

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "advanced_campaign"
needs_sklearn = pytest.mark.skipif(importlib.util.find_spec("sklearn") is None, reason="needs scikit-learn")


@needs_sklearn
def test_the_comparison_spends_the_same_budget_and_is_repeatable(tmp_path):
    def run(name):
        done = subprocess.run(
            [sys.executable, str(FOLDER / "compare_strategies.py"), "--pools", "2", "--out", name],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        return json.loads((tmp_path / name).read_text("utf-8"))

    first = run("a.json")
    assert first == run("b.json") and first["data"] == "SYNTHETIC"
    assert first["calculations_per_strategy_and_pool"] == 32
    for case in ("training_table_follows_the_pool", "training_table_wrong_for_two_metals"):
        assert set(first[case]["mean_hits_found"]) == {"random", "frozen", "retrained"}


@pytest.mark.external
@needs_sklearn
@pytest.mark.skipif(importlib.util.find_spec("pyzeo") is None, reason="needs pyzeo")
def test_the_campaign_runs_from_training_to_a_second_round(tmp_path):
    done = subprocess.run(
        [sys.executable, str(FOLDER / "run_campaign.py"), "demo folder"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    demo = tmp_path / "demo folder"
    text = done.stdout
    assert "wrote 24 SYNTHETIC candidates" in text and "round 1: identical" in text
    assert "round 2: identical" in text and "every recorded file is unchanged" in text
    assert "flagged out of domain" in text and "mofsift submits nothing" in text
    assert not list(demo.rglob("POTCAR")) and list(demo.rglob("POTCAR.spec"))
    report = json.loads((demo / "report.json").read_text("utf-8"))
    assert "SYNTHETIC" in (demo / "archive" / "round_1.csv").read_text("utf-8")  # a failure, with its cost
    assert report  # what is in it is tested with the campaign module
    # the bundle that MOF Discovery Studio reads
    bundle = read_bundle(demo / "export" / "campaign_synthetic")
    assert len(bundle.table) == 24 and {"prediction_ood", "select_reason"} <= set(bundle.table.columns)
    assert bundle.manifest["schema_version"] == "1.0.0"
