"""Prediction and selection in one run: the columns of ``predict`` feed the rules of ``select``.

Synthetic data and a small model (``predict_helpers``). The tests need scikit-learn.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

pytest.importorskip("sklearn")

import mofsift.cli as cli
from mofsift import runner as R
from mofsift.io.tables import read_table, write_table
from mofsift.predict import registry
from mofsift.predict.dataset import build_dataset
from mofsift.predict.models import ModelSpec
from mofsift.predict.train import train
from predict_helpers import SMALL_MODEL, TARGET, synthetic_table


def test_a_batch_is_selected_from_the_predictions_of_the_same_run(tmp_path):
    data = build_dataset(synthetic_table(), TARGET, "eV")
    model = train(data, ModelSpec(**SMALL_MODEL), name="toy", seed=1, calibration_fraction=0.25)
    registry.save_model(model, tmp_path / "models" / "toy")
    config = tmp_path / "run.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "project": "p",
                "generate": {"source": "cifs", "cif_dir": "cifs"},
                "predict": {"enabled": True, "model": "models/toy"},
                "filter": ["density < 1.7"],
                "select": {"enabled": True, "strategy": "lcb", "batch_size": 3},
            }
        ),
        encoding="utf-8",
    )
    run = R.Run.load(config)
    assert R.table_stages(run.cfg) == (
        "generate",
        "qc",
        "describe",
        "score",
        "predict",
        "filter",
        "select",
    )
    table = synthetic_table(12, seed=6, unlabelled=0).drop(columns=[TARGET])
    table.loc["s004", "pld"] = pd.NA  # a row the model cannot predict
    write_table(table, tmp_path / "work" / "04_score.csv")
    for command in ("predict", "filter", "select"):
        res = CliRunner().invoke(cli.app, [command, str(config)])
        assert res.exit_code == 0, res.output

    out = read_table(tmp_path / "work" / "06_select.csv")
    assert len(out) == 12 and out["select_selected"].sum() == 3
    assert not out.loc["s004", "select_selected"] and pd.isna(out.loc["s004", "select_score"])
    eligible = out[out["filter_pass"] & out["prediction"].notna()]
    score = eligible["prediction"] - run.cfg.select.kappa * eligible["prediction_uncertainty"]
    assert set(out.index[out["select_selected"]]) == set(score.sort_values().index[:3])

    res = CliRunner().invoke(cli.app, ["export", str(config)])
    assert res.exit_code == 0, res.output
    manifest = json.loads((tmp_path / "export" / "p" / "manifest.json").read_text(encoding="utf-8"))
    names = [s["stage"] for s in manifest["stages"]]
    assert names.index("predict") < names.index("filter") < names.index("select")
