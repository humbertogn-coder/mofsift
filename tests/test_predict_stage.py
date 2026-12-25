"""The optional ``predict`` stage in a run: tables, filters, export, plan and command line.

The stand-in data are synthetic (``predict_helpers``); the models are small ensembles trained on
them. The tests need scikit-learn (extra ``ml``).
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

pytest.importorskip("sklearn")

import mofsift.cli as cli
from conftest import MOLECULE_QC
from mofsift import runner as R
from mofsift.config import ConfigError, parse_config
from mofsift.io.tables import STAGE_FILES, read_table, sha256_file, write_table
from mofsift.plan import plan_stages
from mofsift.predict import registry
from mofsift.predict.columns import COLUMNS
from mofsift.predict.dataset import build_dataset
from mofsift.predict.models import ModelSpec
from mofsift.predict.train import train
from predict_helpers import SMALL_MODEL, TARGET, synthetic_table

cli_runner = CliRunner()
ALL = {"pormake": True, "scikit-learn": True, "pyarrow": True}


@pytest.fixture(scope="module")
def trained():
    data = build_dataset(synthetic_table(), TARGET, "eV")
    return train(data, ModelSpec(**SMALL_MODEL), name="toy", seed=1, calibration_fraction=0.25)


@pytest.fixture(autouse=True)
def _without_geometry_and_xtb_tools(monkeypatch):
    """These runs must not depend on whether pyzeo and tblite happen to be installed."""
    real = cli.default_tools

    def tools(cfg=None):
        found = real(cfg)
        for tool in found:
            if tool.name in ("pyzeo", "tblite", "zeo++ (network)"):
                tool.check = lambda: (False, "not installed")
        return found

    monkeypatch.setattr(cli, "default_tools", tools)


def _config(tmp_path, **sections):
    data = {"project": "p", "generate": {"source": "cifs", "cif_dir": "cifs"}, "qc": MOLECULE_QC, **sections}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture
def project(tmp_path, trained):
    """A config with the stage on, a model folder next to it and a hand-made score table.

    The score table stands in for the output of the stages before: it has the columns the model
    reads, with synthetic values, and one row without a pore diameter.
    """
    registry.save_model(trained, tmp_path / "models" / "toy")
    config = _config(tmp_path, predict={"enabled": True, "model": "models/toy"})
    table = synthetic_table(12, seed=6, unlabelled=0).drop(columns=[TARGET])
    table.loc["s004", "pld"] = pd.NA
    write_table(table, tmp_path / "work" / "04_score.csv")
    return config


# ------------------------------------------------------------- off by default
def test_the_stage_is_off_by_default_and_then_nothing_changes(tmp_path, cif_dir):
    config = _config(tmp_path)
    run = R.Run.load(config)
    assert run.cfg.predict.enabled is False and run.cfg.predict.model is None
    assert R.table_stages(run.cfg) == R.TABLE_STAGES == ("generate", "qc", "describe", "score", "filter")
    assert "predict" not in [p.stage for p in plan_stages(run.cfg, ALL)]
    assert STAGE_FILES["predict"] == "04a_predict.csv"
    res = cli_runner.invoke(cli.app, ["run", str(config), "-q"])
    assert res.exit_code == 0 and "predict" not in res.output
    assert not (tmp_path / "work" / "04a_predict.csv").exists()
    filtered = read_table(tmp_path / "work" / "05_filter.csv")
    assert not [c for c in filtered.columns if c in COLUMNS]
    manifest = json.loads((tmp_path / "export" / "p" / "manifest.json").read_text(encoding="utf-8"))
    assert [s["stage"] for s in manifest["stages"]] == ["generate", "qc", "describe", "score", "filter"]
    off = cli_runner.invoke(cli.app, ["predict", str(config)])
    assert off.exit_code == 1 and "predict cannot run: predict is disabled in the config" in off.output


def test_the_config_section(minimal_dict):
    cfg = parse_config(minimal_dict)
    assert cfg.predict.model_dump(mode="json") == {
        "enabled": False,
        "model": None,
        "on_missing_feature": "skip",
        "interval_level": 0.9,
        "applicability": "auto",
        "on_version_mismatch": "error",
    }
    with pytest.raises(ConfigError, match=r"predict\.model \(the model folder\) is not set"):
        parse_config({**minimal_dict, "predict": {"enabled": True}})
    with pytest.raises(ConfigError, match="modle"):
        parse_config({**minimal_dict, "predict": {"modle": "m"}})
    with pytest.raises(ConfigError, match="interval_level"):
        parse_config({**minimal_dict, "predict": {"interval_level": 1.0}})
    with pytest.raises(ConfigError, match="on_missing_feature"):
        parse_config({**minimal_dict, "predict": {"on_missing_feature": "zero"}})
    assert parse_config({**minimal_dict, "predict": {"interval_level": None}}).predict.interval_level is None


# -------------------------------------------------------------------- plan
def test_the_plan_lists_the_stage_between_score_and_filter_when_it_is_on(minimal_dict):
    data = {**minimal_dict, "predict": {"enabled": True, "model": "models/toy"}, "filter": ["prediction < 1"]}
    plans = {p.stage: p for p in plan_stages(parse_config(data), ALL)}
    assert list(plans)[-4:] == ["score", "predict", "filter", "export"]
    assert plans["predict"].action == "run" and plans["predict"].reason == "model: models/toy"
    assert plans["filter"].action == "run"
    missing = {p.stage: p for p in plan_stages(parse_config(data), {**ALL, "scikit-learn": False})}
    assert missing["predict"].action == "error"
    assert missing["predict"].reason == "scikit-learn is not installed (pip install 'mofsift[ml]')"


def test_a_filter_on_a_prediction_column_needs_the_stage(minimal_dict):
    data = {**minimal_dict, "filter": ["prediction < 1 and prediction_ood == False"]}
    plan = {p.stage: p for p in plan_stages(parse_config(data), ALL)}["filter"]
    assert plan.action == "error"
    assert plan.reason == (
        "the column prediction, prediction_ood is written by the predict stage, which is off "
        "(predict.enabled: false)"
    )


# ------------------------------------------------------------------- stage
def test_the_stage_adds_its_columns_and_a_status_for_every_row(project):
    res = cli_runner.invoke(cli.app, ["predict", str(project)])
    assert res.exit_code == 0, res.output
    assert "predict: 12 row(s): 11 predicted, 1 not" in res.output
    assert f"{TARGET} in eV, mofal_c@1, trained on 82 row(s)" in res.output
    assert "applicability (mofal_range):" in res.output and "a flag, not a rejection" in res.output
    assert "interval: split_absolute at nominal level 0.9; the level holds only for rows" in res.output
    work = project.parent / "work"
    before, after = read_table(work / "04_score.csv"), read_table(work / "04a_predict.csv")
    assert list(after.columns) == [*before.columns, *COLUMNS] and list(after.index) == list(before.index)
    assert after[list(before.columns)].equals(before)  # only columns are added
    assert after["predict_status"].value_counts().to_dict() == {"ok": 11, "skipped": 1}
    assert after.loc["s004", "predict_skip_reason"] == "missing input pld (column pld)"
    assert pd.isna(after.loc["s004", "prediction"]) and after["prediction"].notna().sum() == 11
    assert str(after["prediction"].dtype) == "Float64" and str(after["prediction_ood"].dtype) == "boolean"

    meta = json.loads((work / "04a_predict.meta.json").read_text(encoding="utf-8"))
    card = registry.read_card(project.parent / "models" / "toy")
    assert meta["stage"] == "predict" and meta["status_counts"] == {"ok": 11, "skipped": 1, "failed": 0}
    assert meta["details"]["input_sha256"] == sha256_file(work / "04_score.csv")
    model = meta["details"]["model"]
    assert model["estimator_sha256"] == card["estimator"]["sha256"] and model["name"] == "toy"
    assert model["training_data_sha256"] == card["training_data"]["content_sha256"]
    assert model["applied_with"]["scikit-learn"] == model["libraries"]["scikit-learn"]
    assert meta["tools"]["scikit-learn"]
    log = (work / "run.log").read_text(encoding="utf-8")
    assert "predict: 12 rows, 11 ok, 1 skipped, 0 failed; model toy@" in log

    # a second call gives the same table, byte for byte
    first = (work / "04a_predict.csv").read_bytes()
    assert cli_runner.invoke(cli.app, ["predict", str(project)]).exit_code == 0
    assert (work / "04a_predict.csv").read_bytes() == first


def test_the_filters_read_the_predict_table_when_the_stage_is_on(project):
    data = yaml.safe_load(project.read_text(encoding="utf-8"))
    data["filter"] = ["prediction < 2.5", "prediction_ood == False"]
    project.write_text(yaml.safe_dump(data), encoding="utf-8")
    early = cli_runner.invoke(cli.app, ["filter", str(project)])
    assert early.exit_code == 1 and "04a_predict.csv does not exist; run 'mofsift predict" in early.output
    assert cli_runner.invoke(cli.app, ["predict", str(project)]).exit_code == 0
    res = cli_runner.invoke(cli.app, ["filter", str(project)])
    assert res.exit_code == 0, res.output
    assert "1 undecided because a value is missing" in res.output  # the row that was not predicted
    work = project.parent / "work"
    filtered = read_table(work / "05_filter.csv")
    predicted = read_table(work / "04a_predict.csv")
    expected = (predicted["prediction"] < 2.5).fillna(False) & (~predicted["prediction_ood"]).fillna(False)
    assert filtered["filter_pass"].tolist() == expected.tolist() and 0 < expected.sum() < 12
    assert "prediction < 2.5 [missing: prediction]" in filtered.loc["s004", "filter_rejected_by"]
    meta = json.loads((work / "05_filter.meta.json").read_text(encoding="utf-8"))
    assert meta["details"]["input_sha256"] == sha256_file(work / "04a_predict.csv")


def test_the_bundle_names_the_model_and_its_checksum_and_holds_no_model_file(project):
    for command in ("predict", "filter", "export"):
        res = cli_runner.invoke(cli.app, [command, str(project)])
        assert res.exit_code == 0, res.output
    bundle = project.parent / "export" / "p"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    stages = {s["stage"]: s for s in manifest["stages"]}
    assert list(stages)[-2:] == ["predict", "filter"]
    card = registry.read_card(project.parent / "models" / "toy")
    assert stages["predict"]["details"]["model"]["estimator_sha256"] == card["estimator"]["sha256"]
    assert stages["predict"]["details"]["model"]["label"] == f"toy@{card['estimator']['sha256'][:12]}"
    assert manifest["config"]["predict"]["model"] == "models/toy"
    columns = {c["name"]: c for c in manifest["columns"]}
    assert columns["prediction_sigma_tree"]["group"] == "predict"
    assert "not a calibrated uncertainty" in columns["prediction_sigma_tree"]["description"]
    files = [p.name for p in bundle.rglob("*") if p.is_file()]
    assert not [name for name in files if name.endswith((".joblib", ".pkl", ".pickle"))]
    assert cli_runner.invoke(cli.app, ["validate", str(bundle)]).exit_code == 0
    # a model file put into a bundle is still rejected
    (bundle / "model.joblib").write_bytes(b"x")
    refused = cli_runner.invoke(cli.app, ["validate", str(bundle)])
    assert refused.exit_code == 1 and "model.joblib: restricted or unsafe file type" in refused.output


def test_an_export_warns_when_the_model_was_replaced_after_the_prediction(project, trained):
    for command in ("predict", "filter"):
        assert cli_runner.invoke(cli.app, [command, str(project)]).exit_code == 0
    data = build_dataset(synthetic_table(60, seed=8), TARGET, "eV")
    registry.save_model(train(data, "mean", name="toy"), project.parent / "models" / "toy", overwrite=True)
    res = cli_runner.invoke(cli.app, ["export", str(project)])
    assert res.exit_code == 0
    assert "04a_predict.csv was made with another model than the one predict.model names now" in res.output


def test_a_model_that_cannot_be_used_stops_the_stage_with_a_message(project):
    folder = project.parent / "models" / "toy"
    with open(folder / "model.joblib", "ab") as fh:
        fh.write(b"\0")
    res = cli_runner.invoke(cli.app, ["predict", str(project)])
    assert res.exit_code == 1 and "predict cannot run:" in res.output
    assert "does not match the model card" in res.output and "Traceback" not in res.output
    assert not (project.parent / "work" / "04a_predict.csv").exists()

    (folder / "model_card.json").unlink()
    res = cli_runner.invoke(cli.app, ["predict", str(project)])
    assert res.exit_code == 1 and "no model_card.json" in res.output

    data = yaml.safe_load(project.read_text(encoding="utf-8"))
    data["predict"] = {"enabled": True}
    project.write_text(yaml.safe_dump(data), encoding="utf-8")
    res = cli_runner.invoke(cli.app, ["predict", str(project)])
    assert res.exit_code == 2 and "predict.model (the model folder) is not set" in res.output


def test_the_stage_without_scikit_learn_is_a_message_not_a_traceback(project, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "sklearn", None)  # makes 'import sklearn' fail
    res = cli_runner.invoke(cli.app, ["predict", str(project)])
    assert res.exit_code == 1 and "predict cannot run: scikit-learn is not installed" in res.output
    assert "pip install 'mofsift[ml]'" in res.output and "Traceback" not in res.output
    assert not (project.parent / "work" / "04a_predict.csv").exists()


def test_a_table_that_already_has_predictions_is_not_predicted_again(project):
    work = project.parent / "work"
    assert cli_runner.invoke(cli.app, ["predict", str(project)]).exit_code == 0
    (work / "04_score.csv").write_bytes((work / "04a_predict.csv").read_bytes())
    res = cli_runner.invoke(cli.app, ["predict", str(project)])
    assert res.exit_code == 1 and "already has columns written by the predict stage" in res.output


# --------------------------------------------------------------- whole run
def test_run_carries_out_the_stage_in_place(tmp_path, cif_dir, trained):
    """From CIF files to a bundle. The stand-in structures are molecules without pore descriptors,
    so the rows are predicted only because the config asks for imputation, and say so."""
    registry.save_model(trained, tmp_path / "models" / "toy")
    config = _config(
        tmp_path,
        predict={"enabled": True, "model": "models/toy", "on_missing_feature": "impute"},
        filter=["prediction != None"],
    )
    doctor = cli_runner.invoke(cli.app, ["doctor", str(config), "--json"])
    stages = [s["stage"] for s in json.loads(doctor.stdout)["config"]["stages"]]
    assert stages[-4:] == ["score", "predict", "filter", "export"]
    res = cli_runner.invoke(cli.app, ["run", str(config), "-q"])
    assert res.exit_code == 0, res.output
    lines = res.output.splitlines()
    order = [
        next(i for i, line in enumerate(lines) if line.startswith(f"{s}:"))
        for s in ("score", "predict", "filter")
    ]
    assert order == sorted(order)
    assert "predict: 3 row(s): 3 predicted, 0 not" in res.output
    assert "3 row(s) predicted from imputed features" in res.output
    table = read_table(tmp_path / "work" / "05_filter.csv")
    assert (table["prediction_reliability"] == "imputed_inputs").all() and table["filter_pass"].all()
    assert table["prediction_imputed_features"].str.contains("PLD_A").all()
    bundle = tmp_path / "export" / "p"
    assert cli_runner.invoke(cli.app, ["validate", str(bundle)]).exit_code == 0
    exported = pd.read_csv(bundle / "candidates.csv")
    assert "prediction" in exported.columns and len(exported) == 3

    # without imputation the rows are skipped, with the reason, and the run still completes
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["predict"]["on_missing_feature"] = "skip"
    data["filter"] = []
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    res = cli_runner.invoke(cli.app, ["run", str(config), "-q"])
    assert res.exit_code == 0 and "predict: 3 row(s): 0 predicted, 3 not" in res.output
    table = read_table(tmp_path / "work" / "04a_predict.csv")
    assert (table["predict_status"] == "skipped").all() and table["prediction"].isna().all()
    assert table["predict_skip_reason"].str.contains(r"missing input pld \(column pld\)").all()


def test_run_stops_before_the_long_stages_when_scikit_learn_is_missing(project, monkeypatch):
    real = cli.default_tools

    def tools(cfg=None):
        found = real(cfg)
        for tool in found:
            if tool.name == "scikit-learn":
                tool.check = lambda: (False, "not installed")
        return found

    monkeypatch.setattr(cli, "default_tools", tools)
    res = cli_runner.invoke(cli.app, ["run", str(project)])
    assert res.exit_code == 1
    assert "predict cannot run: scikit-learn is not installed (pip install 'mofsift[ml]')" in res.output
    assert not (project.parent / "work" / "01_generate.csv").exists()
