"""The commands ``train``, ``predict`` (direct form) and ``evaluate``, and the evaluation reports.

All data are synthetic (``predict_helpers``). Most tests need scikit-learn (extra ``ml``); the
ones at the top check what happens without it and run everywhere.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

import mofsift.cli as cli
from mofsift.io.tables import read_table, write_table
from predict_helpers import SMALL_MODEL, TARGET, synthetic_table

runner = CliRunner()
needs_sklearn = pytest.mark.skipif(
    __import__("importlib").util.find_spec("sklearn") is None, reason="needs scikit-learn (extra ml)"
)


@pytest.fixture
def folder(tmp_path):
    """A labelled table (200 rows, 20 of them without a label) and a table of new rows."""
    write_table(synthetic_table(200, seed=0, unlabelled=20), tmp_path / "labelled.csv")
    write_table(synthetic_table(40, seed=5, unlabelled=0), tmp_path / "new.csv")
    return tmp_path


def _spec(folder, **changes):
    data = {
        "table": "labelled.csv",
        "target": {"column": TARGET, "unit": "eV"},
        "model": dict(SMALL_MODEL),
        "name": "demo",
        "group_columns": ["metal", "topology"],
        "calibration": {"fraction": 0.2},
        "seed": 1,
        "output": "models/demo",
        **changes,
    }
    path = folder / "spec.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _train(folder, **changes):
    res = runner.invoke(cli.app, ["train", str(_spec(folder, **changes))])
    assert res.exit_code == 0, res.output
    return folder / "models" / "demo"


# --------------------------------------------------- without scikit-learn
def test_mofsift_and_its_commands_load_without_scikit_learn():
    code = (
        "import sys, mofsift, mofsift.cli, mofsift.runner, mofsift.predict, mofsift.predict.stage\n"
        "import mofsift.predict.commands\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('sklearn', 'joblib')))"
    )
    done = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert done.stdout.strip() == "[]"


def test_a_missing_scikit_learn_is_a_message_not_a_traceback(folder, monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)  # makes 'import sklearn' fail
    res = runner.invoke(cli.app, ["train", str(_spec(folder))])
    assert res.exit_code == 1
    assert "train cannot run: scikit-learn is not installed" in res.output
    assert "pip install 'mofsift[ml]'" in res.output and "Traceback" not in res.output
    assert not (folder / "models").exists()
    res = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--table",
            str(folder / "labelled.csv"),
            "--target",
            TARGET,
            "--unit",
            "eV",
            "--preset",
            "ridge",
            "--out",
            str(folder / "report.json"),
        ],
    )
    assert res.exit_code == 1 and "evaluate cannot run: scikit-learn is not installed" in res.output


def test_the_help_says_that_a_model_file_runs_code():
    for command in ("train", "predict", "evaluate"):
        res = runner.invoke(cli.app, [command, "--help"], terminal_width=200)
        assert res.exit_code == 0
        text = " ".join(res.output.split())
        assert "joblib (pickle) file" in text and "trust" in text, command
    text = " ".join(runner.invoke(cli.app, ["train", "--help"], terminal_width=200).output.split())
    assert "Nothing is downloaded" in text and "unlabelled, not negatives" in text


# ---------------------------------------------------------------------- train
@needs_sklearn
def test_train_from_a_spec_file(folder):
    res = runner.invoke(cli.app, ["train", str(_spec(folder))])
    assert res.exit_code == 0, res.output
    assert "train: model demo@" in res.output and f"for {TARGET} in eV" in res.output
    assert "table: 200 row(s): 180 labelled, 20 not, 0 with a missing feature" in res.output
    assert "used: 144 for training, 36 for calibration" in res.output
    assert "20 row(s) without a label were not used (unlabelled, not negatives)" in res.output
    assert "calibration: split_absolute on 36 row(s) kept apart from training" in res.output
    assert "error on the calibration rows (n = 36): MAE " in res.output
    assert "loading it runs code" in res.output
    model = folder / "models" / "demo"
    card = json.loads((model / "model_card.json").read_text(encoding="utf-8"))
    assert card["name"] == "demo" and card["training_data"]["source"] == "labelled.csv"
    assert card["training_data"]["group_columns"] == ["metal", "topology"]
    assert str(folder) not in json.dumps(card)  # no path of this machine in the card

    again = runner.invoke(cli.app, ["train", str(folder / "spec.yaml")])
    assert again.exit_code == 1 and "already holds a model; use --force" in again.output
    forced = runner.invoke(cli.app, ["train", str(folder / "spec.yaml"), "--force", "--seed", "2"])
    assert forced.exit_code == 0
    replaced = json.loads((model / "model_card.json").read_text(encoding="utf-8"))
    assert replaced["seed"] == 2 and replaced["estimator"]["sha256"] != card["estimator"]["sha256"]


@needs_sklearn
def test_train_from_options_alone(folder):
    args = ["train", "--table", str(folder / "labelled.csv"), "--target", TARGET, "--unit", "eV"]
    args += ["--model", "ridge", "--out", str(folder / "m"), "--group-column", "metal"]
    res = runner.invoke(cli.app, args)
    assert res.exit_code == 0, res.output
    assert "no calibration set: the model gives no interval" in res.output
    card = json.loads((folder / "m" / "model_card.json").read_text(encoding="utf-8"))
    assert card["model"]["preset"] == "ridge" and card["name"] == "ridge" and card["calibration"] is None
    assert card["training_data"]["group_columns"] == ["metal"]


def test_what_train_refuses_before_it_reads_any_data(folder):
    none = runner.invoke(cli.app, ["train"])
    assert none.exit_code == 2 and "give --table, --target and --unit, --out or a spec file" in none.output
    typo = runner.invoke(cli.app, ["train", str(_spec(folder, calibraton={"fraction": 0.2}))])
    assert typo.exit_code == 2 and "calibraton: Extra inputs are not permitted" in typo.output
    nested = runner.invoke(cli.app, ["train", str(_spec(folder, model={"kind": "extra_trees", "trees": 3}))])
    assert nested.exit_code == 2 and "trees" in nested.output
    absent = runner.invoke(cli.app, ["train", str(folder / "nothing.yaml")])
    assert absent.exit_code == 2 and "training spec not found" in absent.output
    preset = runner.invoke(cli.app, ["train", str(_spec(folder, model="forest"))])
    assert (
        preset.exit_code == 2
        and "unknown model preset 'forest'; known: mean, mofal_extra_trees, ridge" in (preset.output)
    )
    rule = runner.invoke(cli.app, ["train", str(_spec(folder, applicability=["hull"]))])
    assert rule.exit_code == 2 and "unknown applicability rule hull" in rule.output
    table = runner.invoke(cli.app, ["train", str(_spec(folder, table="other.csv"))])
    assert table.exit_code == 2 and "other.csv: table not found" in table.output
    target = runner.invoke(cli.app, ["train", str(_spec(folder, target={"column": "gap", "unit": "eV"}))])
    assert target.exit_code == 2 and "no target column 'gap'" in target.output
    unit = runner.invoke(cli.app, ["train", str(_spec(folder, target={"column": TARGET}))])
    assert unit.exit_code == 2 and "target.unit: Field required" in unit.output
    features = runner.invoke(cli.app, ["train", str(_spec(folder, feature_set="soap"))])
    assert features.exit_code == 2 and "unknown feature set 'soap'" in features.output
    assert not (folder / "models").exists()


# -------------------------------------------------------------------- predict
@needs_sklearn
def test_predict_any_table_with_a_model_folder(folder):
    model = _train(folder)
    out = folder / "predicted.csv"
    args = ["predict", "--table", str(folder / "new.csv"), "--model", str(model), "--out", str(out)]
    res = runner.invoke(cli.app, args)
    assert res.exit_code == 0, res.output
    assert "predict: 40 row(s): 40 predicted, 0 not" in res.output and "model demo@" in res.output
    table = read_table(out)
    assert len(table) == 40 and table["prediction"].notna().all() and TARGET in table.columns
    assert (table["prediction_unit"] == "eV").all() and table["prediction_lower"].notna().all()
    again = runner.invoke(cli.app, args)
    assert again.exit_code == 1 and "already exists; use --force" in again.output
    twice = runner.invoke(
        cli.app, ["predict", "--table", str(out), "--model", str(model), "--out", str(folder / "x.csv")]
    )
    assert twice.exit_code == 2 and "already has prediction columns" in twice.output


@needs_sklearn
def test_predict_reads_tables_with_other_column_names(folder):
    model = _train(folder)
    catalogue = synthetic_table(10, seed=3, unlabelled=0).rename(
        columns={"pld": "PLD_A", "lcd": "LCD_A", "volume": "vol_A3"}
    )
    catalogue.index.name = "name"
    catalogue.to_csv(folder / "catalogue.csv")
    args = ["predict", "--table", str(folder / "catalogue.csv"), "--model", str(model)]
    args += ["--out", str(folder / "out.csv"), "--id-column", "name", "--input-map", "mofal"]
    res = runner.invoke(cli.app, [*args, "--interval-level", "0.5", "--applicability", "none"])
    assert res.exit_code == 0, res.output
    assert "applicability: not assessed" in res.output and "nominal level 0.5" in res.output
    wrong = runner.invoke(cli.app, [*args[:-2], "--force"])  # the default map does not fit these columns
    assert wrong.exit_code == 0 and "predict: 10 row(s): 0 predicted, 10 not" in wrong.output
    assert read_table(folder / "out.csv")["predict_skip_reason"].str.contains("missing input pld").all()


def test_predict_takes_a_config_or_a_table_with_a_model_and_an_output(folder):
    for args in (["predict"], ["predict", "--table", "t.csv"], ["predict", "c.yaml", "--table", "t.csv"]):
        res = runner.invoke(cli.app, args)
        assert res.exit_code == 2
        assert "predict takes either CONFIG, or --table, --model and --out together" in res.output
    args = ["predict", "--table", str(folder / "new.csv"), "--out", str(folder / "o.csv")]
    missing = runner.invoke(cli.app, [*args, "--model", str(folder / "nowhere")])
    assert missing.exit_code == 1 and "predict cannot run:" in missing.output
    assert "model folder not found" in missing.output
    option = runner.invoke(cli.app, [*args, "--model", "m", "--on-missing-feature", "zero"])
    assert option.exit_code == 2 and "--on-missing-feature must be one of skip, fail, impute" in option.output
    table = runner.invoke(cli.app, ["predict", "--table", "no.csv", "--model", "m", "--out", "o.csv"])
    assert table.exit_code == 2 and "no.csv: table not found" in table.output


# ------------------------------------------------------------------- evaluate
def _evaluate(folder, *extra, table="new.csv", out="report.json"):
    args = ["evaluate", "--table", str(folder / table), "--target", TARGET, "--unit", "eV"]
    return runner.invoke(cli.app, [*args, "--out", str(folder / out), *extra])


@needs_sklearn
def test_evaluate_a_model_on_a_labelled_table(folder):
    model = _train(folder)
    res = _evaluate(folder, "--model", str(model), "--group-column", "metal", "--threshold", "2.0")
    assert res.exit_code == 0, res.output
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert report["kind"] == "mofsift-evaluation" and report["mode"] == "model"
    assert report["target"] == {"name": TARGET, "unit": "eV"} and report["data"]["n_labelled"] == 40
    assert report["model"]["label"].startswith("demo@") and report["min_rows"] == 10
    overall = report["overall"]
    assert (
        overall["n"] == 40 and overall["mae"]["ci_low"] < overall["mae"]["value"] < overall["mae"]["ci_high"]
    )
    assert overall["mae"]["value"] < 0.6 and overall["ci"]["n_resamples"] == 2000
    # the trivial baseline is the mean of the training targets, from the model card
    card = json.loads((model / "model_card.json").read_text(encoding="utf-8"))
    baseline = report["baselines"]["models"]["training_mean"]
    assert baseline["n"] == 40 and baseline["pearson"]["value"] is None  # a constant has no correlation
    assert baseline["signed_error"]["value"] == pytest.approx(
        card["training_data"]["target_summary"]["mean"] - read_table(folder / "new.csv")[TARGET].mean(),
        abs=1e-4,
    )
    assert report["baselines"]["absolute_error_difference"]["model_minus_training_mean"][
        "interval_excludes_zero"
    ]
    # ten rows per metal on average: some groups are below the minimum and are refused, with their size
    groups = report["by_group"]["metal"]
    assert sum(g["n"] for g in groups.values()) == 40
    assert any("refused" in g for g in groups.values()) and any("mae" in g for g in groups.values())
    threshold = report["thresholds"][0]
    assert threshold["threshold"] == 2.0 and threshold["n_positive"] + threshold["n_negative"] == 40
    assert report["coverage"]["n"] == 40 and report["coverage"]["nominal_level"] == 0.9
    assert report["coverage"]["ci_low"] <= report["coverage"]["value"] <= report["coverage"]["ci_high"]
    assert report["spread"]["sigma_tree"]["n"] == 40 and "Not a calibration" in report["spread"]["note"]
    domain = report["applicability"]
    assert domain["inside"]["n"] + domain["outside"]["n"] == 40 and domain["n_not_assessed"] == 0
    assert "no others" in report["statement"]
    summary = (folder / "report.txt").read_text(encoding="utf-8")
    assert "Overall      n = 40: MAE " in summary and "Statistics are not computed below 10 rows." in summary
    assert "not computed (n = " in summary and summary.rstrip().endswith("hypothetical frameworks).")
    assert "Interval coverage at nominal level 0.9: " in summary and summary in res.output + "\n"
    # same input, same bytes
    first = (folder / "report.json").read_bytes()
    assert (
        _evaluate(folder, "--model", str(model), "--group-column", "metal", "--threshold", "2.0").exit_code
        == 0
    )
    assert (folder / "report.json").read_bytes() == first


@needs_sklearn
def test_evaluating_on_the_training_table_is_called_in_sample(folder):
    model = _train(folder)
    res = _evaluate(folder, "--model", str(model), "--group-column", "metal", "--group-column", "topology")
    assert res.exit_code == 0 and "whether single rows of this table were part of the training" in res.output
    same = _evaluate(
        folder,
        "--model",
        str(model),
        "--group-column",
        "metal",
        "--group-column",
        "topology",
        table="labelled.csv",
    )
    assert same.exit_code == 0
    assert (
        "the evaluation table is the table the model was trained on: these errors are in-sample"
        in same.output
    )
    wrong_unit = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--table",
            str(folder / "new.csv"),
            "--target",
            TARGET,
            "--unit",
            "meV",
            "--model",
            str(model),
            "--out",
            str(folder / "r.json"),
        ],
    )
    assert (
        wrong_unit.exit_code == 2
        and "the model predicts in eV; the labels are given in meV" in wrong_unit.output
    )


@needs_sklearn
def test_evaluate_a_preset_on_splits(folder):
    res = _evaluate(
        folder, "--preset", "ridge", "--folds", "4", "--group-column", "metal", table="labelled.csv"
    )
    assert res.exit_code == 0, res.output
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "cross_validation" and report["split"]["kind"] == "random"
    assert [f["n_test"] for f in report["split"]["folds"]] == [45] * 4 and report["overall"]["n"] == 180
    assert report["data"]["n_unlabelled"] == 20  # counted, never evaluated
    assert list(report["baselines"]["models"]) == ["model", "mean_of_training_rows"]
    assert report["coverage"] is None and report["spread"] is None  # ridge: no spread; no calibration asked

    logo = _evaluate(
        folder, "--preset", "ridge", "--split", "logo:metal", "--group-column", "metal", table="labelled.csv"
    )
    assert logo.exit_code == 0, logo.output
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert [f["held_out"] for f in report["split"]["folds"]] == ["Co", "Cu", "Fe", "Zn"]
    assert sum(f["n_test"] for f in report["split"]["folds"]) == 180
    # zinc has another label level in the synthetic data: leaving it out shows in its group, and only there
    by_metal = report["by_group"]["metal"]
    assert by_metal["Zn"]["mae"]["value"] > 1.5 > by_metal["Cu"]["mae"]["value"]

    unknown = _evaluate(folder, "--preset", "ridge", "--split", "logo:linker", table="labelled.csv")
    assert unknown.exit_code == 2 and "'linker' is not one of the group columns" in unknown.output
    kind = _evaluate(folder, "--preset", "ridge", "--split", "stratified", table="labelled.csv")
    assert kind.exit_code == 2 and "use random, group:<column> or logo:<column>" in kind.output
    many = _evaluate(folder, "--preset", "ridge", "--folds", "500", table="labelled.csv")
    assert many.exit_code == 2 and "cannot make 500 folds" in many.output


@needs_sklearn
def test_coverage_is_measured_on_held_out_rows_and_drops_under_shift():
    """Synthetic data in which zinc has another label level than the other metals.

    Random folds: test rows are exchangeable with the calibration rows and the intervals cover
    about 90 %. Leaving one metal out: they are not, and the coverage is far below the nominal
    level. The report states both with their counts; it does not hide the second.
    """
    from mofsift.predict.dataset import build_dataset
    from mofsift.predict.evaluation import cross_validate
    from mofsift.predict.models import ModelSpec

    data = build_dataset(synthetic_table(400, seed=2, unlabelled=0), TARGET, "eV", group_columns=["metal"])
    spec = ModelSpec(n_members=2, n_estimators=10)
    options = {
        "calibration_fraction": 0.25,
        "interval_level": 0.9,
        "n_resamples": 200,
        "baselines": ("mean",),
    }
    exchangeable = cross_validate(data, spec, split="random", folds=4, **options)
    found = exchangeable["coverage"]
    assert found["n"] == 400 and 0.84 <= found["value"] <= 0.96 and found["nominal_level"] == 0.9
    assert exchangeable["split"]["calibration_method"] == "split_absolute"
    assert all(
        f["n_calibration"] > 0 and f["n_train"] + f["n_calibration"] + f["n_test"] == 400
        for f in exchangeable["split"]["folds"]
    )
    assert exchangeable["spread"]["sigma_tree"]["n"] == 400

    shifted = cross_validate(data, spec, split="logo:metal", **options)
    assert shifted["coverage"]["n"] == 400 and shifted["coverage"]["ci_high"] < 0.9
    normalised = cross_validate(
        data, spec, split="random", folds=4, calibration_method="split_normalised", **options
    )
    assert normalised["coverage"]["n"] == 400 and 0.84 <= normalised["coverage"]["value"] <= 0.96


@needs_sklearn
def test_folds_keep_rows_of_one_structure_together():
    from mofsift.predict.dataset import build_dataset
    from mofsift.predict.evaluation import make_splits

    table = synthetic_table(60, seed=1, unlabelled=0).assign(geometry_hash=[f"h{i // 3}" for i in range(60)])
    table["family"] = [f"f{i // 12}" for i in range(60)]  # five families of four structures each
    data = build_dataset(table, TARGET, "eV", group_columns=["metal", "family"])
    assert data.structure_columns == ("geometry_hash",)
    rows = np.flatnonzero(data.usable)
    for kind in ("random", "group:family"):
        for part in make_splits(data, rows, kind, folds=3, seed=0):
            assert not {i // 3 for i in part.train} & {i // 3 for i in part.test}, kind
    # the triples mix metals: a training row that shares a structure with a tested row is dropped
    parts = make_splits(data, rows, "logo:metal")
    assert sum(p.n_dropped_from_training for p in parts) > 0
    for part in parts:
        assert not {i // 3 for i in part.train} & {i // 3 for i in part.test}


@needs_sklearn
def test_evaluate_predictions_that_already_exist(folder):
    model = _train(folder)
    predicted = folder / "predicted.csv"
    args = ["predict", "--table", str(folder / "new.csv"), "--model", str(model), "--out", str(predicted)]
    assert runner.invoke(cli.app, args).exit_code == 0
    with_model = _evaluate(folder, "--model", str(model), out="a.json")
    archived = _evaluate(folder, "--predictions", str(predicted), out="b.json")
    assert with_model.exit_code == 0 and archived.exit_code == 0, archived.output
    a = json.loads((folder / "a.json").read_text(encoding="utf-8"))
    b = json.loads((folder / "b.json").read_text(encoding="utf-8"))
    assert b["mode"] == "predictions" and b["data"]["n_labelled_with_prediction"] == 40
    # the table holds six decimals, the model more: the same statistics to that precision
    assert b["overall"]["mae"]["value"] == pytest.approx(a["overall"]["mae"]["value"], abs=1e-4)
    assert (
        b["coverage"]["k"] == a["coverage"]["k"]
        and b["applicability"]["outside"]["n"] == a["applicability"]["outside"]["n"]
    )
    assert list(b["baselines"]["models"]) == ["model", "mean_of_these_labels"]
    assert any("not a predictor that existed beforehand" in note for note in b["notes"])


def test_evaluate_archived_predictions_without_any_model(folder):
    """A table of predictions is enough; this mode needs no scikit-learn."""
    labels = read_table(folder / "new.csv")
    rng = np.random.default_rng(0)
    predictions = pd.DataFrame(
        {"mu": labels[TARGET].astype(float) + rng.normal(scale=0.1, size=40), "spread": 0.1},
        index=labels.index,
    ).iloc[:30]
    write_table(predictions, folder / "archived.csv")
    res = _evaluate(folder, "--predictions", str(folder / "archived.csv"), "--prediction-column", "mu")
    assert res.exit_code == 0, res.output
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert report["overall"]["n"] == 30 and 0.04 < report["overall"]["mae"]["value"] < 0.15
    assert report["notes"][0] == "10 row(s) of the labelled table have no row in the predictions table"
    assert report["spread"] is None and report["coverage"] is None and report["applicability"] is None
    few = _evaluate(
        folder, "--predictions", str(folder / "archived.csv"), "--prediction-column", "mu", "--min-rows", "50"
    )
    assert (
        few.exit_code == 0 and "n = 30: not computed (n = 30 is below the minimum of 50 rows)" in few.output
    )
    column = _evaluate(folder, "--predictions", str(folder / "archived.csv"))
    assert column.exit_code == 2 and "no column 'prediction'" in column.output


def test_evaluate_needs_exactly_one_source_of_predictions(folder):
    none = _evaluate(folder)
    both = _evaluate(folder, "--model", "m", "--preset", "ridge")
    for res in (none, both):
        assert res.exit_code == 2 and "exactly one of --model, --preset and --predictions" in res.output
    preset = _evaluate(folder, "--preset", "forest")
    assert preset.exit_code == 2 and "unknown model preset 'forest'" in preset.output
    rows = _evaluate(folder, "--preset", "mean", "--min-rows", "1")
    assert rows.exit_code == 2 and "--min-rows must be at least 2" in rows.output
