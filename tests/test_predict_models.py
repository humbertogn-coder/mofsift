"""Data sets, model presets, training, model folders and inference of ``mofsift.predict``.

All data are synthetic (``predict_helpers``). The tests need scikit-learn (extra ``ml``) and are
skipped without it; what happens without it is tested in ``test_predict_cli.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from bench_helpers import git, reference_checkout
from mofsift.predict import applicability, inference, registry
from mofsift.predict.dataset import DatasetError, build_dataset, numeric_target
from mofsift.predict.features import compute_features
from mofsift.predict.models import (
    MODEL_PRESETS,
    ModelError,
    ModelSpec,
    fit_model,
    get_model_spec,
)
from mofsift.predict.splits import NO_IDENTITY
from mofsift.predict.train import TrainError, train
from predict_helpers import SMALL_MODEL, TARGET, synthetic_table

SMALL = ModelSpec(**SMALL_MODEL)


@pytest.fixture(scope="module")
def table():
    return synthetic_table()


@pytest.fixture(scope="module")
def dataset(table):
    return build_dataset(table, TARGET, "eV", group_columns=["metal", "topology"])


@pytest.fixture(scope="module")
def trained(dataset):
    return train(
        dataset,
        SMALL,
        name="toy",
        seed=1,
        calibration_fraction=0.25,
        applicability=("mofal_range", "zscore_distance"),
    )


@pytest.fixture(scope="module")
def model_dir(trained, tmp_path_factory):
    folder = tmp_path_factory.mktemp("models") / "toy"
    registry.save_model(trained, folder)
    return folder


# ------------------------------------------------------------------ data set
def test_a_missing_label_is_missing_and_an_unlabelled_row_is_not_a_negative(table, dataset):
    assert dataset.counts() == {
        "n_rows": 120,
        "n_labelled": 110,
        "n_unlabelled": 10,
        "n_incomplete_features": 0,
        "n_labelled_with_features": 110,
    }
    assert np.isnan(dataset.target[-10:]).all() and not (dataset.target[-10:] == 0).any()
    assert dataset.target_unit == "eV" and list(dataset.groups.columns) == ["metal", "topology"]
    assert dataset.structure.tolist() == list(range(120))  # no identity column: every row on its own


def test_the_target_must_be_numbers_with_a_unit(table):
    with pytest.raises(DatasetError, match="needs a unit"):
        build_dataset(table, TARGET, " ")
    with pytest.raises(DatasetError, match="no target column 'gap'"):
        build_dataset(table, "gap", "eV")
    with pytest.raises(DatasetError, match="no group column linker"):
        build_dataset(table, TARGET, "eV", group_columns=["linker"])
    text = table.astype({TARGET: object})
    text.loc["s003", TARGET] = "metallic"
    with pytest.raises(DatasetError, match=r"1 value\(s\) are not numbers \('metallic'\)"):
        build_dataset(text, TARGET, "eV")
    values = numeric_target(pd.DataFrame({"y": [1.0, None, float("inf")]}), "y")
    assert values[0] == 1.0 and np.isnan(values[1:]).all()  # nothing that is not a number becomes one


def test_the_checksum_follows_what_the_model_sees(table, dataset):
    assert build_dataset(table, TARGET, "eV").content_sha256() == dataset.content_sha256()
    unused = table.assign(comment="x")
    assert build_dataset(unused, TARGET, "eV").content_sha256() == dataset.content_sha256()
    changed = table.copy()
    changed.loc["s000", TARGET] += 0.001
    assert build_dataset(changed, TARGET, "eV").content_sha256() != dataset.content_sha256()
    assert build_dataset(table, TARGET, "meV").content_sha256() != dataset.content_sha256()


def test_structure_columns_of_the_qc_stage_are_used_when_present(table):
    with_identity = table.assign(structure_id=["a", "a", *[None] * 118])
    found = build_dataset(with_identity, TARGET, "eV")
    assert found.structure_columns == ("structure_id",) and found.structure[0] == found.structure[1]


# ------------------------------------------------------------------- presets
def test_the_preset_of_the_study_has_its_hyperparameters():
    """src/mofal/surrogate.py: SEEDS (line 15), ET_PARAMS (line 16), the pipeline (lines 51-52)."""
    spec = get_model_spec("mofal_extra_trees")
    assert spec.kind == "extra_trees" and spec.n_members == 5
    assert (spec.n_estimators, spec.max_features, spec.min_samples_leaf) == (300, "sqrt", 2)
    assert spec.seeds == [42, 123, 456, 789, 2024] == spec.member_seeds(seed=99)
    assert set(MODEL_PRESETS) == {"mofal_extra_trees", "ridge", "mean"}
    with pytest.raises(ModelError, match="unknown model preset 'xgboost'"):
        get_model_spec("xgboost")


def test_the_fitted_preset_is_five_forests_of_300_trees_and_its_statistics_are_those_of_the_study():
    """The fitted estimators carry the settings, and mean and spreads follow the study's formulas.

    Synthetic data, 40 rows and 6 features. The expected numbers are computed here from the 1,500
    tree predictions in the way ``Ensemble.predict`` of the study does.
    """
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 6))
    y = x[:, 0] - 2 * x[:, 1] + rng.normal(scale=0.1, size=40)
    model = fit_model(get_model_spec("mofal_extra_trees"), x, y, seed=7)
    members = model.payload["members"]
    assert (model.n_members, model.n_trees) == (5, 1500)
    for member, seed in zip(members, (42, 123, 456, 789, 2024), strict=True):
        assert [name for name, _ in member.steps] == ["imp", "m"]
        assert member.named_steps["imp"].strategy == "median"
        forest = member.named_steps["m"]
        assert type(forest).__name__ == "ExtraTreesRegressor" and len(forest.estimators_) == 300
        assert forest.random_state == seed and forest.max_features == "sqrt"
        assert forest.min_samples_leaf == 2 and forest.bootstrap is False and forest.max_depth is None
    new = rng.normal(size=(7, 6))
    trees = [np.stack([t.predict(new) for t in m.named_steps["m"].estimators_]) for m in members]
    member_means = np.stack([t.mean(axis=0) for t in trees])
    found = model.predict(new)
    assert np.array_equal(found.mean, member_means.mean(axis=0))
    assert np.array_equal(found.sigma_seed, member_means.std(axis=0))
    assert np.array_equal(found.sigma_tree, np.concatenate(trees, axis=0).std(axis=0))
    assert (found.sigma_seed < found.sigma_tree).all()  # the two are different quantities
    assert found.uncertainty is found.sigma_tree and found.uncertainty_kind == "tree_spread"
    # the forest's own prediction is the mean over its trees
    assert np.allclose(member_means[0], members[0].predict(new), rtol=0, atol=1e-12)


def test_an_ensemble_of_another_size_and_its_seeds():
    spec = ModelSpec(n_members=3, n_estimators=4, max_features=None, min_samples_leaf=1)
    assert spec.member_seeds(10) == [10, 11, 12]
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    model = fit_model(spec, x, y, seed=10)
    assert (model.n_members, model.n_trees) == (3, 12)
    assert [m.named_steps["m"].random_state for m in model.payload["members"]] == [10, 11, 12]
    new = rng.normal(size=(10, 3))
    again = fit_model(spec, x, y, seed=10).predict(new)
    assert np.array_equal(again.mean, model.predict(new).mean)  # same seed, same model
    assert not np.array_equal(fit_model(spec, x, y, seed=11).predict(new).mean, again.mean)
    one = fit_model(ModelSpec(n_members=1, n_estimators=4), x, y).predict(x)
    assert one.sigma_seed is None and one.sigma_tree is not None  # no spread over one member, not zero
    with pytest.raises(ValueError, match=r"2 seed\(s\) for 3 member\(s\)"):
        ModelSpec(n_members=3, seeds=[1, 2])
    with pytest.raises(ValueError, match="must differ"):
        ModelSpec(n_members=2, seeds=[5, 5])
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        ModelSpec(n_trees=3)  # type: ignore[call-arg]


def test_the_baselines():
    x = np.arange(20.0).reshape(10, 2)
    y = 2.0 * x[:, 0] + 1.0
    mean = fit_model(get_model_spec("mean"), x, y)
    found = mean.predict(x[:3])
    assert found.mean.tolist() == [float(np.mean(y))] * 3
    assert found.sigma_tree is None and found.sigma_seed is None and found.uncertainty_kind is None
    ridge = fit_model(ModelSpec(kind="ridge", alpha=1e-8), x, y).predict(x)
    assert np.allclose(ridge.mean, y, atol=1e-4) and ridge.sigma_tree is None
    with pytest.raises(ModelError, match="at least 2 rows"):
        fit_model(get_model_spec("mean"), x[:1], y[:1])
    with pytest.raises(ModelError, match="unlabelled rows cannot be trained on"):
        fit_model(get_model_spec("mean"), x, np.where(np.arange(10) == 0, np.nan, y))


# ------------------------------------------------------------------ training
def test_training_uses_labelled_rows_only_and_keeps_the_calibration_set_apart(dataset, trained):
    data = trained.card["training_data"]
    assert (data["n_rows"], data["n_labelled"], data["n_unlabelled"]) == (120, 110, 10)
    assert data["n_training"] + data["n_calibration"] == 110 and data["n_calibration"] == 28
    assert trained.notes == [
        NO_IDENTITY,  # the synthetic table has no identity column
        "10 row(s) without a label were not used (unlabelled, not negatives)",
    ]
    calibration = trained.card["calibration"]
    assert calibration["method"] == "split_absolute" and calibration["n"] == 28
    assert calibration["scores"] == sorted(calibration["scores"]) and calibration["fraction"] == 0.25
    assert "exchangeability" in calibration["assumption"]
    summary = data["target_summary"]
    assert summary["n"] == data["n_training"] and 0.8 < summary["mean"] < 3.5
    metrics = trained.card["training_metrics"]
    # errors on the training rows are small by construction; the held-out error is near the noise
    assert metrics["in_sample"]["n"] == 82 and metrics["calibration_holdout"]["n"] == 28
    assert metrics["in_sample"]["mae"]["value"] < metrics["calibration_holdout"]["mae"]["value"] < 0.6
    assert "not a measure of predictive accuracy" in metrics["note"]


def test_the_model_card_names_everything_that_defines_the_model(dataset, trained):
    import sklearn

    card = trained.card
    assert (
        card["schema_version"] == "1.0.0" and card["kind"] == "mofsift-model-card" and card["name"] == "toy"
    )
    assert card["feature_set"]["name"] == "mofal_c" and card["feature_set"]["version"] == "1"
    assert len(card["feature_set"]["feature_names"]) == 64 and card["feature_set"]["input_map"] == "mofsift"
    assert card["target"] == {"name": TARGET, "unit": "eV"}
    assert card["training_data"]["content_sha256"] == dataset.content_sha256()
    assert card["training_data"]["group_columns"] == ["metal", "topology"]
    assert card["model"]["hyperparameters"]["n_estimators"] == 12 and card["model"]["seeds"] == [1, 2]
    assert card["model"]["n_trees"] == 24 and card["seed"] == 1
    assert card["libraries"]["scikit-learn"] == sklearn.__version__
    assert card["libraries"]["numpy"] == np.__version__ and card["libraries"]["python"]
    assert [rule["preset"] for rule in card["applicability"]] == ["mofal_range", "zscore_distance"]
    assert list(card["applicability"][0]["bounds"]) == list(applicability.MOFAL_RANGE_FEATURES)
    assert card["applicability"][0]["n_rows"] == card["training_data"]["n_training"]
    assert "Loading it runs code" in card["security_note"]
    json.dumps(card, allow_nan=False)  # plain JSON


def test_rows_of_one_structure_never_sit_on_both_sides_of_the_calibration_split(table):
    paired = table.assign(structure_id=[f"g{i // 2}" for i in range(120)])
    data = build_dataset(paired, TARGET, "eV")
    result = train(data, "mean", seed=3, calibration_fraction=0.3, applicability=())
    assert result.card["training_data"]["n_calibration"] % 2 == 0
    assert result.card["calibration"]["kept_together"] == ["structure_id"]
    assert result.card["applicability"] == []


def test_training_without_calibration_gives_no_interval_and_says_so(dataset, tmp_path):
    result = train(dataset, "mean", seed=0)
    assert result.card["calibration"] is None and result.card["training_data"]["n_calibration"] == 0
    assert result.card["training_metrics"]["calibration_holdout"] is None
    assert result.card["model"]["seeds"] == [] and result.card["model"]["n_trees"] is None
    registry.save_model(result, tmp_path / "mean")
    loaded = registry.load_model(tmp_path / "mean")
    found = inference.predict_table(synthetic_table(8, seed=5), loaded)
    assert found.columns["prediction_lower"].isna().all()
    assert found.columns["prediction_sigma_tree"].isna().all()  # a baseline has no spread, not a zero
    assert found.columns["prediction_uncertainty_kind"].isna().all()
    assert set(found.columns["prediction_reliability"]) <= {"in_domain_no_interval", "out_of_domain"}
    assert found.notes == [
        "no interval: the model was trained without a calibration set (prediction_lower and "
        "prediction_upper are empty)"
    ]


def test_what_cannot_be_trained_is_refused(table, dataset):
    nothing = table.assign(**{TARGET: pd.array([pd.NA] * 120, dtype="Float64")})
    with pytest.raises(TrainError, match="at least 2 rows with a label and every feature"):
        train(build_dataset(nothing, TARGET, "eV"), "mean")
    with pytest.raises(TrainError, match="unknown model preset"):
        train(dataset, "forest")
    with pytest.raises(TrainError, match="calibration_fraction"):
        train(dataset, "mean", calibration_fraction=1.0)
    with pytest.raises(TrainError, match="needs a model with a tree spread"):
        train(dataset, "mean", calibration_fraction=0.2, calibration_method="split_normalised")
    with pytest.raises(TrainError, match="unknown applicability preset"):
        train(dataset, "mean", applicability=("hull",))
    with pytest.raises(TrainError, match="not among the group columns"):
        train(dataset, "mean", calibration_fraction=0.2, calibration_group_columns=("linker",))


def test_the_normalised_calibration_stores_its_floor(dataset):
    result = train(dataset, SMALL, seed=1, calibration_fraction=0.25, calibration_method="split_normalised")
    calibration = result.card["calibration"]
    spread = result.card["training_data"]["target_summary"]["std"]
    assert calibration["method"] == "split_normalised" and calibration["spread"] == "sigma_tree"
    assert calibration["sigma_floor"] == pytest.approx(1e-3 * spread)


def test_the_applicability_rule_can_be_fitted_on_a_part_of_the_training_rows(dataset):
    """The study fitted its ranges on the database rows only, not on the labels it added later."""
    mask = np.zeros(120, dtype=bool)
    mask[:40] = True
    result = train(dataset, "mean", applicability=("mofal_range",), applicability_rows=mask)
    assert result.card["training_data"]["n_applicability"] == 40
    assert result.card["applicability"][0]["n_rows"] == 40
    expected = applicability.fit_range(dataset.features.iloc[:40])["bounds"]
    assert result.card["applicability"][0]["bounds"] == expected
    with pytest.raises(TrainError, match="selects no training row"):
        train(dataset, "mean", applicability_rows=np.zeros(120, dtype=bool))


# --------------------------------------------------------------- model folder
def test_a_model_folder_round_trip_gives_the_same_predictions(table, trained, model_dir):
    assert sorted(p.name for p in model_dir.iterdir()) == ["model.joblib", "model_card.json"]
    card = registry.read_card(model_dir)
    assert card["estimator"]["file"] == "model.joblib" and card["estimator"]["format"] == "joblib"
    assert card["estimator"]["sha256"] == registry.sha256_file(model_dir / "model.joblib")
    assert card["estimator"]["bytes"] == (model_dir / "model.joblib").stat().st_size
    loaded = registry.load_model(model_dir)
    assert loaded.notes == [] and loaded.label == f"toy@{card['estimator']['sha256'][:12]}"
    x = compute_features(table).values.to_numpy()
    assert np.array_equal(loaded.model.predict(x).mean, trained.model.predict(x).mean)
    assert loaded.calibration.n == 28
    assert set(registry.card_json_schema()["required"]) >= {"estimator", "feature_set", "target", "libraries"}


def test_training_twice_gives_the_same_estimator_file(dataset, model_dir, tmp_path):
    again = train(
        dataset,
        SMALL,
        name="toy",
        seed=1,
        calibration_fraction=0.25,
        applicability=("mofal_range", "zscore_distance"),
    )
    card = registry.save_model(again, tmp_path / "again")
    first = registry.read_card(model_dir)
    assert card["estimator"]["sha256"] == first["estimator"]["sha256"]
    assert {**card, "created_utc": None} == {**first, "created_utc": None}


def test_a_changed_estimator_file_is_not_loaded(trained, tmp_path, monkeypatch):
    folder = tmp_path / "m"
    registry.save_model(trained, folder)
    with open(folder / "model.joblib", "ab") as fh:
        fh.write(b"\0")
    import joblib

    def never(*args, **kwargs):
        raise AssertionError("the file must not be unpickled when its checksum is wrong")

    monkeypatch.setattr(joblib, "load", never)
    with pytest.raises(ModelError, match="does not match the model card"):
        registry.load_model(folder)


def test_a_card_that_is_not_valid_is_refused(trained, tmp_path):
    folder = tmp_path / "m"
    registry.save_model(trained, folder)
    path = folder / "model_card.json"
    card = json.loads(path.read_text(encoding="utf-8"))

    def write(**changes):
        path.write_text(json.dumps({**card, **changes}), encoding="utf-8")

    write(colour="blue")
    with pytest.raises(ModelError, match="colour: Extra inputs are not permitted"):
        registry.read_card(folder)
    write(schema_version="2.0.0")
    with pytest.raises(ModelError, match=r"schema 2.0.0 cannot be read .* \(it reads 1.x\)"):
        registry.load_model(folder)
    write(kind="something else")
    with pytest.raises(ModelError, match="not a mofsift model card"):
        registry.read_card(folder)
    write(estimator={**card["estimator"], "file": "../model.joblib"})
    with pytest.raises(ModelError, match="outside the model folder"):
        registry.load_model(folder)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ModelError, match="cannot read the model card"):
        registry.read_card(folder)
    with pytest.raises(ModelError, match="model folder not found"):
        registry.read_card(tmp_path / "nowhere")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ModelError, match=r"no model_card\.json"):
        registry.read_card(tmp_path / "empty")


def test_another_scikit_learn_version_is_refused_unless_accepted(trained, tmp_path):
    folder = tmp_path / "m"
    registry.save_model(trained, folder)
    path = folder / "model_card.json"
    card = json.loads(path.read_text(encoding="utf-8"))
    card["libraries"] = {**card["libraries"], "scikit-learn": "1.9.1", "numpy": "1.0.0"}
    path.write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(ModelError, match=r"written with scikit-learn 1.9.1") as refused:
        registry.load_model(folder)
    assert "predict.on_version_mismatch: warn" in str(refused.value)
    loaded = registry.load_model(folder, on_version_mismatch="warn")
    assert loaded.notes[0].startswith("the model was written with scikit-learn 1.9.1; scikit-learn ")
    assert loaded.notes[0].endswith("predictions may differ from those of the original model")
    assert loaded.notes[1].startswith("the model was written with numpy 1.0.0; numpy ")


def test_a_model_folder_is_not_overwritten_unasked(trained, model_dir):
    with pytest.raises(ModelError, match="already holds a model"):
        registry.save_model(trained, model_dir)


# ------------------------------------------------------------------ inference
def _predict(model_dir, table, **options):
    return inference.predict_table(table, registry.load_model(model_dir), **options)


def test_prediction_columns_of_complete_rows(model_dir):
    new = synthetic_table(30, seed=9, unlabelled=0)
    found = _predict(model_dir, new)
    columns = found.columns
    assert list(columns.columns) == list(inference.C.COLUMNS) and list(columns.index) == list(new.index)
    assert (columns["predict_status"] == "ok").all() and columns["predict_skip_reason"].isna().all()
    assert columns["prediction"].notna().all() and (columns["prediction_unit"] == "eV").all()
    assert (columns["prediction_target"] == TARGET).all()
    assert (
        columns["prediction_model"].iloc[0].startswith("toy@")
        and len(columns["prediction_model"].iloc[0]) == 16
    )
    assert (columns["prediction_feature_set"] == "mofal_c@1").all()
    assert (columns["prediction_uncertainty"] == columns["prediction_sigma_tree"]).all()
    assert (columns["prediction_uncertainty_kind"] == "tree_spread").all()
    assert (columns["prediction_sigma_seed"] >= 0).all() and columns["prediction_sigma_seed"].notna().all()
    # split conformal at 0.9 with 28 calibration rows: the 27th smallest score, the same width everywhere
    q = sorted(registry.read_card(model_dir)["calibration"]["scores"])[26]
    assert np.allclose(columns["prediction_upper"] - columns["prediction"], q, atol=2e-6)
    assert np.allclose(columns["prediction"] - columns["prediction_lower"], q, atol=2e-6)
    assert (columns["prediction_interval_level"] == 0.9).all()
    assert (columns["prediction_interval_method"] == "split_absolute").all()
    assert columns["prediction_ood"].notna().all()
    flagged = columns[columns["prediction_ood"]]
    assert len(flagged) > 0 and flagged["prediction_ood_reason"].str.startswith("mofal_range: ").all()
    assert (flagged["prediction_reliability"] == "out_of_domain").all()
    inside = columns[~columns["prediction_ood"]]
    assert (inside["prediction_reliability"] == "in_domain_with_interval").all()
    assert inside["prediction_ood_reason"].isna().all()
    assert found.details["predicted"] == 30 and found.details["model"]["label"].startswith("toy@")
    assert found.details["reliability"]["out_of_domain"] == len(flagged) == found.details["out_of_domain"]
    # the same call again gives the same bytes
    assert _predict(model_dir, new).columns.to_csv() == columns.to_csv()


def test_a_row_with_a_missing_feature_is_skipped_failed_or_imputed(model_dir):
    new = synthetic_table(6, seed=4, unlabelled=0)
    new.loc["s001", "pld"] = pd.NA
    new.loc["s002", ["formula", "n_atoms", "density", "volume", "pld", "lcd"]] = pd.NA

    skipped = _predict(model_dir, new).columns
    assert skipped["predict_status"].tolist() == ["ok", "skipped", "skipped", "ok", "ok", "ok"]
    assert skipped.loc["s001", "predict_skip_reason"] == "missing input pld (column pld)"
    assert pd.isna(skipped.loc["s001", "prediction"]) and pd.isna(skipped.loc["s001", "prediction_model"])
    assert skipped.loc["s001", "prediction_reliability"] == "not_predicted"
    assert skipped.loc["s001", "prediction_reliability_reason"] == "skipped: missing input pld (column pld)"

    failed = _predict(model_dir, new, on_missing_feature="fail").columns
    assert failed["predict_status"].tolist() == ["ok", "failed", "failed", "ok", "ok", "ok"]
    assert failed.loc["s001", "predict_skip_reason"] == "missing input pld (column pld)"

    imputed = _predict(model_dir, new, on_missing_feature="impute")
    columns = imputed.columns
    # a row without any feature is not predicted even then
    assert columns["predict_status"].tolist() == ["ok", "ok", "skipped", "ok", "ok", "ok"]
    assert columns.loc["s001", "prediction_imputed_features"] == "PLD_A;LCD_minus_PLD;LCD_over_PLD"
    assert columns.loc["s001", "prediction_reliability"] == "imputed_inputs"
    assert columns.loc["s000", "prediction_reliability"] != "imputed_inputs"
    assert pd.isna(columns.loc["s000", "prediction_imputed_features"])
    assert imputed.details["imputed"] == 1 and imputed.details["predicted"] == 5
    with pytest.raises(ModelError, match="on_missing_feature must be one of"):
        _predict(model_dir, new, on_missing_feature="zero")


def test_interval_and_applicability_options(model_dir):
    new = synthetic_table(12, seed=2, unlabelled=0)
    none = _predict(model_dir, new, interval_level=None, applicability="none")
    assert none.columns["prediction_lower"].isna().all() and none.columns["prediction_ood"].isna().all()
    assert (none.columns["prediction_reliability"] == "domain_not_assessed").all()
    assert set(none.columns["prediction_reliability_reason"]) == {"no applicability rule was applied"}
    assert none.notes == [] and none.details["applicability"] is None

    # 28 calibration rows are too few for 0.99: the quantile does not exist, and the run says so
    high = _predict(model_dir, new, interval_level=0.99)
    assert (
        high.columns["prediction_lower"].isna().all()
        and high.columns["prediction_interval_level"].isna().all()
    )
    assert high.notes == [
        "no interval: the calibration set (28 rows) is too small for level 0.99: the finite-sample "
        "quantile needs at least 99 rows"
    ]
    assert "in_domain_no_interval" in set(high.columns["prediction_reliability"])

    distance = _predict(model_dir, new, applicability="zscore_distance")
    assert distance.details["applicability"] == "zscore_distance"
    reasons = distance.columns["prediction_ood_reason"].dropna()
    assert reasons.str.startswith("zscore_distance: ").all()


def test_a_rule_the_card_does_not_hold_cannot_be_applied(dataset, tmp_path):
    registry.save_model(train(dataset, "mean", applicability=("zscore_distance",)), tmp_path / "m")
    with pytest.raises(
        ModelError, match=r"holds no applicability rule 'mofal_range' \(it holds: zscore_distance\)"
    ):
        _predict(tmp_path / "m", synthetic_table(4), applicability="mofal_range")


def test_a_model_of_another_feature_set_version_is_not_applied(trained, tmp_path):
    folder = tmp_path / "m"
    registry.save_model(trained, folder)
    loaded = registry.load_model(folder)
    loaded.card["feature_set"]["version"] = "0"
    with pytest.raises(ModelError, match="trained on feature set mofal_c@0"):
        inference.predict_table(synthetic_table(4), loaded)
    loaded.card["feature_set"]["name"] = "soap"
    with pytest.raises(ModelError, match="a feature set this version of mofsift does not have"):
        inference.predict_table(synthetic_table(4), loaded)


# ------------------------------------------------------------------ reference
_REFERENCE_SCRIPT = """
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1] + "/src")
import pandas as pd
from mofal.features import FEATURE_SET_C, featurize_candidates
from mofal.surrogate import (ET_PARAMS, OOD_DESCRIPTORS, OOD_QUANTILES, SEEDS, flag_ood, ood_ranges,
                             train_ensemble)
cat = pd.read_csv(sys.argv[1] + "/data/catalogue/passed.csv")
geo = pd.read_csv(sys.argv[1] + "/data/catalogue/zeopp.csv")
cand = featurize_candidates(cat, geo).set_index("name")
labels = pd.read_csv(sys.argv[2]).set_index("name")["label"]
train = cand.loc[labels.index].assign(gap_PBE=labels)
ensemble = train_ensemble(train, n_jobs=1)
rest = cand.drop(index=labels.index)
pred = ensemble.predict(rest)
ranges = ood_ranges(train)
ood = flag_ood(rest, ranges)
print(json.dumps({
    "seeds": list(SEEDS), "params": ET_PARAMS, "descriptors": list(OOD_DESCRIPTORS),
    "quantiles": list(OOD_QUANTILES), "index": list(rest.index),
    "ranges": {k: [float(v[0]).hex(), float(v[1]).hex()] for k, v in ranges.items()},
    "mu": [float(v).hex() for v in pred["mu"]], "sigma_tree": [float(v).hex() for v in pred["sigma_tree"]],
    "sigma_seed": [float(v).hex() for v in pred["sigma_seed"]],
    "is_ood": [bool(v) for v in ood["is_ood"]], "ood_reasons": list(ood["ood_reasons"])}))
"""


@pytest.mark.reference
def test_the_preset_equals_the_surrogate_code_of_the_reference_on_the_same_training_rows(tmp_path):
    """``train_ensemble``, ``Ensemble.predict``, ``ood_ranges`` and ``flag_ood`` of the study against ours.

    The training table of the study (QMOF) is not available, so both codes are trained on the same
    stand-in: 60 frameworks of the reference catalogue with a **synthetic** label (twice the
    density plus noise; not a result of anything). The other 71 frameworks are predicted. With
    the same scikit-learn in both interpreters the two ensembles are the same trees, so mean and
    spreads are compared exactly; the applicability ranges, flags and reasons as well. This checks
    the code path of the preset, not the published model.
    """
    checkout = reference_checkout()
    passed = pd.read_csv(checkout / "data" / "catalogue" / "passed.csv")
    zeopp = pd.read_csv(checkout / "data" / "catalogue" / "zeopp.csv")
    table = passed.merge(zeopp, on="name", how="left")
    table["density"] = table["density_zeo"].fillna(table["density"])
    table = table.set_index("name")
    rng = np.random.default_rng(11)
    chosen = sorted(rng.choice(len(table), size=60, replace=False).tolist())
    label = pd.Series(np.nan, index=table.index)
    label.iloc[chosen] = 2.0 * table["density"].iloc[chosen] + rng.normal(scale=0.1, size=60)
    label.dropna().rename("label").to_csv(tmp_path / "labels.csv", float_format="%.17g")

    done = subprocess.run(
        [sys.executable, "-B", "-c", _REFERENCE_SCRIPT, str(checkout), str(tmp_path / "labels.csv")],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    expected = json.loads(done.stdout)
    spec = get_model_spec("mofal_extra_trees")
    assert expected["seeds"] == spec.seeds
    assert expected["params"] == {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 2}
    assert tuple(expected["descriptors"]) == applicability.MOFAL_RANGE_FEATURES
    assert tuple(expected["quantiles"]) == applicability.MOFAL_RANGE_QUANTILES

    labelled = table.assign(label=pd.read_csv(tmp_path / "labels.csv").set_index("name")["label"])
    data = build_dataset(labelled, "label", "synthetic", input_map="mofal")
    result = train(data, "mofal_extra_trees", applicability=("mofal_range",))
    rest = labelled[labelled["label"].isna()]
    assert list(rest.index) == expected["index"] and len(rest) == 71
    found = result.model.predict(compute_features(rest, "mofal_c", "mofal").values.to_numpy())
    for name, ours in (
        ("mu", found.mean),
        ("sigma_tree", found.sigma_tree),
        ("sigma_seed", found.sigma_seed),
    ):
        theirs = np.array([float.fromhex(v) for v in expected[name]])
        assert np.array_equal(ours, theirs), name

    fitted = result.card["applicability"][0]
    for name, (low, high) in expected["ranges"].items():
        assert fitted["bounds"][name] == [float.fromhex(low), float.fromhex(high)], name
    flags = applicability.assess(fitted, compute_features(rest, "mofal_c", "mofal").values)
    assert flags.out_of_domain == expected["is_ood"]
    assert [r or "" for r in flags.reason] == expected["ood_reasons"]
    assert git(checkout, "status", "--short", "--ignored") == ""


# ------------------------------------------------------------ the geometry behind the descriptors
def test_descriptors_of_another_kind_of_geometry_are_noted():
    """A density of a relaxed structure is not the density of the structure as built."""
    table = synthetic_table(80, unlabelled=0)
    silent = train(build_dataset(table, TARGET, "eV"), ModelSpec(**SMALL_MODEL), seed=1)
    assert silent.card["training_data"]["input_structures"] == {"not stated": 80}
    table["descriptor_structure"] = "relaxed"
    for column in ("density", "volume"):  # what the feature set reads for a relaxed row
        table[f"relax_{column}"] = table[column]
    result = train(build_dataset(table, TARGET, "eV"), ModelSpec(**SMALL_MODEL), seed=1)
    assert result.card["training_data"]["input_structures"] == {"relaxed": 80}
    assert inference.geometry_protocol_note(result.card, ["relaxed", "relaxed"]) is None
    note = inference.geometry_protocol_note(result.card, ["relaxed", "generated", "generated"])
    assert note.startswith("2 of 3 row(s) are described on the generated structure") and "relaxed one" in note
    # a card of an earlier version, or a table that does not say: nothing can be compared
    assert inference.geometry_protocol_note(silent.card, ["generated"]) is None
    older = {
        "training_data": {k: v for k, v in silent.card["training_data"].items() if k != "input_structures"}
    }
    assert inference.geometry_protocol_note(older, ["generated"]) is None
    table.loc[table.index[:10], "descriptor_structure"] = "generated"
    mixed = train(build_dataset(table, TARGET, "eV"), ModelSpec(**SMALL_MODEL), seed=1)
    assert any("different geometries (10 generated, 70 relaxed)" in n for n in mixed.notes)
