"""Spreads, conformal intervals, applicability rules, splits and error statistics.

Pure arithmetic on small arrays whose expected values are worked out in the comments. None of
these tests needs scikit-learn.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from mofsift.predict import applicability, calibration, metrics, splits
from mofsift.predict.uncertainty import ensemble_statistics


# ------------------------------------------------------------------ spreads
def test_the_two_spreads_of_a_small_ensemble():
    """Two members of two trees, one row. Trees 1, 3 (member mean 2) and 5, 7 (member mean 6)."""
    found = ensemble_statistics([np.array([[1.0], [3.0]]), np.array([[5.0], [7.0]])])
    assert found.mean.tolist() == [4.0]  # mean of the member means 2 and 6
    assert found.sigma_seed.tolist() == [2.0]  # population std of (2, 6)
    # population std of (1, 3, 5, 7): sqrt((9 + 1 + 1 + 9) / 4) = sqrt(5); it mixes trees and seeds
    assert found.sigma_tree.tolist() == [pytest.approx(math.sqrt(5.0))]
    assert (found.n_members, found.n_trees) == (2, 4)


def test_the_mean_is_the_mean_of_member_means_not_of_all_trees():
    """With members of unequal size the two differ: (mean(0, 0, 0, 4), mean(8)) -> (1 + 8) / 2."""
    found = ensemble_statistics([np.array([[0.0], [0.0], [0.0], [4.0]]), np.array([[8.0]])])
    assert found.mean.tolist() == [4.5]
    assert found.sigma_seed.tolist() == [3.5]


def test_a_spread_that_cannot_be_computed_is_missing_not_zero():
    one_member = ensemble_statistics([np.array([[1.0, 2.0], [3.0, 2.0]])])
    assert one_member.sigma_seed is None and one_member.sigma_tree.tolist() == [1.0, 0.0]
    one_tree = ensemble_statistics([np.array([[1.0]])])
    assert one_tree.sigma_seed is None and one_tree.sigma_tree is None
    with pytest.raises(ValueError):
        ensemble_statistics([])
    with pytest.raises(ValueError):
        ensemble_statistics([np.zeros((2, 3)), np.zeros((2, 4))])


# ---------------------------------------------------------------- conformal
def test_the_conformal_rank_and_the_smallest_calibration_set():
    # k = ceil((n + 1) * level): 9 rows at 0.9 -> ceil(9.0) = 9, the largest score
    assert calibration.conformal_rank(9, 0.9) == 9
    assert calibration.conformal_rank(8, 0.9) is None  # ceil(8.1) = 9 > 8: the quantile does not exist
    assert calibration.conformal_rank(19, 0.9) == 18 and calibration.conformal_rank(99, 0.9) == 90
    assert calibration.min_calibration_size(0.9) == 9
    assert calibration.min_calibration_size(0.95) == 19
    assert calibration.min_calibration_size(0.99) == 99
    assert calibration.min_calibration_size(0.5) == 1
    for level in (0.5, 0.8, 0.9, 0.95, 0.99):
        n = calibration.min_calibration_size(level)
        assert calibration.conformal_rank(n, level) == n and calibration.conformal_rank(n - 1, level) is None
    with pytest.raises(calibration.CalibrationError):
        calibration.conformal_rank(10, 1.0)


def test_split_conformal_interval_from_absolute_residuals():
    """Residuals 0.1 ... 1.9 in steps of 0.1 (19 rows): at 0.9 the 18th smallest, 1.8, bounds the interval."""
    y = np.arange(1, 20) / 10.0
    cal = calibration.calibrate(y, np.zeros(19))
    assert cal.method == "split_absolute" and cal.n == 19 and cal.problem(0.9) is None
    assert cal.quantile(0.9) == pytest.approx(1.8) and cal.quantile(0.95) == pytest.approx(1.9)
    lower, upper = cal.interval([1.0, -2.0], 0.9)
    assert lower.tolist() == pytest.approx([-0.8, -3.8]) and upper.tolist() == pytest.approx([2.8, -0.2])
    assert cal.interval([1.0], 0.99) is None
    assert cal.problem(0.99) == (
        "the calibration set (19 rows) is too small for level 0.99: the finite-sample quantile "
        "needs at least 99 rows"
    )
    again = calibration.ConformalCalibration.from_dict(cal.as_dict())
    assert again == cal


def test_the_normalised_interval_scales_with_the_spread_and_has_a_floor():
    """Scores |y - mean| / max(sigma, floor): residuals 1, 2, 3 with spreads 1, 4, 0 and floor 0.5."""
    cal = calibration.calibrate(
        [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], "split_normalised", sigma=[1.0, 4.0, 0.0], sigma_floor=0.5
    )
    assert cal.scores == (0.5, 1.0, 6.0) and cal.sigma_floor == 0.5 and cal.spread == "sigma_tree"
    assert cal.quantile(0.5) == 1.0  # k = ceil(4 * 0.5) = 2
    lower, upper = cal.interval([10.0, 10.0], 0.5, sigma=[2.0, 0.0])
    assert (lower.tolist(), upper.tolist()) == ([8.0, 9.5], [12.0, 10.5])  # 1.0 * max(sigma, 0.5)
    with pytest.raises(calibration.CalibrationError, match="needs the spread"):
        calibration.calibrate([1.0], [0.0], "split_normalised")
    with pytest.raises(calibration.CalibrationError, match="unknown interval method"):
        calibration.calibrate([1.0], [0.0], "jackknife")
    with pytest.raises(calibration.CalibrationError, match="missing label"):
        calibration.calibrate([np.nan], [0.0])


def test_the_coverage_guarantee_holds_on_exchangeable_data_and_fails_under_shift():
    """Synthetic data. Exchangeable rows are covered at about the level; shifted rows are not.

    With 4,000 calibration and 4,000 test rows the coverage scatters by about 0.006 around 0.9.
    """
    rng = np.random.default_rng(7)
    cal = calibration.calibrate(rng.normal(size=4000), np.zeros(4000))
    lower, upper = cal.interval(np.zeros(4000), 0.9)
    same = calibration.coverage(rng.normal(size=4000), lower, upper)
    assert same["n"] == 4000 and 0.88 < same["value"] < 0.92
    assert same["ci_low"] < same["value"] < same["ci_high"]
    shifted = calibration.coverage(rng.normal(loc=2.0, size=4000), lower, upper)
    assert shifted["value"] < 0.5  # the calibration says nothing about rows of another kind


def test_coverage_counts_and_exact_binomial_interval():
    found = calibration.coverage([1.0, 2.0, 3.0, np.nan, 5.0], [0, 0, 0, 0, np.nan], [1.0, 1.5, 4, 9, 9])
    # usable rows: 3 (one without a label, one without an interval); inside: 1.0 (on the bound) and 3.0
    assert (found["k"], found["n"], found["n_without"]) == (2, 3, 2) and found["value"] == 0.6667
    assert (found["ci_low"], found["ci_high"]) == pytest.approx((0.0943, 0.9916), abs=1e-4)
    # closed forms: no success in 5 trials, and only successes
    assert calibration.clopper_pearson(0, 5) == (0.0, pytest.approx(1 - 0.025 ** (1 / 5)))
    assert calibration.clopper_pearson(5, 5) == (pytest.approx(0.025 ** (1 / 5)), 1.0)
    assert calibration.clopper_pearson(0, 0) is None
    assert calibration.proportion(0, 0) == {"k": 0, "n": 0, "value": None, "ci_low": None, "ci_high": None}


# ------------------------------------------------------------- applicability
def _five(**columns) -> pd.DataFrame:
    base = {name: [1.0] * len(next(iter(columns.values()))) for name in applicability.MOFAL_RANGE_FEATURES}
    return pd.DataFrame({**base, **columns})


def test_the_range_rule_of_the_study():
    """Training values 0 ... 100 in steps of 1: the 5 % and 95 % quantiles are 5 and 95."""
    train = pd.DataFrame({name: np.arange(101.0) for name in applicability.MOFAL_RANGE_FEATURES})
    fitted = applicability.fit("mofal_range", train)
    assert fitted["quantiles"] == [0.05, 0.95] and fitted["n_rows"] == 101
    assert list(fitted["bounds"]) == ["density", "PLD_A", "n_atoms", "metal_frac", "C_per_atom"]
    assert all(bounds == [5.0, 95.0] for bounds in fitted["bounds"].values())
    rows = pd.DataFrame(
        {
            "density": [5.0, 4.99, 50.0, 50.0, np.nan, np.nan],
            "PLD_A": [95.0, 50.0, 95.01, 50.0, 50.0, 96.0],
            "n_atoms": [50.0, 50.0, 50.0, 50.0, 50.0, 50.0],
            "metal_frac": [50.0, 50.0, 50.0, 50.0, 50.0, 50.0],
            "C_per_atom": [50.0, 200.0, 50.0, 50.0, 50.0, 50.0],
        }
    )
    found = applicability.assess(fitted, rows)
    # the bounds belong to the range; any violated descriptor flags the row; the study's text format
    assert found.out_of_domain == [False, True, True, False, None, True]
    assert found.reason == [
        None,
        "density<5.00;C_per_atom>95.00",
        "PLD_A>95.00",
        None,
        "not assessed: density missing",
        "PLD_A>95.00",
    ]


def test_range_quantiles_interpolate_linearly_like_pandas():
    train = _five(density=[0.0, 1.0, 2.0, 10.0])
    bounds = applicability.fit_range(train)["bounds"]["density"]
    # positions 0.05 * 3 = 0.15 and 0.95 * 3 = 2.85: 0.15 and 2 + 0.85 * 8 = 8.8
    assert bounds == pytest.approx([0.15, 8.8])
    with pytest.raises(applicability.ApplicabilityError, match="needs the feature"):
        applicability.fit_range(train.drop(columns="PLD_A"))
    with pytest.raises(applicability.ApplicabilityError, match="unknown applicability preset"):
        applicability.fit("convex_hull", train)


def test_the_distance_rule():
    """Features a (mean 0, std 1) and b (mean 10, std 2); c is constant in training."""
    train = pd.DataFrame({"a": [-1.0, 1.0, -1.0, 1.0], "b": [8.0, 8.0, 12.0, 12.0], "c": [3.0] * 4})
    fitted = applicability.fit_zscore(train, quantile=0.5)
    assert fitted["features"] == ["a", "b"] and fitted["constant"] == {"c": 3.0}
    assert fitted["mean"] == [0.0, 10.0] and fitted["std"] == [1.0, 2.0]
    assert fitted["threshold"] == 1.0  # every training row has z = (+-1, +-1): distance sqrt((1 + 1) / 2)
    rows = pd.DataFrame(
        {"a": [0.5, 3.0, 0.0, np.nan], "b": [10.0, 10.0, 10.0, 10.0], "c": [3.0, 3.0, 4.0, 3.0]}
    )
    found = applicability.assess(fitted, rows)
    assert found.out_of_domain == [False, True, True, None]
    # second row: z = (3, 0), distance sqrt(9 / 2) = 2.12
    assert found.reason[1] == "distance 2.12 > 1.00 (largest: a z=+3.0, b z=+0.0)"
    assert found.reason[2] == "constant in the training set, differs here: c"
    assert found.reason[3] == "not assessed: a feature is missing"


# -------------------------------------------------------------------- splits
def test_structure_groups_join_rows_that_share_any_identity_column():
    table = pd.DataFrame(
        {
            "structure_id": ["a", "a", None, None, None, None],
            "geometry_hash": ["h1", "h2", "h2", "h3", "h4", "h5"],
            "composition_group": [None, None, None, "c", "c", None],
        }
    )
    # rows 0-1 by structure_id, 1-2 by geometry_hash, 3-4 by composition_group, 5 alone
    assert splits.structure_groups(table).tolist() == [0, 0, 0, 1, 1, 2]
    assert splits.structure_groups(table, ["composition_group"]).tolist() == [0, 1, 2, 3, 3, 4]
    assert splits.structure_groups(pd.DataFrame({"x": [1, 2]})).tolist() == [0, 1]
    with pytest.raises(splits.SplitError, match="no column qmof_id"):
        splits.structure_groups(table, ["qmof_id"])


def test_a_random_split_is_deterministic_and_keeps_structures_together():
    groups = [i // 2 for i in range(40)]  # 20 structures of two rows each
    first = splits.random_split(40, 0.25, seed=3, keep_together=groups)
    again = splits.random_split(40, 0.25, seed=3, keep_together=groups)
    other = splits.random_split(40, 0.25, seed=4, keep_together=groups)
    assert first.test.tolist() == again.test.tolist() and first.test.tolist() != other.test.tolist()
    assert len(first.test) == 10 and len(first.train) == 30
    assert sorted([*first.train, *first.test]) == list(range(40))
    assert not {groups[i] for i in first.test} & {groups[i] for i in first.train}
    with pytest.raises(splits.SplitError):
        splits.random_split(4, 0.5, seed=0, keep_together=["s"] * 4)
    with pytest.raises(splits.SplitError):
        splits.random_split(4, 1.5, seed=0)


def test_group_folds_never_divide_a_group_or_a_structure():
    metal = ["Cu"] * 6 + ["Zn"] * 4 + ["Fe"] * 3 + ["Co"] * 2 + [None]
    folds = splits.group_kfold(metal, 3, seed=1)
    assert len(folds) == 3 and sorted(np.concatenate([f.test for f in folds]).tolist()) == list(range(16))
    for fold in folds:
        assert not {metal[i] for i in fold.test if metal[i]} & {metal[i] for i in fold.train if metal[i]}
    assert [f.test.tolist() for f in splits.group_kfold(metal, 3, seed=1)] == [f.test.tolist() for f in folds]
    # a structure shared by a copper and a zinc row ties the two groups together
    structure = [f"s{i}" for i in range(16)]
    structure[6] = "s0"
    tied = splits.group_kfold(metal, 3, seed=1, keep_together=structure)
    assert all((0 in f.test) == (6 in f.test) for f in tied)
    with pytest.raises(splits.SplitError, match="cannot make 9 folds"):
        splits.group_kfold(metal, 9, seed=0)
    assert [len(f.test) for f in splits.random_kfold(10, 5, seed=0)] == [2] * 5


def test_leave_one_group_out_drops_training_rows_that_share_a_structure():
    metal = ["Cu", "Cu", "Zn", "Zn", "Fe", None]
    structure = ["s1", "s2", "s2", "s3", "s4", "s5"]  # a copper and a zinc row hold the same structure
    found = splits.leave_one_group_out(metal, keep_together=structure)
    assert [s.held_out for s in found] == ["Cu", "Fe", "Zn"]
    copper = found[0]
    assert copper.test.tolist() == [0, 1] and copper.train.tolist() == [3, 4, 5]
    assert copper.n_dropped_from_training == 1  # row 2 shares s2 with a test row
    assert found[1].test.tolist() == [4] and found[1].train.tolist() == [0, 1, 2, 3, 5]
    with pytest.raises(splits.SplitError, match="at least two groups"):
        splits.leave_one_group_out(["Cu", "Cu"])


# ---------------------------------------------------------------- statistics
def test_error_statistics_of_four_rows_by_hand():
    reference = [1.0, 2.0, 3.0, 4.0]
    predicted = [1.0, 3.0, 2.0, 6.0]  # errors 0, +1, -1, +2
    found = metrics.regression_metrics(predicted, reference, min_rows=4, n_resamples=200)
    assert found["n"] == 4 and found["n_without"] == 0
    assert found["mae"]["value"] == 1.0  # (0 + 1 + 1 + 2) / 4
    assert found["rmse"]["value"] == pytest.approx(math.sqrt(6 / 4), abs=1e-4)
    assert found["signed_error"]["value"] == 0.5  # predicted minus reference: too large on average
    assert found["r2"]["value"] == pytest.approx(1 - 6 / 5, abs=1e-4)  # SS_res 6, SS_tot 5
    assert found["spearman"]["value"] == 0.8  # ranks (1, 3, 2, 4) against (1, 2, 3, 4)
    # deviations (-2, 0, -1, 3) and (-1.5, -0.5, 0.5, 1.5): 7 / sqrt(14 * 5)
    assert found["pearson"]["value"] == pytest.approx(7 / math.sqrt(70), abs=1e-4)
    assert found["mae"]["ci_low"] <= 1.0 <= found["mae"]["ci_high"]
    assert found["ci"] == {"level": 0.95, "method": "percentile bootstrap over rows", "n_resamples": 200}


def test_a_statistic_is_refused_below_the_minimum_number_of_rows():
    found = metrics.regression_metrics([1.0, 2.0, np.nan], [1.0, 2.5, 3.0])
    assert found == {"n": 2, "n_without": 1, "refused": "n = 2 is below the minimum of 10 rows"}
    by_group = metrics.grouped_metrics(
        [1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 6.0], ["Cu", "Cu", "Cu", "Zn", None], min_rows=3
    )
    assert list(by_group) == ["(missing)", "Cu", "Zn"]
    assert by_group["Cu"]["n"] == 3 and by_group["Cu"]["mae"]["value"] == 0.0
    assert by_group["Zn"] == {"n": 1, "n_without": 0, "refused": "n = 1 is below the minimum of 3 rows"}


def test_a_statistic_that_is_not_defined_is_none():
    found = metrics.regression_metrics([1.0, 1.0, 1.0], [1.0, 2.0, 3.0], min_rows=3, n_resamples=50)
    assert found["pearson"] == {"value": None, "ci_low": None, "ci_high": None}  # constant prediction
    assert found["spearman"]["value"] is None and found["mae"]["value"] == 1.0
    constant_labels = metrics.regression_metrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0], min_rows=3, n_resamples=50)
    assert constant_labels["r2"]["value"] is None
    assert metrics.tidy(float("nan")) is None and metrics.tidy(-0.00001) == 0.0


def test_the_bootstrap_is_reproducible_and_contains_the_value():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    p = y + rng.normal(scale=0.5, size=200)
    first = metrics.regression_metrics(p, y, n_resamples=300, seed=5)
    assert first == metrics.regression_metrics(p, y, n_resamples=300, seed=5)
    assert first["mae"]["ci_low"] < first["mae"]["value"] < first["mae"]["ci_high"]
    assert 0.3 < first["mae"]["value"] < 0.5  # E|N(0, 0.5)| = 0.5 * sqrt(2 / pi) = 0.399


def test_the_vectorised_bootstrap_equals_the_statistic_applied_to_each_resample():
    """The six statistics are computed for all resamples at once; a wrapped copy goes one by one."""
    rng = np.random.default_rng(1)
    y = np.round(rng.normal(size=25), 1)  # rounded: ties, so that average ranks matter
    p = np.round(y + rng.normal(scale=0.5, size=25), 1)
    for name, statistic in metrics.STATISTICS.items():
        fast = metrics.bootstrap_interval(statistic, p, y, n_resamples=300, seed=3)
        slow = metrics.bootstrap_interval(lambda a, b, f=statistic: f(a, b), p, y, n_resamples=300, seed=3)
        assert fast == pytest.approx(slow, rel=1e-12, abs=1e-12), name
    # resamples in which a statistic is not defined are left out; too many of them: no interval
    constant = np.array([1.0, 1.0, 1.0, 2.0])
    assert metrics.bootstrap_interval(metrics.pearson, constant, constant, n_resamples=200) is None
    assert metrics.bootstrap_interval(metrics.mae, [1.0], [2.0]) is None


def test_comparison_with_a_baseline_on_the_same_rows():
    reference = np.arange(12.0)
    model = reference + 0.1
    baseline = np.full(12, reference.mean())
    partly = np.where(np.arange(12) < 2, np.nan, reference)  # predicts ten of the twelve rows
    found = metrics.compare_models(
        {"model": model, "mean": baseline, "partly": partly}, reference, main="model", n_resamples=200
    )
    assert found["n"] == 10  # only the rows every predictor has
    assert (
        found["models"]["model"]["mae"]["value"] == 0.1 and found["models"]["partly"]["mae"]["value"] == 0.0
    )
    difference = found["absolute_error_difference"]["model_minus_mean"]
    assert difference["value"] < 0 and difference["interval_excludes_zero"] is True
    same = metrics.paired_error_difference(model, model, reference, n_resamples=100)
    assert same["value"] == 0.0 and same["interval_excludes_zero"] is False
    assert "refused" in metrics.paired_error_difference(model[:3], baseline[:3], reference[:3])


def test_threshold_classification_counts():
    reference = [0.1, 0.2, 0.3, 0.9, 1.5, 2.0]
    predicted = [0.2, 0.7, 0.4, 0.3, 1.0, 2.5]
    half, one, none = metrics.threshold_classification(predicted, reference, [0.5, 1.0, 0.05], min_rows=6)
    # below 0.5: labels 3 positive; flagged 0.2, 0.4, 0.3 -> tp 2 (rows 1, 3), fp 1 (row 4), fn 1
    assert (half["tp"], half["fp"], half["fn"], half["tn"]) == (2, 1, 1, 2)
    assert half["recall"]["value"] == 0.6667 and half["precision"]["value"] == 0.6667
    assert half["specificity"]["value"] == 0.6667 and half["n_positive"] == 3 and half["n_flagged"] == 3
    assert (one["tp"], one["fp"], one["fn"], one["tn"]) == (4, 0, 0, 2)
    assert none["n_flagged"] == 0 and none["precision"]["value"] is None  # nothing to be precise about
    refused = metrics.threshold_classification(predicted, reference, [0.5])
    assert refused[0]["refused"] == "n = 6 is below the minimum of 10 rows" and "tp" not in refused[0]


def test_spread_against_error():
    reference = np.zeros(10)
    predicted = np.arange(1.0, 11.0)  # absolute errors 1 ... 10
    spread = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 5.0, 5.0])
    found = metrics.spread_error_relation(predicted, reference, spread, n_resamples=200)
    # within 1 spread: errors 1, 2 (<= 2) -> 2 rows; within 2 spreads: 1-4 (<= 4) and 6-10 (<= 10) -> 9 rows
    assert [w["k"] for w in found["within"]] == [2, 9] and found["within"][0]["n"] == 10
    assert found["spearman_spread_vs_absolute_error"]["value"] == pytest.approx(0.8704, abs=1e-4)
    assert found["mean_spread"] == 3.5 and found["mean_absolute_error"] == 5.5
    assert "refused" in metrics.spread_error_relation(predicted[:5], reference[:5], spread[:5])


def test_duplicates_without_identity_columns_stay_on_one_side_of_a_split():
    from mofsift.predict.dataset import build_dataset
    from mofsift.predict.evaluation import make_splits
    from predict_helpers import TARGET, synthetic_table

    one = synthetic_table(40, unlabelled=0)
    two = one.copy()
    two.index = pd.Index([f"copy{i}" for i in range(40)], name="id")
    data = build_dataset(pd.concat([one, two]), TARGET, "eV")
    assert data.structure_columns == ()
    for part in make_splits(data, np.arange(80), "random", folds=4):
        assert not {i % 40 for i in part.train} & {i % 40 for i in part.test}
