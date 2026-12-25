"""The selection strategies, on numbers that can be checked by hand."""

from __future__ import annotations

import numpy as np
import pytest

from mofsift.select import strategies as s

NAN = float("nan")


def test_every_strategy_of_the_config_states_a_direction():
    from typing import get_args

    from mofsift.select.config import Strategy

    assert set(s.DIRECTIONS) == set(get_args(Strategy))
    assert s.DIRECTIONS["greedy"] is None  # the direction of the column, given by the user
    assert {name for name, d in s.DIRECTIONS.items() if d == s.MAXIMISE} == {"ucb", "maxmin", "per_cost"}
    assert all(d in (s.MINIMISE, s.MAXIMISE) for name, d in s.DIRECTIONS.items() if name != "greedy")


def test_greedy_is_the_column_and_keeps_missing_values_missing():
    out = s.greedy([0.5, NAN, 0.1])
    assert out[0] == 0.5 and np.isnan(out[1]) and out[2] == 0.1


def test_confidence_bounds():
    mean, spread = [1.0, 0.8, 0.4], [0.5, 0.1, NAN]
    assert s.lower_confidence_bound(mean, spread)[:2] == pytest.approx([0.5, 0.7])
    assert s.lower_confidence_bound(mean, spread, kappa=2.0)[:2] == pytest.approx([0.0, 0.6])
    assert s.upper_confidence_bound(mean, spread)[:2] == pytest.approx([1.5, 0.9])
    # kappa 0 is the greedy rule on the mean, but a row without a spread still has no bound
    assert s.lower_confidence_bound(mean, spread, kappa=0.0)[:2] == pytest.approx([1.0, 0.8])
    assert np.isnan(s.lower_confidence_bound(mean, spread)[2])
    assert np.isnan(s.upper_confidence_bound(mean, spread)[2])


def test_random_scores_depend_on_the_seed_and_the_set_of_ids_only():
    ids = ["c", "a", "b", "d"]
    first = dict(zip(ids, s.random_scores(ids, 7), strict=True))
    again = dict(zip(sorted(ids), s.random_scores(sorted(ids), 7), strict=True))
    assert first == again  # the order of the rows does not matter
    assert all(0.0 <= v < 1.0 for v in first.values()) and len(set(first.values())) == 4
    other = dict(zip(ids, s.random_scores(ids, 8), strict=True))
    assert other != first
    # the numbers are those of numpy's default generator for the IDs in sorted order
    assert [first[i] for i in sorted(ids)] == list(np.random.default_rng(7).random(4))
    with pytest.raises(ValueError, match="unique"):
        s.random_scores(["a", "a"], 1)


def test_per_cost_is_benefit_over_cost_and_refuses_a_negative_benefit():
    out = s.per_cost([1.0, 2.0, 3.0, NAN], [2.0, 4.0, 0.0, 1.0])
    assert out[:2] == pytest.approx([0.5, 0.5])
    assert np.isnan(out[2]) and np.isnan(out[3])  # no positive cost, no benefit: no score
    with pytest.raises(ValueError, match="never negative"):
        s.per_cost([0.5, -0.1], [1.0, 1.0])


def test_the_acquisition_score_of_the_study():
    labels = {"pcu": 3, "cds": 1}
    mean, spread = [0.7, 0.7, 0.7, 0.7], [0.2, 0.2, 0.2, 0.2]
    groups, ood = ["pcu", "new", "cds", "pcu"], [True, False, False, False]
    out = s.mofal_acquisition(mean, spread, groups, ood, labels)
    assert out[0] == pytest.approx(0.7 - 0.2 - 0.3 / 3 + 0.5)  # 0.9
    assert out[1] == pytest.approx(0.7 - 0.2 - 0.3)  # a group without labels: the full bonus
    assert out[2] == pytest.approx(out[1])  # one label gives the same bonus as none: max(1, N)
    assert out[3] == pytest.approx(0.4)
    other = s.mofal_acquisition(mean, spread, groups, ood, labels, kappa=2.0, alpha=0.6, beta=0.0)
    assert other[0] == pytest.approx(0.7 - 0.4 - 0.2) and other[1] == pytest.approx(0.7 - 0.4 - 0.6)


def test_the_acquisition_score_does_not_read_a_missing_value_as_zero():
    import pandas as pd

    out = s.mofal_acquisition(
        [0.7, 0.7, NAN, 0.7],
        [0.2, 0.2, 0.2, NAN],
        ["pcu", None, "pcu", "pcu"],
        [pd.NA, False, False, False],
        {},
    )
    assert np.isnan(out).all()  # no flag, no group, no mean, no spread
    # text is not a flag: "False" would count as true
    with pytest.raises(ValueError, match="must be true or false, not 'False'"):
        s.mofal_acquisition([0.7], [0.2], ["pcu"], ["False"], {})
    assert s.mofal_acquisition([0.7, 0.7], [0.2, 0.2], ["pcu", "pcu"], [1, 0], {}) == pytest.approx(
        [0.7, 0.2]
    )


def test_standardise():
    column = [[1.0], [2.0], [3.0]]
    assert s.standardise(column, "zscore")[:, 0] == pytest.approx([-1.224744871, 0.0, 1.224744871])
    assert s.standardise(column, "range")[:, 0] == pytest.approx([0.0, 0.5, 1.0])
    assert s.standardise(column, "none")[:, 0] == pytest.approx([1.0, 2.0, 3.0])
    constant = s.standardise([[5.0, 1.0], [5.0, 3.0]], "zscore")
    assert constant[:, 0].tolist() == [0.0, 0.0] and constant[:, 1] == pytest.approx([-1.0, 1.0])
    with pytest.raises(ValueError, match="missing"):
        s.standardise([[1.0], [NAN]], "zscore")
    with pytest.raises(ValueError, match="unknown scaling"):
        s.standardise(column, "robust")


def test_weighted_sum_with_the_range_normalisation():
    # A is minimised, B maximised. Scaled so that 0 is the best and 1 the worst value:
    # A: 1, 2, 3 -> 0, 0.5, 1;   B: 10, 30, 20 -> 1, 0, 0.5
    objectives = [[1.0, 10.0], [2.0, 30.0], [3.0, 20.0]]
    out = s.weighted_sum(objectives, ["minimise", "maximise"], [1.0, 3.0])
    assert out == pytest.approx([(0 + 3 * 1) / 4, (0.5 + 0) / 4, (1 + 3 * 0.5) / 4])
    # equal weights: the middle row is the best compromise
    assert np.argmin(s.weighted_sum(objectives, ["minimise", "maximise"], [1.0, 1.0])) == 1
    # without normalisation the sum is taken on the raw (oriented) values
    raw = s.weighted_sum(objectives, ["minimise", "maximise"], [1.0, 1.0], "none")
    assert raw == pytest.approx([(1 - 10) / 2, (2 - 30) / 2, (3 - 20) / 2])
    with pytest.raises(ValueError, match="positive"):
        s.weighted_sum(objectives, ["minimise", "maximise"], [1.0, 0.0])
    with pytest.raises(ValueError, match="missing"):
        s.weighted_sum([[1.0, NAN]], ["minimise", "maximise"], [1.0, 1.0])
    with pytest.raises(ValueError, match="direction"):
        s.weighted_sum(objectives, ["minimise", "down"], [1.0, 1.0])


def test_pareto_fronts():
    points = [[1, 5], [2, 2], [5, 1], [3, 3], [4, 4], [2, 2]]
    fronts = s.pareto_fronts(points, ["minimise", "minimise"])
    # (3, 3) is dominated by (2, 2) only; (4, 4) also by (3, 3); equal rows share a front
    assert fronts.tolist() == [1, 1, 1, 2, 3, 1]
    # maximising both turns the order of the diagonal around
    assert s.pareto_fronts(points, ["maximise", "maximise"]).tolist() == [1, 3, 1, 2, 1, 3]
    # one objective: the fronts are the dense ranks
    assert s.pareto_fronts([[3.0], [1.0], [2.0], [1.0]], ["minimise"]).tolist() == [3, 1, 2, 1]
    assert s.pareto_fronts(np.zeros((0, 2)), ["minimise", "minimise"]).tolist() == []


def test_pareto_fronts_agree_with_peeling_the_fronts_one_by_one():
    rng = np.random.default_rng(3)
    points = rng.integers(0, 7, size=(300, 3)).astype(float)  # a coarse grid: many equal rows
    directions = ["minimise", "maximise", "minimise"]
    oriented = points * np.array([1.0, -1.0, 1.0])

    def dominates(a, b):
        return (a <= b).all() and (a < b).any()

    # the definition, literally: remove the rows nothing dominates, number them, repeat
    expected = np.zeros(len(points), dtype=int)
    remaining, number = list(range(len(points))), 0
    while remaining:
        number += 1
        free = [i for i in remaining if not any(dominates(oriented[j], oriented[i]) for j in remaining)]
        expected[free] = number
        remaining = [i for i in remaining if i not in set(free)]
    assert s.pareto_fronts(points, directions).tolist() == expected.tolist()
    assert number > 3


def test_distances_of_the_max_min_criterion():
    features = [[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]]
    assert s.distance_to_nearest(features, [0]).tolist() == [0.0, 5.0, 10.0]
    assert s.distance_to_nearest(features, [0, 2]).tolist() == [0.0, 5.0, 0.0]
    assert np.isnan(s.distance_to_nearest(features, [])).all()  # nothing chosen: not defined
    assert s.distance_to_centre(features).tolist() == [5.0, 0.0, 5.0]
