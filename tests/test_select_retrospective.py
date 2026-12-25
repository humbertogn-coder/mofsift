"""The retrospective comparison of selection rules (``benchmarks/mof45/selection_retrospective.py``).

The statistics are tested on pools small enough to work out by hand, and the whole analysis on
the **synthetic** archive of ``select_helpers`` with invented outcomes. The run on the real data
is behind the marker ``reference`` and is compared with the committed result file.
"""

from __future__ import annotations

import importlib
import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest

from bench_helpers import ROOT, git, import_mof45, reference_checkout
from select_helpers import RULES, write_archive

retro = importlib.import_module("selection_retrospective")  # bench_helpers put its folder on the path
archive = importlib.import_module("replay_selection")

RESULT = ROOT / "docs" / "data" / retro.RESULT_NAME

# five frameworks, two of them hits; groups a, a, b, b, c
HITS = np.array([1.0, 0.0, 1.0, 0.0, 0.0])
COST = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
GROUPS = {"g": ["a", "a", "b", "b", "c"]}
NAMES = ["f0", "f1", "f2", "f3", "f4"]
OUTCOMES = {"hits": HITS, "core_h": COST}


def test_the_hypergeometric_distribution():
    pmf = retro.hypergeometric_pmf(5, 2, 2)
    assert pmf == pytest.approx({0: 0.3, 1: 0.6, 2: 0.1})
    assert sum(x * p for x, p in pmf.items()) == pytest.approx(2 * 2 / 5)
    assert retro.tail_at_least(pmf, 1) == pytest.approx(0.7) and retro.tail_at_most(pmf, 1) == pytest.approx(
        0.9
    )
    assert retro.tail_at_least(pmf, 0) == pytest.approx(1.0) and retro.tail_at_least(pmf, 3) == 0.0
    # every row is a success, or the sample is the population: one outcome
    assert retro.hypergeometric_pmf(4, 4, 2) == {2: 1.0} and retro.hypergeometric_pmf(4, 1, 4) == {1: 1.0}
    with pytest.raises(ValueError):
        retro.hypergeometric_pmf(4, 5, 2)


def test_all_batches_and_the_batches_within_caps():
    batches = retro.all_batches(5, 2)
    assert batches.shape == (10, 2) and batches[0].tolist() == [0, 1] and batches[-1].tolist() == [3, 4]
    assert {tuple(b) for b in batches.tolist()} == set(itertools.combinations(range(5), 2))
    allowed = retro.within_caps(batches, GROUPS, {"g": 1})
    assert [tuple(b) for b in batches[~allowed].tolist()] == [(0, 1), (2, 3)]  # two of one group
    assert retro.within_caps(batches, GROUPS, {"g": 2}).all() and retro.within_caps(batches, GROUPS, {}).all()


def test_exact_distributions_over_all_batches_and_within_the_caps():
    summary, per_batch, capped = retro.enumerate_random(OUTCOMES, GROUPS, {"g": 1}, 2, NAMES)
    every, within = summary["any_batch"], summary["within_caps"]
    assert every["batches"] == 10 and within["batches"] == 8 and within["share_of_all_batches"] == 0.8
    # all pairs: the hypergeometric distribution of two hits among five
    assert every["hits"]["batches"] == {"0": 3, "1": 6, "2": 1} and every["hits"]["mean"] == 0.8
    assert every["core_h"]["mean"] == 60.0 and (every["core_h"]["min"], every["core_h"]["max"]) == (
        30.0,
        90.0,
    )
    # without (f0, f1) and (f2, f3): hits 2, 1, 1, 1, 0, 0, 1, 0 and costs 40, 50, 60, 50, 60, 70, 80, 90
    assert within["hits"]["batches"] == {"0": 3, "1": 4, "2": 1} and within["hits"]["mean"] == 0.75
    assert within["hits"]["pmf"] == {"0": 0.375, "1": 0.5, "2": 0.125}
    assert within["core_h"]["mean"] == 62.5 and within["core_h"]["quantiles"]["0.5"] == 60.0
    assert within["core_h"]["sd"] == pytest.approx(np.std([40, 50, 60, 50, 60, 70, 80, 90]), abs=0.05)
    assert within["frameworks_in_every_batch"] == []
    assert len(per_batch["hits"]) == 10 and len(capped["hits"]) == 8
    # where a batch lies: (f0, f2) has two hits and costs 40
    placed = retro.place({"hits": 2, "core_h": 40.0}, capped)
    assert placed == {
        "share_of_batches_with_at_least_as_many_hits": 0.125,
        "share_of_batches_costing_no_more": 0.125,
    }
    assert (
        retro.place({"hits": 0, "core_h": 90.0}, capped)["share_of_batches_with_at_least_as_many_hits"] == 1.0
    )


def test_a_framework_that_the_caps_force_into_every_batch_is_named():
    groups = {"g": ["a", "a", "a", "b"]}
    outcomes = {"hits": np.array([0.0, 0.0, 0.0, 1.0]), "core_h": np.ones(4)}
    summary, _, _ = retro.enumerate_random(outcomes, groups, {"g": 1}, 2, ["a1", "a2", "a3", "b1"])
    assert summary["within_caps"]["batches"] == 3
    assert summary["within_caps"]["frameworks_in_every_batch"] == ["b1"]
    assert summary["within_caps"]["hits"]["batches"] == {"1": 3}  # so every allowed batch has the hit
    assert summary["any_batch"]["hits"]["mean"] == 0.5


def test_the_monte_carlo_of_the_random_walk_agrees_with_all_orders_within_its_error():
    from mofsift.select.batch import choose_batch

    found = retro.random_walks(NAMES, OUTCOMES, GROUPS, {"g": 1}, 2, draws=4000, seed=11)
    assert found["draws"] == 4000 and found["seed"] == 11
    assert found == retro.random_walks(NAMES, OUTCOMES, GROUPS, {"g": 1}, 2, draws=4000, seed=11)
    assert found != retro.random_walks(NAMES, OUTCOMES, GROUPS, {"g": 1}, 2, draws=4000, seed=12)
    assert found["complete_batches"] == {"mean": 1.0, "standard_error": 0.0}  # two rows can always be found
    # the exact value: every one of the 120 orders, walked
    group = dict(zip(NAMES, GROUPS["g"], strict=True))
    exact_hits, exact_cost = [], []
    for order in itertools.permutations(NAMES):
        picked = choose_batch(list(order), batch_size=2, caps={"g": 1}, groups={"g": group}).picked
        exact_hits.append(sum(HITS[NAMES.index(p)] for p in picked))
        exact_cost.append(sum(COST[NAMES.index(p)] for p in picked))
    for name, exact in (("hits", exact_hits), ("core_h", exact_cost)):
        error = found[name]["standard_error"]
        assert 0 < error < 0.5 and abs(found[name]["mean"] - np.mean(exact)) < 4 * error + 0.05
    # three different quantities: any batch 0.8, a uniform draw from the allowed batches 0.75, the walk 23/30
    assert np.mean(exact_hits) == pytest.approx(23 / 30) and np.mean(exact_cost) == pytest.approx(185 / 3)


def test_a_walk_that_the_caps_leave_short_is_counted_as_it_is():
    outcomes = {"hits": np.array([1.0, 1.0, 0.0]), "core_h": np.array([5.0, 5.0, 1.0])}
    found = retro.random_walks(["a1", "a2", "b1"], outcomes, {"g": ["a", "a", "b"]}, {"g": 1}, 3, 200, 1)
    assert found["complete_batches"]["mean"] == 0.0 and found["rows"]["mean"] == 2.0
    assert found["hits"] == {"mean": 1.0, "standard_error": 0.0} and found["core_h"]["mean"] == 6.0


# ---------------------------------------------------------- outcomes of a pool
def _manifest(names, labels, gaps, costs) -> dict:
    """A manifest with the fields the analysis reads; the outcomes are invented."""
    frameworks = []
    for k, name in enumerate(names):
        accepted = bool(labels[k])
        frameworks.append(
            {
                "id": name,
                "split": "iteration_2" if k % 3 == 0 else "pool_completion",
                "label": {
                    "accepted": accepted,
                    "gap_eV": gaps[k] if accepted else None,
                    "run_kind": ("sibling" if k % 4 == 0 else "primary") if accepted else None,
                },
                "failure": None if accepted else {"class": "structural"},
                "cost": {"core_h": costs[k]},
            }
        )
    return {
        "benchmark": {"name": "synthetic"},
        "source": {"commit": "0" * 40},
        "frameworks": frameworks,
    }


def test_outcomes_keep_a_missing_gap_missing_and_count_failed_runs_in_the_cost():
    ranking = pd.DataFrame({"mu": [0.1, 0.2, 0.3]}, index=pd.Index(["x", "y", "z"], name="id"))
    manifest = _manifest(["x", "y", "z"], [True, False, True], [0.3, 0.0, 0.8], [100.0, 900.0, 50.0])
    table = retro.pool_table(ranking, manifest)
    assert table["label"].tolist() == [True, False, True]
    assert pd.isna(table.loc["y", "gap_eV"]) and table.loc["y", "failure_class"] == "structural"
    outcomes = retro.outcome_arrays(table, (0.5, 1.0))
    # y has no label: it is not a framework with a gap below 0.5 eV, whatever number its row held
    assert outcomes["gap_below_0.5_eV"].tolist() == [1.0, 0.0, 0.0]
    assert outcomes["gap_below_1_eV"].tolist() == [1.0, 0.0, 1.0]
    assert outcomes["without_label"].tolist() == [0.0, 1.0, 0.0]
    whole = retro.batch_metrics(outcomes, [0, 1, 2])
    assert whole == {
        "rows": 3,
        "labels": 2,
        "without_label": 1,
        "core_h": 1050.0,  # the failed run is paid for
        "gap_below_0.5_eV": 1,
        "gap_below_1_eV": 2,
        "core_h_per_label": 525.0,
    }
    assert retro.batch_metrics(outcomes, [1])["core_h_per_label"] is None  # no label: no ratio, not zero
    with pytest.raises(retro.RetrospectiveError, match="no outcome in the manifest for z"):
        retro.pool_table(ranking, _manifest(["x", "y"], [True, True], [0.1, 0.2], [1.0, 1.0]))
    outside = _manifest(["x", "y", "z"], [True] * 3, [0.1] * 3, [1.0] * 3)
    outside["frameworks"][0]["split"] = "iteration_0"
    with pytest.raises(retro.RetrospectiveError, match="not a framework of the pool: x"):
        retro.pool_table(ranking, outside)


@pytest.fixture
def synthetic(tmp_path):
    """The synthetic archive and invented outcomes for the pool of its third round."""
    root = tmp_path / "reference"
    batches = write_archive(root)
    tree = import_mof45.open_source(root, worktree=True)
    names = list(archive.read_frame(tree, "data/al/iter2/acquisition_ranking.csv").index)
    rng = np.random.default_rng(7)
    labels = rng.random(len(names)) < 0.85
    manifest = _manifest(
        names, labels, rng.uniform(0.0, 2.0, len(names)).round(3).tolist(), [100.0] * len(names)
    )
    return root, manifest, batches, names


def test_the_analysis_of_a_synthetic_pool(synthetic, tmp_path):
    root, manifest, batches, names = synthetic
    tree = import_mof45.open_source(root, worktree=True)
    result = retro.analyse(tree, manifest, draws=300, seed=3)
    size, n = RULES[2]["n"], len(names)
    assert result["settings"]["batch_size"] == size and result["pool"]["frameworks"] == n
    assert result["settings"]["caps"] == {"topology": 4, "metal": 2, "substituent": 4}
    within, free = result["strategies_within_caps"], result["strategies_without_caps"]
    assert set(within) == set(free) == {"acquisition", "greedy_mean", "lcb"}
    assert within["acquisition"]["batch"] == batches[2]  # the rule of the study gives the archived batch
    for block in (within, free):
        for found in block.values():
            assert found["rows"] == len(found["batch"]) == found["labels"] + found["without_label"]
            assert found["core_h"] == 100.0 * found["rows"] and found["complete"] == (found["rows"] == size)
            assert found["gap_below_0.5_eV"] <= found["gap_below_1_eV"] <= found["labels"]
    # without caps the greedy rule takes the lowest predictions, whatever their groups
    table = archive.read_frame(tree, "data/al/iter2/acquisition_ranking.csv")
    assert free["greedy_mean"]["batch"] == list(table.sort_values("mu").index[:size])
    random = result["random"]
    assert random["batches_of_this_size"] == math.comb(n, size) == random["any_batch"]["batches"]
    for name, hyper in random["hypergeometric"].items():
        # the enumeration and the closed form are two routes to the same expectation
        assert random["any_batch"][name]["mean"] == pytest.approx(hyper["expected"], abs=1e-4)
        assert hyper["expected"] == pytest.approx(size * hyper["in_pool"] / n, abs=1e-4)
    assert 0 < random["within_caps"]["batches"] < random["any_batch"]["batches"]
    assert random["any_batch"]["core_h"]["mean"] == 100.0 * size
    assert random["walk_under_caps"]["draws"] == 300 and random["walk_under_caps"]["seed"] == 3
    test = result["prospective_test_of_the_study"]["gap_below_0.5_eV"]
    assert test["in_selected_batch"] == within["acquisition"]["gap_below_0.5_eV"]
    assert test["expected_at_random"] == pytest.approx(size * test["in_pool"] / n, abs=1e-4)
    assert 0.0 <= test["probability_random_at_least_as_many"] <= 1.0
    shares = within["acquisition"]["among_batches_within_caps"]
    assert all(0.0 <= value <= 1.0 for value in shares.values())
    assert result["pool"]["labels"] + result["pool"]["without_label"] == n
    # the same inputs give the same bytes; the tables can be printed
    assert import_mof45.to_json(result) == import_mof45.to_json(
        retro.analyse(tree, manifest, draws=300, seed=3)
    )
    tables = retro.markdown_tables(result)
    assert set(tables) == {"strategies", "without_caps", "within_caps", "walk"}
    assert (
        "| `acquisition` |" in tables["strategies"] and "random batch within the caps" in tables["strategies"]
    )


def test_above_the_bound_nothing_is_enumerated_and_the_result_says_so(synthetic):
    root, manifest, _, _ = synthetic
    tree = import_mof45.open_source(root, worktree=True)
    result = retro.analyse(tree, manifest, draws=50, seed=1, max_batches=10)
    random = result["random"]
    assert random["any_batch"] is None and random["within_caps"] is None
    assert "exceed the limit of 10" in random["not_enumerated"]
    assert random["hypergeometric"]["labels"]["expected"] > 0  # the closed form needs no enumeration
    assert random["walk_under_caps"]["draws"] == 50
    assert "among_batches_within_caps" not in result["strategies_within_caps"]["acquisition"]
    assert set(retro.markdown_tables(result)) == {"strategies", "without_caps", "walk"}


def test_the_command_writes_the_result_and_reports_what_it_cannot_do(synthetic, tmp_path, capsys):
    root, manifest, _, _ = synthetic
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "out"
    arguments = ["--source", str(root), "--worktree", "--manifest", str(path)]
    assert retro.main([*arguments, "--draws", "100", "--out", str(out)]) == 0
    written = json.loads((out / retro.RESULT_NAME).read_text(encoding="utf-8"))
    assert written["random"]["walk_under_caps"]["draws"] == 100
    assert "<!-- table:strategies -->" in capsys.readouterr().out
    manifest["frameworks"].pop()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert retro.main(arguments) == 1
    assert "no outcome in the manifest" in capsys.readouterr().err


# ------------------------------------------------------------ the real pool
def test_the_committed_result_says_what_the_documentation_says():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    pool, random = result["pool"], result["random"]
    assert (pool["frameworks"], pool["labels"], pool["without_label"]) == (26, 24, 2)
    assert pool["gap_below_0.5_eV"] == 10 and pool["gap_below_1_eV"] == 19
    assert random["batches_of_this_size"] == 1562275 and random["within_caps"]["batches"] == 2022
    # the prospective test of the study, derived again: 3 against 3.08 expected at random
    test = result["prospective_test_of_the_study"]["gap_below_0.5_eV"]
    assert (test["in_selected_batch"], test["expected_at_random"]) == (3, 3.0769)
    assert test["probability_random_at_least_as_many"] == pytest.approx(0.6879, abs=1e-4)
    within = result["strategies_within_caps"]
    assert [within[name]["gap_below_0.5_eV"] for name in ("acquisition", "greedy_mean", "lcb")] == [3, 3, 3]
    # no rule found more low-gap frameworks than a random batch within the caps holds on average
    assert all(
        found["gap_below_0.5_eV"] < random["within_caps"]["gap_below_0.5_eV"]["mean"]
        for found in within.values()
    )
    assert within["acquisition"]["core_h"] == pool["core_h_selected_batch"] == 3741.0
    assert not within["lcb"]["complete"] and within["lcb"]["rows"] == 6
    page = (ROOT / "docs" / "candidate-selection.md").read_text(encoding="utf-8")
    for table in retro.markdown_tables(result).values():
        assert table in page


@pytest.mark.reference
def test_the_analysis_of_the_reference_reproduces_the_committed_result(tmp_path):
    checkout = reference_checkout()
    assert retro.main(["--source", str(checkout), "--out", str(tmp_path)]) == 0
    assert (tmp_path / retro.RESULT_NAME).read_bytes() == RESULT.read_bytes()
    assert git(checkout, "status", "--short", "--ignored") == ""
