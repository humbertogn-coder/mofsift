"""The walk that chooses a batch: caps, forced rows, budget, and the reason for every row."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from mofsift.select.batch import BUDGET, CAP, FORCED, FULL, RANKED, BatchError, choose_batch

RANKING = ["a", "b", "c", "d", "e", "f"]
METAL = {"a": "Fe", "b": "Fe", "c": "Fe", "d": "Co", "e": "Co", "f": "Zn"}
NET = {"a": "pcu", "b": "cds", "c": "cds", "d": "cds", "e": "pcu", "f": "pcu"}


def test_without_constraints_the_best_rows_are_taken_in_order():
    batch = choose_batch(RANKING, batch_size=3)
    assert batch.picked == ["a", "b", "c"] and batch.complete
    assert [batch.outcomes[r].kind for r in RANKING] == [RANKED] * 3 + [FULL] * 3
    assert batch.outcomes["d"].detail == "3 of 3" and batch.cost is None


def test_a_cap_passes_a_row_over_and_the_walk_goes_on():
    batch = choose_batch(RANKING, batch_size=4, caps={"metal": 2}, groups={"metal": METAL})
    assert batch.picked == ["a", "b", "d", "e"]
    assert batch.outcomes["c"].kind == CAP and batch.outcomes["c"].detail == "metal = Fe: 2 of 2"
    assert batch.outcomes["f"].kind == FULL
    assert batch.counts == {"metal": {"Co": 2, "Fe": 2}}


def test_caps_on_several_columns_all_apply_and_all_are_named():
    batch = choose_batch(
        RANKING, batch_size=4, caps={"metal": 1, "net": 1}, groups={"metal": METAL, "net": NET}
    )
    # a (Fe, pcu); b: Fe full; c: Fe full; d (Co, cds); e: Co and pcu full; f: pcu full
    assert batch.picked == ["a", "d"] and not batch.complete
    assert batch.outcomes["e"] == type(batch.outcomes["e"])(CAP, "metal = Co: 1 of 1; net = pcu: 1 of 1")
    assert batch.outcomes["f"].detail == "net = pcu: 1 of 1"
    assert FULL not in {o.kind for o in batch.outcomes.values()}  # the batch never filled


def test_forced_rows_come_first_count_toward_the_caps_and_are_not_tested():
    batch = choose_batch(
        RANKING, batch_size=4, caps={"metal": 2}, groups={"metal": METAL}, forced=["c", "b", "a"]
    )
    # three forced Fe rows exceed the cap of 2: they are taken all the same, and no other Fe row can follow
    assert batch.picked == ["c", "b", "a", "d"]
    assert [batch.outcomes[r].kind for r in ("c", "b", "a", "d")] == [FORCED, FORCED, FORCED, RANKED]
    assert batch.counts["metal"] == {"Co": 1, "Fe": 3}
    # a forced row need not be in the ranking
    outside = choose_batch(["a", "b"], batch_size=2, forced=["z"])
    assert outside.picked == ["z", "a"] and outside.outcomes["b"].kind == FULL


def test_forced_rows_alone_can_fill_the_batch():
    batch = choose_batch(RANKING, batch_size=2, forced=["e", "f"])
    assert batch.picked == ["e", "f"]
    assert all(batch.outcomes[r].kind == FULL for r in "abcd")


def test_the_budget_passes_over_rows_that_do_not_fit():
    cost = {"a": 60.0, "b": 50.0, "c": 30.0, "d": 20.0, "e": 10.0, "f": 5.0}
    batch = choose_batch(RANKING, batch_size=4, cost=cost, budget=100.0, unit="core_h")
    # a (60); b would give 110; c (90); d would give 110; e (100); f does not fit any more
    assert batch.picked == ["a", "c", "e"] and not batch.complete
    assert batch.cost == 100.0 and batch.n_without_cost == 0
    assert batch.outcomes["b"].kind == BUDGET
    assert batch.outcomes["b"].detail == "cost 50 core_h, 40 of 100 core_h left"
    assert batch.outcomes["f"].detail == "cost 5 core_h, 0 of 100 core_h left"


def test_forced_rows_count_toward_the_budget_and_are_not_tested_against_it():
    cost = {"a": 60.0, "b": 50.0, "c": 30.0}
    batch = choose_batch(["a", "b", "c"], batch_size=3, forced=["a", "b"], cost=cost, budget=100.0)
    assert batch.picked == ["a", "b"] and batch.cost == 110.0  # the forced rows exceed the budget
    assert batch.outcomes["c"].kind == BUDGET


def test_without_a_budget_the_cost_is_summed_over_the_rows_that_have_one():
    batch = choose_batch(["a", "b", "c"], batch_size=3, cost={"a": 1.5, "b": float("nan")})
    assert batch.cost == 1.5 and batch.n_without_cost == 2  # never counted as zero silently


def test_what_cannot_be_checked_is_an_error():
    with pytest.raises(BatchError, match="no value in the capped column metal"):
        choose_batch(["a", "x"], batch_size=2, caps={"metal": 1}, groups={"metal": METAL})
    with pytest.raises(BatchError, match="forced row z has no cost"):
        choose_batch(["a"], batch_size=2, forced=["z"], cost={"a": 1.0}, budget=5.0)
    with pytest.raises(BatchError, match="row b has no cost"):
        choose_batch(["a", "b"], batch_size=2, cost={"a": 1.0}, budget=5.0)
    with pytest.raises(BatchError, match="twice in the ranking"):
        choose_batch(["a", "a"], batch_size=2)
    with pytest.raises(BatchError, match="twice among the forced"):
        choose_batch(["a"], batch_size=2, forced=["b", "b"])
    with pytest.raises(BatchError, match="at least 1"):
        choose_batch(["a"], batch_size=0)


def test_reorder_is_asked_before_every_pick_with_what_was_chosen():
    calls = []

    def worst_first(remaining, picked):
        calls.append((tuple(remaining), tuple(picked)))
        return sorted(remaining, reverse=True)

    batch = choose_batch(["a", "b", "c", "d"], batch_size=2, reorder=worst_first)
    assert batch.picked == ["d", "c"]
    assert calls == [(("a", "b", "c", "d"), ()), (("c", "b", "a"), ("d",))]
    assert {batch.outcomes[r].kind for r in ("a", "b")} == {FULL}


# ---------------------------------------------------------------- the reference algorithm
def _reference_select_batch(rows, n, max_per_topology, max_per_metal, forced, max_per_substituent):
    """The selection of the reference study, transcribed from ``select_batch`` in
    ``src/mofal/acquisition.py`` (lines 28-61; MIT licence, Guerrero Navarro, Ghotbi, Balbuena).

    ``rows`` is a list of dicts with name, score, topology, metal, substituent; unique scores.
    """
    picked, topo_c, metal_c, sub_c = [], Counter(), Counter(), Counter()
    by_name = {r["name"]: r for r in rows}
    for name in forced:
        if name in by_name:
            r = by_name[name]
            picked.append(name)
            topo_c[r["topology"]] += 1
            metal_c[r["metal"]] += 1
            sub_c[r["substituent"]] += 1
    for r in sorted(rows, key=lambda r: r["score"]):
        if len(picked) >= n:
            break
        if r["name"] in picked:
            continue
        if topo_c[r["topology"]] >= max_per_topology or metal_c[r["metal"]] >= max_per_metal:
            continue
        if sub_c[r["substituent"]] >= max_per_substituent:
            continue
        picked.append(r["name"])
        topo_c[r["topology"]] += 1
        metal_c[r["metal"]] += 1
        sub_c[r["substituent"]] += 1
    return picked


def test_the_walk_is_the_selection_of_the_reference_study_on_random_pools():
    rng = np.random.default_rng(20261224)
    for _ in range(300):
        size = int(rng.integers(5, 40))
        rows = [
            {
                "name": f"r{i:02d}",
                "score": float(score),
                "topology": str(rng.choice(["pcu", "cds", "bcu", "dia"])),
                "metal": str(rng.choice(["Fe", "Co", "Cu", "Zn", "Mn"])),
                "substituent": str(rng.choice(["H", "F4", "NH2"])),
            }
            for i, score in enumerate(rng.permutation(size))
        ]
        n = int(rng.integers(1, 12))
        caps = {k: int(rng.integers(1, 5)) for k in ("topology", "metal", "substituent")}
        forced = [
            str(x) for x in rng.choice([r["name"] for r in rows], int(rng.integers(0, 3)), replace=False)
        ]
        forced = forced[:n]
        expected = _reference_select_batch(
            rows, n, caps["topology"], caps["metal"], forced, caps["substituent"]
        )
        batch = choose_batch(
            [r["name"] for r in sorted(rows, key=lambda r: r["score"])],
            batch_size=n,
            caps=caps,
            groups={k: {r["name"]: r[k] for r in rows} for k in caps},
            forced=forced,
        )
        assert batch.picked == expected
