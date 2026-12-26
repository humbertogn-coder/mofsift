#!/usr/bin/env python3
"""Random choice, a frozen model and a retrained model at equal budget, on SYNTHETIC pools.

    python examples/advanced_campaign/compare_strategies.py [--pools 20] [--out FILE.json]

Every pool has 150 candidates whose outcomes are all known, which a real campaign never has. The three
strategies start from the same training table and the same pool and spend the same number of
calculations; a failed calculation uses up its place. In a round a strategy sees the first training
table and the outcomes of its own earlier rounds, and nothing else.

The unit of the comparison is the pool: differences are taken within a pool, and the interval is a
bootstrap over pools. The answer belongs to the invented rule of ``synthetic.py``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import synthetic

from mofsift.predict.dataset import build_dataset
from mofsift.predict.models import ModelSpec
from mofsift.predict.train import train
from mofsift.select.strategies import greedy, random_scores

STRATEGIES = ("random", "frozen", "retrained")
POOL, ROUNDS, BATCH, HIT = 150, 4, 8, 1.1
FAILS = 0.2
MODEL = ModelSpec(kind="extra_trees", n_members=1, n_estimators=80)


def features(table: pd.DataFrame) -> np.ndarray:
    return build_dataset(table, synthetic.TARGET, "eV").features.to_numpy(dtype=float)


def fitted(table: pd.DataFrame):
    return train(build_dataset(table, synthetic.TARGET, "eV"), MODEL, applicability=(), seed=0).model


def one_pool(seed: int, misplaced: bool) -> dict[str, dict[str, float]]:
    base = synthetic.rows(160, seed=10_000 + seed, misplaced=misplaced)
    pool = synthetic.rows(POOL, seed=20_000 + seed, misplaced=False)
    truth = pool[synthetic.TARGET].to_numpy()
    open_shell = pool["metal"].isin(synthetic.OPEN_SHELL).to_numpy()
    fails = open_shell & (np.random.default_rng(30_000 + seed).random(POOL) < FAILS)
    x = features(pool)
    frozen = fitted(base)
    out = {}
    for strategy in STRATEGIES:
        taken = np.zeros(POOL, dtype=bool)
        model = frozen
        for number in range(ROUNDS):
            if strategy == "random":
                score = random_scores(list(pool.index), seed * 100 + number)
            else:
                if strategy == "retrained" and number:
                    model = fitted(pd.concat([base, pool[taken & ~fails]]))
                score = greedy(model.predict(x).mean)
            order = np.lexsort((np.arange(POOL), score, taken))  # untouched rows first, best score first
            taken[order[:BATCH]] = True
        found = taken & ~fails
        rest = ~taken
        out[strategy] = {
            "hits": int((truth[found] < HIT).sum()),
            "failed": int((taken & fails).sum()),
            "calculations": int(taken.sum()),
            "error_on_the_rest_eV": float(np.abs(model.predict(x[rest]).mean - truth[rest]).mean())
            if strategy != "random"
            else None,
        }
    out["pool"] = {"hits_in_the_pool": int((truth[~fails] < HIT).sum())}
    return out


def interval(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (5000, len(values)))].mean(axis=1)
    return [round(float(q), 2) for q in np.quantile(means, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pools", type=int, default=20)
    parser.add_argument("--out")
    args = parser.parse_args()
    report = {
        "data": "SYNTHETIC",
        "pools": args.pools,
        "calculations_per_strategy_and_pool": ROUNDS * BATCH,
        "training_table_follows_the_pool": compare(args.pools, misplaced=False),
        "training_table_wrong_for_two_metals": compare(args.pools, misplaced=True),
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=1)


def compare(pools: int, *, misplaced: bool) -> dict:
    runs = [one_pool(seed, misplaced) for seed in range(pools)]
    hits = {s: np.array([r[s]["hits"] for r in runs], dtype=float) for s in STRATEGIES}
    return {
        "mean_hits_in_a_pool": round(float(np.mean([r["pool"]["hits_in_the_pool"] for r in runs])), 1),
        "mean_hits_found": {s: round(float(v.mean()), 2) for s, v in hits.items()},
        "mean_failed_calculations": {
            s: round(float(np.mean([r[s]["failed"] for r in runs])), 1) for s in STRATEGIES
        },
        "difference_in_hits": {
            f"{a}_minus_{b}": {
                "mean": round(float((hits[a] - hits[b]).mean()), 2),
                "interval_95": interval(hits[a] - hits[b]),
            }
            for a, b in (("frozen", "random"), ("retrained", "random"), ("retrained", "frozen"))
        },
        "mean_error_on_the_rows_left_eV": {
            s: round(float(np.mean([r[s]["error_on_the_rest_eV"] for r in runs])), 3)
            for s in ("frozen", "retrained")
        },
    }


if __name__ == "__main__":
    main()
