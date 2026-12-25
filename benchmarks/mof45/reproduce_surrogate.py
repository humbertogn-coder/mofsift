#!/usr/bin/env python3
"""Train the surrogate of the reference study again and compare it with its archived predictions.

    python benchmarks/mof45/reproduce_surrogate.py --qmof /path/to/qmof.csv \\
        --source /path/to/MOF_3D_Generator [--out DIR] [--n-jobs 2]

**This script needs the QMOF table** (``qmof.csv``, 20,372 rows in the version the study used;
QMOF Database, https://doi.org/10.6084/m9.figshare.13147324), which is not redistributed with the
reference repository or with mofsift. Nothing is downloaded: the file must be given.

What it does, following ``scripts/05_train_predict.py --iteration 0`` and
``mofal.features.featurize_qmof`` of the reference:

1. **Training table.** Columns ``info.formula``, ``info.natoms``, ``info.pld``, ``info.lcd``,
   ``info.density``, ``info.volume`` and the target ``outputs.pbe.bandgap`` (eV). Numbers that
   cannot be read become missing; rows without a gap or without an atom count are dropped; rows
   with a negative gap are dropped; rows with a missing value in any of the 64 features are
   dropped (``features.py:146-150, 170``). No DFT label of the study is added (iteration 0).
2. **Model.** Feature set ``mofal_c``, preset ``mofal_extra_trees`` (5 x 300 trees, seeds 42, 123,
   456, 789, 2024), applicability rule ``mofal_range`` fitted on the QMOF rows.
3. **Candidates.** ``data/catalogue/passed.csv`` joined with ``zeopp.csv``; density from Zeo++.
4. **Comparison** with ``data/al/iter0/predictions.csv``: ``mu``, ``sigma_tree``, ``sigma_seed``,
   the applicability flag and its reason.

**Tolerance.** Two outcomes count as a reproduction:

``identical_trees``
    ``mu`` and both spreads agree within 1e-9 eV. The ensembles consist of the same trees; what
    remains is the order of floating-point sums. This is expected with the scikit-learn version of
    the study (1.9.1, ``model_info.json``) and the same QMOF file.

``statistically_equivalent``
    The trees differ but the two ensembles are two draws of the same procedure. ExtraTrees draws
    split thresholds and candidate features from a random stream; the same seed gives the same
    trees only if the library consumes that stream in the same way, which scikit-learn does not
    promise across versions. For two independent draws the ensemble means differ, per candidate,
    with a standard deviation of ``sqrt(2 / 1500) * sigma_tree`` (1,500 trees; the archive is
    consistent with independent trees: its mean ``sigma_seed``, 0.026 eV, is close to
    ``sigma_tree / sqrt(300)``, 0.032 eV). Accepted: every ``|mu - mu_archived|`` within 5 of these
    standard deviations and their root mean square at most 1.5; ``sigma_tree`` within 15 %
    (the relative standard error of a standard deviation of 1,500 values is 1.8 %).

In both cases the applicability flags and reasons must be **identical**: they depend on the QMOF
quantiles only, not on any random number. A difference there means another QMOF table.
Anything else is reported as ``different``, with the numbers.

Run on 2026-12-25 with the QMOF table of the authors and scikit-learn 1.9.1 and 1.10.0: verdict
``identical_trees`` with both (``docs/data/surrogate_reproduction_mof45.json``).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import import_mof45 as source
import numpy as np
import pandas as pd

from mofsift.io.tables import EXACT_FLOATS
from mofsift.predict import applicability
from mofsift.predict.dataset import build_dataset
from mofsift.predict.features import compute_features
from mofsift.predict.train import TrainingResult, train

DEFAULT_COMMIT = "3cadf199ce85fffec705f60606786564fbcc5432"
RESULT_NAME = "surrogate_reproduction.json"
QMOF_TARGET = "outputs.pbe.bandgap"
QMOF_NUMERIC = ("info.natoms", "info.pld", "info.lcd", "info.density", "info.volume", QMOF_TARGET)
QMOF_ROWS_OF_THE_STUDY = 20372
N_TREES = 1500
EXACT_TOLERANCE = 1e-9
MAX_Z, MAX_RMS_Z, MAX_RELATIVE_SPREAD = 5.0, 1.5, 0.15
NEEDED = ("data/catalogue/passed.csv", "data/catalogue/zeopp.csv", "data/al/iter0")


def qmof_training_table(qmof: pd.DataFrame) -> pd.DataFrame:
    """The rows of the QMOF table the study trained on, before the check of the 64 features.

    Column names are stripped, the numeric columns are read as numbers (anything else becomes
    missing), rows without a gap or an atom count are dropped, and rows with a negative gap.
    """
    table = qmof.copy()
    table.columns = [str(c).strip() for c in table.columns]
    absent = [c for c in (*QMOF_NUMERIC, "info.formula") if c not in table.columns]
    if absent:
        raise ValueError(f"the QMOF table has no column {', '.join(absent)}")
    for column in QMOF_NUMERIC:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table.dropna(subset=[QMOF_TARGET, "info.natoms"])
    table = table[table[QMOF_TARGET] >= 0].copy()
    if "qmof_id" in table.columns and table["qmof_id"].is_unique and table["qmof_id"].notna().all():
        table = table.set_index("qmof_id")
    else:
        table.index = [f"row{i}" for i in table.index]
    table.index = table.index.astype("string")
    table.index.name = "id"
    return table


def train_on_qmof(qmof: pd.DataFrame, *, n_jobs: int = 1) -> TrainingResult:
    """The surrogate of iteration 0: ``mofal_extra_trees`` on the QMOF rows, no calibration set."""
    table = qmof_training_table(qmof)
    data = build_dataset(table, QMOF_TARGET, "eV", feature_set="mofal_c", input_map="qmof")
    return train(data, "mofal_extra_trees", name="mofal_iter0", applicability=("mofal_range",), n_jobs=n_jobs)


def candidate_table(tree: source.SourceTree) -> pd.DataFrame:
    """The candidates as the study featurised them: catalogue joined with Zeo++, density from Zeo++."""
    passed = pd.read_csv(io.StringIO(tree.read_text("data/catalogue/passed.csv")), **EXACT_FLOATS)
    zeopp = pd.read_csv(io.StringIO(tree.read_text("data/catalogue/zeopp.csv")), **EXACT_FLOATS)
    table = passed.merge(zeopp, on="name", how="left")
    table["density"] = table["density_zeo"].fillna(table["density"])
    return table.set_index("name")


def compare(found: pd.DataFrame, archived: pd.DataFrame) -> dict[str, Any]:
    """Our predictions against the archived ones (columns ``mu``, ``sigma_tree``, ``sigma_seed``,
    ``is_ood``, ``ood_reasons``; same index), with the verdict defined in the module text."""
    if list(found.index) != list(archived.index):
        raise ValueError("the two tables do not hold the same candidates in the same order")
    d_mu = (found["mu"] - archived["mu"]).to_numpy(dtype=float)
    scale = np.sqrt(2.0 / N_TREES) * archived["sigma_tree"].to_numpy(dtype=float)
    z = d_mu / scale
    relative = (found["sigma_tree"] / archived["sigma_tree"] - 1.0).to_numpy(dtype=float)
    d_seed = (found["sigma_seed"] - archived["sigma_seed"]).to_numpy(dtype=float)
    reasons_theirs = archived["ood_reasons"].fillna("").astype(str)
    flags_equal = bool(
        (found["is_ood"].astype(bool).to_numpy() == archived["is_ood"].astype(bool).to_numpy()).all()
    )
    reasons_equal = bool(
        (found["ood_reasons"].fillna("").astype(str).to_numpy() == reasons_theirs.to_numpy()).all()
    )
    exact = bool(
        np.abs(d_mu).max() <= EXACT_TOLERANCE
        and np.abs(found["sigma_tree"] - archived["sigma_tree"]).max() <= EXACT_TOLERANCE
        and np.abs(d_seed).max() <= EXACT_TOLERANCE
    )
    statistical = bool(
        np.abs(z).max() <= MAX_Z
        and float(np.sqrt(np.mean(z**2))) <= MAX_RMS_Z
        and np.abs(relative).max() <= MAX_RELATIVE_SPREAD
    )
    if not (flags_equal and reasons_equal):
        verdict = "different"
    elif exact:
        verdict = "identical_trees"
    elif statistical:
        verdict = "statistically_equivalent"
    else:
        verdict = "different"
    return {
        "n_candidates": len(found),
        "max_abs_difference_mu_eV": float(np.abs(d_mu).max()),
        "rms_difference_mu_eV": float(np.sqrt(np.mean(d_mu**2))),
        "max_abs_z": float(np.abs(z).max()),
        "rms_z": float(np.sqrt(np.mean(z**2))),
        "max_relative_difference_sigma_tree": float(np.abs(relative).max()),
        "max_abs_difference_sigma_seed_eV": float(np.abs(d_seed).max()),
        "applicability_flags_identical": flags_equal,
        "applicability_reasons_identical": reasons_equal,
        "n_flag_differences": int(
            (found["is_ood"].astype(bool).to_numpy() != archived["is_ood"].astype(bool).to_numpy()).sum()
        ),
        "tolerances": {
            "identical_trees_eV": EXACT_TOLERANCE,
            "max_z": MAX_Z,
            "max_rms_z": MAX_RMS_Z,
            "max_relative_sigma_tree": MAX_RELATIVE_SPREAD,
            "z": "difference of mu divided by sqrt(2 / 1500) * archived sigma_tree",
        },
        "verdict": verdict,
    }


def predict_candidates(result: TrainingResult, candidates: pd.DataFrame) -> pd.DataFrame:
    """``mu``, the two spreads and the applicability flag of the candidates, as the archive names them."""
    features = compute_features(candidates, "mofal_c", "mofal")
    if not features.complete.all():
        raise ValueError(f"{int((~features.complete).sum())} candidate(s) lack a descriptor")
    predicted = result.model.predict(features.values.to_numpy())
    flags = applicability.assess(result.card["applicability"][0], features.values)
    return pd.DataFrame(
        {
            "mu": predicted.mean,
            "sigma_seed": predicted.sigma_seed,
            "sigma_tree": predicted.sigma_tree,
            "is_ood": flags.out_of_domain,
            "ood_reasons": [r or "" for r in flags.reason],
        },
        index=candidates.index,
    )


def reproduce(qmof_csv: Path, tree: source.SourceTree, *, n_jobs: int = 1) -> dict[str, Any]:
    """Train on the QMOF table, predict the candidates and compare with the archive of iteration 0."""
    qmof = pd.read_csv(qmof_csv, low_memory=False, **EXACT_FLOATS)
    result = train_on_qmof(qmof, n_jobs=n_jobs)
    candidates = candidate_table(tree)
    found = predict_candidates(result, candidates)
    archived = pd.read_csv(
        io.StringIO(tree.read_text("data/al/iter0/predictions.csv")), **EXACT_FLOATS
    ).set_index("name")
    info: Mapping[str, Any] = json.loads(tree.read_text("data/al/iter0/model_info.json"))
    comparison = compare(found.loc[archived.index], archived)
    data = result.card["training_data"]
    return {
        "analysis": "surrogate_reproduction_iter0",
        "source": tree.describe(),
        "qmof": {
            "file_sha256": hashlib.sha256(Path(qmof_csv).read_bytes()).hexdigest(),
            "rows_read": len(qmof),
            "rows_trained_on": data["n_training"],
            "rows_of_the_study": int(info.get("n_qmof", QMOF_ROWS_OF_THE_STUDY)),
            "same_row_count": data["n_training"] == int(info.get("n_qmof", QMOF_ROWS_OF_THE_STUDY)),
        },
        "scikit_learn": {"here": result.card["libraries"]["scikit-learn"], "study": str(info.get("sklearn"))},
        "applicability_bounds": result.card["applicability"][0]["bounds"],
        "comparison": comparison,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce the iteration-0 surrogate of the reference study."
    )
    parser.add_argument("--qmof", required=True, help="the QMOF table (qmof.csv); it is not downloaded")
    parser.add_argument("--source", required=True, help="local checkout of the reference repository")
    parser.add_argument("--commit", default=DEFAULT_COMMIT, help="commit of the reference to read")
    parser.add_argument("--out", help="folder for the result (JSON)")
    parser.add_argument("--n-jobs", type=int, default=1, help="processes used to fit the trees")
    args = parser.parse_args(argv)
    try:
        root = Path(args.source)
        tree = source.ArchiveTree(root, source.resolve_commit(root, args.commit), NEEDED)
        result = reproduce(Path(args.qmof), tree, n_jobs=args.n_jobs)
    except (source.BenchmarkError, OSError, ValueError) as err:
        print(f"reproduce_surrogate: {err}", file=sys.stderr)
        return 1
    found = result["comparison"]
    rows = result["qmof"]
    print(f"QMOF rows trained on: {rows['rows_trained_on']} (study: {rows['rows_of_the_study']})")
    print(f"scikit-learn here {result['scikit_learn']['here']}, study {result['scikit_learn']['study']}")
    print(
        f"mu: max |difference| {found['max_abs_difference_mu_eV']:.3g} eV, "
        f"rms {found['rms_difference_mu_eV']:.3g} eV; max |z| {found['max_abs_z']:.2f}, "
        f"rms z {found['rms_z']:.2f}"
    )
    print(
        f"applicability flags identical: {found['applicability_flags_identical']}; reasons identical: "
        f"{found['applicability_reasons_identical']}"
    )
    print(f"verdict: {found['verdict']}")
    if args.out:
        folder = Path(args.out)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / RESULT_NAME).write_text(source.to_json(result), encoding="utf-8", newline="\n")
        print(f"wrote {folder / RESULT_NAME}")
    return 0 if found["verdict"] != "different" else 2


if __name__ == "__main__":
    sys.exit(main())
