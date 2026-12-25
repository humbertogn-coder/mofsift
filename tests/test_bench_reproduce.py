"""The reproduction of the study's surrogate (``benchmarks/mof45/reproduce_surrogate.py``).

The run on the real training table needs ``MOFSIFT_QMOF_CSV`` (the QMOF table, which is not
redistributed) and ``MOFSIFT_REFERENCE_REPO``; it is skipped otherwise. The other tests use
**synthetic** stand-ins with the column names of the real tables; no value in them is a result.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from bench_helpers import BENCH, git, import_mof45, reference_checkout
from predict_helpers import synthetic_table

if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import reproduce_surrogate as R

QMOF_ENV = "MOFSIFT_QMOF_CSV"


def _synthetic_qmof(n=150, seed=0):
    """Invented rows under the column names of ``qmof.csv``."""
    table = synthetic_table(n, seed=seed, unlabelled=0)
    return pd.DataFrame(
        {
            "qmof_id": [f"qmof-{i:04d}" for i in range(n)],
            "info.formula": table["formula"].to_numpy(),
            "info.natoms": table["n_atoms"].to_numpy(),
            "info.pld": table["pld"].to_numpy(dtype=float),
            "info.lcd": table["lcd"].to_numpy(dtype=float),
            "info.density": table["density"].to_numpy(dtype=float),
            "info.volume": table["volume"].to_numpy(dtype=float),
            "outputs.pbe.bandgap": table["gap_synthetic"].to_numpy(dtype=float),
        }
    )


def test_the_training_rows_follow_the_filters_of_the_study():
    qmof = _synthetic_qmof(8).astype({"outputs.pbe.bandgap": object, "info.natoms": object})
    qmof.columns = [f" {c} " for c in qmof.columns]  # the study strips column names
    qmof.loc[1, " outputs.pbe.bandgap "] = None  # no gap: dropped
    qmof.loc[2, " outputs.pbe.bandgap "] = -0.1  # negative gap: dropped
    qmof.loc[3, " outputs.pbe.bandgap "] = "n/a"  # not a number: read as missing, dropped
    qmof.loc[4, " info.natoms "] = None  # no atom count: dropped
    qmof.loc[5, " info.pld "] = None  # a descriptor is missing: kept here, dropped as incomplete in training
    table = R.qmof_training_table(qmof)
    assert list(table.index) == ["qmof-0000", "qmof-0005", "qmof-0006", "qmof-0007"]
    assert table.index.name == "id" and str(table["outputs.pbe.bandgap"].dtype) == "float64"
    result = R.train_on_qmof(qmof)
    data = result.card["training_data"]
    assert (data["n_rows"], data["n_incomplete_features"], data["n_training"]) == (4, 1, 3)
    assert result.card["feature_set"]["input_map"] == "qmof" and result.card["target"]["unit"] == "eV"
    assert result.card["model"]["preset"] == "mofal_extra_trees" and result.card["calibration"] is None
    with pytest.raises(ValueError, match=r"no column info\.pld"):
        R.qmof_training_table(qmof.drop(columns=" info.pld "))


def _predictions(n=40, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "mu": rng.uniform(0.2, 3.0, n),
            "sigma_seed": rng.uniform(0.01, 0.04, n),
            "sigma_tree": rng.uniform(0.3, 0.7, n),
            "is_ood": rng.random(n) < 0.5,
            "ood_reasons": ["density<0.58" if i % 2 else "" for i in range(n)],
        },
        index=[f"c{i}" for i in range(n)],
    )


def test_the_three_verdicts_of_the_comparison():
    archived = _predictions()
    same = R.compare(archived.copy(), archived)
    assert same["verdict"] == "identical_trees" and same["max_abs_difference_mu_eV"] == 0.0

    # another draw of the same ensemble: mu moves by about sqrt(2 / 1500) * sigma_tree per candidate
    rng = np.random.default_rng(5)
    redrawn = archived.copy()
    redrawn["mu"] += rng.normal(size=40) * np.sqrt(2 / 1500) * archived["sigma_tree"]
    redrawn["sigma_tree"] *= 1 + rng.normal(scale=0.02, size=40)
    found = R.compare(redrawn, archived)
    assert found["verdict"] == "statistically_equivalent" and 0.5 < found["rms_z"] < 1.5

    shifted = archived.assign(mu=archived["mu"] + 0.2)  # ten standard deviations: not the same model
    assert R.compare(shifted, archived)["verdict"] == "different"
    wider = archived.assign(sigma_tree=archived["sigma_tree"] * 1.3)
    assert R.compare(wider, archived)["verdict"] == "different"

    # the applicability flags hold no random number: any difference means another training table
    flipped = archived.copy()
    flipped.iloc[0, flipped.columns.get_loc("is_ood")] = not flipped["is_ood"].iloc[0]
    found = R.compare(flipped, archived)
    assert found["verdict"] == "different" and found["n_flag_differences"] == 1
    reason = archived.copy()
    reason.iloc[1, reason.columns.get_loc("ood_reasons")] = "density<0.57"
    assert R.compare(reason, archived)["verdict"] == "different"
    with pytest.raises(ValueError, match="same candidates"):
        R.compare(archived.iloc[::-1], archived)


def test_the_whole_path_on_a_synthetic_archive(tmp_path):
    """Train on synthetic rows, write the predictions as an archive, and reproduce them.

    The archive was made by the same code and library, so the verdict has to be
    ``identical_trees``. This exercises the path (tables, features, model, flags, comparison),
    not the study's numbers.
    """
    qmof = _synthetic_qmof(150)
    qmof.to_csv(tmp_path / "qmof.csv", index=False)
    candidates = synthetic_table(20, seed=9, unlabelled=0)
    root = tmp_path / "reference"
    (root / "data" / "catalogue").mkdir(parents=True)
    (root / "data" / "al" / "iter0").mkdir(parents=True)
    passed = pd.DataFrame(
        {"name": candidates.index, "formula": candidates["formula"], "n_atoms": candidates["n_atoms"]}
    ).assign(density=1.0)  # the density of the catalogue is replaced by the one of Zeo++
    passed.to_csv(root / "data" / "catalogue" / "passed.csv", index=False)
    zeopp = pd.DataFrame(
        {
            "name": candidates.index,
            "LCD_A": candidates["lcd"].to_numpy(dtype=float),
            "PLD_A": candidates["pld"].to_numpy(dtype=float),
            "vol_A3": candidates["volume"].to_numpy(dtype=float),
            "density_zeo": candidates["density"].to_numpy(dtype=float),
        }
    )
    zeopp.to_csv(root / "data" / "catalogue" / "zeopp.csv", index=False)
    tree = import_mof45.open_source(root, None, worktree=True)
    archive = R.predict_candidates(R.train_on_qmof(qmof), R.candidate_table(tree))
    archive.rename_axis("name").to_csv(
        root / "data" / "al" / "iter0" / "predictions.csv", float_format="%.17g"
    )
    (root / "data" / "al" / "iter0" / "model_info.json").write_text(
        '{"n_qmof": 150, "sklearn": "synthetic"}', encoding="utf-8"
    )
    result = R.reproduce(tmp_path / "qmof.csv", tree)
    assert result["comparison"]["verdict"] == "identical_trees"
    assert result["comparison"]["n_candidates"] == 20 and result["qmof"]["same_row_count"] is True
    assert result["comparison"]["applicability_flags_identical"] is True
    assert list(result["applicability_bounds"]) == ["density", "PLD_A", "n_atoms", "metal_frac", "C_per_atom"]


@pytest.mark.reference
def test_the_surrogate_of_iteration_0_is_reproduced_from_the_qmof_table(tmp_path):
    """BLOCKED on the development machine: needs the QMOF table (20,372 rows), about ten minutes."""
    qmof = os.environ.get(QMOF_ENV)
    if not qmof:
        pytest.skip(f"set {QMOF_ENV} to the QMOF table (qmof.csv) to run this test")
    if not Path(qmof).is_file():
        pytest.skip(f"{QMOF_ENV}={qmof} is not a file")
    checkout = reference_checkout()
    code = R.main(["--qmof", qmof, "--source", str(checkout), "--out", str(tmp_path), "--n-jobs", "2"])
    import json

    result = json.loads((tmp_path / R.RESULT_NAME).read_text(encoding="utf-8"))
    assert result["qmof"]["rows_trained_on"] == R.QMOF_ROWS_OF_THE_STUDY
    assert result["comparison"]["applicability_flags_identical"], result["comparison"]
    assert result["comparison"]["verdict"] in ("identical_trees", "statistically_equivalent"), result
    assert code == 0 and git(checkout, "status", "--short", "--ignored") == ""
