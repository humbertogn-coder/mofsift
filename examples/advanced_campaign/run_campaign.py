#!/usr/bin/env python3
"""One campaign with SYNTHETIC data: train, predict, select, prepare VASP, ingest, update, select again.

    python examples/advanced_campaign/run_campaign.py FOLDER

Needs ``mofsift[zeo,ml]``. Every command is printed before it runs. See README.md next to this file.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import synthetic
import yaml

from mofsift.campaign.core import Campaign
from mofsift.export import validate_bundle
from mofsift.io.tables import read_table

SPEC = {
    "table": "training.csv",
    "id_column": "id",
    "target": {"column": synthetic.TARGET, "unit": "eV"},
    "feature_set": "mofal_c",
    "input_map": "mofsift",
    "model": {"kind": "extra_trees", "n_members": 3, "n_estimators": 60},
    "name": "synthetic_campaign",
    "calibration": {"fraction": 0.2, "method": "split_absolute"},
    "applicability": ["zscore_distance", "mofal_range"],
    "seed": 1,
}
CONFIG = {
    "project": "campaign_synthetic",
    "workdir": "work",
    "generate": {"source": "cifs", "cif_dir": "cifs"},
    "describe": {"geometry": {"enabled": True, "on_missing": "error"}, "xtb": {"enabled": False}},
    "predict": {"enabled": True, "model": "model"},
    "filter": ["qc_pass == True"],
    "select": {
        "enabled": True,
        "strategy": "lcb",
        "batch_size": 4,
        "kappa": 1.0,
        "caps": {"primary_metal": 2},
        "cost": {"source": "power_law", "coefficient": 0.05, "exponent": 2.0, "unit": "core-hours"},
    },
    "dft": {
        "preset": "mofal_v2",
        "magnetism": {"configurations": ["ferro", "alternating"], "initial_moments": {"Cd": 0.0, "Mg": 0.0}},
        "acceptance": {"rule_set": "mofal_labels_v1"},
    },
}


def main(folder: str) -> None:
    here = Path(folder).resolve()
    here.mkdir(parents=True, exist_ok=False)

    def mofsift(*arguments: str) -> None:
        print(f"\n$ mofsift {' '.join(arguments)}", flush=True)
        subprocess.run([sys.executable, "-m", "mofsift.cli", *arguments], cwd=here, check=True)

    def write_yaml(name: str, data: dict) -> None:
        (here / name).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8", newline="\n")

    n = synthetic.write_candidates(here / "cifs")
    training = synthetic.rows(240, seed=7, misplaced=True)
    training.to_csv(here / "training.csv", lineterminator="\n")
    write_yaml("train.yaml", {**SPEC, "output": "model"})
    write_yaml("update.yaml", SPEC)  # the same spec without 'output': the campaign files its models
    write_yaml("mofsift.yaml", CONFIG)
    print(f"wrote {n} SYNTHETIC candidates and {len(training)} SYNTHETIC training rows in {here}")

    mofsift("train", "train.yaml")
    mofsift("run", "mofsift.yaml", "--quiet")
    bundle = validate_bundle(here / "export" / CONFIG["project"])
    print(f"bundle for MOF Discovery Studio: valid: {bundle.ok}")

    mofsift("campaign", "init", "mofsift.yaml", "camp", "--hit", "value < 1.5", "--max-rounds", "3")
    for number in (1, 2):
        mofsift("campaign", "select", "camp")
        mofsift("campaign", "prepare", "camp")
        # Here a person builds the POTCAR files, checks the scripts, submits them and waits.
        table = read_table(here / "work" / "05_filter.csv")
        waiting = Campaign(here / "camp").open_records()
        results = [synthetic.outcome(i, table.loc[i, "name"], int(table.loc[i, "n_atoms"])) for i in waiting]
        archive = here / "archive" / f"round_{number}.csv"
        archive.parent.mkdir(exist_ok=True)
        columns = ["id", "outcome", "value", "unit", "category", "reason", "cost", "cost_unit"]
        pd.DataFrame(results, columns=columns).to_csv(archive, index=False, lineterminator="\n")
        mofsift("campaign", "ingest", "camp", "--labels", f"archive/round_{number}.csv")
        if number == 1:
            mofsift("campaign", "update", "camp", "--spec", "update.yaml")
            write_yaml(
                "mofsift.yaml", {**CONFIG, "predict": {"enabled": True, "model": "camp/models/001/model"}}
            )
            for stage in ("predict", "filter"):
                mofsift(stage, "mofsift.yaml")
    mofsift("campaign", "replay", "camp")
    mofsift("campaign", "stop", "camp", "--reason", "end of the example: decided by the user, not by a rule")
    mofsift("campaign", "report", "camp", "--out", "report.json")
    mofsift("campaign", "status", "camp")
    json.loads((here / "report.json").read_text(encoding="utf-8"))
    print("\nEvery label above is SYNTHETIC.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python run_campaign.py FOLDER   (a new folder)")
    main(sys.argv[1])
