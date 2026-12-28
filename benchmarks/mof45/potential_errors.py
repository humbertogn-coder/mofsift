#!/usr/bin/env python3
"""How far are the forces and the pressure of CHGNet from PBE-D3(BJ) on the archived relaxations?

    python benchmarks/mof45/potential_errors.py --raw RAW --write docs/data

``RAW`` holds the unpacked raw outputs of the study (Zenodo 10.5281/zenodo.25618593). Needs chgnet and
dftd3. No training: the pretrained model is evaluated at geometries of the DFT relaxations, alone and
with the D3(BJ) term, against the forces, the stress and the energies VASP wrote for them.

* Only steps with a converged electronic cycle, and of each relaxation only the distinct geometries
  (``raw_outputs.distinct``): neighbouring steps are copies of one another.
* The unit is the relaxation: an error is averaged over the steps of a run first, then over runs.
* Energies are compared as differences within one relaxation. The zero of CHGNet is not that of PBE.
* Pressure is a third of the trace of the stress, in kB, positive when the cell wants to expand (the
  sign VASP prints).

These geometries lie on relaxation paths and near minima. The numbers say nothing about geometries
far from them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import warnings
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import raw_outputs

RESULT_NAME = "potential_errors_mof45.json"
MODELS = ("chgnet", "chgnet_d3")
LARGE_CHANGE = 0.05
FORCE_BINS = (0.0, 0.05, 0.15, 0.3)


def evaluate(frames: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    from ase import Atoms, units
    from chgnet.model import CHGNet
    from chgnet.model.dynamics import CHGNetCalculator
    from dftd3.ase import DFTD3

    model = CHGNetCalculator(model=CHGNet.load(verbose=False, use_device="cpu"), use_device="cpu")
    dispersion = DFTD3(method="PBE", damping="d3bj")
    per_kB = 0.1 * units.GPa
    out = []
    for frame in frames:
        atoms = Atoms(frame["numbers"], cell=frame["cell"], scaled_positions=frame["coordinates"], pbc=True)
        parts = []
        for calculator in (model, dispersion):
            atoms.calc = calculator
            energy = float(atoms.get_potential_energy()) / len(atoms)
            stress = atoms.get_stress()
            parts.append((energy, atoms.get_forces().copy(), -float(stress[:3].mean()) / per_kB))
        (e, f, p), (e3, f3, p3) = parts
        out.append(
            {
                "run": frame["run"],
                "parent": frame["parent"],
                "step": frame["step"],
                "volume": frame["volume"],
                "dft": {
                    "energy": frame["energy"],
                    "forces": frame["forces"],
                    "pressure": frame["pressure_kB"],
                },
                "chgnet": {"energy": e, "forces": f, "pressure": p},
                "chgnet_d3": {"energy": e + e3, "forces": f + f3, "pressure": p + p3},
            }
        )
    return out


def run_errors(steps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Errors of one relaxation, averaged over its steps."""
    row: dict[str, Any] = {"parent": steps[0]["parent"], "steps": len(steps)}
    row["family"] = "__".join(row["parent"].split("__")[:2])
    row["dft_force_mean_abs"] = float(np.mean([np.abs(s["dft"]["forces"]).mean() for s in steps]))
    for model in MODELS:
        force = [np.abs(s[model]["forces"] - s["dft"]["forces"]).mean() for s in steps]
        pressure = [s[model]["pressure"] - s["dft"]["pressure"] for s in steps]
        row[model] = {
            "force_mae": float(np.mean(force)),
            "pressure_error_mean": float(np.mean(pressure)),
            "pressure_error_at_the_end": pressure[-1],
        }
        if len(steps) >= 3:
            dft = np.array([s["dft"]["energy"] for s in steps]) * 1000
            own = np.array([s[model]["energy"] for s in steps]) * 1000
            row[model]["energy_difference_mae"] = float(np.abs((own - own[-1]) - (dft - dft[-1]))[:-1].mean())
            row["dft_energy_range"] = float(dft.max() - dft.min())
            row[model]["energy_change_first_to_last"] = float(own[-1] - own[0])
            row["dft_energy_change_first_to_last"] = float(dft[-1] - dft[0])
    return row


def summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: Sequence[float]) -> float | None:
        return round(float(np.mean(values)), 3) if values else None

    out: dict[str, Any] = {
        "runs": len(rows),
        "geometries": sum(r["steps"] for r in rows),
        "dft_mean_abs_force_component_eV_per_A": mean([r["dft_force_mean_abs"] for r in rows]),
    }
    for model in MODELS:
        out[model] = {
            "force_mae_eV_per_A": mean([r[model]["force_mae"] for r in rows]),
            "pressure_error_mean_kB": mean([r[model]["pressure_error_mean"] for r in rows]),
            "pressure_error_at_the_dft_end_kB": mean([r[model]["pressure_error_at_the_end"] for r in rows]),
            "energy_difference_mae_meV_per_atom": mean(
                [r[model]["energy_difference_mae"] for r in rows if "energy_difference_mae" in r[model]]
            ),
        }
    out["runs_with_energy_differences"] = sum("energy_difference_mae" in r["chgnet"] for r in rows)
    return out


def by_size_of_the_force(steps: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Geometries grouped by their mean DFT force component, to separate minima from the way to them.

    Near a minimum the forces are close to zero, and a potential that always said zero would be right:
    ``error_of_zero_forces`` is that baseline. ``correlation`` is over all components of the group.
    """
    out = []
    for low, high in (*itertools.pairwise(FORCE_BINS), (FORCE_BINS[-1], float("inf"))):
        group = [s for s in steps if low <= np.abs(s["dft"]["forces"]).mean() < high]
        if not group:
            continue
        dft = [s["dft"]["forces"] for s in group]
        row: dict[str, Any] = {
            "dft_mean_abs_component_from_eV_per_A": low,
            "geometries": len(group),
            "runs": len({s["run"] for s in group}),
            "error_of_zero_forces": round(float(np.mean([np.abs(f).mean() for f in dft])), 3),
        }
        flat = np.concatenate([f.ravel() for f in dft])
        for model in MODELS:
            own = [s[model]["forces"] for s in group]
            row[model] = {
                "force_mae": round(
                    float(np.mean([np.abs(a - b).mean() for a, b in zip(own, dft, strict=True)])), 3
                ),
                "correlation": round(
                    float(np.corrcoef(np.concatenate([f.ravel() for f in own]), flat)[0, 1]), 2
                ),
            }
        out.append(row)
    return out


def path(steps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Energy and pressure along one relaxation, by volume: does the potential go downhill where DFT does?"""
    first = steps[0]
    out: dict[str, Any] = {
        "run": first["run"],
        "volume_change_pct": [round(100 * (s["volume"] / first["volume"] - 1), 2) for s in steps],
    }
    for name in ("dft", *MODELS):
        out[name] = {
            "energy_meV_per_atom": [
                round(1000 * (s[name]["energy"] - first[name]["energy"]), 2) for s in steps
            ],
            "pressure_kB": [round(s[name]["pressure"], 2) for s in steps],
        }
    return out


def rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return round(value, 4) if isinstance(value, float) else value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--write", type=Path, help=f"folder for {RESULT_NAME}")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in raw_outputs.frames(args.raw):
        if frame["converged"]:
            runs[frame["run"]].append(frame)
    chosen = []
    for run in runs.values():
        kept = raw_outputs.distinct(run)
        chosen += kept + ([run[-1]] if kept[-1] is not run[-1] else [])  # the end is always there
    print(f"{len(chosen)} geometries of {len(runs)} relaxations", file=sys.stderr)
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    evaluated = evaluate(chosen)
    for item in evaluated:
        by_run[item["run"]].append(item)
    rows = [{"run": name, **run_errors(steps)} for name, steps in by_run.items()]
    families = sorted({r["family"] for r in rows})
    report = {
        "schema_version": "1.0",
        "analysis": "CHGNet, alone and with D3(BJ), against PBE-D3(BJ) along the DFT relaxations of MOF45",
        "generated_by": "benchmarks/mof45/potential_errors.py",
        "source": {"record": raw_outputs.RECORD, "licence": "CC BY 4.0"},
        "all": summary(rows),
        "by_family": {f: summary([r for r in rows if r["family"] == f]) for f in families},
        "by_size_of_the_dft_force": by_size_of_the_force(evaluated),
        "paths_with_a_large_change_of_volume": [
            path(steps)
            for steps in by_run.values()
            if abs(steps[-1]["volume"] / steps[0]["volume"] - 1) > LARGE_CHANGE
        ],
        "by_run": [rounded(r) for r in rows],
    }
    text = json.dumps(report, indent=1) + "\n"
    if args.write:
        (args.write / RESULT_NAME).write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
