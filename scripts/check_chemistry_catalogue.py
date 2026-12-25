#!/usr/bin/env python3
"""Run the chemistry checks over the frameworks of the MOF_3D_Generator catalogue.

    python scripts/check_chemistry_catalogue.py path/to/MOF_3D_Generator out_folder

A plausibility check of the checks themselves, not a validation against experiment: the
catalogue holds hypothetical frameworks assembled from audited building blocks, so a sound
module should find them charge balanced for the declared metal oxidation states, with every
carboxylate bonded and the number of carboxylates its linkers imply. What it flags on them is
either a property of the building blocks or a miscalibrated check.

Nothing is written into the reference checkout and nothing of it is copied into mofsift: the
structures are read from ``data/catalogue/cifs`` into a work folder under ``out_folder``.

Two runs are made on the same structures:

``declared``   with ``qc.chemistry.oxidation_states`` set from the columns ``metal`` and
               ``metal_ox_state`` of ``data/catalogue/catalogue.csv``;
``estimated``  without them, so that the oxidation states come from charge counting or from
               bond valences.

``linker_smiles`` is filled the way the generate stage does it for a PORMAKE edge (the edge
of the column ``edge_id`` with a carboxylic acid on each connection point) when PORMAKE is
installed, and left empty otherwise. ``expected_formula`` is the column ``formula`` of the
catalogue for the rows whose ``composition_ok`` is true there. The summary (``summary.json``)
holds the number of rows per category for every check, and ``chemistry_<run>.csv`` the columns
of every framework.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from mofsift import generate, qc
from mofsift.chemistry import CATEGORIES, CHECKS
from mofsift.chemistry.stage import category_counts
from mofsift.config import parse_config
from mofsift.io.tables import write_table


def edge_smiles(edge_ids: list[str]) -> dict[str, str]:
    """SMILES the generate stage derives for PORMAKE edges; empty without PORMAKE."""
    try:
        from mofsift.generate.pormake_adapter import PormakeAdapter

        adapter = PormakeAdapter()
    except Exception as err:
        print(f"note: linker_smiles not filled ({type(err).__name__}: {err})")
        return {}
    found = {}
    for edge in sorted(set(edge_ids)):
        smiles = adapter.block_smiles(edge)
        if smiles:
            found[edge] = smiles
    return found


def run(reference: Path, out: Path, declared: bool, catalogue: pd.DataFrame, smiles: dict[str, str]):
    label = "declared" if declared else "estimated"
    states = {}
    if declared:
        pairs = catalogue[["metal", "metal_ox_state"]].drop_duplicates()
        if pairs["metal"].duplicated().any():
            raise SystemExit("a metal has more than one declared oxidation state in the catalogue")
        states = {m: int(s) for m, s in zip(pairs["metal"], pairs["metal_ox_state"], strict=True)}
    cfg = parse_config(
        {
            "project": f"catalogue_{label}",
            "generate": {"source": "cifs", "cif_dir": str(reference / "data" / "catalogue" / "cifs")},
            "qc": {"chemistry": {"enabled": True, "oxidation_states": states}},
        }
    )
    workdir = out / f"work_{label}"
    table = generate.run(cfg, workdir).table
    by_name = catalogue.set_index("name")
    table["linker_smiles"] = pd.array(
        [smiles.get(by_name.loc[name, "edge_id"], pd.NA) for name in table["name"]], dtype="string"
    )
    # the catalogue records that the built formula equals the sum of the building blocks
    table["expected_formula"] = pd.array(
        [
            by_name.loc[name, "formula"] if bool(by_name.loc[name, "composition_ok"]) else pd.NA
            for name in table["name"]
        ],
        dtype="string",
    )
    checked = qc.run(table, cfg, workdir)
    write_table(checked, out / f"chemistry_{label}.csv")
    summary = {
        "rows": len(checked),
        "oxidation_states": states,
        "qc_chemistry_status": checked["qc_chemistry_status"].value_counts().to_dict(),
        "chem_overall": category_counts(checked),
        "checks": {name: category_counts(checked, f"chem_{name}") for name in CHECKS},
        "oxidation_state_source": checked["chem_oxidation_state_source"].value_counts().to_dict(),
        "method": sorted(checked["chem_method"].dropna().unique()),
    }
    return checked, summary


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    reference, out = Path(argv[1]), Path(argv[2])
    catalogue = pd.read_csv(reference / "data" / "catalogue" / "catalogue.csv")
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve().is_relative_to(reference.resolve()):
        raise SystemExit("choose an output folder outside the reference checkout")
    smiles = edge_smiles(list(catalogue["edge_id"]))
    summaries = {"linker_smiles": smiles}
    for declared in (True, False):
        label = "declared" if declared else "estimated"
        checked, summary = run(reference, out, declared, catalogue, smiles)
        summaries[label] = summary
        print(
            f"\n{label}: {len(checked)} structures; "
            f"oxidation states from the config: {summary['oxidation_states']}"
        )
        print(f"  {'check':24s}" + "".join(f"{c:>16s}" for c in CATEGORIES))
        for name in ("overall", *CHECKS):
            counts = summary["chem_overall"] if name == "overall" else summary["checks"][name]
            print(f"  {name:24s}" + "".join(f"{counts[c]:>16d}" for c in CATEGORIES))
    (out / "summary.json").write_text(
        json.dumps(summaries, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwritten: {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
