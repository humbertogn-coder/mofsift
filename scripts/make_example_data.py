"""Write the example structures that ship inside the package (``mofsift/data/example_cifs``).

    python scripts/make_example_data.py

Needs PORMAKE. The four files are made here and by nothing else: three frameworks that PORMAKE
assembles from its own building blocks and one linker given as SMILES, and one of them damaged on
purpose. No file comes from a structure database, and none is a measured crystal structure.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms

from mofsift.config import parse_config
from mofsift.generate import run as generate
from mofsift.io.structures import read_structure

TARGET = Path(__file__).resolve().parents[1] / "src" / "mofsift" / "data" / "example_cifs"
NAMES = {"pcu__N16__E14": "zn4o_bdc", "pcu__N16__E34": "zn4o_bpdc", "pcu__N16__bdc_nh2": "zn4o_bdc_nh2"}
SPEC = {
    "project": "example",
    "seed": 0,
    "generate": {
        "topologies": ["pcu"],
        "nodes": ["N16"],
        "edges": ["E14", "E34"],
        "linkers": {"smiles": {"bdc_nh2": "Nc1cc(C(=O)O)ccc1C(=O)O"}},
    },
}


def cif_text(atoms: Atoms, name: str, remark: str) -> str:
    """A minimal P1 CIF with five decimals, the same bytes on every system."""
    a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
    lines = [
        f"# {remark}",
        "# Hypothetical structure assembled with PORMAKE 0.2.3 (MIT licence) for the mofsift examples (MIT).",
        "# It is not a measured crystal structure and it was not relaxed.",
        f"data_{name}",
        f"_cell_length_a {a:.5f}",
        f"_cell_length_b {b:.5f}",
        f"_cell_length_c {c:.5f}",
        f"_cell_angle_alpha {alpha:.4f}",
        f"_cell_angle_beta {beta:.4f}",
        f"_cell_angle_gamma {gamma:.4f}",
        "_symmetry_space_group_name_H-M 'P 1'",
        "_symmetry_Int_Tables_number 1",
        "loop_",
        "_symmetry_equiv_pos_as_xyz",
        "'x, y, z'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
    ]
    scaled = np.round(atoms.get_scaled_positions(wrap=True), 5) % 1.0
    for i, (symbol, (x, y, z)) in enumerate(zip(atoms.get_chemical_symbols(), scaled, strict=True), 1):
        lines.append(f"{symbol}{i} {symbol} {x:.5f} {y:.5f} {z:.5f}")
    return "\n".join(lines) + "\n"


def damaged(atoms: Atoms) -> Atoms:
    """One carbon atom pushed almost onto its neighbour: a file any check must refuse."""
    out = atoms.copy()
    carbon = [i for i, s in enumerate(out.get_chemical_symbols()) if s == "C"]
    first = carbon[0]
    other = min(carbon[1:], key=lambda j: out.get_distance(first, j, mic=True))
    out.positions[first] += 0.7 * out.get_distance(first, other, mic=True, vector=True)
    return out


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        table = generate(parse_config(SPEC), folder).table
        for _, row in table.iterrows():
            name = NAMES[row["name"]]
            atoms = read_structure(Path(folder) / row["cif_path"])
            remark = f"PORMAKE blocks: topology {row['topology']}, node {row['nodes']}, edge {row['edges']}."
            files = {name: (atoms, remark)}
            if name == "zn4o_bdc":
                broken = "Damaged on purpose: one carbon atom of zn4o_bdc lies almost on its neighbour."
                files["damaged_zn4o_bdc"] = (damaged(atoms), broken)
            for stem, (structure, text) in files.items():
                with open(TARGET / f"{stem}.cif", "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(cif_text(structure, stem, text))


if __name__ == "__main__":
    main()
