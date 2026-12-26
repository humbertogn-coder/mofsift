"""SYNTHETIC data of the advanced example: candidates, training labels and outcomes.

Nothing here is a result. The "gap" is an invented rule: a number per metal, minus 0.4 eV for each
ring beyond the first and 0.3 eV for an amino group, plus noise. The training table follows the same
rule except for copper and nickel, where it is about 1 eV too high: a stand-in for a database whose
labels do not transfer to the candidates for some metals.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "gap_synthetic"
LEVEL = {"Zn": 3.4, "Mg": 3.6, "Cd": 3.2, "Mn": 1.9, "Fe": 1.3, "Co": 1.6, "Ni": 1.8, "Cu": 0.9}
MISPLACED = {"Cu": 1.0, "Ni": 0.8}
OPEN_SHELL = ("Mn", "Fe", "Co", "Ni", "Cu")
LINKERS = {  # carbon, hydrogen, nitrogen of one linker; rings; amino groups; density and pore of the cell
    "bdc": ((8, 4, 0), 1, 0, 0.55, 10.0),
    "bdc_nh2": ((8, 5, 1), 1, 1, 0.62, 7.7),
    "bpdc": ((14, 8, 0), 2, 0, 0.29, 14.5),
}


def rule(metal: str, linker: str) -> float:
    _, rings, amino, *_ = LINKERS[linker]
    return LEVEL[metal] - 0.4 * (rings - 1) - 0.3 * amino


def chance(text: str) -> float:
    """A number between 0 and 1 that depends on ``text`` only: the same on every machine."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) / 16**12


def write_candidates(folder: Path) -> int:
    """The three intact example structures of the package with each of the eight metals."""
    import tempfile

    import mofsift as ms

    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ms.example_cifs(tmp)
        for linker in LINKERS:
            text = (Path(tmp) / f"zn4o_{linker}.cif").read_text(encoding="utf-8")
            body = [line for line in text.splitlines() if not line.startswith("#")]
            for metal in LEVEL:
                lines = [
                    line.replace("Zn", metal) if line.startswith("Zn") else line
                    for line in body
                    if not line.startswith("data_")
                ]
                head = "# SYNTHETIC candidate of the mofsift campaign example: metal of an example replaced"
                (folder / f"{metal}_{linker}.cif").write_text(
                    "\n".join([head, f"data_{metal}_{linker}", *lines]) + "\n", encoding="utf-8", newline="\n"
                )
    return len(LEVEL) * len(LINKERS)


def rows(n: int, seed: int, *, misplaced: bool) -> pd.DataFrame:
    """Rows with the columns a described candidate has, and the label of the rule."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        metal, linker = rng.choice(list(LEVEL)), rng.choice(list(LINKERS))
        (c, h, nitrogen), _, _, density, pore = LINKERS[linker]
        size = rng.uniform(0.94, 1.06)
        lcd = 1.35 * pore * size + rng.normal(0, 0.3)
        counts = {"C": 3 * c, "H": 3 * h, "N": 3 * nitrogen, "O": 13, metal: 4}
        out.append(
            {
                "id": f"synthetic-{seed}-{i:04d}",
                "formula": "".join(f"{e}{k}" for e, k in counts.items() if k),
                "n_atoms": sum(counts.values()),
                "density": round(density / size**3, 5),
                "volume": round(2324.0 * (0.55 / density) * size**3, 2),
                "pld": round(pore * size + rng.normal(0, 0.2), 4),
                "lcd": round(lcd, 4),
                "descriptor_structure": "generated",
                "metal": metal,
                "linker": linker,
                TARGET: round(
                    rule(metal, linker)
                    + rng.normal(0, 0.15)
                    + (MISPLACED.get(metal, 0.0) if misplaced else 0.0),
                    4,
                ),
            }
        )
    return pd.DataFrame(out).set_index("id")


def outcome(record_id: str, name: str, n_atoms: int) -> dict:
    """The invented outcome of one calculation: a value, or a failure, and what it cost."""
    metal, linker = name.split("_", 1)
    draw = chance(f"outcome of {name}")
    cost = round(0.05 * n_atoms**2 * (2.0 if metal in OPEN_SHELL else 1.0))
    if metal in OPEN_SHELL and draw < 0.1:
        category, reason = ("electronic", "SYNTHETIC: the electronic steps did not converge")
        return dict(
            id=record_id,
            outcome="excluded",
            category=category,
            reason=reason,
            cost=2 * cost,
            cost_unit="core-hours",
        )
    value = round(rule(metal, linker) + 0.3 * (chance(f"noise of {name}") - 0.5), 3)
    return dict(id=record_id, outcome="accepted", value=value, unit="eV", cost=cost, cost_unit="core-hours")
