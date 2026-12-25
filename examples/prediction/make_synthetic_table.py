#!/usr/bin/env python3
"""Write two SYNTHETIC tables for trying out ``mofsift train``, ``predict`` and ``evaluate``.

    python examples/prediction/make_synthetic_table.py [FOLDER]

Everything in these tables is invented. Compositions, densities, pore diameters and cell volumes
are drawn at random, and the "gap" is a made-up formula plus noise: 3.0 for zinc and 0.8 for
copper, iron and cobalt, plus half the density, plus Gaussian noise of 0.2. No value is a result
of a calculation or a measurement and no model trained on them says anything about real
frameworks. The tables only have the columns a real labelled table would have, so that the
commands can be tried without any external data set.

``synthetic_labelled.csv``    400 rows; the last 40 have no label (they stand for structures that
                              were never computed: unlabelled, not negatives).
``synthetic_candidates.csv``  60 rows without the label column; half of them are denser than
                              anything in the labelled table, to show the applicability flag.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "gap_synthetic"


def synthetic_rows(n: int, seed: int, density: tuple[float, float] = (0.3, 1.8)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    metals = rng.choice(["Zn", "Cu", "Fe", "Co"], n)
    carbon, hydrogen = rng.integers(8, 40, n), rng.integers(4, 30, n)
    oxygen, metal = rng.integers(4, 16, n), rng.integers(1, 5, n)
    pld = np.round(rng.uniform(3.0, 12.0, n), 3)
    rho = np.round(rng.uniform(*density, n), 4)
    noise = rng.normal(0.0, 0.2, n)
    return pd.DataFrame(
        {
            "id": [f"synthetic-{seed}-{i:03d}" for i in range(n)],
            "formula": [
                f"C{c}H{h}O{o}{m}{k}"
                for c, h, o, m, k in zip(carbon, hydrogen, oxygen, metals, metal, strict=True)
            ],
            "n_atoms": carbon + hydrogen + oxygen + metal,
            "density": rho,
            "volume": np.round(rng.uniform(800.0, 9000.0, n), 1),
            "pld": pld,
            "lcd": np.round(pld + rng.uniform(0.0, 4.0, n), 3),
            "metal": metals,
            TARGET: np.round(np.where(metals == "Zn", 3.0, 0.8) + 0.5 * rho + noise, 4),
        }
    )


def main(folder: str = ".") -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    labelled = synthetic_rows(400, seed=1)
    labelled.loc[labelled.index[-40:], TARGET] = np.nan
    labelled.to_csv(out / "synthetic_labelled.csv", index=False, lineterminator="\n")
    candidates = pd.concat(
        [synthetic_rows(30, seed=2), synthetic_rows(30, seed=3, density=(1.8, 2.6))], ignore_index=True
    )
    candidates.to_csv(out / "synthetic_candidates.csv", index=False, lineterminator="\n")
    print(f"wrote {out / 'synthetic_labelled.csv'} (400 rows, 360 with a label; SYNTHETIC)")
    print(f"wrote {out / 'synthetic_candidates.csv'} (60 rows; SYNTHETIC)")


if __name__ == "__main__":
    main(*sys.argv[1:2])
