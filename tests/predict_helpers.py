"""Synthetic data for the tests of ``mofsift.predict``.

Everything here is **invented**: compositions drawn at random, geometric descriptors drawn at
random, and a "gap" computed from a made-up formula plus noise. No value is a result of any
calculation or measurement; the tables only have the columns and the types of real ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "gap_synthetic"
SMALL_MODEL = {"kind": "extra_trees", "n_members": 2, "n_estimators": 12}
"""A two-member ensemble of twelve trees each: enough to exercise every code path in a second."""


def synthetic_table(n: int = 120, seed: int = 0, *, unlabelled: int = 10) -> pd.DataFrame:
    """A table with the inputs of ``mofal_c`` under the column names of mofsift, and a made-up label.

    The label is ``3.0`` for zinc and ``0.8`` otherwise, plus ``0.5 * density`` and Gaussian noise
    of 0.2: a relation a model can learn, chosen for that reason only. The last ``unlabelled``
    rows have no label.
    """
    rng = np.random.default_rng(seed)
    metals = rng.choice(["Zn", "Cu", "Fe", "Co"], n)
    carbon, hydrogen = rng.integers(8, 40, n), rng.integers(4, 30, n)
    oxygen, metal = rng.integers(4, 16, n), rng.integers(1, 5, n)
    pld = rng.uniform(3.0, 12.0, n)
    density = rng.uniform(0.3, 1.8, n)
    table = pd.DataFrame(
        {
            "formula": [
                f"C{c}H{h}O{o}{m}{k}"
                for c, h, o, m, k in zip(carbon, hydrogen, oxygen, metals, metal, strict=True)
            ],
            "n_atoms": pd.array(carbon + hydrogen + oxygen + metal, dtype="Int64"),
            "density": pd.array(density, dtype="Float64"),
            "volume": pd.array(rng.uniform(800.0, 9000.0, n), dtype="Float64"),
            "pld": pd.array(pld, dtype="Float64"),
            "lcd": pd.array(pld + rng.uniform(0.0, 4.0, n), dtype="Float64"),
            "metal": pd.array(metals, dtype="string"),
            "topology": pd.array(rng.choice(["pcu", "cds", "bcu"], n), dtype="string"),
        },
        index=pd.Index([f"s{i:03d}" for i in range(n)], name="id"),
    )
    label = np.where(metals == "Zn", 3.0, 0.8) + 0.5 * density + rng.normal(0.0, 0.2, n)
    if unlabelled:
        label[-unlabelled:] = np.nan
    table[TARGET] = pd.array(label, dtype="Float64")
    return table
