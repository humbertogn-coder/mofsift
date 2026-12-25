"""Small hand-built structures for the tests of the chemistry checks.

Every structure is one metal centre with a few ligands in a periodic box that is large enough
for the images not to interact. A ligand is written in a local frame (metal at the origin,
ligand along +x, second direction +y) and placed along any direction, so the distances and
angles the tests rely on can be read from the templates below.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

BOX = 30.0
TETRAHEDRON = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
SQUARE = [(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)]
OCTAHEDRON = [*SQUARE, (0, 0, 1), (0, 0, -1)]

_METHYL_H = [(0.38, 1.03, 0.0), (0.38, -0.51, 0.89), (0.38, -0.51, -0.89)]  # C-H 1.10 A


def _water(d):
    return [("O", (d, 0, 0)), ("H", (d + 0.59, 0.76, 0)), ("H", (d + 0.59, -0.76, 0))]


def _hydroxide(d):
    return [("O", (d, 0, 0)), ("H", (d + 0.96, 0, 0))]


def _atom(symbol):
    return lambda d: [(symbol, (d, 0, 0))]


def _methyl(symbol):
    """X-CH3 bound through X (S: thiolate) or the methyl carbon itself (symbol None)."""

    def build(d):
        atoms = [] if symbol is None else [(symbol, (d, 0, 0))]
        c = d if symbol is None else d + 1.82
        return [*atoms, ("C", (c, 0, 0)), *[("H", (c + x, y, z)) for x, y, z in _METHYL_H]]

    return build


def _acetate_chelate(d):
    """Both oxygens at ``d`` from the metal; C-O 1.259 A, O-C-O 120 degrees, C-C 1.52 A."""
    c = 0.63 + float(np.sqrt(d**2 - 1.09**2))
    return [
        ("C", (c, 0, 0)),
        ("O", (c - 0.63, 1.09, 0)),
        ("O", (c - 0.63, -1.09, 0)),
        ("C", (c + 1.52, 0, 0)),
        *[("H", (c + 1.52 + x, y, z)) for x, y, z in _METHYL_H],
    ]


def _acetate_mono(d, acid=False, methyl="H"):
    """One oxygen at ``d`` from the metal, the other 2.18 A further out (with H when ``acid``)."""
    atoms = [
        ("O", (d, 0, 0)),
        ("C", (d + 1.09, 0.63, 0)),
        ("O", (d + 2.18, 0, 0)),
        ("C", (d + 1.09, 2.15, 0)),
        *[(methyl, (d + 1.09 + y, 2.15 + x, z)) for x, y, z in _METHYL_H],
    ]
    return [*atoms, ("H", (d + 2.75, -0.77, 0))] if acid else atoms


def _pyridine(d):
    ring = [("N", (d, 0, 0)), ("C", (d + 2.79, 0, 0)), ("H", (d + 3.87, 0, 0))]
    for s in (1, -1):
        ring += [("C", (d + 0.70, 1.14 * s, 0)), ("C", (d + 2.09, 1.20 * s, 0))]
        ring += [("H", (d + 0.16, 2.075 * s, 0)), ("H", (d + 2.63, 2.135 * s, 0))]
    return ring


def _umbrella_methane(d):
    """A carbon with four hydrogens that all point away from the metal: its valence is full."""
    return [("C", (d, 0, 0)), *[("H", (d + 0.55, 0.67 * a, 0.67 * b)) for a in (1, -1) for b in (1, -1)]]


LIGANDS = {
    "water": _water,
    "hydroxide": _hydroxide,
    "oxo": _atom("O"),
    "chloride": _atom("Cl"),
    "hydride": _atom("H"),
    "acetate": _acetate_chelate,
    "acetate_mono": _acetate_mono,
    "acetic_acid": lambda d: _acetate_mono(d, acid=True),
    "trifluoroacetate_mono": lambda d: _acetate_mono(d, methyl="F"),
    "pyridine": _pyridine,
    "thiolate": _methyl("S"),
    "methyl": _methyl(None),
    "umbrella_methane": _umbrella_methane,
}


def _frame(direction, roll=0.0):
    x = np.array(direction, dtype=float)
    x /= np.linalg.norm(x)
    helper = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    y = np.cross(helper, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    y, z = np.cos(roll) * y + np.sin(roll) * z, np.cos(roll) * z - np.sin(roll) * y
    return np.array([x, y, z])


def complex_(metal="Zn", ligands=(), extra=()):
    """A metal atom at the centre of the box with ``ligands`` = (name, direction, distance[, roll]).

    ``extra`` adds free species the same way, 7 A further out: they are bonded to nothing else
    and more than 4 A away from every other atom and image.
    """
    centre = np.full(3, BOX / 2)
    symbols, positions = [metal], [centre]
    for far, group in ((0.0, ligands), (7.0, extra)):
        for name, direction, distance, *rest in group:
            frame = _frame(direction, *(rest or [0.0]))
            shift = far * frame[0]
            for symbol, local in LIGANDS[name](distance):
                symbols.append(symbol)
                positions.append(centre + shift + np.array(local) @ frame)
    return Atoms(symbols, positions=positions, cell=[BOX] * 3, pbc=True)


def zinc_acetate(d=2.0, extra=()):
    """Tetrahedral Zn(O2CCH3)2(H2O)2 with the acetates bound through one oxygen: C4H10O6Zn."""
    t = TETRAHEDRON
    ligands = [("acetate_mono", t[0], d), ("acetate_mono", t[1], d), ("water", t[2], d), ("water", t[3], d)]
    return complex_("Zn", ligands, extra)


def zinc_pyridine_chloride():
    """Tetrahedral ZnCl2(pyridine)2, C10H10Cl2N2Zn: every check that applies passes."""
    t = TETRAHEDRON
    ligands = [("pyridine", t[0], 2.05), ("pyridine", t[1], 2.05, 0.5), ("chloride", t[2], 2.2)]
    return complex_("Zn", [*ligands, ("chloride", t[3], 2.2)])


def aqua(metal="Zn", directions=TETRAHEDRON, d=2.0):
    """A metal with one water molecule along each direction."""
    return complex_(metal, [("water", direction, d) for direction in directions])


def oxo_cluster(metal="Zn", directions=TETRAHEDRON, d=1.95):
    """A metal with one bare oxygen atom along each direction."""
    return complex_(metal, [("oxo", direction, d) for direction in directions])


def add_methyl(atoms, anchor, away_from, distance):
    """Append a CH3 group with its carbon ``distance`` from ``anchor``, on the far side of ``away_from``."""
    out = atoms.copy()
    frame = _frame(out.positions[anchor] - out.positions[away_from])
    carbon = out.positions[anchor] + distance * frame[0]
    for symbol, local in [("C", (0, 0, 0)), *[("H", h) for h in _METHYL_H]]:
        out.append(symbol)
        out.positions[-1] = carbon + np.array(local) @ frame
    return out
