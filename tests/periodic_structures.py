"""Small periodic structures of known dimensionality, built by hand for the tests.

Every structure is small enough to check on paper: the comments give the bond lengths and
the bond cutoffs of the qc stage (1.2 x the sum of ASE's covalent radii: C-C 1.82, C-H 1.28,
C-N 1.76, Fe-C 2.50, Fe-N 2.44, Fe-Fe 3.17 angstrom).
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111, graphene, make_supercell, molecule
from ase.lattice.hexagonal import Graphite

FRAMEWORK_A = 5.06
"""Cell length of :func:`cyanide_framework`: Fe-C 1.90 + C-N 1.16 + N-Fe 2.00 angstrom."""


def benzene_box() -> Atoms:
    """0D: one benzene molecule in a 20 angstrom box."""
    atoms = molecule("C6H6")
    atoms.set_cell([20.0, 20.0, 20.0])
    atoms.center()
    atoms.pbc = True
    return atoms


def polyethylene() -> Atoms:
    """1D: a zigzag (CH2)n chain along x (C-C 1.53, C-H 1.08), 15 angstrom apart in y and z."""
    positions = [
        [0.00, 0.00, 0.0],
        [1.27, 0.85, 0.0],
        [0.00, -0.60, 0.9],
        [0.00, -0.60, -0.9],
        [1.27, 1.45, 0.9],
        [1.27, 1.45, -0.9],
    ]
    atoms = Atoms("C2H4", positions=positions, cell=[2.54, 15.0, 15.0], pbc=True)
    atoms.center(axis=(1, 2))
    return atoms


def graphene_sheet() -> Atoms:
    """2D: one graphene sheet, 20 angstrom of vacuum between its images."""
    atoms = graphene(vacuum=10.0)
    atoms.pbc = True
    return atoms


def graphite() -> Atoms:
    """2 x 2D: two graphene sheets per cell, 3.35 angstrom apart and not bonded to each other."""
    return Graphite("C", latticeconstant={"a": 2.46, "c": 6.70})


def diamond() -> Atoms:
    """3D: the conventional cell of diamond, 8 atoms."""
    return bulk("C", "diamond", a=3.567, cubic=True)


def lonsdaleite() -> Atoms:
    """3D: hexagonal diamond, 4 atoms; the same composition and bond length as diamond, another net."""
    a, c = 2.522, 4.119
    cell = [[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]]
    scaled = [[1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.5], [1 / 3, 2 / 3, 0.375], [2 / 3, 1 / 3, 0.875]]
    return Atoms("C4", scaled_positions=scaled, cell=cell, pbc=True)


def copper_slab() -> Atoms:
    """2D: three layers of fcc Cu(111) with 10 angstrom of vacuum on each side."""
    atoms = fcc111("Cu", size=(1, 1, 3), a=3.61, vacuum=10.0)
    atoms.pbc = True
    return atoms


def cyanide_framework(shift=(0.0, 0.0, 0.0)) -> Atoms:
    """3D: a primitive cubic net of Fe joined by cyanide along x, y and z (7 atoms).

    Every Fe-C#N-Fe bridge crosses a face of the cell, so the cell alone holds no closed
    path: the framework exists only through the bonds across the boundary, in all three
    directions. The carbon binds one non-metal (N) and one metal (Fe).
    """
    positions = [[0.0, 0.0, 0.0]]
    symbols = ["Fe"]
    for axis in range(3):
        for symbol, along in (("C", 1.90), ("N", 3.06)):
            position = [0.0, 0.0, 0.0]
            position[axis] = along
            positions.append(position)
            symbols.append(symbol)
    atoms = Atoms(symbols, positions=positions, cell=[FRAMEWORK_A] * 3, pbc=True)
    atoms.positions += shift
    return atoms


def interpenetrated() -> Atoms:
    """2 x 3D: two cyanide frameworks, the second moved by half the body diagonal (14 atoms).

    The lines of the two nets are 2.53 angstrom apart, beyond every bond cutoff between them.
    """
    half = FRAMEWORK_A / 2
    return cyanide_framework() + cyanide_framework(shift=(half, half, half))


def interpenetrated_primitive() -> Atoms:
    """The crystal of :func:`interpenetrated` in its primitive (body-centred) cell: 7 atoms.

    The centring translation that turns one net into the other is a lattice vector here, so
    the cell holds one connected component that stands for both nets.
    """
    half = FRAMEWORK_A / 2
    atoms = cyanide_framework()
    atoms.set_cell([[-half, half, half], [half, -half, half], [half, half, -half]], scale_atoms=False)
    return atoms


def framework_with_guest() -> Atoms:
    """3D + 0D: the cyanide framework with one methane in the middle of its cavity (12 atoms).

    The methane hydrogens are 2.6 angstrom or more from every framework atom.
    """
    half, d = FRAMEWORK_A / 2, 0.63
    offsets = [(0, 0, 0), (d, d, d), (-d, -d, d), (-d, d, -d), (d, -d, -d)]
    guest = Atoms("CH4", positions=[[half + o[0], half + o[1], half + o[2]] for o in offsets])
    return cyanide_framework() + guest


def framework_with_chain() -> Atoms:
    """3D + 1D: the cyanide framework with a carbon chain along z through its channel (11 atoms).

    The chain (C-C 1.265) runs 2.53 angstrom from the lines of the framework, just beyond
    the Fe-C cutoff of 2.50; its nearest framework atoms are a carbon at 2.61 and a nitrogen
    at 2.58 angstrom.
    """
    half = FRAMEWORK_A / 2
    chain = Atoms("C4", positions=[[half, half, k * FRAMEWORK_A / 4] for k in range(4)])
    return cyanide_framework() + chain


def sheared(atoms: Atoms) -> Atoms:
    """The same crystal in another unit cell: a' = a + b, b' = b + c, c' = c (determinant 1)."""
    out = atoms.copy()
    cell = np.asarray(atoms.cell.array)
    out.set_cell(np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]]) @ cell, scale_atoms=False)
    return out


def supercell(atoms: Atoms, matrix=((2, 1, 0), (0, 1, 0), (0, 1, 2))) -> Atoms:
    """A supercell with a non-diagonal matrix (determinant 4 by default)."""
    return make_supercell(atoms, np.array(matrix))


def reordered(atoms: Atoms, seed: int = 0) -> Atoms:
    """The same atoms in a random order."""
    return atoms[np.random.default_rng(seed).permutation(len(atoms))]


def lattice_shifted(atoms: Atoms, seed: int = 0) -> Atoms:
    """Every atom moved by its own random lattice vector (up to three cells in each direction)."""
    out = atoms.copy()
    shifts = np.random.default_rng(seed).integers(-3, 4, size=(len(atoms), 3))
    out.positions += shifts @ np.asarray(atoms.cell.array)
    return out
