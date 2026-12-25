"""The bond graph the chemistry checks read, and the first coordination shell of a metal.

**Bond definition.** Two atoms are bonded when their distance is below ``bond_factor`` times
the sum of their covalent radii. The radii are ASE's (``ase.data.covalent_radii``, from
Cordero et al., *Dalton Trans.* 2008, 2832) and the factor is ``qc.bond_factor``; the
neighbour list is built with the same call as in :mod:`mofsift.qc.checks`, so the two modules
see the same bonds. Nothing else decides what a bond is: no bond orders, no electron counts.

What this implies:

* A metal-ligand contact longer than the cutoff is not a bond. With the default factor of 1.2
  the cutoff for Cu-O is 2.38 A, so the elongated axial bonds of a Jahn-Teller distorted
  Cu(II) centre (2.3 to 2.6 A) may or may not count, and the coordination number changes with
  them. Contacts between the bond cutoff and ``near_contact_factor`` are therefore counted
  separately (*near contacts*).
* For large cations the cutoff is generous (La-C 3.40 A, K-H 2.81 A), and atoms that are not
  donors fall inside it: the hydrogen atoms of a coordinated water or hydroxide, and the
  central atom of a group that binds through its oxygen atoms (the carbon of a chelating
  carboxylate, the nitrogen of a nitrate). The *first shell* defined below leaves these out.
* The radii of ASE are single values per element (for Mn, Fe and Co the low-spin ones), so
  the ratio of a distance to the sum of the radii is a coarse scale, not a bond order.

**First shell** (the donor atoms of a metal atom): its bonded non-metal neighbours, except

1. a hydrogen atom that is bonded to a non-metal atom, and
2. an atom other than oxygen that is bonded to an oxygen atom of the same shell which is
   closer to the metal.

Metal-metal contacts are never part of the first shell. The coordination number of the
chemistry checks is the size of the first shell.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.neighborlist import natural_cutoffs, neighbor_list

from mofsift.chem import is_metal


@dataclass(frozen=True)
class Neighbour:
    """One bonded (or near) neighbour of an atom."""

    index: int  # index of the neighbouring atom in the structure
    offset: tuple[int, int, int]  # lattice translation of the image that is the neighbour
    distance: float  # angstrom
    vector: tuple[float, float, float]  # from the atom to this neighbour
    ratio: float  # distance / (sum of the two covalent radii)

    @property
    def array(self) -> np.ndarray:
        return np.array(self.vector)


@dataclass
class BondGraph:
    """Bonds of one periodic structure under the covalent-radius definition."""

    symbols: list[str]
    bond_factor: float
    bonds: list[list[Neighbour]]  # all bonded neighbours of each atom, nearest first
    near_factor: float
    near: list[list[Neighbour]] = field(default_factory=list)  # contacts between the two factors
    metal: list[bool] = field(init=False)
    radii: list[float] = field(init=False)
    _shells: dict[int, list[Neighbour]] = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.metal = [is_metal(s) for s in self.symbols]
        self.radii = [float(covalent_radii[atomic_numbers[s]]) for s in self.symbols]

    # ------------------------------------------------------------ basic views
    def __len__(self) -> int:
        return len(self.symbols)

    @property
    def metal_atoms(self) -> list[int]:
        return [i for i, m in enumerate(self.metal) if m]

    def nonmetal_neighbours(self, i: int) -> list[Neighbour]:
        return [n for n in self.bonds[i] if not self.metal[n.index]]

    def metal_neighbours(self, i: int) -> list[Neighbour]:
        return [n for n in self.bonds[i] if self.metal[n.index]]

    def nonmetal_symbols(self, i: int) -> list[str]:
        """Sorted element symbols of the non-metal atoms bonded to atom ``i``."""
        return sorted(self.symbols[n.index] for n in self.nonmetal_neighbours(i))

    def bonded(self, a: Neighbour, b: Neighbour) -> bool:
        """Whether two neighbours of one atom are bonded to each other (same definition)."""
        gap = float(np.linalg.norm(a.array - b.array))
        return 0.0 < gap < self.bond_factor * (self.radii[a.index] + self.radii[b.index])

    # -------------------------------------------------------------- first shell
    def _shell(self, i: int, candidates: list[Neighbour]) -> list[Neighbour]:
        """``candidates`` (non-metal neighbours of metal ``i``) without rules 1 and 2 of the module."""
        shell = []
        for n in candidates:
            symbol = self.symbols[n.index]
            if symbol == "H" and self.nonmetal_neighbours(n.index):
                continue
            if symbol != "O" and any(
                self.symbols[o.index] == "O" and o.distance < n.distance and self.bonded(n, o)
                for o in candidates
            ):
                continue
            shell.append(n)
        return shell

    def first_shell(self, i: int) -> list[Neighbour]:
        """Donor atoms of metal atom ``i``, nearest first."""
        if i not in self._shells:
            self._shells[i] = self._shell(i, self.nonmetal_neighbours(i))
        return self._shells[i]

    def near_contacts(self, i: int) -> list[Neighbour]:
        """Possible donor atoms of metal ``i`` just outside the bond cutoff.

        Non-metal atoms other than hydrogen and carbon whose distance is between
        ``bond_factor`` and ``near_factor`` times the sum of the covalent radii, without the
        atoms rule 2 excludes (the test then uses the bonded and the near neighbours together).
        """
        if not self.near:
            return []
        outer = [n for n in self.near[i] if not self.metal[n.index]]
        if not outer:
            return []
        candidates = sorted([*self.nonmetal_neighbours(i), *outer], key=lambda n: n.distance)
        kept = {id(n) for n in self._shell(i, candidates)}
        return [n for n in outer if id(n) in kept and self.symbols[n.index] not in ("H", "C")]

    def donor_of(self) -> list[list[int]]:
        """For every atom, the metal atoms that have it in their first shell (with repeats per image)."""
        out: list[list[int]] = [[] for _ in self.symbols]
        for m in self.metal_atoms:
            for n in self.first_shell(m):
                out[n.index].append(m)
        return out


def build_graph(atoms: Atoms, bond_factor: float, near_contact_factor: float | None = None) -> BondGraph:
    """Bond graph of ``atoms`` with the bond definition of the qc stage.

    ``near_contact_factor`` (larger than ``bond_factor``) also collects the contacts between
    the two factors; ``None`` or a value that is not larger collects none.
    """
    symbols = list(atoms.get_chemical_symbols())
    radii = np.array([covalent_radii[atomic_numbers[s]] for s in symbols])
    n = len(symbols)

    def collect(factor: float) -> list[list[Neighbour]]:
        out: list[list[Neighbour]] = [[] for _ in range(n)]
        # the same call as in mofsift.qc.checks.check_atoms, so that both see the same bonds
        i, j, d, vec, shift = neighbor_list("ijdDS", atoms, cutoff=natural_cutoffs(atoms, mult=factor))
        for a, b, dist, v, s in zip(i, j, d, vec, shift, strict=True):
            out[int(a)].append(
                Neighbour(
                    index=int(b),
                    offset=(int(s[0]), int(s[1]), int(s[2])),
                    distance=float(dist),
                    vector=(float(v[0]), float(v[1]), float(v[2])),
                    ratio=float(dist / (radii[a] + radii[b])),
                )
            )
        for entries in out:
            entries.sort(key=lambda e: (e.distance, e.index, e.offset))
        return out

    bonds = collect(bond_factor)
    wide = near_contact_factor is not None and near_contact_factor > bond_factor
    if wide:
        # a pair of the wider list that is not in the bond list lies between the two factors
        bonded = {(a, e.index, e.offset) for a, entries in enumerate(bonds) for e in entries}
        near = [
            [e for e in entries if (a, e.index, e.offset) not in bonded]
            for a, entries in enumerate(collect(float(near_contact_factor)))
        ]
    else:
        near = [[] for _ in range(n)]
    return BondGraph(
        symbols=symbols,
        bond_factor=float(bond_factor),
        bonds=bonds,
        near_factor=float(near_contact_factor) if wide else float(bond_factor),
        near=near,
    )
