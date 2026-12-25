"""Structure identity: a hash of the geometry, and groups of rows that hold the same structure.

Three levels of identity are kept apart.

* **Design**: the record ID (``id``), a hash of what defines the candidate (topology and
  building blocks, or the text of a file). One framework can have several designs.
* **Geometry**: :func:`geometry_hash`, a hash of the cell and of the atoms in it. Equal for the
  same atoms in another order, or moved by lattice vectors; different for any other change.
  It finds exact duplicates and needs no tolerance.
* **Structure**: :func:`find_groups`, the rows whose periodic structures match within
  tolerances whatever the origin, the unit cell or the supercell that describes them
  (pymatgen ``StructureMatcher``). Optional (``qc.duplicates.enabled``), because it compares
  structures in pairs.

Rows of one reduced composition that do not match are reported as a group as well: they
are different conformations of one framework or different frameworks of one composition
(potential polymorphs). Nothing here is a verdict, and nothing is merged or removed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import reduce
from math import gcd

import numpy as np
from ase import Atoms

from mofsift.chem import count_symbols, hill_formula
from mofsift.config import DuplicatesConfig
from mofsift.qc.dimensionality import periodic_bonds

GEOMETRY_HASH_VERSION = 1
"""Version of the definition of :func:`geometry_hash`; it is the digit after the ``g``."""
GRID = 1 << 20
"""Lengths (angstrom), angles (degrees) and fractional coordinates are rounded to 1/GRID."""
SHELLS = 6
"""Number of bonds up to which :func:`bond_fingerprint` looks around every atom."""

EXACT, SAME_CELL, OTHER_CELL, SUPERCELL = "exact", "same_cell", "other_cell", "supercell"
KINDS = (EXACT, SAME_CELL, OTHER_CELL, SUPERCELL)
"""Values of ``duplicate_kind``, from the closest relation to the most distant one."""


def geometry_hash(atoms: Atoms) -> str:
    """Hash of a periodic structure: its cell parameters and the atoms in the cell.

    Invariant to the order of the atoms, to moving any atom by a lattice vector and to a
    rotation of the crystal as a whole (the cell enters as lengths and angles). Not
    invariant to a shift of the origin, to another choice of unit cell or supercell, or to
    any change of a number beyond the rounding: these give another hash.

    Cell lengths (angstrom), cell angles (degrees) and fractional coordinates are rounded to
    the nearest multiple of 2^-20 (9.5e-7). A power of two is used so that a number
    written with a fixed number of decimals, as in a CIF, never lies on the boundary between
    two rounded values, where an error of 1e-16 would decide. The hash is made from
    numbers only: comments and labels of the file it was read from play no part.
    """
    cell = np.asarray(atoms.cell.array, dtype=float)
    inverse = np.linalg.inv(cell)
    positions = np.asarray(atoms.positions, dtype=float)
    # Written out element by element, so that the result for one atom cannot depend on the others.
    fractional = (
        positions[:, 0:1] * inverse[0] + positions[:, 1:2] * inverse[1] + positions[:, 2:3] * inverse[2]
    )
    grid = np.rint(fractional * GRID).astype(np.int64) % GRID
    sites = sorted(zip(atoms.numbers.tolist(), *grid.T.tolist(), strict=True))
    payload = {
        "version": GEOMETRY_HASH_VERSION,
        "cell": [int(x) for x in np.rint(atoms.cell.cellpar() * GRID)],
        "right_handed": bool(np.linalg.det(cell) > 0),
        "sites": sites,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"g{GEOMETRY_HASH_VERSION}-{hashlib.sha256(text.encode('ascii')).hexdigest()[:16]}"


def reduced_formula(atoms: Atoms) -> str:
    """Formula with the element counts divided by their greatest common divisor, Hill order."""
    counts = count_symbols(atoms.get_chemical_symbols())
    divisor = reduce(gcd, counts.values())
    return hill_formula({symbol: count // divisor for symbol, count in counts.items()})


def coordination_sequences(
    atoms: Atoms, bond_factor: float = 1.2, shells: int = SHELLS
) -> list[tuple[int, ...]]:
    """For every atom, the number of atoms reached in exactly 1, 2, ... ``shells`` bonds.

    Counted in the infinite periodic network, with the bonds of the qc stage. For diamond
    every atom has 4, 12, 24, 42, 64, 92; for a graphene sheet 3, 6, 9, 12, 15, 18.
    """
    first, second, _, offsets = periodic_bonds(atoms, bond_factor)
    neighbours: list[set[tuple[int, int, int, int]]] = [set() for _ in range(len(atoms))]
    for a, b, s in zip(first.tolist(), second.tolist(), offsets.tolist(), strict=True):
        neighbours[a].add((b, s[0], s[1], s[2]))
    sequences = []
    for start in range(len(atoms)):
        seen = {(start, 0, 0, 0)}
        frontier = [(start, 0, 0, 0)]
        sequence = []
        for _ in range(shells):
            reached = set()
            for a, x, y, z in frontier:
                for b, sx, sy, sz in neighbours[a]:
                    node = (b, x + sx, y + sy, z + sz)
                    if node not in seen:
                        seen.add(node)
                        reached.add(node)
            sequence.append(len(reached))
            frontier = list(reached)
        sequences.append(tuple(sequence))
    return sequences


def bond_fingerprint(atoms: Atoms, bond_factor: float = 1.2, shells: int = SHELLS) -> str:
    """Hash of the bonds around every atom: its element and its coordination sequence.

    The fingerprint is made from the distinct (element, coordination sequence) pairs and the
    share of the atoms that each one has. It does not depend on the unit cell, the supercell,
    the order of the atoms or any deformation that keeps the bonds. Two networks that differ
    only farther than ``shells`` bonds from every atom (the same building blocks on another
    net) have the same fingerprint.
    """
    counts: dict[tuple[int, tuple[int, ...]], int] = {}
    pairs = zip(atoms.numbers.tolist(), coordination_sequences(atoms, bond_factor, shells), strict=True)
    for key in pairs:
        counts[key] = counts.get(key, 0) + 1
    divisor = reduce(gcd, counts.values())
    payload = [[z, list(seq), n // divisor] for (z, seq), n in sorted(counts.items())]
    text = json.dumps({"shells": shells, "atoms": payload}, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


# ------------------------------------------------------------------ groups
@dataclass(frozen=True)
class Entry:
    """What the comparison needs to know about one row before it reads any structure."""

    id: str
    geometry_hash: str
    formula: str  # reduced formula
    n_atoms: int
    design: str | None = None  # net and nodes of an assembled structure; None for a file


@dataclass
class Identity:
    """Result of the comparison for one row (``None`` = not established)."""

    structure_id: str | None = None
    duplicate_of: str | None = None
    duplicate_kind: str | None = None
    composition_group: str | None = None
    conformation_group: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class _Prepared:
    """One structure in the forms the matcher needs."""

    cellpar: np.ndarray
    n_atoms: int
    reduced: object  # pymatgen Structure in its Niggli cell
    primitive: object | None  # the same for its primitive cell; None when the cell is primitive


def _prepare(atoms: Atoms, stol: float) -> _Prepared:
    from pymatgen.core import Lattice, Structure

    structure = Structure(
        Lattice(np.asarray(atoms.cell.array, dtype=float)),
        atoms.get_chemical_symbols(),
        np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float),
    )
    # The tolerance of the search for a smaller cell is the displacement the matcher accepts.
    tolerance = stol * (structure.volume / len(structure)) ** (1 / 3)
    primitive = structure.get_primitive_structure(tolerance=tolerance)
    return _Prepared(
        cellpar=np.asarray(atoms.cell.cellpar(), dtype=float),
        n_atoms=len(structure),
        reduced=structure.get_reduced_structure(reduction_algo="niggli"),
        primitive=primitive.get_reduced_structure(reduction_algo="niggli")
        if len(primitive) < len(structure)
        else None,
    )


def _relation(matcher, first: _Prepared, second: _Prepared, cfg: DuplicatesConfig) -> str | None:
    """How two structures of one reduced composition are related, or None when they do not match."""
    if first.n_atoms == second.n_atoms and matcher.fit(
        first.reduced, second.reduced, skip_structure_reduction=True
    ):
        lengths = np.abs(first.cellpar[:3] / second.cellpar[:3] - 1.0).max() <= cfg.ltol
        angles = np.abs(first.cellpar[3:] - second.cellpar[3:]).max() <= cfg.angle_tol
        return SAME_CELL if lengths and angles else OTHER_CELL
    if first.primitive is None and second.primitive is None:
        return None
    a = first.primitive if first.primitive is not None else first.reduced
    b = second.primitive if second.primitive is not None else second.reduced
    if len(a) == len(b) and matcher.fit(a, b, skip_structure_reduction=True):
        return SUPERCELL
    return None


def find_groups(
    entries: Sequence[Entry],
    load: Callable[[str], Atoms],
    cfg: DuplicatesConfig,
    bond_factor: float = 1.2,
) -> dict[str, Identity]:
    """Group rows that hold the same periodic structure, and rows of one composition that do not.

    ``load`` returns the structure of a row; it is called only for rows that have to be
    compared (another row has the same reduced composition and another geometry hash).

    The entries are worked through in the order of their IDs and a group is named by its
    smallest ID, so the result for a row depends on which rows are in the table and not on
    their order. Within one reduced composition a structure is compared with the first
    member of every group found so far and joins the first one it matches; the relation that
    was found is its ``duplicate_kind``. Matching within a tolerance is not transitive: two
    structures that both match a third need not match each other, and a structure near the
    tolerance can match more than one group. It is then in the group of the smallest ID.
    """
    from pymatgen.core.structure_matcher import StructureMatcher

    ids = [entry.id for entry in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("the rows to compare must have different IDs")
    matcher = StructureMatcher(
        ltol=cfg.ltol,
        stol=cfg.stol,
        angle_tol=cfg.angle_tol,
        primitive_cell=False,
        scale=False,
        attempt_supercell=False,
    )
    result = {entry.id: Identity() for entry in entries}
    by_formula: dict[str, list[Entry]] = {}
    for entry in sorted(entries, key=lambda e: e.id):
        by_formula.setdefault(entry.formula, []).append(entry)
    for members in by_formula.values():
        _one_composition(members, load, cfg, matcher, bond_factor, result)
    return result


def _one_composition(
    members: list[Entry],
    load: Callable[[str], Atoms],
    cfg: DuplicatesConfig,
    matcher,
    bond_factor: float,
    result: dict[str, Identity],
) -> None:
    """The rows of one reduced composition, in ID order: fill their entries of ``result``."""
    same_hash: dict[str, list[Entry]] = {}
    for entry in members:
        same_hash.setdefault(entry.geometry_hash, []).append(entry)
    distinct = [rows[0] for rows in same_hash.values()]  # the smallest ID of each geometry, ascending
    structures: dict[str, Atoms] = {}
    prepared: dict[str, _Prepared] = {}

    def limit(entry: Entry) -> str | None:
        """Why a structure is compared by its hash only; None when it can be matched."""
        if len(distinct) > cfg.max_group_size:
            return (
                f"{len(distinct)} different structures of this composition "
                f"(qc.duplicates.max_group_size is {cfg.max_group_size}): compared by geometry hash only"
            )
        if entry.n_atoms > cfg.max_atoms:
            return (
                f"{entry.n_atoms} atoms (qc.duplicates.max_atoms is {cfg.max_atoms}): "
                "compared by geometry hash only"
            )
        return None

    def ready(entry: Entry) -> _Prepared:
        if entry.id not in prepared:
            structures[entry.id] = load(entry.id)
            prepared[entry.id] = _prepare(structures[entry.id], cfg.stol)
        return prepared[entry.id]

    def note(entry: Entry, text: str) -> None:
        for row in same_hash[entry.geometry_hash]:
            result[row.id].notes.append(text)

    founders: list[Entry] = []  # the first member of every structure group
    matched: dict[str, tuple[str, str]] = {}  # ID -> (founder, relation)
    for entry in distinct:
        why_not = limit(entry)
        if why_not is not None:
            note(entry, why_not)
        elif len(distinct) > 1:
            for founder in founders:
                if limit(founder) is not None:
                    continue
                try:
                    relation = _relation(matcher, ready(founder), ready(entry), cfg)
                except Exception as err:  # pymatgen can fail on unusual cells; the row says so
                    text = " ".join(str(err).split())[:120]
                    note(
                        entry,
                        f"comparison with {founder.id} failed: {type(err).__name__}"
                        + (f": {text}" if text else ""),
                    )
                    continue
                if relation is not None:
                    matched[entry.id] = (founder.id, relation)
                    break
        if entry.id not in matched:
            founders.append(entry)

    for entry in distinct:
        founder_id, relation = matched.get(entry.id, (entry.id, EXACT))
        for row in same_hash[entry.geometry_hash]:
            identity = result[row.id]
            identity.structure_id = founder_id
            if row.id != founder_id:
                identity.duplicate_of = founder_id
                identity.duplicate_kind = relation

    if len(founders) < 2:
        return
    # Same composition, structures that do not match: potential polymorphs or conformations.
    for entry in members:
        result[entry.id].composition_group = founders[0].id
    # Among them, the rows of one design (same net and nodes) whose bonds agree as well.
    entry_of = {entry.id: entry for entry in members}
    by_design: dict[str, list[Entry]] = {}
    for entry in members:
        if entry.design is not None:
            by_design.setdefault(entry.design, []).append(entry)
    fingerprints: dict[str, str | None] = {}
    for rows in by_design.values():
        if len({result[row.id].structure_id for row in rows}) < 2:
            continue
        by_bonds: dict[str, list[Entry]] = {}
        for row in rows:
            founder_id = str(result[row.id].structure_id)
            if founder_id not in fingerprints:
                fingerprints[founder_id] = None
                founder = entry_of[founder_id]
                if limit(founder) is None:
                    try:
                        ready(founder)
                        fingerprints[founder_id] = bond_fingerprint(structures[founder_id], bond_factor)
                    except Exception as err:
                        note(founder, f"bonds could not be compared: {type(err).__name__}")
            fingerprint = fingerprints[founder_id]
            if fingerprint is not None:
                by_bonds.setdefault(fingerprint, []).append(row)
        for alike in by_bonds.values():
            if len({result[row.id].structure_id for row in alike}) > 1:
                for row in alike:
                    result[row.id].conformation_group = alike[0].id
