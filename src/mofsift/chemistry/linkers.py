"""What the linker of a row implies for its structure, read from ``linker_smiles`` with RDKit.

``linker_smiles`` holds the linker as a neutral molecule, carboxylic acid groups included
(``O=C(O)c1ccc(C(=O)O)cc1`` for terephthalate). From it follow

* the number of carboxylic acid groups per linker;
* the number of linkers in the cell, from the atom counts of the elements of the linker other
  than oxygen and hydrogen (the oxygen and hydrogen of a cell also belong to the nodes);
* the *environment* of every atom of the linker other than oxygen and hydrogen: its element
  and the elements of its bonded neighbours.

The number of linkers can be derived only for a single linker without explicit connection
points (``[*]``), and only when every element gives the same whole number. Carbon that does
not belong to the linker (a capping formate, a solvent molecule) therefore makes the
comparison ``indeterminate`` instead of wrong.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

_ACID_SMARTS = "[#6][CX3](=[OX1])[OX2H1,OX1-]"
"""A carboxylic acid or carboxylate carbon with a carbon neighbour, as in the structures."""

Environment = tuple[str, tuple[str, ...]]


class LinkerError(ValueError):
    """The linker information of a row cannot be used; the message says why."""


class ExplicitConnectionPoints(LinkerError):
    """The linker is written with ``[*]``: its binding groups belong to other blocks."""


@dataclass(frozen=True)
class Linker:
    """One linker molecule as the comparisons need it."""

    smiles: str
    n_acid_groups: int
    counts: Mapping[str, int]  # atoms per element, oxygen and hydrogen left out
    environments: Mapping[Environment, int]  # atoms other than O and H, by element and neighbours


def environment_label(environment: Environment) -> str:
    """``C(C,C,H)``: an atom and the elements bonded to it."""
    symbol, neighbours = environment
    return f"{symbol}({','.join(neighbours)})"


def parse_linker(smiles: str) -> Linker:
    """Read one SMILES. Raises :class:`LinkerError` for an invalid one or one with ``[*]``."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smiles)
    finally:
        RDLogger.EnableLog("rdApp.*")
    if mol is None:
        raise LinkerError(f"the SMILES {smiles!r} cannot be read")
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        raise ExplicitConnectionPoints("the linker is given with explicit connection points")
    acid_carbons = {match[1] for match in mol.GetSubstructMatches(Chem.MolFromSmarts(_ACID_SMARTS))}
    n_acid = len(acid_carbons)
    mol = Chem.AddHs(mol)
    counts: Counter[str] = Counter()
    environments: Counter[Environment] = Counter()
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol in ("O", "H"):
            continue
        counts[symbol] += 1
        environments[(symbol, tuple(sorted(n.GetSymbol() for n in atom.GetNeighbors())))] += 1
    if not counts:
        raise LinkerError("the linker has no atom other than oxygen and hydrogen")
    return Linker(smiles, n_acid, dict(sorted(counts.items())), dict(sorted(environments.items())))


def parse_linkers(text: str) -> list[Linker]:
    """The linkers of a ``linker_smiles`` cell (``;`` between several)."""
    parts = [part.strip() for part in text.split(";") if part.strip()]
    if not parts:
        raise LinkerError("linker_smiles is empty")
    return [parse_linker(part) for part in parts]


def linkers_per_cell(linker: Linker, cell_counts: Mapping[str, int]) -> int:
    """Number of linker molecules in a cell with the element counts ``cell_counts``.

    Raises :class:`LinkerError` when the elements of the linker do not all give the same whole
    number, which happens when the cell holds other organic species or lacks atoms.
    """
    ratios = {el: Fraction(int(cell_counts.get(el, 0)), n) for el, n in linker.counts.items()}
    values = set(ratios.values())
    if len(values) != 1:
        shown = ", ".join(f"{el} {float(r):g}" for el, r in ratios.items())
        raise LinkerError(f"the elements of the linker give different numbers of linkers per cell ({shown})")
    (ratio,) = values
    if ratio.denominator != 1 or ratio < 1:
        raise LinkerError(f"the cell does not hold a whole number of linkers ({float(ratio):g})")
    return int(ratio)
