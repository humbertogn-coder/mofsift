"""Structure files."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

_FULL_OCCUPANCY_TOLERANCE = 1e-3  # an occupancy written as 0.9999 counts as full


class StructureError(ValueError):
    """A structure file cannot be read or is not a periodic crystal structure."""


def read_structure(path: str | Path) -> Atoms:
    """Read one periodic structure from a CIF file.

    A file that had to be simplified (several data blocks, partial occupancy) is read all the
    same; :func:`read_structure_with_notes` says what was done to it.
    """
    return read_structure_with_notes(path)[0]


def read_structure_with_notes(path: str | Path) -> tuple[Atoms, list[str]]:
    """Read one periodic structure from a CIF file, and say what the reader had to decide.

    A CIF can describe more than one ordered structure. The notes name each such case:

    * several data blocks hold atoms: the last one is read, the others are left out;
    * sites shared by several elements (substitutional disorder): the reader keeps one
      element per site;
    * sites with an occupancy below 1 (partly occupied positions, alternative positions of
      a disordered group): every one of them is read as a full atom.

    The list is empty for a file that holds one ordered structure. The structure that is
    returned is the same with and without notes.
    """
    path = Path(path)
    if not path.exists():
        raise StructureError(f"file not found: {path.name}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            blocks = read(str(path), index=":", format="cif")  # every data block that holds atoms
    except Exception as err:  # ASE raises many different errors on malformed CIFs
        text = " ".join(str(err).split())
        raise StructureError(f"{type(err).__name__}: {text[:160]}" if text else type(err).__name__) from err
    atoms = blocks[-1] if blocks else None
    if not isinstance(atoms, Atoms) or len(atoms) == 0:
        raise StructureError("the file contains no atoms")
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    if not np.isfinite(volume) or volume < 1e-6:
        raise StructureError("the file has no unit cell")
    atoms.pbc = True
    notes = []
    if len(blocks) > 1:
        notes.append(f"{len(blocks)} data blocks with atoms: the last one was read")
    notes += _occupancy_notes(atoms)
    return atoms, notes


def _occupancy_notes(atoms: Atoms) -> list[str]:
    """What ASE recorded on sites that are not fully occupied by one element."""
    occupancy = atoms.info.get("occupancy")
    kinds = atoms.arrays.get("spacegroup_kinds")
    if not occupancy or kinds is None:
        return []
    shared = partial = 0
    for kind in kinds.tolist():
        elements = occupancy.get(str(kind), {})
        if len(elements) > 1:
            shared += 1
        elif any(float(value) < 1.0 - _FULL_OCCUPANCY_TOLERANCE for value in elements.values()):
            partial += 1
    notes = []
    if shared:
        notes.append(f"{shared} site(s) shared by several elements: one element was kept per site")
    if partial:
        notes.append(f"{partial} site(s) with partial occupancy were read as full atoms")
    return notes
