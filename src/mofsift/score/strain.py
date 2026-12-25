"""Linker strain: how far a linker in the framework is from the shape it prefers on its own.

    E_strain = E_constrained_linker - E_relaxed_linker

Both energies are MMFF94s energies (RDKit) of **the same molecule**: the linker cut out of the
structure at its metal-ligand bonds, with the protonation it has there, every carboxylic acid
group of the linker SMILES as a carboxylate. No atom is added, so composition, charge, atom
mapping and termination are equal by construction.

* *Constrained*: the heavy atoms stay where the structure has them; only the hydrogen atoms
  relax, because their positions carry no information on the framework.
* *Relaxed*: the lowest energy among full minimisations that start from the shape in the
  framework and from ``CONFORMERS`` embedded conformers with a fixed seed.

The difference is never negative beyond the convergence of the minimiser, because the first of
these starts is the constrained shape itself.

What it is not: MMFF94s is a force field for organic molecules in the gas phase. A carboxylate
in the framework is bound to metals, the free anion is not, so the value contains the repulsion
between the charged ends. For a structure **as assembled** the bonds between blocks have the
lengths the assembly gave them, and most of the value is that artefact, not strain of the
framework. Compare values between structures relaxed in the same way only.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from ase import Atoms

from mofsift.chemistry.environment import BondGraph, build_graph

COLUMNS = {
    "linker_strain": "Float64",
    "linker_strain_mean": "Float64",
    "linker_strain_n": "Int64",
    "linker_strain_category": "string",
    "linker_strain_reason": "string",
    "linker_strain_structure": "string",
}
OK, INDETERMINATE = "ok", "indeterminate"
CONFORMERS = 10
SEED = 42
MAX_STEPS = 2000
KCAL_TO_KJ = 4.184
MAX_HEAVY_ATOMS = 80
MAX_MATCHES = 1000


class StrainError(ValueError):
    """The linker cannot be extracted or evaluated reliably; the message says why."""


def _organic_pieces(graph: BondGraph, atoms: Atoms) -> list[tuple[list[int], np.ndarray]]:
    """Connected non-metal pieces that hold carbon: atom indices and unwrapped positions."""
    cell, positions = np.asarray(atoms.cell), atoms.get_positions()
    seen: dict[int, np.ndarray] = {}
    pieces = []
    for root in range(len(graph)):
        if graph.metal[root] or root in seen:
            continue
        seen[root] = np.zeros(3, dtype=int)
        members, queue = [root], deque([root])
        while queue:
            a = queue.popleft()
            for n in graph.nonmetal_neighbours(a):
                offset = seen[a] + np.array(n.offset)
                if n.index not in seen:
                    seen[n.index] = offset
                    members.append(n.index)
                    queue.append(n.index)
                elif not np.array_equal(seen[n.index], offset):
                    raise StrainError("the organic part is periodic: no single linker can be cut out")
        if any(graph.symbols[i] == "C" for i in members):
            members.sort()
            pieces.append((members, np.array([positions[i] + seen[i] @ cell for i in members])))
    return pieces


def template(smiles: str):
    """The linker molecule with its acid groups as carboxylates, without hydrogen atoms."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise StrainError(f"the SMILES {smiles!r} cannot be read")
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        raise StrainError("the linker is given with explicit connection points, not as a molecule")
    for match in mol.GetSubstructMatches(Chem.MolFromSmarts("[CX3](=O)[OX2H1]")):
        mol.GetAtomWithIdx(match[2]).SetFormalCharge(-1)
    Chem.SanitizeMol(mol)
    return mol


def _molecule(graph: BondGraph, members: list[int], positions: np.ndarray, reference):
    """The piece as an RDKit molecule with the bond orders of ``reference`` and its own hydrogens."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    index = {atom: k for k, atom in enumerate(members)}
    plain = Chem.RWMol()
    for atom in members:
        new = Chem.Atom(graph.symbols[atom])
        new.SetNoImplicit(True)
        plain.AddAtom(new)
    for atom in members:
        for n in graph.nonmetal_neighbours(atom):
            a, b = index[atom], index[n.index]
            if a < b and plain.GetBondBetweenAtoms(a, b) is None:
                plain.AddBond(a, b, Chem.BondType.SINGLE)
    query = Chem.RWMol()  # elements and connections of the linker, without bond orders
    for a in reference.GetAtoms():
        query.AddAtom(Chem.AtomFromSmarts(f"[#{a.GetAtomicNum()}]"))
    for b in reference.GetBonds():
        query.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    heavy = [k for k, atom in enumerate(members) if graph.symbols[atom] != "H"]
    n_bonds = sum(
        1 not in (b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()) for b in plain.GetBonds()
    )
    if len(heavy) != reference.GetNumAtoms() or n_bonds != reference.GetNumBonds():
        raise StrainError(
            f"a piece of the structure ({len(heavy)} heavy atoms, {n_bonds} bonds between them) is not the "
            f"linker of the SMILES ({reference.GetNumAtoms()}, {reference.GetNumBonds()})"
        )
    matches = plain.GetSubstructMatches(query.GetMol(), uniquify=False, maxMatches=MAX_MATCHES)
    if not matches:
        raise StrainError("the bonds of the piece in the structure are not those of the linker SMILES")

    def hydrogens(k: int) -> int:
        return sum(n.GetAtomicNum() == 1 for n in plain.GetAtomWithIdx(k).GetNeighbors())

    # several mappings can have the right elements and connections; the hydrogens tell them apart
    wanted = [a.GetTotalNumHs() for a in reference.GetAtoms()]
    match = next((m for m in matches if [hydrogens(k) for k in m] == wanted), None)
    if match is None:
        found = sum(hydrogens(k) for k in heavy)
        raise StrainError(
            f"the protonation differs: {found} hydrogen atom(s) in the structure, {sum(wanted)} on "
            "the linker, or the same number on other atoms"
        )
    for b in reference.GetBonds():
        bond = plain.GetBondBetweenAtoms(match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()])
        bond.SetBondType(b.GetBondType())
        bond.SetIsAromatic(b.GetIsAromatic())
    for a in reference.GetAtoms():
        target = plain.GetAtomWithIdx(match[a.GetIdx()])
        target.SetFormalCharge(a.GetFormalCharge())
        target.SetIsAromatic(a.GetIsAromatic())
    mol = plain.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except ValueError as err:
        raise StrainError(f"RDKit rejects the piece cut out of the structure ({err})") from err
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for k, xyz in enumerate(positions):
        conformer.SetAtomPosition(k, Point3D(*map(float, xyz)))
    mol.AddConformer(conformer)
    # the free linker must stay the isomer the structure holds (cis or trans, R or S)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def strain_of(mol) -> float:
    """``E_strain`` in kJ/mol of a molecule whose only conformer is its shape in the framework."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if properties is None:
        raise StrainError("MMFF94s has no parameters for an atom of this linker")

    def minimise(work, conformer: int, fixed: bool) -> float | None:
        field = AllChem.MMFFGetMoleculeForceField(work, properties, confId=conformer)
        if field is None:
            return None
        field.Initialize()
        if fixed:
            for a in work.GetAtoms():
                if a.GetAtomicNum() != 1:
                    field.MMFFAddPositionConstraint(a.GetIdx(), 0.0, 1.0e5)
        for _ in range(10):
            if field.Minimize(maxIts=MAX_STEPS) == 0:
                break
        else:
            return None
        plain = AllChem.MMFFGetMoleculeForceField(work, properties, confId=conformer)  # without restraints
        energy = plain.CalcEnergy()
        return energy if np.isfinite(energy) else None

    held = Chem.Mol(mol)
    constrained = minimise(held, held.GetConformer().GetId(), True)
    if constrained is None:
        raise StrainError("the hydrogen atoms of the constrained linker did not converge")
    moved = held.GetConformer().GetPositions() - mol.GetConformer().GetPositions()
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    if np.abs(moved[heavy]).max() > 0.01:
        raise StrainError("the constrained heavy atoms moved by more than 0.01 angstrom")
    free = Chem.Mol(held)
    energies = [minimise(free, free.GetConformer().GetId(), False)]
    embedded = Chem.Mol(mol)
    for conformer in list(AllChem.EmbedMultipleConfs(embedded, numConfs=CONFORMERS, randomSeed=SEED)):
        energies.append(minimise(embedded, conformer, False))
    found = [e for e in energies if e is not None]
    if not found:
        raise StrainError("no minimisation of the free linker converged")
    return (constrained - min(found)) * KCAL_TO_KJ


def describe(atoms: Atoms, linker_smiles: str | None, bond_factor: float = 1.2) -> dict[str, object]:
    """The strain columns of one structure. ``indeterminate`` with a reason when it cannot be told."""
    out: dict[str, object] = dict.fromkeys(COLUMNS)
    try:
        if not linker_smiles:
            raise StrainError("no linker SMILES for this candidate")
        parts = [s.strip() for s in linker_smiles.split(";") if s.strip()]
        if len(parts) != 1:
            raise StrainError(f"{len(parts)} different linkers: the pieces cannot be assigned yet")
        reference = template(parts[0])
        if reference.GetNumAtoms() > MAX_HEAVY_ATOMS:
            raise StrainError(f"the linker has more than {MAX_HEAVY_ATOMS} heavy atoms")
        graph = build_graph(atoms, bond_factor)
        pieces = _organic_pieces(graph, atoms)
        if not pieces:
            raise StrainError("the structure holds no organic piece")
        values = [strain_of(_molecule(graph, members, xyz, reference)) for members, xyz in pieces]
    except StrainError as err:
        out.update(linker_strain_category=INDETERMINATE, linker_strain_reason=str(err))
        return out
    out.update(
        linker_strain=round(max(values), 2),
        linker_strain_mean=round(float(np.mean(values)), 2),
        linker_strain_n=len(values),
        linker_strain_category=OK,
    )
    return out
