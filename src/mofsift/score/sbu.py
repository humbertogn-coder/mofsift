"""Families of secondary building units (SBU), read from the bonds of a structure.

Two nodes with the same metal can be different chemistry: Zn4O(CO2)6 and the zinc paddlewheel
share the metal and nothing else. This module cuts a framework into its inorganic units and
describes each by nuclearity, coordination numbers, bridging atoms, binding groups and
connectivity. The description is a *family name built from counts*, not an identification of a
known SBU and not a statement about whether it can be made.

An SBU is a connected set of metal atoms under three links, with the bonds and the first
coordination shell of :mod:`mofsift.chemistry.environment`:

1. two metals share a donor atom (an oxide, hydroxide, chloride ... or a bridging oxygen);
2. they are bridged by the two oxygens of one carboxylate (or of one phosphonate or sulfonate:
   two oxygens on one C, P or S atom);
3. they are bridged by two nitrogen atoms bonded to each other (pyrazolate, triazolate,
   tetrazolate).

Longer bridges (the N-C-N of an imidazolate, a benzene ring) belong to the linker. A unit that is
connected to its own periodic image is a rod or a layer; it has no nuclearity.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

from ase import Atoms

from mofsift.chemistry.environment import BondGraph, build_graph
from mofsift.qc.dimensionality import analyse

COLUMNS = {
    "sbu_family": "string",
    "sbu_n_families": "Int64",
    "sbu_n_units": "Int64",
    "sbu_nuclearity_max": "Int64",
    "sbu_connectivity_max": "Int64",
    "sbu_infinite": "boolean",
    "sbu_reason": "string",
}
_CENTRES = ("C", "P", "S")


@dataclass(frozen=True)
class Unit:
    """One inorganic unit of the cell."""

    metals: tuple[int, ...]
    rank: int  # 0 for a finite cluster, 1 for a rod, 2 or 3 for an extended inorganic part
    coordination: tuple[int, ...]  # first-shell sizes, sorted; 6 before 4
    bridging: tuple[tuple[str, int], ...]  # (e.g. "mu4-O", how many) atoms on two or more metals, no group
    groups: tuple[tuple[str, int], ...]  # binding groups, e.g. ("O2C", 6), ("N", 2)
    connectivity: int  # binding groups of pieces that bind through at least two groups (linkers)

    def family(self, symbols: list[str]) -> str:
        counts = Counter(symbols[i] for i in self.metals)
        name = "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(counts.items()))
        if self.rank:
            name = f"[{name}]inf-{self.rank}D"
        parts = [f"({what}){n if n > 1 else ''}" for what, n in (*self.bridging, *self.groups)]
        numbers = ",".join(str(n) for n in self.coordination)
        return f"{name}{''.join(parts)} CN{numbers} {self.connectivity}-c"


def _group_centre(graph: BondGraph, oxygen: int) -> int | None:
    """The C, P or S atom of the oxo group ``oxygen`` belongs to (carboxylate, phosphonate, ...).

    The group counts as such when only one of its oxygens is bound to a metal, too.
    """
    for n in graph.nonmetal_neighbours(oxygen):
        if graph.symbols[n.index] in _CENTRES:
            around = graph.nonmetal_neighbours(n.index)
            if sum(graph.symbols[m.index] == "O" for m in around) >= 2:
                return n.index
    return None


def _pieces(graph: BondGraph) -> list[int]:
    """Number of the connected non-metal piece every atom belongs to (-1 for metals)."""
    piece = [-1] * len(graph)
    for root in range(len(graph)):
        if graph.metal[root] or piece[root] >= 0:
            continue
        piece[root] = root
        stack = [root]
        while stack:
            for n in graph.nonmetal_neighbours(stack.pop()):
                if piece[n.index] < 0:
                    piece[n.index] = root
                    stack.append(n.index)
    return piece


def units(graph: BondGraph) -> list[Unit]:
    """The inorganic units of a structure, in the order of their first metal atom."""
    shells = {m: graph.first_shell(m) for m in graph.metal_atoms}
    donors = {n.index for shell in shells.values() for n in shell}
    centre = {d: _group_centre(graph, d) for d in donors if graph.symbols[d] == "O"}

    first: list[int] = []
    second: list[int] = []
    offsets: list[tuple[int, int, int]] = []

    def link(a: int, b: int, offset: tuple[int, int, int]) -> None:
        first.append(a)
        second.append(b)
        offsets.append(offset)

    for metal, shell in shells.items():
        for n in shell:
            link(metal, n.index, n.offset)
    for donor in donors:
        for n in graph.nonmetal_neighbours(donor):
            if centre.get(donor) == n.index or (
                graph.symbols[donor] == graph.symbols[n.index] == "N" and n.index in donors
            ):
                link(donor, n.index, n.offset)

    piece = _pieces(graph)
    out = []
    heads: list[list[int]] = []  # per unit, one atom of each binding group
    for component in analyse(len(graph), first, second, offsets).components if first else ():
        members = set(component.atoms)
        metals = tuple(sorted(members & set(shells)))
        if not metals:
            continue
        on = Counter(n.index for m in metals for n in shells[m])  # donor -> metal contacts
        bridging: Counter[str] = Counter()
        groups: Counter[str] = Counter()
        head: list[int] = []
        seen: set[int] = set()
        for donor in sorted(on):
            symbol = graph.symbols[donor]
            around = graph.nonmetal_neighbours(donor)
            middle = centre.get(donor)
            if middle is not None:
                if middle not in seen:
                    seen.add(middle)
                    n_oxygen = sum(graph.symbols[n.index] == "O" for n in graph.nonmetal_neighbours(middle))
                    groups[f"O{n_oxygen}{graph.symbols[middle]}"] += 1
                    head.append(middle)
                continue
            heavy = [n for n in around if graph.symbols[n.index] != "H"]
            if not heavy:  # oxide, hydroxide, water, halide, sulfide
                label = symbol + ("H" if len(around) == 1 else f"H{len(around)}" if around else "")
                bridging[f"mu{on[donor]}-{label}" if on[donor] > 1 else label] += 1
                continue
            partners = [n.index for n in heavy if symbol == "N" == graph.symbols[n.index] and n.index in on]
            if partners:
                pair = min(donor, *partners)
                if pair not in seen:
                    seen.add(pair)
                    groups["N-N"] += 1
                    head.append(pair)
                continue
            groups[symbol] += 1
            head.append(donor)
        coordination = tuple(sorted((len(shells[m]) for m in metals), reverse=True))
        out.append(
            Unit(
                metals,
                component.rank,
                coordination,
                tuple(sorted(bridging.items())),
                tuple(sorted(groups.items())),
                0,
            )
        )
        heads.append(head)
    # a piece with a single binding group (acetate, pyridine, a solvent molecule) leads nowhere
    ends = Counter(piece[atom] for head in heads for atom in head)
    linked = [sum(ends[piece[atom]] > 1 for atom in head) for head in heads]
    return sorted(
        (replace(u, connectivity=n) for u, n in zip(out, linked, strict=True)), key=lambda u: u.metals
    )


def describe(atoms: Atoms, bond_factor: float = 1.2) -> dict[str, object]:
    """The ``sbu_`` columns of one structure."""
    graph = build_graph(atoms, bond_factor)
    found = units(graph)
    out: dict[str, object] = dict.fromkeys(COLUMNS)
    if not found:
        out["sbu_reason"] = "no metal atom"
        return out
    families = Counter(u.family(graph.symbols) for u in found)
    finite = [u for u in found if u.rank == 0]
    out.update(
        sbu_family="; ".join(sorted(families)),
        sbu_n_families=len(families),
        sbu_n_units=len(found),
        sbu_nuclearity_max=max((len(u.metals) for u in finite), default=None),
        sbu_connectivity_max=max((u.connectivity for u in finite), default=None),
        sbu_infinite=len(finite) < len(found),
    )
    if len(finite) < len(found):
        out["sbu_reason"] = "an inorganic unit is periodic: it has no nuclearity and no connectivity"
    return out
