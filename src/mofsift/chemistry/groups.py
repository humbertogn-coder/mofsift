"""Recognition of ligand groups on the bond graph: carboxylates and formal charges.

The formal charge of the non-metal part of a structure is counted in the ionic picture that
defines oxidation states: every metal-ligand bond is assigned to the ligand, and each ligand
is taken in its closed-shell form. Without bond orders this is possible only for groups whose
charge follows from the number of neighbours of their atoms. Those groups are listed in a
table of patterns (:func:`perceive`); an atom that matches none makes the ligand charge
unknown, and the checks that need it answer ``indeterminate``. The table is deliberately
short. In particular it does not decide

* an oxygen on an sp2 carbon that is bound to a metal (phenoxide, enolate or carbonyl:
  catecholate and semiquinone ligands are the textbook case of an ambiguous charge),
* a terminal sulfur (thiolate or thione),
* a two-coordinate nitrogen outside a six-membered ring or a simple azole ring (imine, azo,
  deprotonated amide, amidinate, the nitrogens of a porphyrin),
* a carbon atom bonded to a metal (alkyl, aryl, carbene), other than cyanide and CO.

"Neighbours" always means bonded non-metal atoms (see :mod:`mofsift.chemistry.environment`).
A *terminal oxygen* is an oxygen with exactly one of them.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass, field

from mofsift.chemistry.environment import BondGraph

HALOGENS = frozenset({"F", "Cl", "Br", "I"})
CHALCOGENS = frozenset({"S", "Se", "Te"})

MONATOMIC_CHARGES: dict[str, int] = {
    "O": -2,
    "S": -2,
    "Se": -2,
    "Te": -2,
    "N": -3,
    "F": -1,
    "Cl": -1,
    "Br": -1,
    "I": -1,
    "H": -1,
}
"""Formal charge of an atom bonded to no other non-metal atom (oxide, sulfide, nitride, halide,
hydride): the closed-shell ion. ``qc.chemistry.formal_charges`` replaces a value."""

MONATOMIC_NAMES = {"O": "oxo", "S": "sulfide", "Se": "selenide", "Te": "telluride", "N": "nitride"}

MAX_NEIGHBOURS = {"H": 1, "C": 4, "N": 4, "O": 3, "F": 1}
"""Largest number of bonded non-metal atoms the octet (for H the duet) allows."""


@dataclass
class Perception:
    """What :func:`perceive` found: a label and a formal charge for every non-metal atom."""

    kinds: list[str]  # label per atom ("metal" for metals)
    charges: list[int | None]  # formal charge booked on the atom; None = not recognised
    notes: dict[int, str] = field(default_factory=dict)  # why an atom is not recognised
    groups: Counter = field(default_factory=Counter)  # recognised charged groups, by name
    user_elements: set[str] = field(default_factory=set)  # elements whose charge came from the config

    @property
    def unrecognised(self) -> list[int]:
        return sorted(self.notes)

    @property
    def total_charge(self) -> int | None:
        """Sum of the formal charges of the non-metal atoms, or None when an atom is not recognised."""
        if self.notes:
            return None
        return sum(c for c in self.charges if c is not None)


@dataclass(frozen=True)
class Carboxylate:
    """One carboxylate group: a carbon with two oxygen neighbours and one carbon neighbour."""

    carbon: int
    oxygens: tuple[int, int]
    state: str  # bound | protonated | dangling | over_bound
    detail: str
    n_metals: int  # metal atoms bonded to its oxygens


CARBOXYLATE_STATES = ("bound", "protonated", "dangling", "over_bound")


# --------------------------------------------------------------------------- helpers
def _a(symbol: str) -> str:
    """The element symbol with its indefinite article, as it is read aloud (an O, a C, an F)."""
    return f"{'an' if symbol[0] in 'AEFHILMNORSX' else 'a'} {symbol}"


def _ring_through(graph: BondGraph, atom: int, largest: int = 6) -> list[int] | None:
    """Atoms of the smallest ring through a two-coordinate ``atom``, up to ``largest`` members."""
    neighbours = [n.index for n in graph.nonmetal_neighbours(atom)]
    if len(neighbours) != 2 or neighbours[0] == neighbours[1]:
        return None
    start, goal = neighbours
    previous: dict[int, int | None] = {start: None}
    queue: deque[tuple[int, int]] = deque([(start, 1)])
    while queue:
        node, size = queue.popleft()
        if node == goal:
            path = [node]
            while previous[path[-1]] is not None:
                path.append(previous[path[-1]])  # type: ignore[arg-type]
            return [atom, *path]
        if size + 1 >= largest:  # the ring would have more than ``largest`` members
            continue
        for n in graph.nonmetal_neighbours(node):
            if n.index != atom and n.index not in previous:
                previous[n.index] = node
                queue.append((n.index, size + 1))
    return None


def _centre_group(
    symbol: str, x: int, k: int, others: list[tuple[str, int, bool, bool]], oxygen_on_metal: bool
) -> tuple[str, int] | str:
    """Name and charge of a group whose central atom has ``k`` terminal oxygens, or why not.

    ``x`` is the number of neighbours of the centre and ``others`` describes those that are
    not terminal oxygens as (symbol, number of neighbours, carries a hydrogen, is bonded to a
    metal).
    """
    other_symbols = sorted(o[0] for o in others)
    if symbol == "C":
        if x == 3 and k == 3:
            return "carbonate", -2
        if x == 3 and k == 2:
            names = {"C": "carboxylate", "H": "formate", "N": "carbamate", "O": "hydrogencarbonate"}
            return names.get(other_symbols[0], "carboxylate-like group"), -1
        if x == 3 and k == 1:
            bridging = [o for o in others if o[0] == "O" and o[1] == 2]
            if any(o[3] for o in bridging):
                return (
                    "an oxygen of a CO2 group that is bonded to a metal and to a second non-metal atom "
                    "(a coordinated acid or ester, or a contact inside the bond cutoff)"
                )
            if bridging:
                return ("carboxylic acid" if any(o[2] for o in bridging) else "ester"), 0
            if "N" in other_symbols:
                return "amide", 0
            if oxygen_on_metal:
                return "an oxygen on an sp2 carbon that is bound to a metal (phenoxide, enolate or carbonyl)"
            return "carbonyl", 0
        if x == 4 and k == 1:
            return "alkoxide", -1
        if x == 4:
            return (
                f"a carbon with four bonded non-metal atoms, {k} of them terminal oxygens "
                "(a CO2 group with a contact inside the bond cutoff, or a geminal diolate)"
            )
        if x == 2 and k == 2:
            return "carbon dioxide", 0
        if x == 2 and k == 1 and others[0][0] == "N" and others[0][1] == 1:
            return "cyanate", -1
        if x == 1 and k == 1:
            return "carbonyl ligand", 0
    elif symbol == "N":
        if x == 3:
            return {3: ("nitrate", -1), 2: ("nitro", 0), 1: ("N-oxide", 0)}[k]
        if x == 2:
            return {2: ("nitrite", -1), 1: ("nitroso", 0)}[k]
        if x == 4:
            return "amine oxide", 1 - k
    elif symbol == "S":
        if x == 4 and k >= 2:
            return {4: ("sulfate", -2), 3: ("sulfonate", -1), 2: ("sulfone", 0)}[k]
        if x == 3:
            return {3: ("sulfite", -2), 2: ("sulfinate", -1), 1: ("sulfoxide", 0)}[k]
    elif symbol == "P":
        if x == 4:
            return {4: ("phosphate", -3), 3: ("phosphonate", -2), 2: ("phosphinate", -1)}.get(
                k, ("phosphine oxide", 0)
            )
    elif symbol == "Si":
        if x == 4:
            return "silanolate", -k
    elif symbol in ("Cl", "Br", "I") and x == k and k in (3, 4):
        return "oxohalogenate", -1
    return f"{_a(symbol)} atom with {x} bonded non-metal atom(s), {k} of them terminal oxygens"


def _simple_azole_ring(graph: BondGraph, ring: list[int], x: list[int]) -> str:
    """Charge class of a five-membered ring that holds a two-coordinate nitrogen.

    ``neutral`` when a ring atom gives two electrons to the ring (N with three neighbours, O or
    S with two); ``anion`` for an azolate whose ring carbons carry only H, halogen, sp3 carbon
    or three-coordinate nitrogen; ``unknown`` otherwise (the charge then depends on bond
    orders outside the ring, as in a porphyrin).
    """
    members = set(ring)
    for atom in ring:
        symbol = graph.symbols[atom]
        if (symbol == "N" and x[atom] == 3) or (symbol in ("O", "S", "Se") and x[atom] == 2):
            return "neutral"
    for atom in ring:
        symbol = graph.symbols[atom]
        if not ((symbol == "C" and x[atom] == 3) or (symbol == "N" and x[atom] == 2)):
            return "unknown"
        for n in graph.nonmetal_neighbours(atom):
            if n.index in members:
                continue
            outside = graph.symbols[n.index]
            if not (
                outside == "H"
                or outside in HALOGENS
                or (outside == "C" and x[n.index] == 4)
                or (outside == "N" and x[n.index] == 3)
            ):
                return "unknown"
    return "anion"


# ------------------------------------------------------------------------ perception
def perceive(graph: BondGraph, formal_charges: Mapping[str, int] | None = None) -> Perception:
    """Label every non-metal atom and book the formal charge of the group it belongs to.

    The charge of a group is booked on one of its atoms (the central atom of an oxo-anion,
    the nitrogen of a cyanide, one nitrogen of an azolate ring), so that the sum over the
    atoms is the ligand charge of the cell. ``formal_charges`` (element -> charge) replaces
    :data:`MONATOMIC_CHARGES` for atoms without a non-metal neighbour.
    """
    user = dict(formal_charges or {})
    n = len(graph)
    symbols = graph.symbols
    neighbours = [[e.index for e in graph.nonmetal_neighbours(i)] for i in range(n)]
    x = [len(v) for v in neighbours]
    on_metal = [bool(v) for v in graph.donor_of()]  # the atom is in the first shell of a metal

    out = Perception(kinds=["metal" if m else "" for m in graph.metal], charges=[None] * n)
    done = list(graph.metal)

    def book(atom: int, kind: str, charge: int, group: str | None = None) -> None:
        out.kinds[atom], out.charges[atom], done[atom] = kind, charge, True
        if group and charge:
            out.groups[group] += 1

    def reject(atom: int, why: str) -> None:
        out.kinds[atom] = out.kinds[atom] or f"unrecognised {symbols[atom]}"
        out.notes[atom] = why
        done[atom] = True

    def monatomic(atom: int) -> None:
        symbol = symbols[atom]
        name = MONATOMIC_NAMES.get(symbol, "halide" if symbol in HALOGENS else "hydride")
        if symbol in user:
            out.user_elements.add(symbol)
            book(atom, name, user[symbol], name)
        elif on_metal[atom] or symbol in HALOGENS:
            book(atom, name, MONATOMIC_CHARGES[symbol], name)
        else:
            reject(atom, f"an isolated {symbol} atom, bonded to nothing")

    def terminal_oxygen(atom: int) -> bool:
        return symbols[atom] == "O" and x[atom] == 1

    # 1. groups with terminal oxygens on a central atom
    for c in range(n):
        if done[c] or symbols[c] in ("O", "H"):
            continue
        terminal = [o for o in neighbours[c] if terminal_oxygen(o)]
        if not terminal:
            continue
        others = [
            (symbols[o], x[o], any(symbols[h] == "H" for h in neighbours[o]), bool(graph.metal_neighbours(o)))
            for o in neighbours[c]
            if not terminal_oxygen(o)
        ]
        found = _centre_group(symbols[c], x[c], len(terminal), others, any(on_metal[o] for o in terminal))
        if isinstance(found, str):
            for o in terminal:
                if not done[o]:
                    reject(o, found)
            if symbols[c] != "C" or x[c] != 3:  # the sp2 carbon itself is an ordinary carbon
                reject(c, found)
            continue
        name, charge = found
        book(c, f"{name} {symbols[c]}", charge, name)
        for o in terminal:
            book(o, f"{name} O", 0)

    # 2. cyanide, thiocyanate, azide: small anions without oxygen
    for a in range(n):
        if done[a]:
            continue
        if symbols[a] == "N" and x[a] == 1:
            c = neighbours[a][0]
            if symbols[c] == "C" and x[c] == 1 and not done[c]:
                book(a, "cyanide N", -1, "cyanide")
                book(c, "cyanide C", 0)
        elif symbols[a] in CHALCOGENS and x[a] == 1:
            c = neighbours[a][0]
            rest = [b for b in neighbours[c] if b != a]
            if symbols[c] == "C" and len(rest) == 1 and symbols[rest[0]] == "N" and x[rest[0]] == 1:
                book(a, "thiocyanate S", -1, "thiocyanate")
        elif symbols[a] == "N" and x[a] == 2 and all(symbols[b] == "N" and x[b] == 1 for b in neighbours[a]):
            book(a, "azide N", -1, "azide")
            for b in neighbours[a]:
                book(b, "azide N", 0)

    # 3. everything else, atom by atom
    azole_rings: dict[frozenset[int], str] = {}
    for a in range(n):
        if done[a]:
            continue
        symbol, k = symbols[a], x[a]
        around = sorted(symbols[b] for b in neighbours[a])
        if k > MAX_NEIGHBOURS.get(symbol, 8):
            reject(a, f"{_a(symbol)} atom with {k} bonded non-metal atoms")
        elif symbol == "H":
            if k == 1:
                book(a, "H", 0)
            elif on_metal[a] or "H" in user:
                monatomic(a)
            else:
                reject(a, "an isolated H atom")
        elif symbol == "O":
            if k == 0:
                monatomic(a)
            elif k == 1 and around == ["H"]:
                book(a, "hydroxo" if on_metal[a] else "hydroxide", -1, "hydroxo")
            elif k == 1 and around == ["O"]:
                reject(a, "an O-O group (peroxide or superoxide)")
            elif k == 1:
                reject(a, f"a terminal oxygen on {around[0]} outside the recognised groups")
            elif k == 2:
                water = around == ["H", "H"]
                kind = (
                    ("aqua" if on_metal[a] else "water")
                    if water
                    else "hydroxyl O"
                    if "H" in around
                    else "ether O"
                )
                book(a, kind, 0)
            elif around == ["H", "H", "H"]:
                book(a, "hydronium", 1, "hydronium")
            else:
                reject(a, "an oxygen with three bonded non-metal atoms")
        elif symbol in HALOGENS:
            if k == 0:
                monatomic(a)
            elif k == 1:
                book(a, f"organic {symbol}", 0)
            else:
                reject(a, f"{_a(symbol)} atom with {k} bonded non-metal atoms")
        elif symbol in CHALCOGENS:
            if k == 0:
                monatomic(a)
            elif k == 2:
                book(a, f"thioether-type {symbol}", 0)
            elif k == 1:
                reject(a, f"a terminal {symbol} atom (thiolate or thione)")
            else:
                reject(a, f"{_a(symbol)} atom with {k} bonded non-metal atoms and no terminal oxygen")
        elif symbol == "N":
            if k == 0:
                monatomic(a)
            elif k == 1:
                c = neighbours[a][0]
                if symbols[c] == "C" and x[c] == 2:
                    book(a, "nitrile N", 0)
                else:
                    reject(a, "a one-coordinate nitrogen that is not a nitrile, cyanide or azide")
            elif k == 2:
                ring = _ring_through(graph, a)
                if ring is not None and len(ring) == 6:
                    book(a, "pyridine-type N", 0)
                elif ring is not None and len(ring) == 5:
                    key = frozenset(ring)
                    if key not in azole_rings:
                        azole_rings[key] = _simple_azole_ring(graph, ring, x)
                        first = True
                    else:
                        first = False
                    if azole_rings[key] == "neutral":
                        book(a, "azole N", 0)
                    elif azole_rings[key] == "anion":
                        book(a, "azolate N", -1 if first else 0, "azolate")
                    else:
                        reject(a, "a nitrogen in a five-membered ring whose charge depends on bond orders")
                else:
                    reject(
                        a,
                        "a two-coordinate nitrogen outside a five- or six-membered ring "
                        "(imine, azo, amide or amidinate)",
                    )
            elif k == 3:
                book(a, "amine-type N", 0)
            else:
                book(a, "ammonium N", 1, "ammonium")
        elif symbol == "C":
            if on_metal[a]:
                reject(a, "a carbon atom bonded to a metal")
            elif 2 <= k <= 4:
                book(a, "C", 0)
            else:
                reject(a, f"a carbon atom with {k} bonded non-metal atom(s)")
        elif symbol in ("P", "As"):
            if k == 3:
                book(a, f"phosphine-type {symbol}", 0)
            elif k == 4:
                book(a, f"phosphonium-type {symbol}", 1, "phosphonium")
            else:
                reject(a, f"{_a(symbol)} atom with {k} bonded non-metal atoms")
        elif symbol == "Si":
            if k == 4:
                book(a, "Si", 0)
            else:
                reject(a, f"an Si atom with {k} bonded non-metal atoms")
        elif symbol == "B":
            if k == 3:
                book(a, "B", 0)
            elif k == 4:
                book(a, "borate B", -1, "borate")
            else:
                reject(a, f"a B atom with {k} bonded non-metal atoms")
        else:
            reject(a, f"no rule for the element {symbol}")
    return out


# ---------------------------------------------------------------------- carboxylates
def _carboxylate_carbon(graph: BondGraph, atom: int) -> tuple[list[int], str | None] | None:
    """The two oxygens of a carboxylate carbon, and its fourth bonded atom when it has one.

    A carboxylate carbon has two oxygen neighbours and one carbon neighbour. A carbon with
    these three and one more bonded non-metal atom is still counted (as over-bound) when one
    of the oxygens is terminal, which tells it from a ketal carbon: in a structure that is
    not relaxed, a contact inside the bond cutoff must not make a group disappear.
    """
    if graph.symbols[atom] != "C":
        return None
    bonded = graph.nonmetal_neighbours(atom)
    around = sorted(graph.symbols[n.index] for n in bonded)
    oxygens = [n.index for n in bonded if graph.symbols[n.index] == "O"]
    if around == ["C", "O", "O"]:
        return oxygens, None
    terminal = any(len(graph.nonmetal_neighbours(o)) == 1 for o in oxygens)
    if len(around) == 4 and around.count("O") == 2 and "C" in around and terminal:
        rest = [s for s in around if s != "O"]
        rest.remove("C")
        return oxygens, rest[0]
    return None


def carboxylates(graph: BondGraph) -> list[Carboxylate]:
    """Every carboxylate group of the structure, classified by what its atoms are bonded to.

    The group is

    ``over_bound``  when an oxygen is bonded to more than two metal atoms, carries a hydrogen
                    and a metal at once, or is bonded to a second non-metal atom other than
                    hydrogen (the group is then an ester, an anhydride or a peroxide, or the
                    structure has a contact inside the bond cutoff), when both oxygens carry a
                    hydrogen, or when the carbon has a fourth bonded non-metal atom;
    ``protonated``  otherwise, when one oxygen carries a hydrogen (a carboxylic acid);
    ``bound``       otherwise, when at least one oxygen is bonded to a metal;
    ``dangling``    otherwise: neither bonded to a metal nor protonated.
    """
    found = []
    for c in range(len(graph)):
        carbon = _carboxylate_carbon(graph, c)
        if carbon is None:
            continue
        oxygens, fourth = carbon
        protonated, problems, n_metals = 0, [], 0
        for o in oxygens:
            others = [graph.symbols[n.index] for n in graph.nonmetal_neighbours(o) if n.index != c]
            metals = len(graph.metal_neighbours(o))
            n_metals += metals
            has_h = "H" in others
            protonated += has_h
            if metals > 2:
                problems.append(f"an oxygen bonded to {metals} metal atoms")
            if has_h and metals:
                problems.append("an oxygen that carries a hydrogen and is bonded to a metal")
            extra = [s for s in others if s != "H"]
            if extra:
                problems.append(f"an oxygen bonded to a second non-metal atom ({extra[0]})")
        if protonated == 2:
            problems.append("both oxygens carry a hydrogen")
        if fourth is not None:
            problems.append(f"the carbon has a fourth bonded non-metal atom ({fourth})")
        if problems:
            state, detail = "over_bound", problems[0]
        elif protonated:
            state, detail = "protonated", "carboxylic acid"
        elif n_metals:
            state, detail = "bound", f"bonded to {n_metals} metal atom(s)"
        else:
            state, detail = "dangling", "neither bonded to a metal nor protonated"
        found.append(Carboxylate(c, (oxygens[0], oxygens[1]), state, detail, n_metals))
    return found
