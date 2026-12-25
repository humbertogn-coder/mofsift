"""Oxidation states of the metal atoms: given, counted or estimated. Never measured.

Three sources, in this order of precedence for each metal element:

``user``             the value of ``qc.chemistry.oxidation_states``;
``charge_counting``  the state that makes the cell neutral, given the formal charges of the
                     recognised ligand groups (:mod:`mofsift.chemistry.groups`). This is the
                     bookkeeping a chemist does on a formula; it assumes a neutral framework
                     and a complete, correctly protonated structure;
``bond_valence``     the most probable state by pymatgen's bond-valence analysis of the
                     geometry around each metal atom.

The last two are **estimates**. An oxidation state is a formalism, the geometry of a
hypothetical structure is not an observation, and neither estimate says anything about the
electronic structure a calculation would find.

Tabulated values come from the installed pymatgen and are named where they are used:

* ``Element.oxidation_states``: the oxidation states pymatgen lists as known for an element;
* ``Element.icsd_oxidation_states``: those with at least 10 instances in the ICSD that make
  up at least 1 % of the entries of the element (pymatgen's definition), called *frequent*
  here; ``Element.common_oxidation_states`` where that list is empty;
* ``Element.data["Shannon radii"]``: the coordination numbers for which Shannon (*Acta
  Cryst.* A32, 751, 1976) tabulates an ionic radius;
* ``pymatgen.analysis.bond_valence``: ``calculate_bv_sum`` with the element parameters of
  O'Keeffe and Brese (*J. Am. Chem. Soc.* 113, 3226, 1991), and ``ICSD_BV_DATA`` and
  ``PRIOR_PROB``, the mean, spread and frequency of the bond-valence sums of each species in
  the ICSD as mined by pymatgen.
"""

from __future__ import annotations

import functools
import inspect
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import SimpleNamespace

from ase import Atoms
from ase.neighborlist import neighbor_list

SOURCE_USER = "user"
SOURCE_COUNTING = "charge_counting"
SOURCE_BOND_VALENCE = "bond_valence"

BOND_VALENCE_METHOD = (
    "pymatgen bond-valence sums (O'Keeffe-Brese parameters) compared with pymatgen's ICSD statistics"
)
BOND_VALENCE_SCALE = 1.0
"""Distance scale of the bond-valence sums. pymatgen suggests 1 for experimental geometries
and 1.015 for GGA-relaxed ones; building blocks come from experimental structures."""
Z_LIMIT = 2.0
"""A bond-valence sum further than this many standard deviations from the ICSD mean of the
assigned species is reported. Two standard deviations is the usual 95 % convention."""

_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}
_ROMAN |= {"XI": 11, "XII": 12, "XIII": 13, "XIV": 14}


# ------------------------------------------------------------------ pymatgen tables
@functools.cache
def _element(symbol: str):
    from pymatgen.core import Element

    return Element(symbol)


@functools.cache
def known_states(symbol: str) -> tuple[int, ...]:
    """Oxidation states pymatgen lists as known for the element (``Element.oxidation_states``)."""
    return tuple(sorted(int(s) for s in _element(symbol).oxidation_states))


@functools.cache
def frequent_states(symbol: str) -> tuple[int, ...]:
    """Oxidation states that are frequent in the ICSD (``Element.icsd_oxidation_states``).

    Falls back to ``Element.common_oxidation_states`` for the elements without an ICSD list
    (Pt and Au among them).
    """
    element = _element(symbol)
    states = element.icsd_oxidation_states or element.common_oxidation_states
    return tuple(sorted(int(s) for s in states))


@functools.cache
def shannon_coordination_numbers(symbol: str, state: int | None = None) -> tuple[int, ...]:
    """Coordination numbers with a Shannon radius for the element, in one oxidation state or in any.

    Empty when pymatgen holds no entry (for the element, or for it in that state).
    """
    table = _element(symbol).data.get("Shannon radii") or {}
    found: set[int] = set()
    for key, entries in table.items():
        try:
            oxidation = int(key)
        except ValueError:
            continue
        if state is not None and oxidation != state:
            continue
        for label in entries:
            number = _ROMAN.get(label.rstrip("SQPY"))  # IVSQ (square planar) and IVPY (pyramidal) are 4
            if number is not None:
                found.add(number)
    return tuple(sorted(found))


@functools.cache
def _bond_valence_module():
    from pymatgen.analysis import bond_valence

    return bond_valence


@functools.cache
def bond_valence_radius() -> float:
    """Radius within which pymatgen sums bond valences (default of ``BVAnalyzer``), in angstrom."""
    analyzer = _bond_valence_module().BVAnalyzer
    return float(inspect.signature(analyzer.__init__).parameters["max_radius"].default)


def library_versions() -> str:
    """Versions of the libraries whose tables the checks read."""
    import importlib.metadata as metadata

    parts = []
    for name in ("pymatgen", "ase", "rdkit"):
        try:
            parts.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:  # pragma: no cover - core dependencies
            parts.append(f"{name} unknown")
    return ", ".join(parts)


# -------------------------------------------------------------------- bond valence
def bond_valence_sums(atoms: Atoms, metal_atoms: list[int]) -> dict[int, float | None]:
    """pymatgen's bond-valence sum of each metal atom, or None where it has no parameters.

    The sum runs over all atoms within :func:`bond_valence_radius`, as in pymatgen's
    ``BVAnalyzer``, and not over the bonds of the bond graph: the ICSD statistics it is
    compared with were made that way. Its value is specific to pymatgen's formula (for
    example the ICSD mean for Zn(II) is 1.72, not 2) and is not an oxidation state by itself.
    """
    if not metal_atoms:
        return {}
    module = _bond_valence_module()
    symbols = atoms.get_chemical_symbols()
    i, j, d = neighbor_list("ijd", atoms, cutoff=bond_valence_radius())
    wanted = set(metal_atoms)
    around: dict[int, list[SimpleNamespace]] = {m: [] for m in metal_atoms}
    for a, b, dist in zip(i, j, d, strict=True):
        if int(a) in wanted:
            around[int(a)].append(
                SimpleNamespace(specie=SimpleNamespace(symbol=symbols[b]), nn_distance=float(dist))
            )
    sums: dict[int, float | None] = {}
    for m in metal_atoms:
        site = SimpleNamespace(specie=SimpleNamespace(symbol=symbols[m]))
        try:
            sums[m] = float(module.calculate_bv_sum(site, around[m], scale_factor=BOND_VALENCE_SCALE))
        except (KeyError, ValueError):  # no parameters for the element or for a neighbour
            sums[m] = None
    return sums


def icsd_statistics(symbol: str) -> dict[int, tuple[float, float, float]]:
    """(mean, standard deviation, frequency) of the ICSD bond-valence sums, by oxidation state."""
    module = _bond_valence_module()
    out = {}
    for species, data in module.ICSD_BV_DATA.items():
        if species.symbol == symbol and species.oxi_state != 0 and data["std"] > 0:
            out[int(species.oxi_state)] = (
                float(data["mean"]),
                float(data["std"]),
                float(module.PRIOR_PROB[species]),
            )
    return out


def state_probabilities(symbol: str, bv_sum: float) -> dict[int, float]:
    """Posterior probability of each oxidation state given a bond-valence sum.

    The per-site step of pymatgen's ``BVAnalyzer``: a Gaussian likelihood with the ICSD mean
    and spread of each species times its ICSD frequency, normalised. The charge-neutrality
    search that ``BVAnalyzer`` runs afterwards is not used: it needs a state for every atom of
    the cell, the organic ones included. Empty when pymatgen has no statistics for the element.
    """
    weights = {
        state: math.exp(-((bv_sum - mean) ** 2) / 2 / std**2) / std * prior
        for state, (mean, std, prior) in icsd_statistics(symbol).items()
    }
    total = sum(weights.values())
    if total <= 0:
        return {}
    return {state: weight / total for state, weight in sorted(weights.items())}


@dataclass(frozen=True)
class BondValenceEstimate:
    """Bond-valence result for one metal element of a structure."""

    mean_sum: float
    min_sum: float
    max_sum: float
    state: int | None  # most probable state over the atoms of the element
    probability: float | None  # its mean posterior probability


def bond_valence_estimates(
    symbols: list[str], sums: Mapping[int, float | None]
) -> dict[str, BondValenceEstimate]:
    """Per metal element: mean and range of the sums and the most probable oxidation state."""
    by_element: dict[str, list[float]] = {}
    for atom, value in sums.items():
        if value is not None:
            by_element.setdefault(symbols[atom], []).append(value)
    out = {}
    for symbol, values in sorted(by_element.items()):
        mean_probability: dict[int, float] = {}
        for value in values:
            for state, p in state_probabilities(symbol, value).items():
                mean_probability[state] = mean_probability.get(state, 0.0) + p / len(values)
        state = probability = None
        if mean_probability:
            state = max(sorted(mean_probability), key=lambda s: mean_probability[s])
            probability = mean_probability[state]
        out[symbol] = BondValenceEstimate(
            sum(values) / len(values), min(values), max(values), state, probability
        )
    return out


def bond_valence_outliers(symbol: str, state: int, values: list[float]) -> tuple[int, float] | None:
    """Atoms whose sum is more than :data:`Z_LIMIT` deviations from the ICSD mean of the species.

    Returns (number of such atoms, largest deviation in standard deviations), or None when
    pymatgen has no statistics for the element in that state.
    """
    stats = icsd_statistics(symbol).get(state)
    if stats is None or not values:
        return None
    mean, std, _ = stats
    z = [abs(v - mean) / std for v in values]
    return sum(v > Z_LIMIT for v in z), max(z)


# ------------------------------------------------------------------ charge counting
@dataclass
class Counting:
    """Outcome of the charge count of one cell."""

    ligand_charge: int
    fixed: dict[str, int]  # user-specified states of the metal elements present
    assigned: dict[str, int] = field(default_factory=dict)  # states that follow from neutrality
    balanced: bool | None = None  # None = neutral for no single state per element
    mean_state: Fraction | None = None  # required mean state of the one element that is free
    n_solutions: int = 0  # assignments that balance, when several elements are free
    note: str = ""


def count_charges(
    metal_counts: Mapping[str, int], user_states: Mapping[str, int], ligand_charge: int
) -> Counting:
    """Find the metal oxidation states for which the cell is neutral.

    ``metal_counts`` is the number of atoms of each metal element. States given by the user
    are fixed. With one element left, its state is the remaining charge divided by its number
    of atoms (when that is an integer). With several, every combination of one frequent state
    per element is tried (:func:`frequent_states`); a unique combination is assigned.
    """
    fixed = {e: int(user_states[e]) for e in sorted(metal_counts) if e in user_states}
    free = [e for e in sorted(metal_counts) if e not in user_states]
    needed = -(ligand_charge + sum(metal_counts[e] * s for e, s in fixed.items()))
    result = Counting(ligand_charge=ligand_charge, fixed=fixed)
    if not free:
        result.balanced = needed == 0
        result.n_solutions = int(needed == 0)
        return result
    if len(free) == 1:
        element = free[0]
        mean = Fraction(needed, metal_counts[element])
        result.mean_state = mean
        if mean.denominator == 1:
            result.assigned = {element: int(mean)}
            result.balanced, result.n_solutions = True, 1
        return result
    options = [frequent_states(e) for e in free]
    solutions = [
        combo
        for combo in itertools.product(*options)
        if sum(metal_counts[e] * s for e, s in zip(free, combo, strict=True)) == needed
    ]
    result.n_solutions = len(solutions)
    if len(solutions) == 1:
        result.assigned = dict(zip(free, solutions[0], strict=True))
        result.balanced = True
    elif solutions:
        result.balanced = True
        shown = " or ".join(
            "/".join(f"{e}({s:+d})" for e, s in zip(free, combo, strict=True)) for combo in solutions[:3]
        )
        result.note = f"{len(solutions)} assignments are neutral ({shown})"
    return result
