"""Where the frontier levels of an xTB calculation sit: Mulliken populations of level sets.

The study mofsift comes from characterised its band edges by the share of the density on the
metal atoms and on the linker (``mofal.xtb.frontier_populations`` and ``mofal.pdos`` in
MOF_3D_Generator, MIT). This module does the same for the Gamma-point calculation that the
xTB sub-stage already runs, from the orbital coefficients and the overlap matrix of tblite.

Definition. tblite returns real coefficients ``C`` (atomic orbitals in rows, levels in columns)
and the overlap matrix ``S`` of the atomic orbitals, at the Gamma point summed over the
periodic images. The levels are orthonormal in the metric of ``S`` (``C^T S C = 1``). The
gross Mulliken population of atomic orbital mu in level i is

    q(mu, i) = C(mu, i) * sum_nu S(mu, nu) C(nu, i),        sum_mu q(mu, i) = 1,

the population of atom A is the sum over its orbitals, ``Q(A, i)``, and the character of a
*set* of n levels is the mean over the set, ``Q(A) = (1/n) sum_i Q(A, i)``. The mean over a
set of degenerate levels does not depend on how the solver happened to mix them; the
population of one of them does. Fractions of element classes and shells are sums of ``Q``
or ``q`` over the atoms or orbitals of the class.

Nothing is clipped and nothing is renormalised. A Mulliken population is not a probability:
the overlap terms can make ``q`` or ``Q`` slightly negative or larger than one, and a
reported fraction can then lie a little outside 0 to 1. The fractions of the five element
classes always sum to one (before rounding), and ``xtb_orbital_negative_population`` says
how much negative population the reported sets hold.

Which levels. The sets follow the occupation classes of ``xtb`` (filled, singly occupied,
fractional, empty; energies rounded to 0.0001 eV):

``filled``   the filled levels within :data:`WINDOW_EV` below the highest filled level;
``empty``    the empty levels within :data:`WINDOW_EV` above the lowest empty level;
``singly``   every partially occupied level, when there is one and all of them are singly
             occupied (the condition of ``xtb_filled_to_singly_separation``).

The character of "the" highest level is not defined when several levels lie within a small
window, so each set is averaged and ``..._n_averaged`` says over how many levels.

These are populations of a semi-empirical, spin-restricted Hamiltonian in a minimal basis at
the Gamma point. They depend on the basis set, as every Mulliken population does, and they
are not observables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mofsift.chem import is_metal

WINDOW_EV = 0.05
"""Levels within this energy of the edge of their class are averaged with it. About kT at the
default electronic temperature (0.043 eV at 500 K), and far above the noise of the levels
(2e-4 eV, ``docs/electronic-descriptors.md``). Part of the algorithm, not a config key."""
DECIMALS = 4
NORM_TOLERANCE = 1e-6
"""Largest accepted deviation of ``sum_mu q(mu, i)`` from one. A larger one means that the
coefficients and the overlap matrix do not follow the convention above."""
MAX_STORED_INDICES = 64

SETS = ("filled", "empty", "singly")
CLASSES = ("metal", "carbon", "nitrogen", "oxygen", "other")
"""Element classes of the fractions. ``metal``: every element that mofsift counts as a metal
(``mofsift.chem.is_metal``); ``carbon``, ``nitrogen``, ``oxygen``: the element; ``other``:
every other non-metal (H, B, F, Si, P, S, Cl, ...)."""
_CLASS_OF = {"C": "carbon", "N": "nitrogen", "O": "oxygen"}

ANALYSIS_OK, ANALYSIS_OFF = "ok", "off"
ANALYSIS_NOT_AVAILABLE, ANALYSIS_FAILED = "not_available", "failed"
ANALYSIS_VALUES = (ANALYSIS_OK, ANALYSIS_OFF, ANALYSIS_NOT_AVAILABLE, ANALYSIS_FAILED)
"""Values of ``xtb_orbital_analysis``. ``ok``: computed (a set whose precondition is not met is
still empty); ``off``: switched off in the config; ``not_available``: the calculation does not
give what the analysis needs; ``failed``: the analysis was attempted and one of its checks did
not hold. Empty for a result of an algorithm version that had no such analysis."""

_SET_SUFFIXES = {
    "n_averaged": "Int64",
    "metal_fraction": "Float64",
    "metal_d_fraction": "Float64",
    "carbon_fraction": "Float64",
    "nitrogen_fraction": "Float64",
    "oxygen_fraction": "Float64",
    "other_fraction": "Float64",
    "dominant_element": "string",
    "ipr": "Float64",
}


def set_column(name: str, suffix: str) -> str:
    """Name of a column of a level set: ``xtb_filled_metal_fraction``."""
    return f"xtb_{name}_{suffix}"


COLUMNS: dict[str, str] = {
    "xtb_orbital_analysis": "string",
    "xtb_orbital_analysis_reason": "string",
    **{set_column(name, suffix): dtype for name in SETS for suffix, dtype in _SET_SUFFIXES.items()},
    "xtb_orbital_negative_population": "Float64",
}
"""The orbital-character columns, with their types. All of them may be empty."""


def element_class(symbol: str) -> str:
    """The class of :data:`CLASSES` an element belongs to."""
    if is_metal(symbol):
        return "metal"
    return _CLASS_OF.get(symbol, "other")


@dataclass(frozen=True)
class Basis:
    """Which atom and which shell every atomic orbital belongs to.

    From tblite: ``atom_of_orbital = shell_map[orbital_map]`` and
    ``l_of_orbital = angular_momenta[orbital_map]`` (0 = s, 1 = p, 2 = d).
    """

    atom_of_orbital: Any
    l_of_orbital: Any
    symbols: Sequence[str]


def mulliken_populations(coefficients: Any, overlap: Any, levels: Sequence[int]) -> Any:
    """Gross Mulliken populations ``q(mu, i)`` of the atomic orbitals in the given levels.

    ``coefficients`` holds the levels in its columns and ``overlap`` is the symmetric overlap
    matrix of the atomic orbitals. Returns an array (atomic orbitals, levels). Only the columns
    asked for are multiplied, so the cost is one matrix-vector product per level.
    """
    import numpy as np

    c = np.asarray(coefficients, dtype=float)
    s = np.asarray(overlap, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or s.shape != c.shape:
        raise ValueError("the coefficients and the overlap matrix must be square matrices of one size")
    if not np.isfinite(c).all() or not np.isfinite(s).all():
        raise ValueError("non-finite orbital coefficients or overlap matrix")
    selected = c[:, list(levels)]
    return selected * (s @ selected)


def level_sets(
    energies_ev: Any, filled: Any, singly: Any, fractional: Any, empty: Any, window: float = WINDOW_EV
) -> dict[str, Any]:
    """Indices of the levels of each set of :data:`SETS`; None where the set is not defined.

    ``energies_ev`` are the level energies and the four masks their occupation classes
    (``xtb.occupation_classes``). Raises ``ValueError`` when the levels are not occupied in
    order of energy: no edge is defined then.
    """
    import numpy as np

    e = np.asarray(energies_ev, dtype=float)
    filled, empty = np.asarray(filled, dtype=bool), np.asarray(empty, dtype=bool)
    partial = np.asarray(singly, dtype=bool) | np.asarray(fractional, dtype=bool)
    d_max = float(e[filled].max()) if filled.any() else None
    e_min = float(e[empty].min()) if empty.any() else None
    s_min = float(e[partial].min()) if partial.any() else None
    s_max = float(e[partial].max()) if partial.any() else None
    disordered = (
        (d_max is not None and s_min is not None and d_max > s_min)
        or (s_max is not None and e_min is not None and s_max > e_min)
        or (d_max is not None and e_min is not None and d_max > e_min)
    )
    if disordered:
        raise ValueError("the levels are not occupied in order of energy")
    slack = 1e-9  # energies come rounded to 0.0001 eV; the window includes its limit
    sets: dict[str, Any] = dict.fromkeys(SETS)
    if d_max is not None:
        sets["filled"] = np.flatnonzero(filled & (e >= d_max - window - slack))
    if e_min is not None:
        sets["empty"] = np.flatnonzero(empty & (e <= e_min + window + slack))
    if partial.any() and not np.asarray(fractional, dtype=bool).any():
        sets["singly"] = np.flatnonzero(partial)
    return sets


def set_character(populations: Any, basis: Basis) -> dict[str, Any]:
    """Character of one level set from its populations ``q(mu, i)`` (atomic orbitals, levels).

    Returns the values of the set columns by suffix (``metal_fraction`` ...), ``by_element``
    and ``by_shell`` (element, or element and shell letter, to mean population) and
    ``negative_population`` (minus the sum of the negative atomic populations).

    * a class fraction is the mean population on the atoms of the class;
    * ``metal_d_fraction`` is the mean population in the d shells of metal atoms;
    * ``dominant_element`` is the element with the largest summed population, the first in
      alphabetical order when two are equal to 1e-9;
    * ``ipr`` is ``sum_A Q(A)^2``, the inverse participation ratio of the set over the atoms:
      1 when one atom holds the set, 1/N when N atoms share it equally. Its inverse is the
      number of atoms the set is spread over, which grows with the size of the cell.

    Raises ``ValueError`` when the populations of a level do not sum to one.
    """
    import numpy as np

    q = np.asarray(populations, dtype=float)
    atom = np.asarray(basis.atom_of_orbital, dtype=int)
    shell = np.asarray(basis.l_of_orbital, dtype=int)
    symbols = list(basis.symbols)
    if q.ndim != 2 or q.shape[1] == 0 or atom.shape != (q.shape[0],) or shell.shape != atom.shape:
        raise ValueError("the populations do not fit the basis: one row per atomic orbital is needed")
    if atom.size and (atom.min() < 0 or atom.max() >= len(symbols)):
        raise ValueError("the basis names an atom that the structure does not have")
    norms = q.sum(axis=0)
    worst = float(np.abs(norms - 1.0).max())
    if not np.isfinite(norms).all() or worst > NORM_TOLERANCE:
        raise ValueError(
            f"the Mulliken populations of a level sum to {float(norms[np.abs(norms - 1.0).argmax()]):.6f}, "
            "not 1: the coefficients and the overlap matrix do not follow the expected convention"
        )
    per_orbital = q.mean(axis=1)
    per_atom = np.bincount(atom, weights=per_orbital, minlength=len(symbols))
    classes = np.array([element_class(symbol) for symbol in symbols])
    metal = classes == "metal"
    out: dict[str, Any] = {"n_averaged": int(q.shape[1])}
    for name in CLASSES:
        out[f"{name}_fraction"] = round(float(per_atom[classes == name].sum()), DECIMALS)
    out["metal_d_fraction"] = round(float(per_orbital[metal[atom] & (shell == 2)].sum()), DECIMALS)
    by_element: dict[str, float] = {}
    for symbol, population in zip(symbols, per_atom, strict=True):
        by_element[symbol] = by_element.get(symbol, 0.0) + float(population)
    largest = max(by_element.values())
    out["dominant_element"] = min(symbol for symbol, value in by_element.items() if value >= largest - 1e-9)
    out["ipr"] = round(float((per_atom**2).sum()), DECIMALS)
    by_shell: dict[str, float] = {}
    for a, l_value, population in zip(atom, shell, per_orbital, strict=True):
        letter = "spdfg"[l_value] if 0 <= l_value < 5 else f"l{l_value}"
        key = f"{symbols[a]} {letter}"
        by_shell[key] = by_shell.get(key, 0.0) + float(population)
    out["by_element"] = {k: round(v, DECIMALS) + 0.0 for k, v in sorted(by_element.items())}
    out["by_shell"] = {k: round(v, DECIMALS) + 0.0 for k, v in sorted(by_shell.items())}
    out["negative_population"] = round(float(-per_atom[per_atom < 0].sum()), DECIMALS) + 0.0
    return out


def not_computed(analysis: str | None, reason: str | None) -> dict[str, Any]:
    """Every orbital-character column empty, with the state of the analysis and its reason."""
    columns: dict[str, Any] = dict.fromkeys(COLUMNS)
    columns.update(xtb_orbital_analysis=analysis, xtb_orbital_analysis_reason=reason)
    return columns


def character(
    energies_ev: Any,
    classes: Mapping[str, Any],
    coefficients: Any,
    overlap: Any,
    basis: Basis,
    order: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The orbital-character columns of one calculation, and what is kept in ``stored_extra``.

    ``energies_ev`` and the masks in ``classes`` (``filled``, ``singly``, ``fractional``,
    ``empty``) describe the levels in order of increasing energy; ``order[k]`` is the column of
    ``coefficients`` that holds level k (default: the columns are in that order already).

    Never raises for a calculation it cannot analyse: the columns are then empty,
    ``xtb_orbital_analysis`` is ``not_available`` or ``failed`` and the reason says why.
    """
    import numpy as np

    try:
        sets = level_sets(
            energies_ev, classes["filled"], classes["singly"], classes["fractional"], classes["empty"]
        )
    except ValueError as err:
        return not_computed(ANALYSIS_NOT_AVAILABLE, str(err)), None
    n_levels = len(np.asarray(energies_ev))
    columns_of = np.arange(n_levels) if order is None else np.asarray(order, dtype=int)
    c = np.asarray(coefficients)
    if c.ndim != 2 or c.shape != (n_levels, n_levels) or np.asarray(overlap).shape != c.shape:
        reason = (
            f"the calculation has {n_levels} levels and gave coefficients of shape {c.shape} and an "
            f"overlap matrix of shape {np.asarray(overlap).shape}"
        )
        return not_computed(ANALYSIS_NOT_AVAILABLE, reason), None
    columns = not_computed(ANALYSIS_OK, None)
    kept: dict[str, Any] = {"definition": "mulliken_gross", "window_ev": WINDOW_EV, "sets": {}}
    negative = 0.0
    try:
        for name, indices in sets.items():
            if indices is None or len(indices) == 0:
                continue
            found = set_character(mulliken_populations(c, overlap, columns_of[indices]), basis)
            for suffix in _SET_SUFFIXES:
                columns[set_column(name, suffix)] = found[suffix]
            negative = max(negative, found["negative_population"])
            listed = [int(i) for i in indices] if len(indices) <= MAX_STORED_INDICES else None
            kept["sets"][name] = {
                "levels": listed,
                "by_element": found["by_element"],
                "by_shell": found["by_shell"],
            }
    except ValueError as err:
        return not_computed(ANALYSIS_FAILED, str(err)), None
    columns["xtb_orbital_negative_population"] = negative
    return columns, kept
