"""Initial magnetic moments, collinear configurations, and the comparison of solutions.

Wording, which the code and its messages keep to (constraint C9 of the project):

* A *configuration* is a set of initial moments, a **start**. What a calculation converges to is
  a *solution*. Several starts can give one solution, and a start can give a solution that does
  not resemble it.
* The solutions compared here are the ones that were found from the starts that were run. The
  lowest of them is the lowest **found**; it is not known to be the magnetic ground state.
* ``high_spin`` and ``low_spin`` of the xTB sub-stage constrain the number of unpaired electrons
  of a spin-restricted model. They are not magnetic configurations and are never compared with
  the solutions here.

Initial moments are per element (Bohr magnetons). The *magnetic sites* of a structure are the
atoms with a non-zero initial moment, in POSCAR order. Configurations:

``ferro``
    Every site gets the moment of its element. The reference run of the study.
``alternating``
    The signs alternate over the magnetic sites in POSCAR order: +, -, +, -. The rule of the
    study's ``--afm`` option (``magmom_string(afm=True)``), which made its ``__afm`` runs.
``pairs``
    ``+m`` and ``-m`` on the two metals of every isolated pair, ``m`` being the larger of the
    element's moment and 2. A pair is two magnetic sites that are each other's nearest magnetic
    neighbour, closer than 4.5 angstrom, with the next magnetic site at least 1.5 times farther.
    The site with the lower index gets ``+m``. Not defined when a magnetic site is in no such pair
    (trinuclear and tetranuclear nodes). The rule of ``bs_magmom_string`` of the study, which made
    its ``__afm2`` and ``static_bs`` (``__afmbs``) runs; here periodic images count as sites too
    (see :func:`isolated_pairs`).
``enumerate``
    The ferromagnetic configuration, then the configurations with a subset of the magnetic sites
    flipped, in a fixed order and up to a cap (see :func:`enumerate_flips`).
explicit
    Moments of the magnetic sites given by the user.

Not expressible by a rule here, and said so in the documentation: the study's magnetic control
runs that put 0.1 Bohr magneton on the oxygen atoms bound to a metal, and its two-step runs with
a fixed total moment (``NUPDOWN``).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase import Atoms

from mofsift.chem import is_metal
from mofsift.dft.presets import Preset

ENUMERATION_EXAMINED_LIMIT = 200_000
"""Candidates the enumeration looks at before it gives up finding more (a guard on run time)."""


class MagnetismError(ValueError):
    """Initial moments cannot be assigned to a structure."""


def element_moments(preset: Preset, user: Mapping[str, float] | None = None) -> dict[str, float]:
    """Initial moment per element: the preset, overridden by the user's values."""
    return {**preset.initial_moments, **dict(user or {})}


def site_moments(symbols: Sequence[str], moments: Mapping[str, float], preset: Preset) -> list[float]:
    """The ferromagnetic start: the moment of its element for every atom, in the order given.

    A non-metal without an entry gets the moment the study gives every such atom (0). A metal
    without an entry is an error: its moment is not guessed.
    """
    out, unknown = [], []
    for symbol in symbols:
        if symbol in moments:
            out.append(float(moments[symbol]))
        elif is_metal(symbol):
            unknown.append(symbol)
        else:
            out.append(float(preset.nonmetal_moment))
    if unknown:
        names = ", ".join(dict.fromkeys(unknown))
        raise MagnetismError(
            f"no initial magnetic moment for {names}: the preset {preset.name} has none, and "
            "dft.magnetism.initial_moments does not name it"
        )
    return out


def magnetic_sites(moments: Sequence[float]) -> list[int]:
    """Indices of the atoms with a non-zero initial moment."""
    return [i for i, m in enumerate(moments) if m != 0.0]


def magmom_text(values: Sequence[float]) -> str:
    """MAGMOM as VASP reads it, run-length encoded: ``[2.0, -2.0, 0, 0, 0]`` -> ``2 -2 3*0``."""
    parts: list[str] = []
    for value, group in itertools.groupby(float(v) for v in values):
        count = len(list(group))
        text = f"{value + 0.0:g}"  # + 0.0 turns -0.0 into 0
        parts.append(f"{count}*{text}" if count > 1 else text)
    return " ".join(parts)


def parse_magmom(text: str) -> list[float]:
    """The moments of a MAGMOM line (collinear), expanded: ``4*1 72*0`` -> 76 values."""
    out: list[float] = []
    for token in text.split():
        if "*" in token:
            count, value = token.split("*", 1)
            out += [float(value)] * int(count)
        else:
            out.append(float(token))
    return out


@dataclass(frozen=True)
class Configuration:
    """A start: one initial moment per atom, in POSCAR order."""

    label: str
    kind: str
    moments: tuple[float, ...]
    rule: str
    isym_zero: bool = False
    flipped: tuple[int, ...] = ()
    """Magnetic sites with reversed sign, as positions in the list of magnetic sites (0-based)."""

    def as_dict(self, sites: Sequence[int]) -> dict[str, Any]:
        return {
            "label": self.label,
            "kind": self.kind,
            "rule": self.rule,
            "magmom": magmom_text(self.moments),
            "magnetic_sites": [int(i) + 1 for i in sites],
            "magnetic_site_moments": [self.moments[i] for i in sites],
            "flipped_magnetic_sites": [int(i) + 1 for i in self.flipped],
            "total_initial_moment": float(sum(self.moments)),
        }


def _with(moments: Sequence[float], sites: Sequence[int], values: Sequence[float]) -> tuple[float, ...]:
    out = list(moments)
    for i, value in zip(sites, values, strict=True):
        out[i] = float(value)
    return tuple(out)


def ferro(moments: Sequence[float]) -> Configuration:
    return Configuration("fm", "ferro", tuple(float(m) for m in moments), "every moment parallel")


def alternating(moments: Sequence[float]) -> Configuration | None:
    """Signs alternate over the magnetic sites in POSCAR order; None with fewer than two sites."""
    sites = magnetic_sites(moments)
    if len(sites) < 2:
        return None
    values = [moments[i] * (1 if k % 2 == 0 else -1) for k, i in enumerate(sites)]
    return Configuration(
        "afm",
        "alternating",
        _with(moments, sites, values),
        "signs alternate over the magnetic sites in POSCAR order",
        flipped=tuple(range(1, len(sites), 2)),
    )


def isolated_pairs(
    atoms: Atoms, sites: Sequence[int], max_distance: float, isolation: float
) -> list[tuple[int, int]]:
    """Pairs of magnetic sites that are mutual nearest magnetic neighbours and stand apart.

    For every site, the nearest other magnetic site must be closer than ``max_distance`` and the
    next one at least ``isolation`` times farther; the two sites of a pair must name each other.
    Empty when a site is in no such pair. Periodic images count as sites: in a small cell, where
    the image of a neighbour (or of the site itself) is as close as the neighbour, there is no
    isolated pair. (The code of the study compares the sites of one cell only; for cells as large
    as its frameworks the two give the same pairs.)
    """
    from ase.neighborlist import neighbor_list

    sites = list(sites)
    if len(sites) < 2:
        return []
    first, second, distance = neighbor_list("ijd", atoms[sites], max_distance * isolation + 1e-6)
    nearest: dict[int, int] = {}
    for a in range(len(sites)):
        mask = first == a
        others = sorted(zip(distance[mask].tolist(), second[mask].tolist(), strict=True))
        if not others or others[0][0] > max_distance or others[0][1] == a:
            return []
        if len(others) > 1 and others[1][0] < isolation * others[0][0]:
            return []
        nearest[a] = others[0][1]
    if any(nearest[nearest[a]] != a for a in nearest):
        return []
    return sorted({tuple(sorted((sites[a], sites[nearest[a]]))) for a in nearest})  # type: ignore[misc]


def pairs(atoms: Atoms, moments: Sequence[float], preset: Preset) -> Configuration | None:
    """``+m`` / ``-m`` on every isolated pair of magnetic sites; None when the rule does not apply."""
    sites = magnetic_sites(moments)
    found = isolated_pairs(atoms, sites, preset.pair_max_distance, preset.pair_isolation)
    if not found:
        return None
    out = list(moments)
    flipped = []
    for a, b in found:
        m = max(abs(moments[a]), preset.pair_min_moment)
        out[a], out[b] = m, -m
        flipped.append(sites.index(b))
    return Configuration(
        "afmbs",
        "pairs",
        tuple(out),
        f"+m and -m on the two metals of every isolated pair, m = max(moment, {preset.pair_min_moment:g})",
        isym_zero=True,
        flipped=tuple(sorted(flipped)),
    )


def explicit(label: str, moments: Sequence[float], values: Sequence[float]) -> Configuration | None:
    """The user's moments on the magnetic sites; None when their number does not fit the structure."""
    sites = magnetic_sites(moments)
    if len(values) != len(sites):
        return None
    return Configuration(
        label, "explicit", _with(moments, sites, values), "moments given in the config", isym_zero=True
    )


# ---------------------------------------------------------------------------- enumeration
def _canonical(flips: frozenset[int], n: int) -> tuple[int, ...]:
    """The representative of a flipped set and its complement (global spin inversion).

    The smaller set; when both have n/2 sites, the one that does not hold site 0.
    """
    other = frozenset(range(n)) - flips
    if len(other) < len(flips) or (len(other) == len(flips) and 0 in flips):
        flips = other
    return tuple(sorted(flips))


def site_permutations(atoms: Atoms, sites: Sequence[int], tolerance: float) -> list[tuple[int, ...]]:
    """How the symmetry operations of the structure permute the given sites.

    The operations are those spglib finds with ``symprec = tolerance`` (through pymatgen) on the
    whole structure, all atoms and their elements considered and no magnetic moment. An image of a
    site is matched to the site of the same element within ``tolerance`` (angstrom). Operations
    that do not map the sites onto each other within the tolerance are left out. The identity is
    always first.
    """
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    sites = list(sites)
    identity = tuple(range(len(sites)))
    structure = AseAtomsAdaptor.get_structure(atoms)
    try:
        operations = SpacegroupAnalyzer(structure, symprec=tolerance).get_symmetry_operations(cartesian=False)
    except Exception:  # spglib found no symmetry data: only the identity is known
        return [identity]
    frac = atoms.get_scaled_positions(wrap=True)[sites]
    symbols = [atoms[i].symbol for i in sites]
    cell = atoms.cell.array
    found = {identity}
    for op in operations:
        images = frac @ np.asarray(op.rotation_matrix).T + np.asarray(op.translation_vector)
        perm = []
        for k, image in enumerate(images):
            delta = frac - image
            delta -= np.round(delta)
            dist = np.linalg.norm(delta @ cell, axis=1)
            j = int(np.argmin(dist))
            if dist[j] > tolerance or symbols[j] != symbols[k]:
                perm = []
                break
            perm.append(j)
        if len(perm) == len(sites) and len(set(perm)) == len(sites):
            found.add(tuple(perm))
    return [identity, *sorted(found - {identity})]


def _orbit_key(flips: tuple[int, ...], n: int, permutations: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    return min(_canonical(frozenset(p[i] for i in flips), n) for p in permutations)


@dataclass
class Enumeration:
    """The outcome of :func:`enumerate_flips`."""

    flips: list[tuple[int, ...]]
    """Flipped sets kept, the empty set (ferromagnetic) first."""
    n_sites: int
    n_distinct_without_symmetry: int
    """2**(n - 1): sign patterns that differ by more than a global inversion."""
    truncated: bool
    exhausted: bool
    """True when every candidate was examined, so the list is complete."""
    symmetry_operations: int
    notes: list[str] = field(default_factory=list)


def enumerate_flips(
    n_sites: int,
    max_configurations: int,
    permutations: Sequence[tuple[int, ...]] | None = None,
) -> Enumeration:
    """Collinear sign patterns of ``n_sites`` magnetic sites, in a fixed order, up to a cap.

    A pattern is the set of flipped sites. Patterns that differ by a global inversion of all
    spins are one pattern; its representative is the smaller set (with n/2 sites flipped, the
    set without site 0). With ``permutations`` (see :func:`site_permutations`), patterns that a
    permutation maps onto each other are one as well, and the first in the order is kept.

    Order: by the number of flipped sites, then lexicographically by the flipped sites. The first
    pattern is the ferromagnetic one (nothing flipped). The list stops at ``max_configurations``.
    """
    if n_sites < 0 or max_configurations < 1:
        raise ValueError("n_sites must not be negative and max_configurations must be at least 1")
    total = 1 if n_sites == 0 else 2 ** (n_sites - 1)
    perms = [tuple(range(n_sites))] if not permutations else list(permutations)
    kept: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    examined, truncated, exhausted = 0, False, True
    for size in range(0, n_sites // 2 + 1):
        for combo in itertools.combinations(range(n_sites), size):
            if 2 * size == n_sites and 0 in combo:
                continue  # the complement, which does not hold site 0, stands for both
            examined += 1
            key = _orbit_key(combo, n_sites, perms) if len(perms) > 1 else combo
            if key in seen:
                continue
            if len(kept) == max_configurations or examined > ENUMERATION_EXAMINED_LIMIT:
                truncated, exhausted = True, False
                break
            seen.add(key)
            kept.append(combo)
        if truncated:
            break
    result = Enumeration(kept, n_sites, total, truncated, exhausted, len(perms))
    if truncated:
        if len(perms) > 1:
            more = "more exist that are not equivalent by symmetry"
        else:
            more = f"{total} exist that differ by more than a global spin inversion"
        result.notes.append(
            f"the cap of {max_configurations} configuration(s) cut the list for {n_sites} magnetic "
            f"sites: {more}; the {len(kept)} with the fewest flipped sites were kept"
        )
    return result


def flip_label(flips: Sequence[int]) -> str:
    """``()`` -> ``fm``; ``(1, 3)`` -> ``flip_2_4`` (magnetic sites counted from 1)."""
    return "fm" if not flips else "flip_" + "_".join(str(i + 1) for i in flips)


def enumerated(moments: Sequence[float], flips: Sequence[int]) -> Configuration:
    sites = magnetic_sites(moments)
    values = [(-moments[i] if k in set(flips) else moments[i]) for k, i in enumerate(sites)]
    if not flips:
        return ferro(moments)
    return Configuration(
        flip_label(flips),
        "enumerate",
        _with(moments, sites, values),
        "sign reversed on the magnetic sites " + ", ".join(str(i + 1) for i in flips),
        isym_zero=True,
        flipped=tuple(flips),
    )


# ------------------------------------------------------------------- final against start
def resembles_start(
    start: Sequence[float], final: Sequence[float], moment_min: float
) -> tuple[bool | None, str]:
    """Whether the final site moments still have the pattern of the start, and why not.

    Compared on the magnetic sites of the start. True when every such site still carries at
    least ``moment_min`` and the signs agree with the start, or with the start inverted as a
    whole. A start without magnetic sites is kept when no atom ends above ``moment_min``.
    None when the two lists do not have the same length.
    """
    if len(start) != len(final):
        return None, f"{len(final)} site moments for {len(start)} atoms"
    sites = magnetic_sites(start)
    if not sites:
        largest = max((abs(float(m)) for m in final), default=0.0)
        if largest >= moment_min:
            return False, f"started without moments, ended with up to {largest:.2f} muB on an atom"
        return True, ""
    lost = [i for i in sites if abs(final[i]) < moment_min]
    if lost:
        return False, f"{len(lost)} of {len(sites)} magnetic sites ended below {moment_min:g} muB"
    signs0 = [math.copysign(1, start[i]) for i in sites]
    signs1 = [math.copysign(1, final[i]) for i in sites]
    if signs1 == signs0 or signs1 == [-s for s in signs0]:
        return True, ""
    changed = sum(a != b for a, b in zip(signs0, signs1, strict=True))
    changed = min(changed, len(sites) - changed)
    return False, f"the sign pattern changed on {changed} of {len(sites)} magnetic sites"


def moments_uniform(
    symbols: Sequence[str], final: Sequence[float], tolerance: float
) -> tuple[bool | None, str]:
    """Whether the metal atoms of each element carry moments of one magnitude.

    False when, for some metal element, the largest and the smallest absolute moment differ by
    ``tolerance`` or more. None when there is no metal atom or the lists do not match.
    """
    if len(symbols) != len(final):
        return None, f"{len(final)} site moments for {len(symbols)} atoms"
    by_element: dict[str, list[float]] = {}
    for symbol, moment in zip(symbols, final, strict=True):
        if is_metal(symbol):
            by_element.setdefault(symbol, []).append(abs(float(moment)))
    if not by_element:
        return None, "no metal atom"
    uneven = [
        f"{el}: {min(v):.2f} to {max(v):.2f} muB"
        for el, v in by_element.items()
        if max(v) - min(v) >= tolerance
    ]
    return (not uneven), "; ".join(uneven)
