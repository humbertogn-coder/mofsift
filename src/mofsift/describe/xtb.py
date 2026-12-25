"""Electronic proxies from periodic GFN-xTB (tblite): frontier levels of one calculation.

Derived from ``mofal.xtb`` in MOF_3D_Generator (MIT). What the calculation is:

* One single point at the Gamma point of the cell as given (tblite has no k-point sampling).
* Spin-restricted, with a fixed number of unpaired electrons and Fermi smearing at the
  electronic temperature. The GFN Hamiltonians used here have no spin polarisation: the number
  of unpaired electrons changes the occupations of one set of levels and nothing else. ``spin:
  high_spin`` and ``spin: low_spin`` are therefore two constraints on that number. They are
  not magnetic configurations, and comparing them is not a comparison of ferro- and
  antiferromagnetic arrangements.
* With ``spin: high_spin`` the number is a rule of thumb: the high-spin count of M(II) for Mn,
  Fe, Co, Ni and Cu, zero for every other element, made consistent with the parity of the
  electron count. It is not a computed spin state.

What the columns are (formulas and measured examples in ``docs/electronic-descriptors.md``):

* ``xtb_gap``, ``xtb_homo`` and ``xtb_lumo`` are the **legacy** quantities, kept bit for bit: a
  level counts as filled when its occupation is above half the largest occupation
  (:func:`frontier_levels`). Without unpaired electrons and without partially occupied levels
  this is the ordinary HOMO-LUMO gap. With unpaired electrons the threshold is exactly 1, the
  occupation of a singly occupied level, and occupation noise of 1e-5 decides on which side
  each such level falls: the legacy gap is then a separation between two levels chosen by that
  noise. It is not a HOMO-LUMO gap and not a band gap.
* The other columns come from **occupation classes** with a stated tolerance
  (:data:`OCCUPATION_TOLERANCE`): a level is filled, singly occupied or empty when its
  occupation is within the tolerance of 2, 1 or 0, and fractional otherwise
  (:func:`occupation_classes`, :func:`frontier_descriptors`). A column whose precondition is
  not met is missing, never zero.
* The **orbital-character** columns say where the levels at the edges of these classes sit:
  the share of their Mulliken population on metal atoms, on carbon, nitrogen, oxygen and the
  other non-metals, in the d shells of the metals, the element with the largest share and an
  inverse participation ratio (``xtb_orbitals``, where the definition is written out).

None of these numbers is an experimental observable. The separation between doubly and singly
occupied levels is not a band gap, and a small gap is not electrical conductivity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mofsift.describe import xtb_orbitals
from mofsift.describe.isolate import run_worker
from mofsift.io.tables import register_columns

ALGORITHM_VERSION = 3
"""Version of what one xTB result holds; raised when a change of this sub-stage changes a stored
value (see docs/reproducibility.md). 1: the four legacy columns. 2: the occupation-class columns
and ``stored_extra`` as well. 3: the orbital-character columns as well."""
COMPATIBLE_ALGORITHM_VERSIONS = (1, 2)
"""Older versions whose stored results may be reused after :func:`upgrade_stored`: their legacy
columns, and the occupation-class columns of version 2, are computed exactly as today. The
columns a later version added stay empty for them."""

COLUMNS = {
    "xtb_gap": "Float64",
    "xtb_homo": "Float64",
    "xtb_lumo": "Float64",
    "xtb_unpaired_electrons": "Int64",
}
"""The legacy columns. Every successful calculation returns all four; a result without one of
them is a failure."""
OPTIONAL_COLUMNS = {
    "xtb_gap_closed_shell": "Float64",
    "xtb_frontier_separation": "Float64",
    "xtb_filled_to_singly_separation": "Float64",
    "xtb_singly_to_empty_separation": "Float64",
    "xtb_fractional_occupation_flag": "boolean",
    "xtb_occupation_sensitivity": "Float64",
    "xtb_spin_assumption": "string",
    "xtb_reliability": "string",
    "xtb_reliability_reason": "string",
    **xtb_orbitals.COLUMNS,
}
"""The occupation-class columns of algorithm 2 and the orbital-character columns of algorithm 3
(:data:`ORBITAL_COLUMNS`). A calculation returns every key, with ``None`` where a precondition
is not met (``xtb_gap_closed_shell`` of a cell with unpaired electrons, for example), and
results stored by an earlier algorithm do not hold the columns added after it. A missing value
in one of these columns is therefore not a failure of the calculation.

Contract with the describe stage, which owns the table: the table columns of the sub-stage are
``{**COLUMNS, **OPTIONAL_COLUMNS}``; only ``COLUMNS`` are required of a result; the optional
values and ``stored_extra`` (see :func:`descriptors`) are kept in the stored record; a record
of an algorithm in :data:`COMPATIBLE_ALGORITHM_VERSIONS` is passed through
:func:`upgrade_stored` when it is reused."""
register_columns(OPTIONAL_COLUMNS)  # so that the column dictionary knows them before the stage does
ORBITAL_COLUMNS = tuple(xtb_orbitals.COLUMNS)
"""The orbital-character columns: where the frontier levels sit (``xtb_orbitals``)."""
CLASS_COLUMNS = tuple(c for c in OPTIONAL_COLUMNS if c not in xtb_orbitals.COLUMNS)
"""The occupation-class columns, which follow from the level energies and occupations alone."""

ANGSTROM_TO_BOHR = 1 / 0.52917721067
KELVIN_TO_HARTREE = 3.166811563e-6
HARTREE_TO_EV = 27.211386245988
HIGH_SPIN_UNPAIRED = {"Mn": 5, "Fe": 4, "Co": 3, "Ni": 2, "Cu": 1}

OCCUPATION_TOLERANCE = 0.05
"""Occupations within this many electrons of 2, 1 or 0 count as filled, singly occupied or empty.

With Fermi smearing a level that lies x kT from the Fermi level of its spin channel deviates
from an integer occupation by 1/(1 + exp(x)); 0.05 corresponds to 2.9 kT (0.13 eV at 500 K).
Measured occupation noise is 1e-7 (``docs/electronic-descriptors.md``). The value is part of the
algorithm: changing it needs a new :data:`ALGORITHM_VERSION`."""
ENERGY_DECIMALS = 4
"""Level energies are rounded to this many decimals (eV) before any new quantity is derived
from them, so that every reported separation is the difference of the reported edges."""
OCCUPATION_DECIMALS = 6
STORED_PADDING = 4  # filled levels kept below, and empty levels kept above, the stored window
MAX_STORED_LEVELS = 256

RELIABILITY_OK = "ok"
RELIABILITY_LIMITED = "limited"
RELIABILITY_UNRELIABLE = "unreliable"
RELIABILITY_NOT_ASSESSED = "not_assessed"
RELIABILITY_VALUES = (
    RELIABILITY_OK,
    RELIABILITY_LIMITED,
    RELIABILITY_UNRELIABLE,
    RELIABILITY_NOT_ASSESSED,
)

# Elements that can carry a partially filled d or f shell: groups 3 to 11 and the f block.
_OPEN_SHELL_CAPABLE = (
    "Sc Ti V Cr Mn Fe Co Ni Cu Y Zr Nb Mo Tc Ru Rh Pd Ag Hf Ta W Re Os Ir Pt Au "
    "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
)
OPEN_SHELL_CAPABLE = frozenset(_OPEN_SHELL_CAPABLE.split())


def unpaired_electrons(symbols: Sequence[str], numbers: Sequence[int], spin: str) -> int:
    """Number of unpaired electrons used for the calculation (see the module docstring)."""
    electrons = int(sum(numbers))
    if spin == "low_spin":
        return electrons % 2
    if spin != "high_spin":
        raise ValueError(f"unknown spin setting {spin!r}")
    u = sum(HIGH_SPIN_UNPAIRED.get(s, 0) for s in symbols)
    if (electrons - u) % 2:
        u = u + 1 if u == 0 else u - 1
    return u


def metals_without_spin_rule(symbols: Sequence[str]) -> tuple[str, ...]:
    """Transition and f-block metals of the cell that the ``high_spin`` rule does not know.

    The rule counts them with zero unpaired electrons, like the main-group elements and
    group 12, for which zero is the expected number. For Cr, V, Ru or Gd it usually is not.
    """
    return tuple(sorted({s for s in symbols if s in OPEN_SHELL_CAPABLE and s not in HIGH_SPIN_UNPAIRED}))


def spin_assumption(spin: str, symbols: Sequence[str]) -> str:
    """Text of ``xtb_spin_assumption``: the rule, and the metals it has no entry for.

    ``low_spin`` (zero unpaired electrons, one for an odd electron count) involves no rule per
    metal. ``high_spin`` is followed by ``; no rule for Cr+Zr`` when such metals are present.
    """
    if spin == "low_spin":
        return "low_spin"
    if spin != "high_spin":
        raise ValueError(f"unknown spin setting {spin!r}")
    missing = metals_without_spin_rule(symbols)
    return "high_spin" + (f"; no rule for {'+'.join(missing)}" if missing else "")


def frontier_levels(energies: Any, occupations: Any) -> tuple[float, float, float]:
    """Legacy (gap, homo, lumo) in eV from orbital energies (hartree) and occupations.

    A level counts as filled when its occupation is above half the largest occupation. This is
    the definition of ``xtb_gap``, ``xtb_homo`` and ``xtb_lumo`` and is kept unchanged. See the
    module docstring for what it means with unpaired electrons.
    """
    import numpy as np

    e = np.atleast_2d(np.asarray(energies, dtype=float))
    occ = np.atleast_2d(np.asarray(occupations, dtype=float)).reshape(e.shape)
    threshold = 0.5 * occ.max()
    filled = occ > threshold
    if not filled.any() or filled.all():
        raise ValueError("cannot separate occupied from empty levels")
    homo = max(ei[fi].max() for ei, fi in zip(e, filled, strict=True) if fi.any())
    lumo = min(ei[~fi].min() for ei, fi in zip(e, filled, strict=True) if (~fi).any())
    return (
        float((lumo - homo) * HARTREE_TO_EV),
        float(homo * HARTREE_TO_EV),
        float(lumo * HARTREE_TO_EV),
    )


# ------------------------------------------------------- occupation classes
@dataclass(frozen=True)
class OccupationClasses:
    """Boolean masks over the levels; every level is in exactly one class."""

    filled: Any  # occupation >= 2 - tolerance
    singly: Any  # 1 - tolerance <= occupation <= 1 + tolerance
    fractional: Any  # none of the other three
    empty: Any  # occupation <= tolerance

    def counts(self) -> dict[str, int]:
        return {
            "filled": int(self.filled.sum()),
            "singly": int(self.singly.sum()),
            "fractional": int(self.fractional.sum()),
            "empty": int(self.empty.sum()),
        }


def _levels(energies: Any, occupations: Any) -> tuple[Any, Any]:
    """One set of spin-restricted levels as two finite 1D arrays of equal length."""
    import numpy as np

    e = np.asarray(energies, dtype=float)
    occ = np.asarray(occupations, dtype=float)
    if e.ndim != 1 or occ.shape != e.shape or e.size == 0:
        raise ValueError("the occupation classes need one set of levels: two 1D arrays of equal length")
    if not np.isfinite(e).all():
        raise ValueError("non-finite orbital energies")
    if not np.isfinite(occ).all():
        raise ValueError("non-finite orbital occupations")
    return e, occ


def occupation_classes(occupations: Any, tolerance: float = OCCUPATION_TOLERANCE) -> OccupationClasses:
    """Class of every level of a spin-restricted calculation (occupations between 0 and 2).

    The class limits are inclusive. Occupations further than ``tolerance`` outside 0 to 2 are
    not those of one set of spin-restricted levels and raise ``ValueError``.
    """
    import numpy as np

    if not 0 < tolerance < 0.5:
        raise ValueError("the occupation tolerance must be between 0 and 0.5")
    occ = np.asarray(occupations, dtype=float)
    if occ.ndim != 1 or not np.isfinite(occ).all():
        raise ValueError("occupations must be a 1D array of finite numbers")
    if occ.size and (occ.min() < -tolerance or occ.max() > 2 + tolerance):
        raise ValueError("occupations outside 0 to 2: not one set of spin-restricted levels")
    filled = occ >= 2 - tolerance
    empty = occ <= tolerance
    singly = (occ >= 1 - tolerance) & (occ <= 1 + tolerance)
    return OccupationClasses(filled, singly, ~(filled | empty | singly), empty)


def _legacy_gap_at(e: Any, occ: Any, threshold: float) -> float | None:
    """The legacy gap (eV) if its threshold were ``threshold``; None when it is undefined."""
    filled = occ > threshold
    if not filled.any() or filled.all():
        return None
    return float(e[~filled].min() - e[filled].max())


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def frontier_descriptors(
    energies_ev: Any,
    occupations: Any,
    *,
    unpaired: int,
    legacy_homo: float,
    legacy_lumo: float,
    max_occupation: float | None = None,
    tolerance: float = OCCUPATION_TOLERANCE,
) -> dict[str, Any]:
    """The occupation-class columns of one set of levels, with ``xtb_reliability`` and its reason.

    ``energies_ev`` and ``occupations`` are all levels of the calculation or a window of them
    that leaves out only filled levels below and empty levels above (then ``max_occupation``
    must be the largest occupation of the whole calculation, which sets the legacy threshold).
    ``legacy_homo`` and ``legacy_lumo`` are the reported ``xtb_homo`` and ``xtb_lumo``.

    With D the filled, S the partially occupied (singly occupied or fractional) and E the
    empty levels, and energies rounded to 0.0001 eV:

    * ``xtb_frontier_separation`` = min e(E) - max e(D). It brackets every partially occupied
      level. Missing without a filled or without an empty level.
    * ``xtb_filled_to_singly_separation`` = min e(S) - max e(D) and
      ``xtb_singly_to_empty_separation`` = min e(E) - max e(S), only when S is not empty and
      holds singly occupied levels only. Neither is a band gap.
    * ``xtb_gap_closed_shell`` = ``xtb_lumo`` - ``xtb_homo``, only without unpaired electrons
      and with S empty; it then equals ``xtb_frontier_separation``.
    * ``xtb_fractional_occupation_flag``: some level is neither filled, singly occupied nor empty.
    * ``xtb_occupation_sensitivity`` = the larger of ``|G(t - tol) - G(t)|`` and
      ``|G(t + tol) - G(t)|``, where ``G(t)`` is the legacy gap with threshold ``t`` and ``t``
      is half the largest occupation: how far ``xtb_gap`` moves when its threshold moves by the
      tolerance. Zero when no occupation lies within the tolerance of the threshold.

    Class separations are missing when the levels are not occupied in order of energy.
    """
    import numpy as np

    e, occ = _levels(energies_ev, occupations)
    e = np.round(e, ENERGY_DECIMALS)
    cls = occupation_classes(occ, tolerance)
    n = cls.counts()
    partial = cls.singly | cls.fractional
    has_filled, has_empty, has_partial = bool(n["filled"]), bool(n["empty"]), bool(partial.any())
    d_max = float(e[cls.filled].max()) if has_filled else None
    e_min = float(e[cls.empty].min()) if has_empty else None
    s_min = float(e[partial].min()) if has_partial else None
    s_max = float(e[partial].max()) if has_partial else None
    # occupied in order of energy: no filled level above a partially occupied or empty one,
    # and no partially occupied level above an empty one
    ordered = not (
        (has_filled and has_partial and d_max > s_min)
        or (has_partial and has_empty and s_max > e_min)
        or (has_filled and has_empty and d_max > e_min)
    )

    def separation(upper: float | None, lower: float | None) -> float | None:
        if upper is None or lower is None or not ordered:
            return None
        return round(upper - lower, ENERGY_DECIMALS)

    only_singly = has_partial and not n["fractional"]
    legacy_gap = round(float(legacy_lumo) - float(legacy_homo), ENERGY_DECIMALS)
    closed_shell = unpaired == 0 and not has_partial and has_filled and has_empty and ordered

    threshold = 0.5 * (float(occ.max()) if max_occupation is None else float(max_occupation))
    shifted = [_legacy_gap_at(e, occ, threshold + step) for step in (-tolerance, tolerance)]
    if None in shifted:
        sensitivity = None
    else:
        sensitivity = round(max(abs(g - legacy_gap) for g in shifted), ENERGY_DECIMALS)

    # ---- reliability: how far the frontier of this calculation is defined at all
    reasons: list[str] = []
    not_a_gap = f"{_plural(unpaired, 'unpaired electron')} imposed: xtb_gap is not a HOMO-LUMO gap"
    if closed_shell:
        level = RELIABILITY_OK
        reasons.append(
            f"closed shell: no unpaired electrons, every level filled or empty within {tolerance:g} electron"
        )
    elif unpaired > 0 and only_singly and n["singly"] == unpaired and ordered:
        level = RELIABILITY_LIMITED
        reasons.append(
            f"{_plural(unpaired, 'unpaired electron')} imposed in "
            f"{_plural(n['singly'], 'singly occupied level')}: "
            "xtb_gap is a spacing set by its occupation threshold, not a HOMO-LUMO gap"
        )
    else:
        level = RELIABILITY_UNRELIABLE
        if n["fractional"]:
            values = occ[cls.fractional]
            reasons.append(
                f"{_plural(n['fractional'], 'level')} with fractional occupation "
                f"({values.min():.3f} to {values.max():.3f}): "
                "the frontier depends on the electronic temperature"
            )
        if n["singly"] != unpaired and (n["singly"] or not n["fractional"]):
            reasons.append(
                f"{_plural(n['singly'], 'level')} with one electron for "
                f"{_plural(unpaired, 'imposed unpaired electron')}"
            )
        if not ordered:
            reasons.append("the levels are not occupied in order of energy")
        if not (has_filled and has_empty):
            reasons.append("no filled level" if not has_filled else "no empty level")
        if unpaired > 0:
            reasons.append(not_a_gap)
        elif n["fractional"] and not n["singly"] and ordered and sensitivity == 0:
            # thermally populated frontier of a cell without unpaired electrons: the legacy
            # threshold still separates the levels on either side of the Fermi level
            level = RELIABILITY_LIMITED
            reasons.append("xtb_gap separates the levels on either side of the Fermi level")
    if sensitivity is None:
        level = RELIABILITY_UNRELIABLE
        reasons.append(f"xtb_gap is undefined when its occupation threshold moves by {tolerance:g}")

    return {
        "xtb_gap_closed_shell": legacy_gap if closed_shell else None,
        "xtb_frontier_separation": separation(e_min, d_max),
        "xtb_filled_to_singly_separation": separation(s_min, d_max) if only_singly else None,
        "xtb_singly_to_empty_separation": separation(e_min, s_max) if only_singly else None,
        "xtb_fractional_occupation_flag": bool(n["fractional"]),
        "xtb_occupation_sensitivity": sensitivity,
        "xtb_reliability": level,
        "xtb_reliability_reason": "; ".join(reasons),
    }


def _with_spin(columns: dict[str, Any], assumption: str | None) -> dict[str, Any]:
    """Add ``xtb_spin_assumption`` and name the metals without a rule in the reason."""
    out = dict(columns)
    out["xtb_spin_assumption"] = assumption
    if assumption and "; no rule for " in assumption:
        metals = assumption.split("; no rule for ", 1)[1]
        note = f"no spin rule for {metals} (zero unpaired electrons assumed for these metals)"
        out["xtb_reliability_reason"] = "; ".join(filter(None, [out.get("xtb_reliability_reason"), note]))
    return out


# ------------------------------------------------- one calculation -> values
def _stored_window(e: Any, occ: Any) -> tuple[int, int] | None:
    """Index range [start, stop) of the levels worth storing; None when it is too long.

    Every level below the range has occupation 2 and every level above it occupation 0 (to
    ``OCCUPATION_DECIMALS``), so the range and the largest occupation determine each quantity
    of :func:`frontier_descriptors`, for any tolerance.
    """
    import numpy as np

    not_full = np.flatnonzero(occ < 2.0)
    not_empty = np.flatnonzero(occ > 0.0)
    first = int(not_full[0]) if not_full.size else len(occ)
    last = int(not_empty[-1]) if not_empty.size else -1
    start = max(min(first, last + 1) - STORED_PADDING, 0)
    stop = min(max(last + 1, first) + STORED_PADDING, len(occ))
    return (start, stop) if stop - start <= MAX_STORED_LEVELS else None


def descriptors(
    energies: Any,
    occupations: Any,
    *,
    symbols: Sequence[str],
    unpaired: int,
    spin: str,
    orbitals: Mapping[str, Any] | None = None,
    orbital_note: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Every column of one calculation, and ``stored_extra``, from the levels tblite returns.

    ``orbitals`` holds what the orbital-character columns need, as tblite gives it:
    ``coefficients`` and ``overlap`` (square matrices; the levels are the columns of the
    coefficients, in the order of ``energies``), ``atom_of_orbital`` and ``l_of_orbital``
    (``xtb_orbitals.Basis``). Without it those columns are empty; ``orbital_note`` then gives
    the state of the analysis and the reason, ``("off", "...")`` for example, and with neither
    argument ``xtb_orbital_analysis`` is empty too.

    ``energies`` in hartree. Raises ``ValueError`` for non-finite levels and when the legacy
    rule cannot separate filled from empty levels (as before); the row then fails with that
    reason. The legacy columns are computed and rounded exactly as in algorithm 1.

    ``stored_extra`` is not a table column. It holds what is needed to derive the
    occupation-class columns again without running xTB (:func:`recompute_from_stored`):

    * ``algorithm_version``, ``occupation_tolerance``;
    * ``spin`` (the setting) and ``metals_without_spin_rule`` (list of symbols);
    * ``n_levels``, ``n_electrons`` (sum of the occupations), ``max_occupation``;
    * ``window_start`` and the lists ``energies_ev`` (4 decimals) and ``occupations``
      (6 decimals): the levels from 4 below the first level that is not full to 4 above the
      last level that is not empty, in order of increasing energy. Every level below the
      window has occupation 2.000000 and every level above it 0.000000. Both lists are null,
      with ``levels_not_stored`` saying why, when the window would exceed 256 levels;
    * ``orbital_character``, when the analysis ran: the definition (``mulliken_gross``), the
      window in eV and, per level set, the indices of its levels in order of energy (null above
      64 levels) and the mean population per element and per element and shell. A few numbers
      per element of the structure, whatever the size of the cell.
    """
    import numpy as np

    e_raw, occ_raw = np.asarray(energies, dtype=float), np.asarray(occupations, dtype=float)
    if not np.isfinite(e_raw).all():
        raise ValueError("non-finite orbital energies")
    if not np.isfinite(occ_raw).all():
        raise ValueError("non-finite orbital occupations")
    gap, homo, lumo = frontier_levels(e_raw, occ_raw)
    values: dict[str, Any] = {
        "xtb_gap": round(gap, 4),
        "xtb_homo": round(homo, 4),
        "xtb_lumo": round(lumo, 4),
        "xtb_unpaired_electrons": int(unpaired),
    }
    assumption = spin_assumption(spin, symbols)
    extra: dict[str, Any] = {
        "algorithm_version": ALGORITHM_VERSION,
        "occupation_tolerance": OCCUPATION_TOLERANCE,
        "spin": spin,
        "metals_without_spin_rule": list(metals_without_spin_rule(symbols)),
    }
    if e_raw.ndim != 1 or occ_raw.shape != e_raw.shape:
        # not produced by the calculation mofsift runs; the legacy rule handles it, the classes do not
        reason = "the levels are not one spin-restricted set: the occupation classes do not apply"
        values.update(_not_assessed(assumption, reason))
        if orbitals is not None:
            orbital_note = (xtb_orbitals.ANALYSIS_NOT_AVAILABLE, reason)
        values.update(xtb_orbitals.not_computed(*(orbital_note or (None, None))))
        return {**values, "stored_extra": {**extra, "levels_not_stored": reason}}

    order = np.argsort(e_raw, kind="stable")
    # the same arithmetic as for xtb_homo and xtb_lumo, so that a level reported there has the same value
    e = np.array([round(float(x) * HARTREE_TO_EV, ENERGY_DECIMALS) for x in e_raw[order]])
    occ = np.array([round(float(x), OCCUPATION_DECIMALS) + 0.0 for x in occ_raw[order]])
    extra.update(
        n_levels=int(e.size),
        n_electrons=round(float(occ_raw.sum()), OCCUPATION_DECIMALS),
        max_occupation=float(occ.max()),
    )
    window = _stored_window(e, occ)
    if window is None:
        extra.update(
            window_start=None,
            energies_ev=None,
            occupations=None,
            levels_not_stored=f"more than {MAX_STORED_LEVELS} levels are neither full nor empty",
        )
        start, stop = 0, int(e.size)
    else:
        start, stop = window
        extra.update(
            window_start=start, energies_ev=e[start:stop].tolist(), occupations=occ[start:stop].tolist()
        )
    try:
        columns = frontier_descriptors(
            e[start:stop],
            occ[start:stop],
            unpaired=int(unpaired),
            legacy_homo=values["xtb_homo"],
            legacy_lumo=values["xtb_lumo"],
            max_occupation=extra["max_occupation"],
        )
    except ValueError as err:  # occupations outside 0 to 2
        values.update(_not_assessed(assumption, str(err)))
        if orbitals is not None:
            orbital_note = (xtb_orbitals.ANALYSIS_NOT_AVAILABLE, str(err))
        values.update(xtb_orbitals.not_computed(*(orbital_note or (None, None))))
        return {**values, "stored_extra": extra}
    values.update(_with_spin(columns, assumption))
    if orbitals is None:
        values.update(xtb_orbitals.not_computed(*(orbital_note or (None, None))))
        return {**values, "stored_extra": extra}
    # The classes of all levels, in order of energy: the same rounded numbers the columns above use.
    cls = occupation_classes(occ)
    try:
        basis = xtb_orbitals.Basis(orbitals["atom_of_orbital"], orbitals["l_of_orbital"], list(symbols))
        character, kept = xtb_orbitals.character(
            e,
            {"filled": cls.filled, "singly": cls.singly, "fractional": cls.fractional, "empty": cls.empty},
            orbitals["coefficients"],
            orbitals["overlap"],
            basis,
            order=order,
        )
    except (KeyError, TypeError, ValueError) as err:  # what was handed over is not what tblite gives
        reason = f"{type(err).__name__}: {err}"
        character, kept = xtb_orbitals.not_computed(xtb_orbitals.ANALYSIS_FAILED, reason), None
    values.update(character)
    if kept is not None:
        extra["orbital_character"] = kept
    return {**values, "stored_extra": extra}


def _not_assessed(assumption: str | None, reason: str) -> dict[str, Any]:
    """The occupation-class columns of a result whose levels could not be classified."""
    columns: dict[str, Any] = dict.fromkeys(CLASS_COLUMNS)
    columns.update(xtb_reliability=RELIABILITY_NOT_ASSESSED, xtb_reliability_reason=reason)
    return _with_spin(columns, assumption)


# --------------------------------------------------------- stored results
def recompute_from_stored(values: Mapping[str, Any], stored_extra: Mapping[str, Any]) -> dict[str, Any]:
    """The optional columns again, from the values and ``stored_extra`` of one result.

    No xTB run is needed. With the tolerance the result was stored with this returns exactly
    the stored columns. The occupation-class columns are derived from the stored levels; the
    orbital-character columns need the orbital coefficients, which are not stored, and are
    returned as ``values`` holds them (empty where it does not). Raises ``ValueError`` when
    the levels were not stored.
    """
    if stored_extra.get("energies_ev") is None or stored_extra.get("occupations") is None:
        why = stored_extra.get("levels_not_stored") or "no levels in stored_extra"
        raise ValueError(f"the levels of this result were not stored: {why}")
    spin = stored_extra.get("spin")
    missing = stored_extra.get("metals_without_spin_rule") or []
    assumption = None
    if spin:
        assumption = spin + (f"; no rule for {'+'.join(missing)}" if spin == "high_spin" and missing else "")
    columns = frontier_descriptors(
        stored_extra["energies_ev"],
        stored_extra["occupations"],
        unpaired=int(values["xtb_unpaired_electrons"]),
        legacy_homo=values["xtb_homo"],
        legacy_lumo=values["xtb_lumo"],
        max_occupation=stored_extra.get("max_occupation"),
    )
    return {**_with_spin(columns, assumption), **{c: values.get(c) for c in ORBITAL_COLUMNS}}


def upgrade_stored(values: Mapping[str, Any], stored: Mapping[str, Any]) -> dict[str, Any]:
    """Values of a stored result with the columns of this algorithm version filled in where possible.

    ``values`` are the stored values and ``stored`` the whole stored record (``settings``,
    possibly ``stored_extra``). The legacy columns are returned untouched. For a result of
    algorithm 1, which holds the four legacy columns only:

    * ``xtb_spin_assumption`` follows from ``settings["spin"]``; the metals without a rule
      were not recorded and the text says so;
    * ``xtb_reliability`` is ``not_assessed`` and the reason says that the result was computed
      by an earlier version (and, with unpaired electrons, that ``xtb_gap`` is not a HOMO-LUMO
      gap);
    * every column that needs the level occupations is ``None`` (missing).

    A record that carries ``stored_extra`` with levels is recomputed from them instead, which
    for a result of algorithm 2 gives back the occupation-class columns it already holds. The
    orbital-character columns of algorithm 3 need the orbital coefficients of the calculation,
    which no earlier result kept: they stay ``None`` for every older result,
    ``xtb_orbital_analysis`` included, and ``describe_xtb_origin`` (``archived``) says why. A
    failed result (a legacy column is missing) is returned as it is: nothing can be derived.
    Values already present are never overwritten.
    """
    out = dict(values)
    if any(out.get(c) is None for c in COLUMNS):
        return out
    extra = stored.get("stored_extra")
    derived: dict[str, Any]
    if isinstance(extra, Mapping) and extra.get("energies_ev") is not None:
        derived = recompute_from_stored(out, extra)
    else:
        version = stored.get("algorithm_version") or 1
        spin = (stored.get("settings") or {}).get("spin")
        if spin == "high_spin":
            assumption = "high_spin; metals without a rule were not recorded"
        else:
            assumption = spin if spin == "low_spin" else None
        reason = (
            f"computed by an earlier version of the xTB sub-stage (algorithm {version}): "
            "the level occupations were not stored"
        )
        unpaired = int(out["xtb_unpaired_electrons"])
        if unpaired > 0:
            reason += f"; {_plural(unpaired, 'unpaired electron')} imposed: xtb_gap is not a HOMO-LUMO gap"
        derived = dict.fromkeys(OPTIONAL_COLUMNS)
        derived.update(
            xtb_spin_assumption=assumption,
            xtb_reliability=RELIABILITY_NOT_ASSESSED,
            xtb_reliability_reason=reason,
        )
    for column in OPTIONAL_COLUMNS:
        if out.get(column) is None:
            out[column] = derived.get(column)
    return out


# ------------------------------------------------------- notices for a table
def table_notices(table: Any) -> list[str]:
    """What a reader of a table with open-shell rows must know, as plain sentences.

    Empty when no row was computed with unpaired electrons. Used for the output of
    ``mofsift describe`` and for the notices of a bundle.
    """
    if "xtb_unpaired_electrons" not in table.columns:
        return []
    open_shell = (table["xtb_unpaired_electrons"] > 0).fillna(False).to_numpy(dtype=bool)
    n = int(open_shell.sum())
    if not n:
        return []
    with_metal = ""
    if "n_transition_metal_atoms" in table.columns:
        metal = (table["n_transition_metal_atoms"] > 0).fillna(False).to_numpy(dtype=bool)
        with_metal = f", {int((open_shell & metal).sum())} of them with transition metals"
    safe = []
    if "xtb_gap_closed_shell" in table.columns:
        safe.append("xtb_gap_closed_shell between closed-shell rows")
    if "xtb_frontier_separation" in table.columns:
        safe.append(
            "xtb_frontier_separation between rows with the same xtb_spin_assumption "
            "whose xtb_reliability is not unreliable"
        )
    if not safe:
        safe.append("xtb_gap between rows with xtb_unpaired_electrons equal to 0")
    return [
        f"{n} row(s) were computed with unpaired electrons (xtb_unpaired_electrons > 0){with_metal}. "
        "In these rows xtb_gap, xtb_homo and xtb_lumo are set by an occupation threshold inside the "
        "partially occupied levels: xtb_gap is not a HOMO-LUMO gap, the separation between doubly and "
        "singly occupied levels is not a band gap, and neither may be compared with the gap of a "
        f"closed-shell row. Columns that can be compared: {'; '.join(safe)}. "
        "high_spin and low_spin fix the number of unpaired electrons of a spin-restricted calculation; "
        "they are not magnetic configurations."
    ]


def settings(
    method: str,
    periodic: bool,
    spin: str,
    electronic_temperature: float,
    max_iterations: int,
    orbital_character: bool = True,
) -> dict[str, Any]:
    """Everything that changes the numbers; part of the cache key.

    ``orbital_character`` is named only when it is switched off, so that the settings of a
    config that does not use the key are those of the results stored before the key existed.
    """
    out = {
        "method": method,
        "periodic": bool(periodic),
        "spin": spin,
        "electronic_temperature": float(electronic_temperature),
        "max_iterations": int(max_iterations),
    }
    if not orbital_character:
        out["orbital_character"] = False
    return out


def compute_tblite(cif: Path, options: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
    """One single-point calculation in its own process. Raises ``WorkerError`` on failure.

    Returns :data:`COLUMNS`, :data:`OPTIONAL_COLUMNS` (``None`` where a precondition is not
    met) and ``stored_extra`` (see :func:`descriptors`).
    """
    return run_worker("mofsift.describe.xtb_worker", {"cif": str(cif), **options}, timeout=timeout)
