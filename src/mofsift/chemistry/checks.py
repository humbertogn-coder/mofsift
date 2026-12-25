"""The chemistry checks on one periodic structure.

:func:`check_structure` builds the bond graph once and runs the eleven checks named in
:data:`mofsift.chemistry.categories.CHECKS`. Each check is a function of the shared
:class:`Context` that returns a :class:`~mofsift.chemistry.categories.CheckResult`; the
numbers and summaries it found go into ``Context.values`` under their column names.

Rules shared by all checks:

* a finding that rests on an estimate is at most a ``warning``;
* ``fail`` means a contradiction with something declared or certain (see
  :mod:`mofsift.chemistry.categories`);
* a value that could not be computed stays ``None``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ase import Atoms

from mofsift.chem import count_symbols, parse_formula
from mofsift.chemistry import geometry, linkers, oxidation
from mofsift.chemistry.categories import (
    CHECKS,
    FAIL,
    INDETERMINATE,
    NOT_APPLICABLE,
    PASS,
    WARNING,
    CheckResult,
    combine,
)
from mofsift.chemistry.config import ChemistryConfig
from mofsift.chemistry.environment import BondGraph, build_graph
from mofsift.chemistry.groups import (
    CARBOXYLATE_STATES,
    MAX_NEIGHBOURS,
    Carboxylate,
    Perception,
    carboxylates,
    perceive,
)

ALGORITHM_VERSION = 1
"""Bump when a check changes what it reports for the same structure and settings."""

SATURATED = {"C": 4, "N": 4, "P": 4, "Si": 4, "B": 4}
"""Number of bonded non-metal atoms at which an atom has no electron pair left to give to a metal."""


@dataclass(frozen=True)
class RowInfo:
    """What the table says about a structure, for the checks that compare with it."""

    linker_smiles: str | None = None
    expected_formula: str | None = None
    composition_ok: bool | None = None  # qc_composition_ok


@dataclass
class ChemistryResult:
    """Outcome of the chemistry checks on one structure."""

    checks: dict[str, CheckResult]
    overall: CheckResult
    values: dict[str, Any]  # the value columns (without the category and reason columns)

    def row(self) -> dict[str, Any]:
        """All columns of the structure except the status pair, by column name."""
        out: dict[str, Any] = {
            "chem_overall": self.overall.category,
            "chem_overall_reason": self.overall.reason,
        }
        for name, result in self.checks.items():
            out[f"chem_{name}"] = result.category
            out[f"chem_{name}_reason"] = result.reason
        out.update(self.values)
        return out


@dataclass
class Context:
    """Everything the checks share for one structure."""

    atoms: Atoms
    cfg: ChemistryConfig
    info: RowInfo
    graph: BondGraph
    perception: Perception
    groups: list[Carboxylate]
    metal_counts: dict[str, int]
    states: dict[str, int] = field(default_factory=dict)  # oxidation state used per metal element
    sources: dict[str, str] = field(default_factory=dict)
    counting: oxidation.Counting | None = None
    bv_sums: dict[int, float | None] = field(default_factory=dict)
    values: dict[str, Any] = field(default_factory=dict)

    @property
    def symbols(self) -> list[str]:
        return self.graph.symbols


# ------------------------------------------------------------------------- helpers
def _signed(value: int) -> str:
    return f"{value:+d}" if value else "0"


def _listed(items: list[str], limit: int = 2) -> str:
    """The first items of a list of findings, with the number of the others."""
    shown = ", ".join(items[:limit])
    return shown + (f", and {len(items) - limit} more" if len(items) > limit else "")


def _per_element(entries: Mapping[str, str]) -> str | None:
    return ";".join(f"{element}:{text}" for element, text in sorted(entries.items())) or None


def _states_text(states: Mapping[str, int]) -> str:
    return ", ".join(f"{element} {_signed(state)}" for element, state in sorted(states.items()))


def _cell_counts(ctx: Context) -> dict[str, int]:
    """Element counts the building blocks imply (``expected_formula``), else those of the structure."""
    if ctx.info.expected_formula:
        try:
            return parse_formula(ctx.info.expected_formula)
        except ValueError:
            pass
    return count_symbols(ctx.symbols)


def _single_linker(ctx: Context) -> tuple[linkers.Linker, int]:
    """The linker of the row and its number per cell; raises ``LinkerError`` when either is unknown."""
    found = linkers.parse_linkers(ctx.info.linker_smiles or "")
    if len(found) > 1:
        raise linkers.LinkerError(
            f"{len(found)} different linkers: the table does not say how many of each the cell holds"
        )
    return found[0], linkers.linkers_per_cell(found[0], _cell_counts(ctx))


# ------------------------------------------------------------- oxidation-state inputs
def assign_oxidation_states(ctx: Context) -> None:
    """Fill ``ctx.states`` and ``ctx.sources``: user input first, then the two estimates."""
    user = {e: s for e, s in ctx.cfg.oxidation_states.items() if e in ctx.metal_counts}
    ligand_charge = ctx.perception.total_charge
    if ligand_charge is not None and ctx.metal_counts:
        ctx.counting = oxidation.count_charges(ctx.metal_counts, user, ligand_charge)
    ctx.bv_sums = oxidation.bond_valence_sums(ctx.atoms, ctx.graph.metal_atoms)
    estimates = oxidation.bond_valence_estimates(ctx.symbols, ctx.bv_sums)
    for element in sorted(ctx.metal_counts):
        if element in user:
            ctx.states[element], ctx.sources[element] = user[element], oxidation.SOURCE_USER
        elif ctx.counting is not None and element in ctx.counting.assigned:
            ctx.states[element] = ctx.counting.assigned[element]
            ctx.sources[element] = oxidation.SOURCE_COUNTING
        elif element in estimates and estimates[element].state is not None:
            ctx.states[element] = int(estimates[element].state)  # type: ignore[arg-type]
            ctx.sources[element] = oxidation.SOURCE_BOND_VALENCE
    ctx.values["chem_metal_oxidation_states"] = _per_element({e: str(s) for e, s in ctx.states.items()})
    ctx.values["chem_oxidation_state_source"] = _per_element(ctx.sources)
    ctx.values["chem_bond_valence_sums"] = _per_element(
        {e: f"{b.mean_sum:.2f}({b.min_sum:.2f}-{b.max_sum:.2f})" for e, b in estimates.items()}
    )
    ctx.values["chem_bond_valence_states"] = _per_element(
        {e: f"{b.state}({b.probability:.2f})" for e, b in estimates.items() if b.state is not None}
    )
    ctx.values["chem_ligand_charge"] = ligand_charge
    net = None
    if ligand_charge is not None and ctx.metal_counts and set(ctx.states) == set(ctx.metal_counts):
        net = ligand_charge + sum(ctx.metal_counts[e] * s for e, s in ctx.states.items())
    ctx.values["chem_net_charge"] = net


# --------------------------------------------------------------------------- checks
def check_charge_balance(ctx: Context) -> CheckResult:
    """Can the cell be neutral?

    ``not_applicable`` without a metal atom. ``indeterminate`` when the ligand charge is not
    known (an atom matches no recognised group). With an oxidation state from the user for
    every metal element: ``pass`` when the charges sum to zero, ``fail`` when they do not
    (``warning`` instead when a carboxylate group is over-bound: the bond graph, and with it
    the ligand charge, is then in doubt).
    Otherwise the states are found by charge counting: ``pass`` when the cell is neutral with
    oxidation states that are frequent for the elements, ``warning`` when it is neutral only
    with an infrequent state, with a non-integer mean state, or with no combination.
    """
    if not ctx.metal_counts:
        return CheckResult(NOT_APPLICABLE, "no metal atom")
    counting = ctx.counting
    if counting is None:
        notes = ctx.perception.notes
        first = notes[min(notes)]
        return CheckResult(
            INDETERMINATE,
            f"the charge of the ligands is not known: {len(notes)} atom(s) not recognised, "
            f"the first: {first}",
        )
    ligands = f"ligands {_signed(counting.ligand_charge)}"
    if ctx.perception.user_elements:
        ligands += f" with user-specified charges for {', '.join(sorted(ctx.perception.user_elements))}"
    free = [e for e in sorted(ctx.metal_counts) if e not in counting.fixed]
    given = f"user-specified {_states_text(counting.fixed)}" if counting.fixed else ""
    if not free:
        metals = sum(ctx.metal_counts[e] * s for e, s in counting.fixed.items())
        if counting.balanced:
            return CheckResult(PASS, f"neutral with the {given}: metals {_signed(metals)}, {ligands}")
        net = metals + counting.ligand_charge
        doubtful = sum(group.state == "over_bound" for group in ctx.groups)
        if doubtful:  # the ligand charge then rests on a bond graph that is itself in doubt
            return CheckResult(
                WARNING,
                f"not neutral with the {given}: metals {_signed(metals)}, {ligands}, net {_signed(net)}, "
                f"but {doubtful} carboxylate group(s) are over-bound and the ligand charge is uncertain",
            )
        return CheckResult(
            FAIL, f"not neutral with the {given}: metals {_signed(metals)}, {ligands}, net {_signed(net)}"
        )
    also = f", next to the {given}" if given else ""
    if len(free) == 1:
        element = free[0]
        frequent = oxidation.frequent_states(element)
        if element in counting.assigned:
            state = counting.assigned[element]
            if state in frequent:
                return CheckResult(
                    PASS,
                    f"neutral when {element} is {_signed(state)} "
                    f"(charge counting, an estimate){also}: {ligands}",
                )
            listed = ", ".join(_signed(s) for s in frequent) or "none listed"
            return CheckResult(
                WARNING,
                f"neutral only when {element} is {_signed(state)}, which is not frequent for {element} "
                f"in the ICSD ({listed}){also}: {ligands}",
            )
        return CheckResult(
            WARNING,
            f"neutral only with a mean oxidation state of {float(counting.mean_state):.3g} for {element} "  # type: ignore[arg-type]
            f"(mixed valence, or charges that do not balance){also}: {ligands}",
        )
    if counting.n_solutions == 1:
        return CheckResult(
            PASS,
            f"neutral with {_states_text(counting.assigned)} (charge counting, an estimate){also}: {ligands}",
        )
    if counting.n_solutions > 1:
        return CheckResult(PASS, f"{counting.note}{also}: {ligands}")
    return CheckResult(
        WARNING,
        f"no combination of frequent oxidation states of {', '.join(free)} makes the cell neutral"
        f"{also}: {ligands}",
    )


def check_oxidation_states(ctx: Context) -> CheckResult:
    """Are the oxidation states in use plausible?

    ``not_applicable`` without a metal atom. ``fail`` when a state given by the user lies
    outside the range of states known for the element. ``warning`` when a state is known but
    not frequent in the ICSD, when an estimated state lies outside the known range, or when
    the bond-valence sum of an atom is more than two standard deviations from the ICSD mean of
    the species. ``indeterminate`` when an element has no state at all. ``pass`` otherwise.
    """
    if not ctx.metal_counts:
        return CheckResult(NOT_APPLICABLE, "no metal atom")
    failures, warnings, fine, notes = [], [], [], []
    missing = [e for e in sorted(ctx.metal_counts) if e not in ctx.states]
    for element, state in sorted(ctx.states.items()):
        source = ctx.sources[element]
        label = f"{element} {_signed(state)} ({source})"
        known = oxidation.known_states(element)
        frequent = oxidation.frequent_states(element)
        if known and not min(known) <= state <= max(known):
            span = f"{_signed(min(known))} to {_signed(max(known))}"
            if source == oxidation.SOURCE_USER:
                failures.append(f"{label} is outside the oxidation states known for {element} ({span})")
            else:
                warnings.append(
                    f"{label}, an estimate, is outside the oxidation states known for {element} ({span})"
                )
        elif state not in frequent:
            listed = ", ".join(_signed(s) for s in frequent) or "none listed"
            warnings.append(f"{label} is not frequent for {element} in the ICSD ({listed})")
        else:
            fine.append(label)
        sums = [v for a, v in ctx.bv_sums.items() if v is not None and ctx.symbols[a] == element]
        outliers = oxidation.bond_valence_outliers(element, state, sums)
        if outliers is None:
            notes.append(f"no bond-valence statistics for {element} {_signed(state)}")
        elif outliers[0]:
            warnings.append(
                f"the bond-valence sum of {outliers[0]} of {len(sums)} {element} atom(s) is up to "
                f"{outliers[1]:.1f} standard deviations from the ICSD mean for {element} {_signed(state)}"
            )
    if missing:
        notes.append(f"no oxidation state for {', '.join(missing)}")
    tail = f" ({_listed(notes)})" if notes else ""
    if failures:
        return CheckResult(FAIL, _listed(failures + warnings) + tail)
    if warnings:
        return CheckResult(WARNING, _listed(warnings) + tail)
    if missing:
        return CheckResult(
            INDETERMINATE,
            f"no oxidation state for {', '.join(missing)}: not given, not determined by charge counting, "
            "and no bond-valence statistics in pymatgen",
        )
    return CheckResult(
        PASS, f"{', '.join(fine)}: frequent in the ICSD and within the spread of its bond-valence sums{tail}"
    )


def check_coordination_number(ctx: Context) -> CheckResult:
    """Is the coordination number of every metal atom one for which Shannon tabulates a radius?

    The reference is the range of coordination numbers in pymatgen's Shannon table for the
    element in the oxidation state in use, or in any state when that one has no entry.
    ``fail`` for a metal atom without any donor atom, ``warning`` for a number outside the
    range, ``indeterminate`` for an element without an entry, ``pass`` otherwise;
    ``not_applicable`` without a metal atom.
    """
    graph = ctx.graph
    if not ctx.metal_counts:
        return CheckResult(NOT_APPLICABLE, "no metal atom")
    numbers: dict[str, Counter] = {}
    for m in graph.metal_atoms:
        numbers.setdefault(ctx.symbols[m], Counter())[len(graph.first_shell(m))] += 1
    ctx.values["chem_coordination_numbers"] = _per_element(
        {e: ",".join(f"{cn}x{n}" for cn, n in sorted(c.items())) for e, c in numbers.items()}
    )
    every = [cn for c in numbers.values() for cn in c]
    ctx.values["chem_cn_min"], ctx.values["chem_cn_max"] = min(every), max(every)
    bare, unusual, unknown, fine = [], [], [], []
    for element, counter in sorted(numbers.items()):
        state = ctx.states.get(element)
        reference = oxidation.shannon_coordination_numbers(element, state) if state is not None else ()
        scope = f"{element} {_signed(state)}" if reference else element
        reference = reference or oxidation.shannon_coordination_numbers(element)
        for cn, n in sorted(counter.items()):
            if cn == 0:
                bare.append(f"{n} {element} atom(s) without any donor atom")
            elif not reference:
                unknown.append(element)
            elif not reference[0] <= cn <= reference[-1]:
                unusual.append(
                    f"{n} {element} atom(s) with coordination number {cn}, outside the range of the "
                    f"Shannon table for {scope} ({reference[0]} to {reference[-1]})"
                )
            else:
                fine.append(f"{element} {cn} (Shannon range for {scope}: {reference[0]} to {reference[-1]})")
    if bare:
        return CheckResult(FAIL, _listed(bare + unusual))
    if unusual:
        return CheckResult(WARNING, _listed(unusual))
    if unknown:
        return CheckResult(
            INDETERMINATE, f"no Shannon entry in pymatgen for {', '.join(sorted(set(unknown)))}"
        )
    return CheckResult(PASS, _listed(fine, limit=4))


def check_coordination_geometry(ctx: Context) -> CheckResult:
    """Do the donor atoms of every metal atom resemble a reference polyhedron?

    ``warning`` when the smallest continuous symmetry measure of an environment exceeds
    ``max_csm``; ``indeterminate`` when ChemEnv has no reference for a coordination number
    (0, or above 13) or could not evaluate an environment; ``pass`` otherwise;
    ``not_applicable`` without a metal atom. This check has no ``fail``: a distorted
    environment is unusual, not impossible.
    """
    graph = ctx.graph
    if not ctx.metal_counts:
        return CheckResult(NOT_APPLICABLE, "no metal atom")
    cache: dict = {}
    found: dict[str, Counter] = {}
    worst: tuple[float, str, str] | None = None
    distorted: Counter = Counter()
    undecided: Counter = Counter()
    for m in graph.metal_atoms:
        element, shell = ctx.symbols[m], graph.first_shell(m)
        try:
            result = geometry.closest_polyhedron(shell, cache)
        except Exception as err:  # ChemEnv raises many kinds of errors on degenerate point sets
            undecided[f"ChemEnv could not evaluate a {element} environment ({type(err).__name__})"] += 1
            continue
        if result is None:
            undecided[f"no reference polyhedron for {element} with {len(shell)} donor atom(s)"] += 1
            continue
        found.setdefault(element, Counter())[result.name] += 1
        if worst is None or result.csm > worst[0]:
            worst = (result.csm, element, result.name)
        if result.csm > ctx.cfg.max_csm:
            distorted[element] += 1
    ctx.values["chem_coordination_geometries"] = _per_element(
        {e: ",".join(f"{name} x{n}" for name, n in sorted(c.items())) for e, c in found.items()}
    )
    ctx.values["chem_csm_max"] = round(worst[0], 3) if worst else None
    if distorted:
        assert worst is not None
        atoms_text = ", ".join(f"{n} {e}" for e, n in sorted(distorted.items()))
        return CheckResult(
            WARNING,
            f"{atoms_text} atom(s) further than {ctx.cfg.max_csm:g} from every reference polyhedron "
            f"(largest measure {worst[0]:.1f}, {worst[1]}, closest to {worst[2]})",
        )
    if undecided:
        return CheckResult(
            INDETERMINATE, _listed([f"{text} ({n} atom(s))" for text, n in sorted(undecided.items())])
        )
    assert worst is not None
    shapes = ", ".join(f"{e} {name}" for e, c in sorted(found.items()) for name in sorted(c))
    return CheckResult(PASS, f"{shapes}: largest symmetry measure {worst[0]:.2f}, limit {ctx.cfg.max_csm:g}")


def check_node_linker(ctx: Context) -> CheckResult:
    """Are the metals bound through atoms that can be donors?

    Every donor atom carries the label of its group (:func:`mofsift.chemistry.groups.perceive`).
    ``fail`` when a metal is bonded, within the sum of the covalent radii, to an atom whose
    valence is already full (a carbon, nitrogen, phosphorus, silicon or boron atom with four
    bonded non-metal atoms): it has no electron pair to give. ``warning`` for the same contact
    at a longer distance, and for donors that are unusual in a framework: carbon, hydride, a
    halogen of an organic group, an ammonium nitrogen, an atom of an unrecognised group.
    ``indeterminate`` when no metal atom has a donor atom; ``pass`` otherwise;
    ``not_applicable`` without a metal atom.
    """
    graph = ctx.graph
    if not ctx.metal_counts:
        return CheckResult(NOT_APPLICABLE, "no metal atom")
    kinds: Counter = Counter()
    impossible: Counter = Counter()
    unusual: Counter = Counter()
    for m in graph.metal_atoms:
        for n in graph.first_shell(m):
            symbol, kind = ctx.symbols[n.index], ctx.perception.kinds[n.index]
            kinds[kind] += 1
            n_bonded = len(graph.nonmetal_neighbours(n.index))
            pair = f"{ctx.symbols[m]}-{symbol}"
            if symbol in SATURATED and n_bonded >= SATURATED[symbol]:
                text = f"{pair} bond(s) to a {symbol} atom that already has {n_bonded} bonded non-metal atoms"
                (impossible if n.ratio <= 1.0 else unusual)[text] += 1
            elif n.index in ctx.perception.notes:
                unusual[f"{pair} bond(s) to {ctx.perception.notes[n.index]}"] += 1
            elif kind == "hydride" or kind.startswith("organic ") or kind in ("ammonium N", "hydronium"):
                unusual[f"{pair} bond(s) to a donor of the kind '{kind}'"] += 1
    ctx.values["chem_donor_groups"] = ";".join(f"{kind} x{n}" for kind, n in sorted(kinds.items())) or None
    if not kinds:
        return CheckResult(INDETERMINATE, "no metal atom has a donor atom")
    if impossible:
        return CheckResult(FAIL, _listed([f"{n} {text}" for text, n in sorted(impossible.items())]))
    if unusual:
        return CheckResult(WARNING, _listed([f"{n} {text}" for text, n in sorted(unusual.items())]))
    return CheckResult(
        PASS, f"every donor atom belongs to a recognised donor group ({', '.join(sorted(kinds))})"
    )


def _organic_atoms(graph: BondGraph) -> list[int]:
    """Atoms of the non-metal fragments that contain carbon (the organic part of the structure)."""
    seen: set[int] = set()
    organic: list[int] = []
    for start in range(len(graph)):
        if start in seen or graph.metal[start]:
            continue
        fragment, stack = [start], [start]
        seen.add(start)
        while stack:
            for n in graph.nonmetal_neighbours(stack.pop()):
                if n.index not in seen:
                    seen.add(n.index)
                    fragment.append(n.index)
                    stack.append(n.index)
        if any(graph.symbols[a] == "C" for a in fragment):
            organic += fragment
    return sorted(organic)


def check_functional_groups(ctx: Context) -> CheckResult:
    """Do the atoms of the organic part have the neighbours the linker SMILES implies?

    For every atom other than oxygen and hydrogen, the element and the elements of its bonded
    non-metal atoms are compared, as numbers per kind, between the fragments of the structure
    that contain carbon and the linker multiplied by its number per cell.
    ``not_applicable`` without ``linker_smiles``; ``indeterminate`` when the SMILES cannot be
    read, has explicit connection points or several linkers, or when the number of linkers
    per cell does not follow from the formula; ``warning`` when the numbers differ; ``pass``
    when they agree. This check has no ``fail``: the comparison depends on the bond
    definition.
    """
    if not ctx.info.linker_smiles:
        return CheckResult(NOT_APPLICABLE, "the table has no linker_smiles for this row")
    try:
        linker, n_linkers = _single_linker(ctx)
    except linkers.LinkerError as err:
        return CheckResult(INDETERMINATE, str(err))
    expected = Counter({env: n * n_linkers for env, n in linker.environments.items()})
    found: Counter = Counter()
    for atom in _organic_atoms(ctx.graph):
        symbol = ctx.symbols[atom]
        if symbol not in ("O", "H"):
            found[(symbol, tuple(ctx.graph.nonmetal_symbols(atom)))] += 1
    if found == expected:
        return CheckResult(
            PASS,
            f"the {sum(expected.values())} atoms other than O and H of {n_linkers} linker(s) have the "
            "neighbours the SMILES implies",
        )
    differences = [
        f"{n} x {linkers.environment_label(env)} expected and not found"
        for env, n in sorted((expected - found).items())
    ] + [
        f"{n} x {linkers.environment_label(env)} found and not expected"
        for env, n in sorted((found - expected).items())
    ]
    return CheckResult(WARNING, f"differs from {n_linkers} x the linker: {_listed(differences, limit=3)}")


def check_carboxylates(ctx: Context) -> CheckResult:
    """Is every carboxylate group bonded to a metal?

    ``not_applicable`` when the structure has no carboxylate group; ``warning`` when a group
    is dangling or over-bound (:func:`mofsift.chemistry.groups.carboxylates`); ``pass``
    otherwise. Protonated groups are judged by the protonation check. This check has no
    ``fail`` and no ``indeterminate``.
    """
    counts = Counter(g.state for g in ctx.groups)
    ctx.values["chem_n_carboxylates"] = len(ctx.groups)
    for state in CARBOXYLATE_STATES:
        ctx.values[f"chem_n_carboxylates_{state.replace('_', '')}"] = counts[state]
    if not ctx.groups:
        return CheckResult(NOT_APPLICABLE, "no carboxylate group in the structure")
    total = len(ctx.groups)
    if counts["dangling"] or counts["over_bound"]:
        parts = []
        if counts["dangling"]:
            parts.append(f"{counts['dangling']} dangling (neither bonded to a metal nor protonated)")
        if counts["over_bound"]:
            detail = next(g.detail for g in ctx.groups if g.state == "over_bound")
            parts.append(f"{counts['over_bound']} over-bound ({detail})")
        return CheckResult(WARNING, f"of {total} carboxylate group(s): {' and '.join(parts)}")
    text = f"{total} carboxylate group(s), {counts['bound']} bonded to metal"
    if counts["protonated"]:
        text += f", {counts['protonated']} protonated"
    return CheckResult(PASS, text)


def check_carboxylate_count(ctx: Context) -> CheckResult:
    """Does the structure hold the number of carboxylate groups its building blocks imply?

    The expected number is the number of carboxylic acid groups of the linker SMILES times
    the number of linkers per cell. ``not_applicable`` without ``linker_smiles``, for a linker
    with explicit connection points (its binding groups belong to other blocks), and when
    neither the linker nor the structure has such a group; ``indeterminate`` when the SMILES
    cannot be read or the number of linkers does not follow from the formula; ``fail`` when
    groups are missing or duplicated; ``pass`` when the numbers agree.
    """
    ctx.values["chem_n_carboxylates_expected"] = None
    if not ctx.info.linker_smiles:
        return CheckResult(NOT_APPLICABLE, "the table has no linker_smiles for this row")
    try:
        linker, n_linkers = _single_linker(ctx)
    except linkers.ExplicitConnectionPoints as err:
        return CheckResult(NOT_APPLICABLE, f"{err}: the table does not say which groups bind the metal")
    except linkers.LinkerError as err:
        return CheckResult(INDETERMINATE, str(err))
    expected, found = linker.n_acid_groups * n_linkers, len(ctx.groups)
    ctx.values["chem_n_carboxylates_expected"] = expected
    implied = f"{n_linkers} linker(s) with {linker.n_acid_groups} acid group(s) each imply {expected}"
    if expected == 0 and found == 0:
        return CheckResult(
            NOT_APPLICABLE, "the linker has no carboxylic acid group and the structure no carboxylate"
        )
    if found == expected:
        return CheckResult(PASS, f"{found} carboxylate group(s), as implied: {implied}")
    word = "missing" if found < expected else "duplicated or extra"
    return CheckResult(FAIL, f"{abs(found - expected)} carboxylate group(s) {word}: {found} found, {implied}")


def check_protonation(ctx: Context) -> CheckResult:
    """Do the hydrogen atoms sit where they are expected?

    ``fail`` when an atom that carries a hydrogen has more bonded non-metal atoms than its
    valence allows (carbon or nitrogen more than four, oxygen more than three), or a hydrogen
    has more than one. ``warning`` for a carboxylic acid group, a hydride, an ammonium
    nitrogen, a hydronium ion or a hydroxide that is not bonded to a metal.
    ``indeterminate`` for a structure without any hydrogen, unless the building blocks imply
    none (``expected_formula``). ``pass`` otherwise. This check has no ``not_applicable``.
    """
    graph, symbols = ctx.graph, ctx.symbols
    hydrogens = [i for i, s in enumerate(symbols) if s == "H"]
    if not hydrogens:
        if ctx.info.expected_formula and "H" not in _cell_counts(ctx):
            return CheckResult(PASS, "the building blocks imply no hydrogen and the structure has none")
        return CheckResult(
            INDETERMINATE, "no hydrogen atom in the structure: none is needed, or they are not modelled"
        )
    impossible: Counter = Counter()
    for h in hydrogens:
        bonded = graph.nonmetal_neighbours(h)
        if len(bonded) > MAX_NEIGHBOURS["H"]:
            impossible["hydrogen atom(s) bonded to more than one non-metal atom"] += 1
    for atom, symbol in enumerate(symbols):
        limit = MAX_NEIGHBOURS.get(symbol)
        around = graph.nonmetal_symbols(atom)
        if symbol != "H" and limit is not None and "H" in around and len(around) > limit:
            impossible[f"{symbol} atom(s) with a hydrogen and {len(around)} bonded non-metal atoms"] += 1
    suspicious: Counter = Counter()
    for group in ctx.groups:
        if group.state == "protonated":
            suspicious["carboxylic acid group(s)"] += 1
        elif group.state == "over_bound" and "hydrogen" in group.detail:
            suspicious[f"carboxylate group(s) with {group.detail}"] += 1
    for atom, kind in enumerate(ctx.perception.kinds):
        if kind == "hydride":
            suspicious["hydride(s) on a metal"] += 1
        elif kind == "hydronium":
            suspicious["hydronium ion(s)"] += 1
        elif kind == "hydroxide":
            suspicious["hydroxide(s) not bonded to a metal"] += 1
        elif kind == "ammonium N" and "H" in graph.nonmetal_symbols(atom):
            suspicious["ammonium nitrogen(s)"] += 1
    if impossible:
        return CheckResult(FAIL, _listed([f"{n} {text}" for text, n in sorted(impossible.items())]))
    if suspicious:
        return CheckResult(
            WARNING, _listed([f"{n} {text}" for text, n in sorted(suspicious.items())], limit=3)
        )
    return CheckResult(
        PASS,
        f"{len(hydrogens)} hydrogen atom(s), no carboxylic acid, hydride, ammonium, hydronium or "
        "free hydroxide",
    )


def check_metal_ligand_distances(ctx: Context) -> CheckResult:
    """Are the metal-ligand distances usual on the scale of the covalent radii?

    For every bond of a metal to a donor atom the ratio of the distance to the sum of the two
    covalent radii is taken. ``warning`` when a ratio is below ``short_bond_ratio``, or when
    possible donor atoms lie between ``qc.bond_factor`` and ``near_contact_factor`` times the
    sum (they are not counted as bonds, so the coordination number depends on the bond
    factor). ``indeterminate`` when no metal atom has a donor atom; ``pass`` otherwise;
    ``not_applicable`` without a metal atom. This check has no ``fail``: the hard limits on
    distances are those of the structural checks (``qc.min_distance_heavy``).
    """
    graph = ctx.graph
    ctx.values.update(chem_ml_ratio_min=None, chem_ml_ratio_max=None, chem_n_near_contacts=None)
    if not ctx.metal_counts:
        return CheckResult(NOT_APPLICABLE, "no metal atom")
    bonds = [
        (n.ratio, n.distance, ctx.symbols[m], ctx.symbols[n.index])
        for m in graph.metal_atoms
        for n in graph.first_shell(m)
    ]
    near = [
        (n.distance, ctx.symbols[m], ctx.symbols[n.index])
        for m in graph.metal_atoms
        for n in graph.near_contacts(m)
    ]
    ctx.values["chem_n_near_contacts"] = len(near)
    if not bonds:
        return CheckResult(INDETERMINATE, "no metal atom has a donor atom")
    shortest, longest = min(bonds), max(bonds)
    ctx.values["chem_ml_ratio_min"] = round(shortest[0], 3)
    ctx.values["chem_ml_ratio_max"] = round(longest[0], 3)
    findings = []
    short = [b for b in bonds if b[0] < ctx.cfg.short_bond_ratio]
    if short:
        findings.append(
            f"{len(short)} metal-ligand bond(s) shorter than {ctx.cfg.short_bond_ratio:g} x the sum of the "
            f"covalent radii (shortest {shortest[2]}-{shortest[3]} {shortest[1]:.3f} A, "
            f"ratio {shortest[0]:.2f})"
        )
    if near:
        nearest = min(near)
        findings.append(
            f"{len(near)} contact(s) between {graph.bond_factor:g} and {graph.near_factor:g} x the sum of "
            f"the covalent radii are not counted as bonds (nearest {nearest[1]}-{nearest[2]} "
            f"{nearest[0]:.3f} A)"
        )
    if findings:
        return CheckResult(WARNING, _listed(findings))
    return CheckResult(
        PASS,
        f"{len(bonds)} metal-ligand bond(s) between {shortest[0]:.2f} and {longest[0]:.2f} x the sum of the "
        "covalent radii",
    )


def check_composition(ctx: Context) -> CheckResult:
    """Does the formula equal the sum of the building blocks? Read from ``qc_composition_ok``.

    ``pass`` and ``fail`` repeat the result of the structural checks; ``not_applicable`` when
    the building blocks are not known; ``indeterminate`` when they are known and qc did not
    compare. Nothing is computed here.
    """
    if ctx.info.composition_ok is True:
        return CheckResult(PASS, "the formula equals the sum of the building blocks")
    if ctx.info.composition_ok is False:
        return CheckResult(FAIL, "the formula differs from the sum of the building blocks")
    if ctx.info.expected_formula:
        return CheckResult(INDETERMINATE, "the table has an expected_formula but no qc_composition_ok")
    return CheckResult(NOT_APPLICABLE, "the building blocks are not known (no expected_formula)")


_FUNCTIONS: dict[str, Callable[[Context], CheckResult]] = {
    "charge_balance": check_charge_balance,
    "oxidation_states": check_oxidation_states,
    "coordination_number": check_coordination_number,
    "coordination_geometry": check_coordination_geometry,
    "node_linker": check_node_linker,
    "functional_groups": check_functional_groups,
    "carboxylates": check_carboxylates,
    "carboxylate_count": check_carboxylate_count,
    "protonation": check_protonation,
    "metal_ligand_distances": check_metal_ligand_distances,
    "composition": check_composition,
}

VALUE_COLUMNS = (
    "chem_metal_oxidation_states",
    "chem_oxidation_state_source",
    "chem_bond_valence_sums",
    "chem_bond_valence_states",
    "chem_ligand_charge",
    "chem_net_charge",
    "chem_coordination_numbers",
    "chem_cn_min",
    "chem_cn_max",
    "chem_coordination_geometries",
    "chem_csm_max",
    "chem_donor_groups",
    "chem_n_carboxylates",
    "chem_n_carboxylates_bound",
    "chem_n_carboxylates_protonated",
    "chem_n_carboxylates_dangling",
    "chem_n_carboxylates_overbound",
    "chem_n_carboxylates_expected",
    "chem_ml_ratio_min",
    "chem_ml_ratio_max",
    "chem_n_near_contacts",
)


def method_text() -> str:
    """Value of ``chem_method``: the version of the checks and of the libraries they read."""
    return f"mofsift chemistry checks {ALGORITHM_VERSION}, {oxidation.library_versions()}"


def check_structure(
    atoms: Atoms,
    cfg: ChemistryConfig | None = None,
    bond_factor: float = 1.2,
    info: RowInfo | None = None,
) -> ChemistryResult:
    """Run every chemistry check on a periodic ASE structure.

    ``bond_factor`` is ``qc.bond_factor``, so that the checks see the bonds of the qc stage.
    ``info`` carries what the table says about the structure; without it the checks that
    compare with the building blocks answer ``not_applicable``.
    """
    cfg = cfg or ChemistryConfig()
    info = info or RowInfo()
    graph = build_graph(atoms, bond_factor, cfg.near_contact_factor)
    ctx = Context(
        atoms=atoms,
        cfg=cfg,
        info=info,
        graph=graph,
        perception=perceive(graph, cfg.formal_charges),
        groups=carboxylates(graph),
        metal_counts=count_symbols(graph.symbols[m] for m in graph.metal_atoms),
    )
    ctx.values = dict.fromkeys(VALUE_COLUMNS)
    assign_oxidation_states(ctx)
    results = {name: _FUNCTIONS[name](ctx) for name in CHECKS}
    return ChemistryResult(checks=results, overall=combine(results), values=ctx.values)
