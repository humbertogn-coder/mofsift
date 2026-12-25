#!/usr/bin/env python3
"""Does the archived CHGNet pre-relaxation anticipate the DFT structural failures of MOF45?

    python benchmarks/mof45/chgnet_validation.py --source /path/to/MOF_3D_Generator --out DIR

The reference study archived, for 44 of its 45 frameworks, the structure relaxed with CHGNet and
one log row (``data/prerelaxed/``). Five frameworks collapsed or sheared in the DFT relaxation.
This script asks whether a criterion computed on the archived CHGNet result would have flagged
them. It runs no relaxation and no electronic-structure calculation.

Two stages that do not share data:

1. **Screen.** For every framework the criteria are computed from two files only, the
   as-assembled CIF and the archived CHGNet structure, plus the row of the CHGNet log. The stage
   reads the source through ``ScreenInputs``, which refuses every path outside
   ``data/catalogue/cifs/`` and ``data/prerelaxed/``: a final DFT geometry, a DFT table or a run
   folder cannot enter a criterion.
2. **Outcome.** The DFT outcome of each framework (accepted label, structural failure, electronic
   failure, wall-time exclusion), its gap and its cost come from the benchmark import
   (``import_mof45.build``). They are joined to the flags afterwards.

What counts as what:

* positive: DFT structural failure (collapse or shear), 5 frameworks;
* negative: accepted DFT label, 36 frameworks (35 with a CHGNet structure);
* electronic failures (3) and the wall-time exclusion (1) are neither: their relaxations did not
  finish, so whether the framework keeps its shape in DFT is not known. They get their own row.

Criteria, all with the settings mofsift has today:

* the cell volume or a cell angle changed more than a limit (20 % and 10 degrees, the limits of
  ``describe.relax``; 10 % and 5 degrees as stricter variants);
* the relaxed structure fails the structural checks (``mofsift.qc.check_atoms``), including new
  contacts between atoms that are not bonded in the building blocks (bond list of the CIF);
* ``relax_pass`` is false: the three together, the rule of ``mofsift.describe.relax``;
* the CHGNet run did not converge (flag of the log);
* the bond graph changed, or the coordination number of a metal atom changed, between the
  as-assembled and the relaxed structure. Bonds are defined as in the structural checks: two atoms
  closer than 1.20 times the sum of their covalent radii.

Every proportion is given with its counts and an exact binomial (Clopper-Pearson) interval. With
five positives these intervals are wide; nothing here supports a statement beyond this data set.

Outputs: ``relaxation_validation_mof45.json`` (aggregates and the names of flagged frameworks;
the copy in ``docs/data/`` is committed) and ``chgnet_criteria.csv`` (one row per framework,
computed from files in a folder the licence file of the source does not name; not committed).
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import import_mof45 as source
import numpy as np
from mof45_stats import LEVEL, binary_metrics, proportion, roc_auc, tidy

SCHEMA_VERSION = "1.0"
RESULT_NAME = "relaxation_validation_mof45.json"
CRITERIA_TABLE_NAME = "chgnet_criteria.csv"

SCREEN_PREFIXES = ("data/catalogue/cifs/", "data/prerelaxed/")
PRERELAX_SCRIPT = "scripts/09_prerelax_chgnet.py"
PRERELAX_REQUIREMENTS = "requirements-prerelax.txt"

MAX_VOLUME_CHANGE = 20.0
MAX_ANGLE_CHANGE = 10.0
"""Limits of ``describe.relax`` in mofsift (percent, degrees); a test compares them with the config."""
STRICT_VOLUME_CHANGE = 10.0
STRICT_ANGLE_CHANGE = 5.0
BOND_FACTOR = 1.20
QC_SETTINGS = {
    "min_distance": 0.70,
    "min_distance_heavy": 1.00,
    "nonbonded_factor": 0.80,
    "bond_factor": BOND_FACTOR,
    "require_single_framework": None,
    "check_valence": True,
}
"""Thresholds of the structural checks, written out so that a changed default cannot change the result.
``require_single_framework: None`` leaves fragments and periodicity to ``qc.dimensionality`` at its
defaults (sheets and frameworks accepted, detached fragments fail), as ``describe.relax`` does."""
BOND_FACTORS = (1.10, 1.15, 1.20, 1.25, 1.30)
LOW_GAP_THRESHOLDS = (0.5, 1.0)

POSITIVE, NEGATIVE = "structural_failure", "accepted"
CLASSES = (POSITIVE, NEGATIVE, "electronic_failure", "walltime_or_budget", "other")
_CLASS_OF_FAILURE = {
    source.STRUCTURAL: POSITIVE,
    source.ELECTRONIC: "electronic_failure",
    source.WALLTIME: "walltime_or_budget",
    source.OTHER: "other",
}


class LeakError(RuntimeError):
    """A screening criterion tried to read something that is not available before DFT."""


class ScreenInputs:
    """The only view of the source a screening criterion gets.

    It serves the as-assembled CIFs and the CHGNet archive and refuses everything else, so that no
    DFT result can reach a criterion by mistake.
    """

    def __init__(self, tree: source.SourceTree) -> None:
        self._tree = tree

    @staticmethod
    def _allow(path: str) -> None:
        if not path.startswith(SCREEN_PREFIXES):
            raise LeakError(f"a screening criterion may not read {path}: it is not available before DFT")

    def exists(self, path: str) -> bool:
        self._allow(path)
        return self._tree.exists(path)

    def read_bytes(self, path: str) -> bytes:
        self._allow(path)
        return self._tree.read_bytes(path)

    def read_text(self, path: str) -> str:
        self._allow(path)
        return self._tree.read_text(path)


# ----------------------------------------------------------------- screen
def cif_bond_list(text: str) -> list[tuple[int, int]] | None:
    """Bonds of the building blocks from the ``_geom_bond`` loop of a PORMAKE CIF, as atom indices.

    ``None`` when the file has no such loop; the contact check that needs it is then not run.
    """
    lines = [line.strip() for line in text.splitlines()]
    labels: list[str] = []
    bonds: list[tuple[str, str]] | None = None
    position = 0
    while position < len(lines):
        if lines[position] != "loop_":
            position += 1
            continue
        position += 1
        heads = []
        while position < len(lines) and lines[position].startswith("_"):
            heads.append(lines[position])
            position += 1
        rows = []
        while (
            position < len(lines)
            and lines[position]
            and not lines[position].startswith(("loop_", "_", "data_", "#"))
        ):
            rows.append(lines[position].split())
            position += 1
        if "_atom_site_label" in heads:
            column = heads.index("_atom_site_label")
            labels = [row[column] for row in rows]
        if "_geom_bond_atom_site_label_1" in heads and "_geom_bond_atom_site_label_2" in heads:
            first = heads.index("_geom_bond_atom_site_label_1")
            second = heads.index("_geom_bond_atom_site_label_2")
            bonds = [(row[first], row[second]) for row in rows]
    if bonds is None or not labels:
        return None
    index = {label: number for number, label in enumerate(labels)}
    if len(index) != len(labels) or any(a not in index or b not in index for a, b in bonds):
        return None
    return [(index[a], index[b]) for a, b in bonds]


def bond_counter(atoms, factor: float = BOND_FACTOR) -> Counter:
    """Bonds as ordered pairs of atom indices, counted once per periodic image.

    The definition of the structural checks of mofsift: neighbours within ``factor`` times the sum
    of the covalent radii (``ase.neighborlist.natural_cutoffs``). The image a bond goes through is
    not part of the key, so two files that wrap an atom differently give the same bonds.
    """
    from ase.neighborlist import natural_cutoffs, neighbor_list

    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=factor))
    return Counter(zip(i.tolist(), j.tolist(), strict=True))


def graph_comparison(before, after, factor: float = BOND_FACTOR) -> dict[str, Any]:
    """Compare the bond graphs of two structures with the same atoms in the same order."""
    from mofsift.chem import is_metal

    symbols = after.get_chemical_symbols()
    if before.get_chemical_symbols() != symbols:
        raise ValueError("the two structures must hold the same atoms in the same order")
    bonds_before, bonds_after = bond_counter(before, factor), bond_counter(after, factor)
    metal = np.array([is_metal(s) for s in symbols], dtype=bool)

    def coordination(bonds: Counter, ligands_only: bool) -> np.ndarray:
        count = np.zeros(len(symbols), dtype=int)
        for (a, b), multiplicity in bonds.items():
            if not (ligands_only and metal[b]):
                count[a] += multiplicity
        return count

    def environments(bonds: Counter) -> Counter:
        neighbours: dict[int, list[str]] = {a: [] for a in range(len(symbols))}
        for (a, b), multiplicity in bonds.items():
            neighbours[a] += [symbols[b]] * multiplicity
        return Counter((symbols[a], tuple(sorted(found))) for a, found in neighbours.items())

    all_before, all_after = coordination(bonds_before, False), coordination(bonds_after, False)
    lig_before, lig_after = coordination(bonds_before, True), coordination(bonds_after, True)

    def metal_cn(count: np.ndarray) -> list[tuple[str, int]]:
        return sorted((symbols[a], int(count[a])) for a in np.flatnonzero(metal))

    return {
        "n_bonds_added": sum((bonds_after - bonds_before).values()) // 2,
        "n_bonds_removed": sum((bonds_before - bonds_after).values()) // 2,
        "n_metal_atoms": int(metal.sum()),
        "n_metal_cn_changed": int((all_before[metal] != all_after[metal]).sum()),
        "n_metal_ligand_cn_changed": int((lig_before[metal] != lig_after[metal]).sum()),
        # the same two questions asked without the atom-by-atom correspondence
        "environments_changed": environments(bonds_before) != environments(bonds_after),
        "metal_cn_multiset_changed": metal_cn(all_before) != metal_cn(all_after),
    }


def relax_reasons(
    volume_change: float,
    angle_change: float,
    relaxed,
    bonds: Sequence[Sequence[int]] | None,
    *,
    max_volume_change: float = MAX_VOLUME_CHANGE,
    max_angle_change: float = MAX_ANGLE_CHANGE,
) -> list[str]:
    """Why a relaxed structure does not have ``relax_pass`` in mofsift; empty when it has.

    A restatement of ``mofsift.describe.relax.assess`` on top of the public ``check_atoms``, so
    that this script does not depend on the relaxation module. A test compares the two.
    """
    from mofsift.config import QCConfig
    from mofsift.qc import check_atoms

    reasons = []
    if abs(volume_change) > max_volume_change:
        reasons.append(f"volume changed by {volume_change:+.1f} % (limit {max_volume_change:g} %)")
    if angle_change > max_angle_change:
        reasons.append(f"a cell angle changed by {angle_change:.1f} degrees (limit {max_angle_change:g})")
    checked = check_atoms(relaxed, QCConfig(**QC_SETTINGS), bonds=bonds)
    return reasons + [f"after relaxation: {reason}" for reason in checked.reasons]


def screen_framework(inputs: ScreenInputs, name: str, log_row: Mapping[str, str] | None) -> dict | None:
    """Everything the criteria use for one framework; ``None`` when there is no CHGNet archive."""
    from mofsift.config import QCConfig
    from mofsift.qc import check_atoms

    cif_path, relaxed_path = f"data/catalogue/cifs/{name}.cif", f"data/prerelaxed/{name}.vasp"
    if not inputs.exists(relaxed_path) or log_row is None:
        return None
    assembled = source.read_structure(inputs, cif_path)
    relaxed = source.read_structure(inputs, relaxed_path)
    volume_change, angle_change = source.cell_change(assembled, relaxed)
    out: dict[str, Any] = {
        "id": name,
        "n_atoms": len(relaxed),
        "volume_change_pct": round(volume_change, 3),
        "max_angle_change_deg": round(angle_change, 3),
        "log_converged": source.as_boolean(log_row.get("converged")),
        "log_steps": source.as_integer(log_row.get("steps")),
        "log_fmax_initial": source.as_number(log_row.get("fmax_initial"), 3),
        "log_fmax_final": source.as_number(log_row.get("fmax_final"), 3),
        "log_seconds": source.as_number(log_row.get("seconds"), 1),
    }
    # the POSCAR groups the atoms by element; put the CIF in the same order
    order = source.species_order(assembled.get_chemical_symbols(), relaxed.get_chemical_symbols())
    bonds = None
    graph: dict[str, Any] = dict.fromkeys(
        (
            "n_bonds_added",
            "n_bonds_removed",
            "n_metal_atoms",
            "n_metal_cn_changed",
            "n_metal_ligand_cn_changed",
            "environments_changed",
            "metal_cn_multiset_changed",
        )
    )
    out["max_displacement_A"] = None
    if order is not None:
        aligned = assembled[order]
        shift = relaxed.get_scaled_positions(wrap=False) - aligned.get_scaled_positions(wrap=False)
        shift -= np.round(shift)
        out["max_displacement_A"] = round(float(np.linalg.norm(shift @ relaxed.cell.array, axis=1).max()), 3)
        graph = graph_comparison(aligned, relaxed)
        listed = cif_bond_list(inputs.read_text(cif_path))
        if listed is not None:
            new_index = np.empty(len(order), dtype=int)
            new_index[order] = np.arange(len(order))
            bonds = [(int(new_index[a]), int(new_index[b])) for a, b in listed]
    out.update(graph)
    checked = check_atoms(relaxed, QCConfig(**QC_SETTINGS), bonds=bonds)
    reasons = relax_reasons(volume_change, angle_change, relaxed, bonds)
    out.update(
        qc_passed=bool(checked.passed),
        qc_reasons="; ".join(checked.reasons) or None,
        n_nonbonded_contacts=checked.n_nonbonded_contacts,
        relax_pass=not reasons,
        relax_reasons="; ".join(reasons) or None,
    )
    return out


def screen_all(inputs: ScreenInputs, names: Sequence[str]) -> dict[str, dict[str, Any] | None]:
    """The screen of every framework, from files that exist before any DFT calculation."""
    reader = csv.DictReader(io.StringIO(inputs.read_text(source.PRERELAX_LOG), newline=""))
    log = {row["name"]: row for row in reader}
    return {name: screen_framework(inputs, name, log.get(name)) for name in names}


CRITERIA: dict[str, tuple[str, Callable[[Mapping[str, Any]], bool | None]]] = {
    "relax_pass_false": (
        "`relax_pass` of mofsift is false: volume change above 20 %, or a cell angle changed by more "
        "than 10 degrees, or the relaxed structure fails the structural checks",
        lambda s: not s["relax_pass"],
    ),
    "volume_change_above_20pct": (
        "cell volume changed by more than 20 %",
        lambda s: abs(s["volume_change_pct"]) > MAX_VOLUME_CHANGE,
    ),
    "volume_change_above_10pct": (
        "cell volume changed by more than 10 %",
        lambda s: abs(s["volume_change_pct"]) > STRICT_VOLUME_CHANGE,
    ),
    "angle_change_above_10deg": (
        "a cell angle changed by more than 10 degrees",
        lambda s: s["max_angle_change_deg"] > MAX_ANGLE_CHANGE,
    ),
    "angle_change_above_5deg": (
        "a cell angle changed by more than 5 degrees",
        lambda s: s["max_angle_change_deg"] > STRICT_ANGLE_CHANGE,
    ),
    "qc_recheck_failed": (
        "the relaxed structure fails the structural checks of mofsift",
        lambda s: not s["qc_passed"],
    ),
    "not_converged": (
        "the CHGNet run is not marked converged in the archived log",
        lambda s: None if s["log_converged"] is None else not s["log_converged"],
    ),
    "bond_graph_changed": (
        "at least one bond appeared or disappeared (bonds: 1.20 x sum of covalent radii)",
        lambda s: None if s["n_bonds_added"] is None else s["n_bonds_added"] + s["n_bonds_removed"] > 0,
    ),
    "metal_coordination_changed": (
        "the coordination number of at least one metal atom changed (same bonds)",
        lambda s: None if s["n_metal_cn_changed"] is None else s["n_metal_cn_changed"] > 0,
    ),
}
"""Name -> (definition, flag). A flag is True when the criterion predicts a structural failure."""

DESCRIPTORS: dict[str, tuple[str, Callable[[Mapping[str, Any]], float | None]]] = {
    "abs_volume_change_pct": ("absolute volume change, %", lambda s: abs(s["volume_change_pct"])),
    "max_angle_change_deg": ("largest cell-angle change, degrees", lambda s: s["max_angle_change_deg"]),
    "n_bonds_changed": (
        "bonds that appeared or disappeared",
        lambda s: None if s["n_bonds_added"] is None else s["n_bonds_added"] + s["n_bonds_removed"],
    ),
    "share_of_metal_atoms_with_changed_coordination": (
        "share of the metal atoms whose coordination number changed",
        lambda s: None if not s["n_metal_atoms"] else s["n_metal_cn_changed"] / s["n_metal_atoms"],
    ),
    "max_displacement_A": ("largest displacement of an atom, angstrom", lambda s: s["max_displacement_A"]),
    "log_fmax_initial": ("largest force before the relaxation, eV/angstrom", lambda s: s["log_fmax_initial"]),
    "log_steps": ("optimiser steps", lambda s: s["log_steps"]),
}
"""Continuous quantities of the screen, oriented so that a larger value would mean more suspicious."""


# ---------------------------------------------------------------- outcome
def outcome_class(framework: Mapping[str, Any]) -> str:
    """The DFT outcome of a framework: an accepted label, or the class of its failure."""
    if framework["label"]["accepted"]:
        return NEGATIVE
    return _CLASS_OF_FAILURE[framework["failure"]["class"]]


def _dft_start(framework: Mapping[str, Any]) -> str:
    return framework["geometry"]["dft_start"]["started_from"]


def _earlier_as_assembled(framework: Mapping[str, Any]) -> bool:
    """An earlier DFT relaxation of this framework was started from the as-assembled geometry."""
    attempts = framework["geometry"]["dft_earlier_attempts"]
    return any(a["started_from"] == source.AS_ASSEMBLED for a in attempts)


def _core_h(frameworks: Sequence[Mapping[str, Any]]) -> float:
    return round(float(sum(f["cost"]["core_h"] for f in frameworks if f["cost"] is not None)), 1)


def evaluate(
    flags: Mapping[str, bool | None],
    frameworks: Sequence[Mapping[str, Any]],
    *,
    low_gap_thresholds: Sequence[float] = LOW_GAP_THRESHOLDS,
    level: float = LEVEL,
) -> dict[str, Any]:
    """Compare the flags of one criterion with the DFT outcomes.

    ``flags`` maps a framework to True (flagged), False (kept) or None (the criterion could not be
    computed). Only frameworks with a flag enter the counts; the others are listed.
    """
    by_class: dict[str, list[Mapping[str, Any]]] = {k: [] for k in CLASSES}
    for framework in frameworks:
        by_class[outcome_class(framework)].append(framework)
    seen = [f for f in frameworks if flags.get(f["id"]) is not None]
    flagged = [f for f in seen if flags[f["id"]]]

    def split(group: Sequence[Mapping[str, Any]]) -> tuple[list, list]:
        evaluated = [f for f in group if flags.get(f["id"]) is not None]
        return [f for f in evaluated if flags[f["id"]]], [f for f in evaluated if not flags[f["id"]]]

    def counts(group_pos: Sequence, group_neg: Sequence) -> dict[str, int]:
        (tp, fn), (fp, tn) = split(group_pos), split(group_neg)
        return {"tp": len(tp), "fp": len(fp), "fn": len(fn), "tn": len(tn)}

    matrix = counts(by_class[POSITIVE], by_class[NEGATIVE])
    true_positives, _ = split(by_class[POSITIVE])
    false_positives, _ = split(by_class[NEGATIVE])
    others = [f for k in CLASSES[2:] for f in split(by_class[k])[0]]
    kept_negatives = [f for f in by_class[NEGATIVE] if flags.get(f["id"]) is not None]

    by_start = {}
    for start in (source.AS_ASSEMBLED, source.PRERELAXED):
        positives = [f for f in by_class[POSITIVE] if _dft_start(f) == start]
        negatives = [f for f in by_class[NEGATIVE] if _dft_start(f) == start]
        part = counts(positives, negatives)
        by_start[start] = {
            **part,
            "recall": proportion(part["tp"], part["tp"] + part["fn"], level),
            "false_rejection_rate": proportion(part["fp"], part["fp"] + part["tn"], level),
        }

    low_gap = {}
    for threshold in low_gap_thresholds:
        low = [f for f in kept_negatives if f["label"]["gap_eV"] < threshold]
        removed = sorted(f["id"] for f in low if flags[f["id"]])
        low_gap[f"{threshold:g}"] = {
            "threshold_eV": threshold,
            "n_labels_below": len(low),
            "n_removed": len(removed),
            "removed": removed,
        }

    positives_cost = _core_h(by_class[POSITIVE])
    everything = _core_h(frameworks)
    return {
        "n_evaluated": len(seen),
        "not_evaluated": sorted(f["id"] for f in frameworks if flags.get(f["id"]) is None),
        "n_flagged": len(flagged),
        "confusion": matrix,
        **binary_metrics(matrix["tp"], matrix["fp"], matrix["fn"], matrix["tn"], level),
        "retention": proportion(len(seen) - len(flagged), len(seen), level),
        "other_classes": {
            k: {"n_flagged": len(split(by_class[k])[0]), "n_evaluated": sum(map(len, split(by_class[k])))}
            for k in CLASSES[2:]
        },
        "flagged": {k: sorted(f["id"] for f in split(by_class[k])[0]) for k in CLASSES},
        "by_dft_start": by_start,
        "cost": {
            "unit": "core-hours",
            "avoided_on_structural_failures": _core_h(true_positives),
            "all_structural_failures": positives_cost,
            "share_of_structural_failure_cost_avoided": (
                tidy(_core_h(true_positives) / positives_cost) if positives_cost else None
            ),
            "of_flagged_accepted_frameworks": _core_h(false_positives),
            "of_flagged_other_classes": _core_h(others),
            "all_frameworks": everything,
            "share_of_all_cost_avoided_on_structural_failures": (
                tidy(_core_h(true_positives) / everything) if everything else None
            ),
        },
        "low_gap_removed": low_gap,
    }


def descriptor_summary(
    values: Mapping[str, float | None], frameworks: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """How a continuous quantity of the screen is distributed over the two outcome classes."""
    groups = {
        k: [values[f["id"]] for f in frameworks if outcome_class(f) == k and values.get(f["id"]) is not None]
        for k in (POSITIVE, NEGATIVE)
    }
    pos, neg = groups[POSITIVE], groups[NEGATIVE]

    def spread(found: Sequence[float]) -> dict[str, Any]:
        if not found:
            return {"n": 0, "min": None, "median": None, "max": None}
        return {
            "n": len(found),
            "min": tidy(min(found), 3),
            "median": tidy(statistics.median(found), 3),
            "max": tidy(max(found), 3),
        }

    return {
        "roc_auc": tidy(roc_auc(pos, neg), 3),
        POSITIVE: spread(pos),
        NEGATIVE: spread(neg),
        "largest_negative_exceeds_every_positive": bool(pos and neg and max(neg) > max(pos)),
    }


SENSITIVITY_VARIANTS: dict[str, Callable[[Mapping[str, Any]], bool]] = {
    "bond_graph_changed": lambda g: g["n_bonds_added"] + g["n_bonds_removed"] > 0,
    "metal_coordination_changed": lambda g: g["n_metal_cn_changed"] > 0,
    "metal_ligand_coordination_changed": lambda g: g["n_metal_ligand_cn_changed"] > 0,
}
"""The bond criteria whose dependence on the bond factor is reported. The third counts only the
non-metal neighbours of a metal atom, so that a metal-metal contact is not a coordination change."""


def bond_factor_sensitivity(
    inputs: ScreenInputs, frameworks: Sequence[Mapping[str, Any]], names: Sequence[str]
) -> list[dict[str, Any]]:
    """Confusion counts of the bond criteria for several factors that define a bond."""
    pairs = {}
    for name in names:
        assembled = source.read_structure(inputs, f"data/catalogue/cifs/{name}.cif")
        relaxed = source.read_structure(inputs, f"data/prerelaxed/{name}.vasp")
        order = source.species_order(assembled.get_chemical_symbols(), relaxed.get_chemical_symbols())
        pairs[name] = None if order is None else (assembled[order], relaxed)
    rows = []
    for factor in BOND_FACTORS:
        compared = {n: None if pair is None else graph_comparison(*pair, factor) for n, pair in pairs.items()}
        for key, flag in SENSITIVITY_VARIANTS.items():
            flags = {n: (None if g is None else flag(g)) for n, g in compared.items()}
            found = evaluate(flags, frameworks)
            rows.append(
                {
                    "bond_factor": factor,
                    "criterion": key,
                    **found["confusion"],
                    "other_classes_flagged": sum(v["n_flagged"] for v in found["other_classes"].values()),
                }
            )
    return rows


def prerelaxation_settings(tree: source.SourceTree) -> dict[str, Any]:
    """Settings of the archived pre-relaxation, read from the script of the source; null if not found."""
    out: dict[str, Any] = {"script": PRERELAX_SCRIPT, "script_sha256": None}
    out.update(dict.fromkeys(("optimizer", "fmax_eV_per_A", "max_steps", "relax_cell", "chgnet_version")))
    if tree.exists(PRERELAX_SCRIPT):
        text = tree.read_text(PRERELAX_SCRIPT)
        out["script_sha256"] = tree.sha256(PRERELAX_SCRIPT)

        def first(pattern: str) -> str | None:
            found = re.search(pattern, text)
            return found.group(1) if found else None

        fmax, steps = first(r'"--fmax",[^)]*default=([0-9.]+)'), first(r'"--steps",[^)]*default=(\d+)')
        cell = first(r"relax_cell=(True|False)")
        out.update(
            optimizer=first(r'optimizer_class="(\w+)"'),
            fmax_eV_per_A=float(fmax) if fmax else None,
            max_steps=int(steps) if steps else None,
            relax_cell=None if cell is None else cell == "True",
        )
    if tree.exists(PRERELAX_REQUIREMENTS):
        found = re.search(r"^chgnet==([\w.]+)", tree.read_text(PRERELAX_REQUIREMENTS), re.M)
        out["chgnet_version"] = found.group(1) if found else None
    return out


def analyse(
    tree: source.SourceTree,
    expected: Mapping[str, Any] | None = None,
    *,
    low_gap_thresholds: Sequence[float] = LOW_GAP_THRESHOLDS,
    level: float = LEVEL,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run both stages on one state of the source: (result, one row per framework)."""
    benchmark = source.build(tree, expected)
    frameworks = benchmark.frameworks
    names = [f["id"] for f in frameworks]
    screens = screen_all(ScreenInputs(tree), names)  # stage 1: nothing of DFT can be read here
    changes = {row["id"]: row for row in benchmark.geometry["frameworks"]}
    screened = [f for f in frameworks if screens[f["id"]] is not None]

    criteria = {}
    for key, (definition, flag) in CRITERIA.items():
        flags = {n: (None if screens[n] is None else flag(screens[n])) for n in names}
        found = evaluate(flags, frameworks, low_gap_thresholds=low_gap_thresholds, level=level)
        criteria[key] = {"definition": definition, **found}

    descriptors = {}
    for key, (definition, value) in DESCRIPTORS.items():
        values = {n: (None if screens[n] is None else value(screens[n])) for n in names}
        descriptors[key] = {"definition": definition, **descriptor_summary(values, frameworks)}

    sensitivity = bond_factor_sensitivity(ScreenInputs(tree), frameworks, [f["id"] for f in screened])

    positives = []
    for framework in frameworks:
        if outcome_class(framework) != POSITIVE:
            continue
        screen, change = screens[framework["id"]], changes[framework["id"]]
        positives.append(
            {
                "id": framework["id"],
                "node_block": framework["node_block"],
                "dft_started_from": framework["geometry"]["dft_start"]["started_from"],
                "core_h": framework["cost"]["core_h"] if framework["cost"] else None,
                "dft_final_vs_as_assembled": change["dft_final_vs_as_assembled"],
                "chgnet": None
                if screen is None
                else {
                    key: screen[key]
                    for key in (
                        "volume_change_pct",
                        "max_angle_change_deg",
                        "relax_pass",
                        "n_bonds_added",
                        "n_bonds_removed",
                        "n_metal_cn_changed",
                        "n_metal_atoms",
                    )
                },
            }
        )

    classes = Counter(outcome_class(f) for f in frameworks)
    start_table = {
        start: {k: sum(outcome_class(f) == k and _dft_start(f) == start for f in frameworks) for k in CLASSES}
        for start in (source.AS_ASSEMBLED, source.PRERELAXED)
    }
    found_screens = [screens[f["id"]] for f in screened]
    aligned = [s for s in found_screens if s["n_bonds_added"] is not None]
    result = {
        "schema_version": SCHEMA_VERSION,
        "analysis": "Archived CHGNet pre-relaxation of MOF45 against DFT structural failure",
        "generated_by": "benchmarks/mof45/chgnet_validation.py",
        "source": benchmark.manifest["source"],
        "settings": {
            "prerelaxation": prerelaxation_settings(tree),
            "max_volume_change_pct": MAX_VOLUME_CHANGE,
            "max_angle_change_deg": MAX_ANGLE_CHANGE,
            "strict_volume_change_pct": STRICT_VOLUME_CHANGE,
            "strict_angle_change_deg": STRICT_ANGLE_CHANGE,
            "structural_checks": QC_SETTINGS,
            "confidence_level": level,
            "interval": "Clopper-Pearson; balanced accuracy: Bonferroni combination of two such intervals",
            "low_gap_thresholds_eV": list(low_gap_thresholds),
            "screen_inputs": list(SCREEN_PREFIXES),
        },
        "population": {
            "primary_frameworks": len(frameworks),
            "with_chgnet_archive": len(screened),
            "without_chgnet_archive": [
                {"id": f["id"], "class": outcome_class(f)} for f in frameworks if screens[f["id"]] is None
            ],
            "classes": {k: classes.get(k, 0) for k in CLASSES},
            "classes_with_chgnet_archive": {k: sum(outcome_class(f) == k for f in screened) for k in CLASSES},
            "classes_by_dft_start": start_table,
            "earlier_dft_attempt_as_assembled": {
                k: sum(outcome_class(f) == k and _earlier_as_assembled(f) for f in frameworks)
                for k in CLASSES
            },
            "nonbonded_contact_check_run": sum(s["n_nonbonded_contacts"] is not None for s in found_screens),
            "atom_correspondence": {
                "n_compared": len(aligned),
                "largest_displacement_A": max((s["max_displacement_A"] for s in aligned), default=None),
                "bond_graph_flag_equals_environment_test": sum(
                    (s["n_bonds_added"] + s["n_bonds_removed"] > 0) == s["environments_changed"]
                    for s in aligned
                ),
                "metal_flag_equals_multiset_test": sum(
                    (s["n_metal_cn_changed"] > 0) == s["metal_cn_multiset_changed"] for s in aligned
                ),
            },
        },
        "cost": {
            "unit": "core-hours",
            "all_frameworks": _core_h(frameworks),
            "by_class": {k: _core_h([f for f in frameworks if outcome_class(f) == k]) for k in CLASSES},
            "chgnet_seconds_logged": tidy(sum(s["log_seconds"] or 0.0 for s in found_screens), 1),
        },
        "structural_failures": positives,
        "criteria": criteria,
        "descriptors": descriptors,
        "bond_factor_sensitivity": sensitivity,
    }
    table = []
    for framework in frameworks:
        screen = screens[framework["id"]]
        row: dict[str, Any] = {
            "id": framework["id"],
            "dft_outcome": outcome_class(framework),
            "dft_started_from": framework["geometry"]["dft_start"]["started_from"],
        }
        if screen is not None:
            row.update({k: v for k, v in screen.items() if k != "id"})
            row.update({key: flag(screen) for key, (_, flag) in CRITERIA.items()})
        table.append(row)
    return result, table


# ----------------------------------------------------------------- report
def _ratio(record: Mapping[str, Any]) -> str:
    """``k/n = value (low to high)``; a proportion without trials is not defined."""
    if not record["n"]:
        return "not defined"
    interval = f"{record['ci_low']:.2f} to {record['ci_high']:.2f}"
    return f"{record['k']}/{record['n']} = {record['value']:.2f} ({interval})"


def _hours(value: float | None) -> str:
    return "not recorded" if value is None else f"{value:,.1f}"


def _value(value: float | None, spec: str = ".2f") -> str:
    return "not defined" if value is None else format(value, spec)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


_CLASS_TITLES = {
    POSITIVE: "DFT structural failure (positive)",
    NEGATIVE: "Accepted DFT label (negative)",
    "electronic_failure": "Electronic failure (separate)",
    "walltime_or_budget": "Wall-time exclusion (separate)",
    "other": "Other (separate)",
}


def markdown_tables(result: Mapping[str, Any]) -> dict[str, str]:
    """The tables of ``docs/relaxation-validation.md``, rendered from a result.

    The page holds these tables verbatim and a test renders them again from the committed result,
    so a number of the page cannot drift from the file.
    """
    population, criteria = result["population"], result["criteria"]
    by_start = population["classes_by_dft_start"]
    assembled, chgnet = source.AS_ASSEMBLED, source.PRERELAXED
    tables = {}

    rows = [
        [
            _CLASS_TITLES[key],
            str(population["classes"][key]),
            str(population["classes_with_chgnet_archive"][key]),
            str(by_start[assembled][key]),
            str(by_start[chgnet][key]),
        ]
        for key in CLASSES
        if population["classes"][key] or key != "other"
    ]
    rows.append(
        [
            "**All**",
            f"**{population['primary_frameworks']}**",
            f"**{population['with_chgnet_archive']}**",
            f"**{sum(by_start[assembled].values())}**",
            f"**{sum(by_start[chgnet].values())}**",
        ]
    )
    header = ["DFT outcome", "Frameworks", "With a CHGNet archive", "DFT started as assembled"]
    tables["population"] = _table([*header, "DFT started from CHGNet"], rows)

    rows = []
    for key, found in criteria.items():
        c, balanced = found["confusion"], found["balanced_accuracy"]
        interval = f" ({_value(balanced['ci_low'])} to {_value(balanced['ci_high'])})"
        rows.append(
            [
                f"`{key}`",
                f"{found['n_flagged']}/{found['n_evaluated']}",
                *(str(c[k]) for k in ("tp", "fp", "fn", "tn")),
                _ratio(found["recall"]),
                _ratio(found["false_rejection_rate"]),
                _ratio(found["precision"]),
                _value(balanced["value"]) + (interval if balanced["value"] is not None else ""),
                _ratio(found["retention"]),
            ]
        )
    header = ["Criterion", "Flagged", "TP", "FP", "FN", "TN", "Recall", "False-rejection rate"]
    tables["criteria"] = _table([*header, "Precision", "Balanced accuracy", "Retention"], rows)

    thresholds = [f"{t:g}" for t in result["settings"]["low_gap_thresholds_eV"]]
    rows = []
    for key, found in criteria.items():
        other, cost = found["other_classes"], found["cost"]
        avoided, total = cost["avoided_on_structural_failures"], cost["all_structural_failures"]
        rows.append(
            [
                f"`{key}`",
                *(f"{other[k]['n_flagged']}/{other[k]['n_evaluated']}" for k in CLASSES[2:4]),
                f"{_hours(avoided)} of {_hours(total)}",
                _hours(cost["of_flagged_accepted_frameworks"]),
                *(
                    f"{found['low_gap_removed'][t]['n_removed']}/{found['low_gap_removed'][t]['n_labels_below']}"
                    for t in thresholds
                ),
            ]
        )
    header = ["Criterion", "Electronic failures flagged", "Wall-time exclusions flagged"]
    header += ["Core-hours avoided on structural failures", "Core-hours of flagged accepted frameworks"]
    tables["consequences"] = _table([*header, *(f"Labels below {t} eV removed" for t in thresholds)], rows)

    rows = []
    for row in result["structural_failures"]:
        dft, screen = row["dft_final_vs_as_assembled"], row["chgnet"]
        none = "not in the repository"
        screened = (
            [none] * 4
            if screen is None
            else [
                f"{screen['volume_change_pct']:+.2f} %, {screen['max_angle_change_deg']:.2f} deg",
                "true" if screen["relax_pass"] else "false",
                f"{screen['n_bonds_added']} / {screen['n_bonds_removed']}",
                f"{screen['n_metal_cn_changed']} of {screen['n_metal_atoms']}",
            ]
        )
        rows.append(
            [
                f"`{row['id']}`",
                "as assembled" if row["dft_started_from"] == assembled else "CHGNet",
                none
                if dft is None
                else f"{dft['volume_change_pct']:+.1f} %, {dft['max_angle_change_deg']:.1f} deg",
                *screened,
                _hours(row["core_h"]),
            ]
        )
    header = ["Framework", "DFT started from", "DFT: volume, angle", "CHGNet: volume, angle", "`relax_pass`"]
    header += ["Bonds added / removed", "Metal atoms with changed coordination", "Core-hours"]
    tables["structural_failures"] = _table(header, rows)

    rows = []
    for key, found in criteria.items():
        a, p = found["by_dft_start"][assembled], found["by_dft_start"][chgnet]
        cells = [" / ".join(str(part[k]) for k in ("tp", "fp", "fn", "tn")) for part in (a, p)]
        rows.append([f"`{key}`", *cells, _ratio(a["recall"]), _ratio(p["recall"])])
    header = [
        "Criterion",
        "Started as assembled: TP / FP / FN / TN",
        "Started from CHGNet: TP / FP / FN / TN",
    ]
    tables["by_dft_start"] = _table(
        [*header, "Recall, started as assembled", "Recall, started from CHGNet"], rows
    )

    rows = []
    for found in result["descriptors"].values():
        cells = [
            ", ".join(_value(part[k], "g") for k in ("min", "median", "max")) + f" (n = {part['n']})"
            for part in (found[POSITIVE], found[NEGATIVE])
        ]
        rows.append([found["definition"], _value(found["roc_auc"]), *cells])
    header = ["Quantity of the CHGNet result", "ROC-AUC", "Structural failures: min, median, max"]
    tables["descriptors"] = _table([*header, "Accepted: min, median, max"], rows)

    rows = []
    sensitivity = result["bond_factor_sensitivity"]
    for factor in sorted({row["bond_factor"] for row in sensitivity}):
        cells = []
        for name in SENSITIVITY_VARIANTS:
            (row,) = [r for r in sensitivity if r["bond_factor"] == factor and r["criterion"] == name]
            cells += [f"{row['tp']}/{row['tp'] + row['fn']}", f"{row['fp']}/{row['fp'] + row['tn']}"]
        rows.append([f"{factor:.2f}", *cells])
    header = ["Bond factor", "Bond graph: failures flagged", "Bond graph: accepted flagged"]
    header += ["Metal coordination: failures flagged", "Metal coordination: accepted flagged"]
    header += ["Metal-ligand coordination: failures flagged", "Metal-ligand coordination: accepted flagged"]
    tables["bond_factor_sensitivity"] = _table(header, rows)
    tables["summary"] = summary(result)
    return tables


def summary(result: Mapping[str, Any]) -> str:
    """The findings in sentences, every number taken from the result (the page quotes them verbatim)."""
    criteria, population, cost = result["criteria"], result["population"], result["cost"]
    rule, metal, graph = (
        criteria["relax_pass_false"],
        criteria["metal_coordination_changed"],
        criteria["bond_graph_changed"],
    )
    volume = result["descriptors"]["abs_volume_change_pct"]
    n_pos, n_neg = rule["n_positive"], rule["n_negative"]
    silent = [k for k, c in criteria.items() if c["n_flagged"] == 0]
    rows = [r for r in result["bond_factor_sensitivity"] if r["criterion"] == "metal_coordination_changed"]
    factors = [r["bond_factor"] for r in rows]
    from_chgnet = source.PRERELAXED
    started = rule["by_dft_start"][from_chgnet]
    failure_cost, all_cost = cost["by_class"][POSITIVE], cost["all_frameworks"]
    low = [metal["low_gap_removed"][f"{t:g}"] for t in result["settings"]["low_gap_thresholds_eV"]]
    low_text = " and ".join(f"{part['n_removed']} below {part['threshold_eV']:g} eV" for part in low)
    lines = [
        f"- `relax_pass`, the rule mofsift applies, is false for {rule['n_flagged']} of the "
        f"{rule['n_evaluated']} archived CHGNet results. It flagged {rule['confusion']['tp']} of the {n_pos} "
        f"DFT structural failures: recall {_ratio(rule['recall'])}.",
        f"- Criteria that flagged no framework at all: {', '.join(f'`{k}`' for k in silent) or 'none'}.",
        "- The CHGNet volume change of the structural failures is at most "
        f"{_value(volume[POSITIVE]['max'], 'g')} % in absolute value; that of the accepted frameworks "
        f"reaches {_value(volume[NEGATIVE]['max'], 'g')} %. ROC-AUC of the absolute volume change: "
        f"{_value(volume['roc_auc'])} (0.5 is no separation; below 0.5 the failures changed less).",
        f"- `metal_coordination_changed` flagged {metal['confusion']['tp']} of the {n_pos} structural "
        f"failures (recall {_ratio(metal['recall'])}) and {metal['confusion']['fp']} of the {n_neg} "
        f"accepted frameworks (false-rejection rate {_ratio(metal['false_rejection_rate'])}). "
        f"`bond_graph_changed` flagged {graph['confusion']['tp']} and {graph['confusion']['fp']}.",
        f"- With bond factors from {min(factors):.2f} to {max(factors):.2f}, `metal_coordination_changed` "
        f"flagged {min(r['tp'] for r in rows)} to {max(r['tp'] for r in rows)} of the {n_pos} failures and "
        f"{min(r['fp'] for r in rows)} to {max(r['fp'] for r in rows)} of the {n_neg} accepted frameworks.",
        f"- Of the {started['tp'] + started['fn']} structural failures whose DFT relaxation started from the "
        f"CHGNet structure, `relax_pass_false` flagged {started['tp']} and `metal_coordination_changed` "
        f"{metal['by_dft_start'][from_chgnet]['tp']}.",
        f"- The {n_pos} structural failures used {_hours(failure_cost)} of {_hours(all_cost)} core-hours "
        f"({100 * failure_cost / all_cost:.1f} %). `relax_pass_false` would have avoided "
        f"{_hours(rule['cost']['avoided_on_structural_failures'])} core-hours of them; "
        f"`metal_coordination_changed` {_hours(metal['cost']['avoided_on_structural_failures'])}, while "
        f"removing {metal['confusion']['fp']} accepted labels that cost "
        f"{_hours(metal['cost']['of_flagged_accepted_frameworks'])} core-hours, {low_text}.",
        f"- The archived CHGNet runs of the {population['with_chgnet_archive']} frameworks took "
        f"{cost['chgnet_seconds_logged']:,.0f} s in total according to the log.",
    ]
    return "\n".join(lines)


def to_csv(table: Sequence[Mapping[str, Any]]) -> str:
    columns = list(dict.fromkeys(key for row in table for key in row))
    return source.to_csv([{c: row.get(c) for c in columns} for row in table], columns)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Archived CHGNet pre-relaxation of MOF45 against DFT structural failure."
    )
    parser.add_argument("--source", required=True, help="local checkout of the reference repository")
    parser.add_argument(
        "--commit", default=source.DEFAULT_COMMIT, help="commit, tag or branch to read (default: tag v1.1)"
    )
    parser.add_argument(
        "--worktree", action="store_true", help="read the checked-out files instead of the git objects"
    )
    parser.add_argument("--out", help="folder for the result (JSON) and the per-framework table (CSV)")
    parser.add_argument(
        "--low-gap",
        type=float,
        nargs="+",
        default=list(LOW_GAP_THRESHOLDS),
        metavar="EV",
        help="thresholds on the accepted gap for the low-gap accounting (default: 0.5 1.0)",
    )
    parser.add_argument(
        "--markdown", action="store_true", help="print every table of docs/relaxation-validation.md"
    )
    args = parser.parse_args(argv)
    try:
        tree = source.open_source(args.source, args.commit, worktree=args.worktree)
        result, table = analyse(tree, low_gap_thresholds=args.low_gap)
    except source.BenchmarkError as err:
        print(f"chgnet_validation: {err}", file=sys.stderr)
        return 1
    print(f"commit read: {result['source']['commit']} ({result['source']['read_from']})")
    tables = markdown_tables(result)
    if args.markdown:
        for name, text in tables.items():
            print(f"\n<!-- table:{name} -->\n{text}")
    else:
        print(tables["criteria"])
    if args.out:
        folder = Path(args.out)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / RESULT_NAME).write_text(source.to_json(result), encoding="utf-8", newline="\n")
        (folder / CRITERIA_TABLE_NAME).write_text(to_csv(table), encoding="utf-8", newline="\n")
        print(f"wrote {folder / RESULT_NAME}\nwrote {folder / CRITERIA_TABLE_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
