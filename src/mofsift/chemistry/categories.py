"""The five outcomes of a chemistry check and the rule that combines them.

Every check answers with one category and one short reason:

``pass``            the evidence was sufficient and nothing unusual was found;
``warning``         the evidence was sufficient and something is unusual by a stated criterion,
                    or a problem was found that rests on an estimate;
``fail``            the structure contradicts something that is declared or certain: an oxidation
                    state or a charge given in the config, the building blocks named in the
                    table, or elementary valence. A finding that rests on an estimate is never a
                    ``fail``;
``indeterminate``   the check applies, but the information to decide is missing (no parameters,
                    a group that is not recognised, a number the table does not carry);
``not_applicable``  the check has no object in this structure (no metal, no carboxylate, no
                    building-block information).

``indeterminate`` and ``not_applicable`` never count against a structure.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

PASS = "pass"
WARNING = "warning"
FAIL = "fail"
INDETERMINATE = "indeterminate"
NOT_APPLICABLE = "not_applicable"

CATEGORIES = (PASS, WARNING, FAIL, INDETERMINATE, NOT_APPLICABLE)
"""The closed set of values of a category column."""

SEVERITY_ORDER = (FAIL, WARNING, INDETERMINATE, PASS, NOT_APPLICABLE)
"""From the most to the least severe; the overall category is the first one that occurs."""

CHECKS = (
    "charge_balance",
    "oxidation_states",
    "coordination_number",
    "coordination_geometry",
    "node_linker",
    "functional_groups",
    "carboxylates",
    "carboxylate_count",
    "protonation",
    "metal_ligand_distances",
    "composition",
)
"""Names of the checks, in the order of their columns."""


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one check: a category and the reason for it."""

    category: str
    reason: str

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"unknown category {self.category!r}")
        if not self.reason.strip():
            raise ValueError("a check result needs a reason")
        if ";" in self.reason:  # ';' separates the entries of qc_reasons and of the summaries
            raise ValueError("a reason must not contain ';'")


def worst(categories: Iterable[str]) -> str:
    """The most severe of ``categories`` (``not_applicable`` when there is none)."""
    found = set(categories)
    for category in SEVERITY_ORDER:
        if category in found:
            return category
    return NOT_APPLICABLE


def combine(results: Mapping[str, CheckResult]) -> CheckResult:
    """The overall result: the most severe category of the checks, with the checks that have it.

    ``pass`` therefore means that every check that applies passed, and ``indeterminate`` that
    no check found a problem but at least one could not decide.
    """
    overall = worst(r.category for r in results.values())
    parts = []
    for category in (FAIL, WARNING, INDETERMINATE):
        names = [name for name, r in results.items() if r.category == category]
        if names:
            parts.append(f"{category}: {', '.join(names)}")
    if overall == PASS:
        n_pass = sum(r.category == PASS for r in results.values())
        reason = f"{n_pass} check(s) passed, the others do not apply"
        if n_pass == len(results):
            reason = "every check passed"
    elif overall == NOT_APPLICABLE:
        reason = "no check applies to this structure"
    else:
        reason = ", ".join(parts) if len(parts) == 1 else " / ".join(parts)
    return CheckResult(overall, reason)
