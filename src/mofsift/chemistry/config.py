"""The ``qc.chemistry`` section of the config.

This module must not import :mod:`mofsift.config` (which imports it) nor anything slow: it is
read on every run, whether the checks are enabled or not.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mofsift.chem import is_metal

CheckName = Literal[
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
]
Level = Literal["fail", "warning"]

DEFAULT_MAX_CSM = 10.0
"""pymatgen ChemEnv, ``SimplestChemenvStrategy.DEFAULT_CONTINUOUS_SYMMETRY_MEASURE_CUTOFF``."""
DEFAULT_NEAR_CONTACT_FACTOR = 1.4
"""pymatgen ChemEnv, ``SimplestChemenvStrategy.DEFAULT_DISTANCE_CUTOFF`` (see docs/chemistry.md)."""
DEFAULT_SHORT_BOND_RATIO = 0.8
"""The default of ``qc.nonbonded_factor``."""


def _element_symbols() -> frozenset[str]:
    from ase.data import chemical_symbols

    return frozenset(chemical_symbols[1:])


def _check_elements(values: dict[str, int], want_metal: bool, key: str, other: str) -> dict[str, int]:
    if not values:
        return values
    known = _element_symbols()
    for symbol in values:
        if symbol not in known:
            raise ValueError(f"{symbol!r} is not an element symbol")
        if is_metal(symbol) != want_metal:
            kind = "metal" if want_metal else "non-metal"
            raise ValueError(f"{symbol} is not a {kind}: {key} is for {kind}s, {other} for the others")
    return dict(sorted(values.items()))


class ChemistryConfig(BaseModel):
    """Optional chemical-consistency checks of the qc stage (charges, oxidation states,
    coordination, carboxylate groups, metal-ligand distances). Off by default. The checks are
    heuristics on the bond graph; they grade a structure and by default do not change qc_pass."""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    enabled: bool = Field(
        False,
        description="Run the chemistry checks and write the chem_ columns. false = nothing is "
        "computed and no column is added.",
    )
    oxidation_states: dict[str, int] = Field(
        default_factory=dict,
        description="Oxidation state of every atom of a metal element, e.g. {Cu: 2, Zn: 2}. A value "
        "given here is used instead of any estimate and is reported as user-specified.",
    )
    formal_charges: dict[str, int] = Field(
        default_factory=dict,
        description="Formal charge of an atom of a non-metal element that is bonded to no other "
        "non-metal atom (a monatomic ligand or ion), e.g. {O: -1} when the oxygen atoms of a node "
        "stand for hydroxide groups whose hydrogen is not in the structure. Replaces the built-in "
        "values (O -2, S -2, Se -2, N -3, F, Cl, Br, I and H -1) and is reported as user-specified.",
    )
    max_csm: float = Field(
        DEFAULT_MAX_CSM,
        gt=0,
        le=100,
        description="Largest continuous symmetry measure (0 to 100, from pymatgen ChemEnv) between "
        "the environment of a metal and the closest reference polyhedron; above it the geometry is "
        "reported as a warning. The default is the cutoff ChemEnv itself uses.",
    )
    short_bond_ratio: float = Field(
        DEFAULT_SHORT_BOND_RATIO,
        gt=0,
        lt=1,
        description="A metal-ligand bond shorter than this fraction of the sum of the two covalent "
        "radii is reported as a warning. The default is that of qc.nonbonded_factor.",
    )
    near_contact_factor: float = Field(
        DEFAULT_NEAR_CONTACT_FACTOR,
        gt=1,
        le=2,
        description="Metal-ligand contacts between qc.bond_factor and this multiple of the sum of "
        "the covalent radii are not bonds but are counted and reported as a warning, because the "
        "coordination numbers depend on them. A value at or below qc.bond_factor turns this off.",
    )
    affects_qc_pass: dict[CheckName, Level] = Field(
        default_factory=dict,
        description="Checks that count for qc_pass, with the level from which they count, e.g. "
        "{charge_balance: fail, carboxylates: warning}. 'fail' = qc_pass is false when the check "
        "is fail; 'warning' = also when it is warning. The reason is added to qc_reasons. Empty "
        "(the default) = the chemistry checks never change qc_pass. indeterminate and "
        "not_applicable never count.",
    )

    @field_validator("oxidation_states")
    @classmethod
    def _metals(cls, v: dict[str, int]) -> dict[str, int]:
        return _check_elements(v, True, "oxidation_states", "formal_charges")

    @field_validator("formal_charges")
    @classmethod
    def _non_metals(cls, v: dict[str, int]) -> dict[str, int]:
        return _check_elements(v, False, "formal_charges", "oxidation_states")

    @field_validator("affects_qc_pass")
    @classmethod
    def _sorted(cls, v: dict[str, str]) -> dict[str, str]:
        return dict(sorted(v.items()))
