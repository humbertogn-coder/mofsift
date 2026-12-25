"""The columns the chemistry checks write: name, pandas dtype, unit and description.

:mod:`mofsift.columns` copies the entries into the column dictionary. This module must not
import it (it is imported from there).
"""

from __future__ import annotations

from mofsift.chemistry.categories import CHECKS
from mofsift.io.tables import register_columns

GROUP = "qc.chemistry"
STATUS_COLUMN = "qc_chemistry_status"
REASON_COLUMN = "qc_chemistry_skip_reason"

_CATEGORY = "pass, warning, fail, indeterminate or not_applicable"
_ESTIMATE = "An estimate from a heuristic, not established chemistry"

_CHECK_TEXT = {
    "charge_balance": "Whether the cell can be neutral: the oxidation states of the metals against the "
    "formal charges of the recognised ligand groups. fail only with user-specified oxidation states",
    "oxidation_states": "Whether the oxidation states in chem_metal_oxidation_states are plausible: "
    "frequent for the element in the ICSD, and compatible with the bond-valence sums",
    "coordination_number": "Whether the coordination number of every metal atom lies in the range for "
    "which Shannon tabulates an ionic radius. fail for a metal atom without any donor atom",
    "coordination_geometry": "Whether the donor atoms of every metal atom resemble a reference "
    "polyhedron of pymatgen ChemEnv (continuous symmetry measure up to qc.chemistry.max_csm)",
    "node_linker": "Whether the metals are bound through atoms that can act as donors, by the kind of "
    "group each donor atom belongs to. fail for a bond to an atom whose valence is already full",
    "functional_groups": "Whether the atoms of the organic part have the neighbours that linker_smiles "
    "implies. not_applicable without linker_smiles",
    "carboxylates": "Whether every carboxylate group is bonded to a metal. warning for groups that are "
    "dangling or over-bound",
    "carboxylate_count": "Whether the number of carboxylate groups is the one linker_smiles and the "
    "formula imply. fail when groups are missing or duplicated, not_applicable without linker_smiles",
    "protonation": "Whether the hydrogen atoms sit where they are expected: no carboxylic acid group, "
    "hydride, ammonium, hydronium or free hydroxide",
    "metal_ligand_distances": "Whether the metal-ligand distances are usual relative to the sum of the "
    "covalent radii: none below qc.chemistry.short_bond_ratio, no contact just outside the bond cutoff",
    "composition": "Whether the formula equals the sum of the building blocks, from qc_composition_ok. "
    "not_applicable when the building blocks are not known",
}

_INT, _FLOAT, _TEXT = "Int64", "Float64", "string"

COLUMN_SPECS: dict[str, tuple[str, str | None, str]] = {
    "chem_overall": (
        _TEXT,
        None,
        f"The most severe category of the chemistry checks, in the order fail, warning, indeterminate, "
        f"pass, not_applicable: {_CATEGORY}. A plausibility grade, not a statement about synthesis.",
    ),
    "chem_overall_reason": (_TEXT, None, "The checks that give chem_overall its category."),
}
for _check in CHECKS:
    COLUMN_SPECS[f"chem_{_check}"] = (_TEXT, None, f"{_CHECK_TEXT[_check]}: {_CATEGORY}.")
    COLUMN_SPECS[f"chem_{_check}_reason"] = (_TEXT, None, f"Why chem_{_check} has its category.")
COLUMN_SPECS |= {
    "chem_metal_oxidation_states": (
        _TEXT,
        None,
        "Oxidation state the checks use for each metal element, as Cu:2;Zn:2. Given by the user or "
        f"estimated; chem_oxidation_state_source says which. {_ESTIMATE} unless the source is user.",
    ),
    "chem_oxidation_state_source": (
        _TEXT,
        None,
        "Where each oxidation state comes from, as Cu:user;Zn:charge_counting. user = given in the "
        "config; charge_counting = the state that makes the cell neutral (an estimate); bond_valence = "
        "most probable state from pymatgen's bond-valence analysis (an estimate).",
    ),
    "chem_bond_valence_sums": (
        _TEXT,
        "valence unit",
        "Mean and range of pymatgen's bond-valence sum of the atoms of each metal element, as "
        "Zn:1.56(1.55-1.57). Compare it with pymatgen's ICSD mean for the species, not with the "
        "oxidation state itself.",
    ),
    "chem_bond_valence_states": (
        _TEXT,
        None,
        "Most probable oxidation state of each metal element from the bond-valence sums, with its "
        f"mean probability, as Zn:2(0.98). {_ESTIMATE}. The probability is relative to the states for "
        "which pymatgen has ICSD statistics, so it is 1 for an element with a single such state.",
    ),
    "chem_ligand_charge": (
        _INT,
        "e",
        "Sum of the formal charges of the recognised ligand groups in the cell. Empty when a group is "
        "not recognised.",
    ),
    "chem_net_charge": (
        _INT,
        "e",
        "Metal oxidation states plus chem_ligand_charge for the cell. Empty when either is unknown. "
        "It is zero by construction for states found by charge counting.",
    ),
    "chem_coordination_numbers": (
        _TEXT,
        None,
        "Coordination numbers per metal element with the number of atoms, as Zn:4x3,6x1. Donor atoms "
        "are bonded non-metal atoms (covalent radii times qc.bond_factor); metal-metal contacts do "
        "not count.",
    ),
    "chem_cn_min": (_INT, None, "Smallest coordination number of a metal atom."),
    "chem_cn_max": (_INT, None, "Largest coordination number of a metal atom."),
    "chem_coordination_geometries": (
        _TEXT,
        None,
        "Closest ChemEnv reference polyhedron per metal element with the number of atoms, as "
        "Cu:Square plane x12.",
    ),
    "chem_csm_max": (
        _FLOAT,
        None,
        "Largest continuous symmetry measure (0 to 100) between a metal environment and its closest "
        "reference polyhedron.",
    ),
    "chem_donor_groups": (
        _TEXT,
        None,
        "Kinds of the donor atoms of the metals with the number of metal-donor bonds, as "
        "carboxylate O x12;oxo x4.",
    ),
    "chem_n_carboxylates": (
        _INT,
        None,
        "Carboxylate groups in the cell: carbon atoms with two oxygen neighbours and one carbon neighbour.",
    ),
    "chem_n_carboxylates_bound": (_INT, None, "Carboxylate groups bonded to at least one metal atom."),
    "chem_n_carboxylates_protonated": (_INT, None, "Carboxylate groups that carry a hydrogen (free acid)."),
    "chem_n_carboxylates_dangling": (
        _INT,
        None,
        "Carboxylate groups that are neither bonded to a metal nor protonated.",
    ),
    "chem_n_carboxylates_overbound": (
        _INT,
        None,
        "Carboxylate groups with an oxygen bonded to more than two metals, to a metal and a hydrogen, "
        "or to a second non-metal atom, or with both oxygens protonated.",
    ),
    "chem_n_carboxylates_expected": (
        _INT,
        None,
        "Carboxylate groups implied by linker_smiles and the formula. Empty when the table does not "
        "carry that information.",
    ),
    "chem_ml_ratio_min": (
        _FLOAT,
        None,
        "Smallest metal-ligand bond length divided by the sum of the two covalent radii.",
    ),
    "chem_ml_ratio_max": (
        _FLOAT,
        None,
        "Largest metal-ligand bond length divided by the sum of the two covalent radii. Never above "
        "qc.bond_factor, which defines a bond.",
    ),
    "chem_n_near_contacts": (
        _INT,
        None,
        "Metal-ligand contacts between qc.bond_factor and qc.chemistry.near_contact_factor times the "
        "sum of the covalent radii. They are not counted as bonds.",
    ),
    "chem_method": (
        _TEXT,
        None,
        "Version of the chemistry checks and of the libraries whose tables they read.",
    ),
    STATUS_COLUMN: (_TEXT, None, "Whether the chemistry checks ran: ok, skipped or failed."),
    REASON_COLUMN: (_TEXT, None, "Why, when the status is not ok."),
}

COLUMNS: dict[str, str] = {name: spec[0] for name, spec in COLUMN_SPECS.items()}
"""pandas dtype of every column, in table order."""

register_columns(COLUMNS)
