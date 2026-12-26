"""The column dictionary: what every column of the tables means.

Each column a stage writes has an entry here with the stage that writes it, its unit and
a one-line description. An export copies the entries of its columns into the manifest, so
a table or a viewer bundle can be read without the documentation at hand. A test keeps
this dictionary and the columns registered by the stages in step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from mofsift.chemistry.columns import COLUMN_SPECS as _CHEMISTRY_COLUMNS
from mofsift.chemistry.columns import GROUP as _CHEMISTRY_GROUP
from mofsift.predict.columns import COLUMN_SPECS as _PREDICT_COLUMNS
from mofsift.predict.columns import GROUP as _PREDICT_GROUP
from mofsift.select.columns import COLUMN_SPECS as _SELECT_COLUMNS
from mofsift.select.columns import GROUP as _SELECT_GROUP

ID_DESCRIPTION = (
    "Record ID; the key of the table. It depends only on what defines the candidate: it identifies "
    "the design (topology and building blocks, or the text of a file), not the geometry."
)

JSON_TYPES = {"string": "string", "Int64": "integer", "Float64": "number", "boolean": "boolean"}
"""Type names used in manifests and JSON Schemas, by pandas dtype of the working tables."""
PANDAS_TYPES = {v: k for k, v in JSON_TYPES.items()}


@dataclass(frozen=True)
class ColumnInfo:
    group: str  # the stage (or sub-stage) that writes the column
    description: str
    unit: str | None = None


def _status(group: str, what: str) -> dict[str, ColumnInfo]:
    key = group.replace(".", "_")
    return {
        f"{key}_status": ColumnInfo(group, f"Whether {what}: ok, skipped or failed."),
        f"{key}_skip_reason": ColumnInfo(group, "Why, when the status is not ok."),
    }


def _failure(group: str) -> dict[str, ColumnInfo]:
    """The failure category of a describe sub-stage (the vocabulary is in describe/failures.py)."""
    key = group.replace(".", "_")
    return {
        f"{key}_failure_category": ColumnInfo(
            group,
            "Kind of failure when the status is failed: timeout, memory_error, missing_dependency, "
            "invalid_structure, electronic_nonconvergence, geometry_nonconvergence, backend_failure, "
            "interrupted or unknown. The reason is in the skip_reason column.",
        )
    }


def _stored(group: str) -> dict[str, ColumnInfo]:
    """Failure category and provenance of a sub-stage whose results are stored per structure."""
    key = group.replace(".", "_")
    return {
        **_failure(group),
        f"{key}_origin": ColumnInfo(
            group,
            "Where the stored result of the row comes from: current = made by the present algorithm "
            "version; archived = made by an older algorithm version and shown as it was stored; "
            "no_provenance = stored by a version of mofsift that did not record what produced it.",
        ),
        f"{key}_backend": ColumnInfo(
            group,
            "Program and version that computed the stored result of the row, as recorded when it was "
            "computed; empty when that was not recorded.",
        ),
    }


def _orbital(name: str, levels: str) -> dict[str, ColumnInfo]:
    """The orbital-character columns of one level set of the xTB sub-stage (describe/xtb_orbitals.py)."""
    group = "describe.xtb"
    basis = (
        "Mulliken populations of a semi-empirical, spin-restricted Gamma-point calculation in a "
        "minimal basis: basis-set dependent, not an observable."
    )
    share = f"Mean gross Mulliken population of the level set '{name}' ({levels})"
    classes = {
        "metal": "on metal atoms",
        "metal_d": "in the d shells of metal atoms",
        "carbon": "on carbon atoms",
        "nitrogen": "on nitrogen atoms",
        "oxygen": "on oxygen atoms",
        "other": "on every other non-metal (H, B, F, Si, P, S, Cl, ...)",
    }
    out = {
        f"xtb_{name}_n_averaged": ColumnInfo(
            group,
            f"Number of levels averaged in the level set '{name}': {levels}. The other columns of the "
            "set are means over them.",
        )
    }
    for key, where in classes.items():
        out[f"xtb_{name}_{key}_fraction"] = ColumnInfo(
            group,
            f"{share} {where}. Not clipped: it can lie slightly outside 0 to 1. {basis}",
        )
    out[f"xtb_{name}_dominant_element"] = ColumnInfo(
        group, f"Element with the largest summed Mulliken population in the level set '{name}'."
    )
    out[f"xtb_{name}_ipr"] = ColumnInfo(
        group,
        f"Inverse participation ratio of the level set '{name}' over the atoms: the sum of the squared "
        "mean atomic Mulliken populations. 1 = on one atom; 1/N = shared equally by N atoms. It "
        "depends on the size of the cell.",
    )
    return out


_A = "angstrom"

COLUMN_INFO: dict[str, ColumnInfo] = {
    # ------------------------------------------------------------ generate
    "name": ColumnInfo("generate", "Readable label: topology__nodes__edges, or the file name."),
    "source": ColumnInfo("generate", "Where the structure comes from: pormake or cifs."),
    "topology": ColumnInfo("generate", "Net the structure was assembled on; empty for existing CIFs."),
    "nodes": ColumnInfo("generate", "Node building blocks, + between several."),
    "edges": ColumnInfo("generate", "Edge building blocks, + between several; empty without edges."),
    "source_file": ColumnInfo("generate", "Original file inside cif_dir; empty for assembled structures."),
    "n_atoms": ColumnInfo("generate", "Atoms in the unit cell."),
    "formula": ColumnInfo("generate", "Formula of the unit cell, Hill order."),
    "expected_formula": ColumnInfo("generate", "Sum of the building blocks; empty for existing CIFs."),
    "linker_smiles": ColumnInfo(
        "generate", "Canonical SMILES of the linkers when they are known, ; between several."
    ),
    "node_rmsd": ColumnInfo("generate", "Largest node-to-vertex misfit reported by PORMAKE.", _A),
    "cif_path": ColumnInfo(
        "generate", "Path of the structure file, relative to the folder that holds the table."
    ),
    **_status("generate", "the structure was built or read"),
    # ------------------------------------------------------------------ qc
    "density": ColumnInfo("qc", "Density from the cell and the atomic masses.", "g/cm3"),
    "volume": ColumnInfo("qc", "Cell volume.", "angstrom3"),
    "cell_a": ColumnInfo("qc", "Cell length a.", _A),
    "cell_b": ColumnInfo("qc", "Cell length b.", _A),
    "cell_c": ColumnInfo("qc", "Cell length c.", _A),
    "cell_alpha": ColumnInfo("qc", "Cell angle alpha.", "degree"),
    "cell_beta": ColumnInfo("qc", "Cell angle beta.", "degree"),
    "cell_gamma": ColumnInfo("qc", "Cell angle gamma.", "degree"),
    "qc_min_distance": ColumnInfo("qc", "Shortest interatomic distance.", _A),
    "qc_n_close_pairs": ColumnInfo("qc", "Pairs of atoms closer than qc.min_distance."),
    "qc_n_overlaps": ColumnInfo("qc", "Heavy-heavy or H-H pairs closer than qc.min_distance_heavy."),
    "qc_n_nonbonded_contacts": ColumnInfo("qc", "Non-bonded pairs closer than allowed."),
    "qc_n_components": ColumnInfo("qc", "Connected components of the bond network."),
    "qc_n_isolated_atoms": ColumnInfo("qc", "Atoms without any bond."),
    "qc_n_bad_h": ColumnInfo(
        "qc",
        "H atoms that do not have exactly one neighbour. A metal next to an H that has its one "
        "non-metal neighbour counts only when it is closer than the sum of the covalent radii.",
    ),
    "qc_n_bad_c": ColumnInfo(
        "qc",
        "C atoms with fewer than 2 or more than 4 non-metal neighbours. A C with one non-metal "
        "neighbour that also binds a metal (cyanide, carbonyl) is not counted.",
    ),
    "qc_n_short_bonds": ColumnInfo("qc", "Compressed covalent bonds (reported, not a check)."),
    "qc_composition_ok": ColumnInfo("qc", "The formula equals the sum of the building blocks."),
    "qc_node_rmsd_ok": ColumnInfo("qc", "The node misfit is within qc.max_node_rmsd."),
    "qc_dimensionality": ColumnInfo(
        "qc",
        "Periodic ranks of all bonded components, lowest first: 3D for one or more frameworks, 0D+3D "
        "for a framework with finite fragments or guests, 2D for sheets, 0D for molecules.",
    ),
    "qc_periodic_rank": ColumnInfo(
        "qc",
        "Highest periodic rank of a bonded component: the number of independent lattice directions "
        "(0 to 3) along which an atom is bonded to its own periodic images.",
    ),
    "qc_n_periodic_networks": ColumnInfo(
        "qc",
        "Separate bonded networks of rank 1 to 3 per unit cell. For rank 3 the number does not "
        "depend on the cell that describes the crystal.",
    ),
    "qc_n_finite_components": ColumnInfo(
        "qc", "Bonded components of rank 0 per unit cell: molecules, clusters and single atoms."
    ),
    "qc_interpenetration_candidate": ColumnInfo(
        "qc",
        "Two separate periodic networks have translations that together span three dimensions, so "
        "each runs through the other without end. Stacked sheets and parallel chains are not flagged. "
        "Follows from the bond graph only; says nothing on catenation or its degree.",
    ),
    "qc_dimensionality_pass": ColumnInfo(
        "qc",
        "The structure is accepted by qc.dimensionality (accepted_dimensions, allow_interpenetration, "
        "guest_policy). Part of qc_pass.",
    ),
    "qc_dimensionality_reason": ColumnInfo(
        "qc",
        "Why qc_dimensionality_pass is false, separated by ; . An entry that starts with note: is "
        "reported without failing the structure (guest_policy: report).",
    ),
    "qc_pass": ColumnInfo(
        "qc", "No enabled structural check failed. Not a statement about stability or synthesis."
    ),
    "qc_reasons": ColumnInfo("qc", "The failed checks, separated by ; ."),
    "qc_structure_notes": ColumnInfo(
        "qc",
        "What the reader decided to obtain one ordered structure from the file: several data blocks, "
        "sites shared by elements, partial occupancy. Empty when there was nothing to decide.",
    ),
    "geometry_hash": ColumnInfo(
        "qc",
        "Hash of the cell parameters and of the atoms in the cell, rounded to 2^-20. Equal for the "
        "same atoms in another order or moved by lattice vectors; any other change gives another hash.",
    ),
    "structure_id": ColumnInfo(
        "qc",
        "Smallest record ID of the rows that hold the same periodic structure as this one, within "
        "the tolerances of qc.duplicates. Empty unless qc.duplicates.enabled.",
    ),
    "duplicate_of": ColumnInfo(
        "qc",
        "structure_id, for every row of a structure group except the one that names it. A filter "
        "duplicate_of == None keeps one row per structure.",
    ),
    "duplicate_kind": ColumnInfo(
        "qc",
        "Relation to the row named in duplicate_of: exact (same geometry_hash), same_cell (matches, "
        "same cell parameters), other_cell (matches, another unit cell with as many atoms) or "
        "supercell (matches after reduction to primitive cells).",
    ),
    "composition_group": ColumnInfo(
        "qc",
        "Smallest record ID of the rows with the same reduced composition, when they hold more than "
        "one structure: potential polymorphs or conformations of one framework. Not a verdict.",
    ),
    "conformation_group": ColumnInfo(
        "qc",
        "Smallest record ID of the rows of one composition group that were assembled on the same net "
        "from the same nodes and have the same bonds around every atom, in more than one structure.",
    ),
    "duplicate_note": ColumnInfo(
        "qc", "Why the comparison of this row was limited (too many atoms, too large a group) or failed."
    ),
    **_status("qc", "the checks ran"),
    # -------------------------------------------- qc.chemistry (optional; mofsift.chemistry.columns)
    **{
        name: ColumnInfo(_CHEMISTRY_GROUP, description, unit)
        for name, (_, unit, description) in _CHEMISTRY_COLUMNS.items()
    },
    # ------------------------------------------------- describe.composition
    "primary_metal": ColumnInfo("describe.composition", "Most abundant metal (ties: alphabetical)."),
    "metals": ColumnInfo("describe.composition", "All metals present, + between them."),
    "n_metal_atoms": ColumnInfo("describe.composition", "Metal atoms in the unit cell."),
    "metal_fraction": ColumnInfo("describe.composition", "Metal atoms as a fraction of all atoms."),
    "n_transition_metal_atoms": ColumnInfo("describe.composition", "d-block atoms in the unit cell."),
    "has_open_shell_3d_metal": ColumnInfo(
        "describe.composition",
        "The primary metal is Ti-Cu. A flag on the composition, not a computed spin state.",
    ),
    "c_fraction": ColumnInfo("describe.composition", "C atoms as a fraction of all atoms."),
    "h_fraction": ColumnInfo("describe.composition", "H atoms as a fraction of all atoms."),
    "n_fraction": ColumnInfo("describe.composition", "N atoms as a fraction of all atoms."),
    "o_fraction": ColumnInfo("describe.composition", "O atoms as a fraction of all atoms."),
    "heteroatom_fraction": ColumnInfo(
        "describe.composition", "N, O, S, F, Cl, Br and I atoms as a fraction of all atoms."
    ),
    "mean_atomic_number": ColumnInfo("describe.composition", "Mean atomic number over all atoms."),
    "std_atomic_number": ColumnInfo("describe.composition", "Spread of the atomic number over all atoms."),
    "mean_electronegativity": ColumnInfo(
        "describe.composition", "Mean Pauling electronegativity over all atoms."
    ),
    "std_electronegativity": ColumnInfo(
        "describe.composition", "Spread of the Pauling electronegativity over all atoms."
    ),
    **_status("describe.composition", "the composition descriptors were computed"),
    **_failure("describe.composition"),
    # ------------------------------------------------------- describe.relax
    "relax_model": ColumnInfo(
        "describe.relax",
        "Potential used for the relaxation, with its version: 'CHGNet 0.3.0'; for the mace backend "
        "'MACE' and the name of the model file; for a calculator of the user the class of the calculator.",
    ),
    "relax_converged": ColumnInfo(
        "describe.relax",
        "The optimiser reached relax.fmax within relax.max_steps, for the atoms and, when the cell "
        "is relaxed, for the cell as well.",
    ),
    "relax_n_steps": ColumnInfo("describe.relax", "Optimiser steps taken."),
    "relax_fmax_initial": ColumnInfo(
        "describe.relax", "Largest force on an atom in the structure as built.", "eV/angstrom"
    ),
    "relax_fmax_final": ColumnInfo(
        "describe.relax", "Largest force on an atom in the relaxed structure.", "eV/angstrom"
    ),
    "relax_energy_change": ColumnInfo(
        "describe.relax",
        "Energy of the relaxed structure minus that of the structure as built, from the potential.",
        "eV/atom",
    ),
    "relax_volume": ColumnInfo("describe.relax", "Cell volume of the relaxed structure.", "angstrom3"),
    "relax_density": ColumnInfo("describe.relax", "Density of the relaxed structure.", "g/cm3"),
    "relax_volume_change": ColumnInfo(
        "describe.relax", "Change of the cell volume in the relaxation.", "percent"
    ),
    "relax_max_angle_change": ColumnInfo(
        "describe.relax", "Largest change of a cell angle in the relaxation.", "degree"
    ),
    "relax_pass": ColumnInfo(
        "describe.relax",
        "The cell changed less than the limits of the config and the relaxed structure passes the "
        "structural checks. A screen with a machine-learned potential, not a proof of stability.",
    ),
    "relax_reasons": ColumnInfo("describe.relax", "Why relax_pass is false, separated by ; ."),
    "descriptor_structure": ColumnInfo(
        "describe.relax",
        "Structure that pore geometry and xTB read, and that an export carries: relaxed or generated.",
    ),
    "relax_backend": ColumnInfo(
        "describe.relax",
        "Backend that supplied the calculator of the relaxation, as its stored record tells: chgnet, "
        "mace or calculator (describe.relax.backend). Empty when the record does not tell. The "
        "package and its version are in describe_relax_backend, the potential in relax_model.",
    ),
    "relax_model_checksum": ColumnInfo(
        "describe.relax",
        "SHA-256 of the model file the relaxation used, as recorded when it was computed; empty when "
        "the backend has no model file or the checksum was not recorded.",
    ),
    "relax_n_metal_coordination_changed": ColumnInfo(
        "describe.relax",
        "Number of metal atoms whose count of bonded neighbours differs between the structure as built "
        "and the relaxed structure (bonds: covalent radii times qc.bond_factor). Reported only: it is "
        "not part of relax_pass and not a validated criterion, and it depends on the bond factor "
        "(docs/relaxation-validation.md). Empty without metal atoms.",
    ),
    "relax_n_bonds_broken": ColumnInfo(
        "describe.relax",
        "Bonds of the structure as built that the relaxed structure does not have, per cell (bonds: "
        "covalent radii times qc.bond_factor). Reported only.",
    ),
    "relax_n_bonds_formed": ColumnInfo(
        "describe.relax",
        "Bonds of the relaxed structure that the structure as built does not have, per cell. Reported only.",
    ),
    "relax_cell_mode": ColumnInfo(
        "describe.relax",
        "variable = cell and atoms were relaxed (needs the stress); fixed = the atoms only. In a fixed "
        "cell the volume cannot change, so a shrinking framework is not seen.",
    ),
    "relax_warnings": ColumnInfo(
        "describe.relax",
        "What to look at in this relaxation, separated by ; : not converged, deformed beyond the limits, "
        "bond network changed. Empty when nothing stands out, which is not a sign of stability.",
    ),
    **_status("describe.relax", "the relaxation ran"),
    **_stored("describe.relax"),
    # ---------------------------------------------------- describe.geometry
    "zeo_high_accuracy": ColumnInfo(
        "describe.geometry", "Zeo++ accuracy setting that produced this row: OCC, DEF or off."
    ),
    "lcd": ColumnInfo("describe.geometry", "Largest cavity diameter (largest included sphere).", _A),
    "pld": ColumnInfo("describe.geometry", "Pore limiting diameter (largest free sphere).", _A),
    "lcd_free_path": ColumnInfo(
        "describe.geometry", "Largest included sphere along the free-sphere path.", _A
    ),
    "accessible_surface_m2_g": ColumnInfo("describe.geometry", "Surface accessible to the probe.", "m2/g"),
    "accessible_surface_m2_cm3": ColumnInfo(
        "describe.geometry", "Surface accessible to the probe.", "m2/cm3"
    ),
    "accessible_volume_fraction": ColumnInfo(
        "describe.geometry", "Fraction of the cell volume accessible to the centre of the probe."
    ),
    "accessible_volume_cm3_g": ColumnInfo(
        "describe.geometry", "Volume accessible to the centre of the probe.", "cm3/g"
    ),
    **_status("describe.geometry", "the pore geometry was computed"),
    **_stored("describe.geometry"),
    # --------------------------------------------------------- describe.xtb
    "xtb_gap": ColumnInfo(
        "describe.xtb",
        "Legacy quantity: xtb_lumo minus xtb_homo from periodic GFN-xTB. A proxy, not a DFT or measured "
        "band gap. It is the HOMO-LUMO gap only when xtb_unpaired_electrons is 0 and no level is "
        "partially occupied (then see xtb_gap_closed_shell); with unpaired electrons it is a spacing "
        "between two levels picked by occupation noise, not a gap.",
        "eV",
    ),
    "xtb_homo": ColumnInfo(
        "describe.xtb",
        "Legacy quantity: highest level whose occupation is above half the largest occupation. The "
        "highest doubly occupied level only in closed-shell rows. Not an ionisation energy.",
        "eV",
    ),
    "xtb_lumo": ColumnInfo(
        "describe.xtb",
        "Legacy quantity: lowest level whose occupation is not above half the largest occupation. The "
        "lowest empty level only in closed-shell rows. Not an electron affinity.",
        "eV",
    ),
    "xtb_unpaired_electrons": ColumnInfo(
        "describe.xtb",
        "Unpaired electrons imposed on the calculation (a rule of thumb, not computed; see "
        "xtb_spin_assumption). Not a magnetic configuration.",
    ),
    "xtb_gap_closed_shell": ColumnInfo(
        "describe.xtb",
        "xtb_lumo minus xtb_homo for rows without unpaired electrons in which every level is filled or "
        "empty within 0.05 electron: the HOMO-LUMO gap of the calculation. Empty for every other row. "
        "A proxy of orbital energies; a small value is not conductivity.",
        "eV",
    ),
    "xtb_frontier_separation": ColumnInfo(
        "describe.xtb",
        "Lowest empty level minus highest filled level (occupation within 0.05 of 0 and of 2); every "
        "partially occupied level lies in between. Equal to xtb_gap_closed_shell in closed-shell rows; "
        "in any other row it is not a band gap.",
        "eV",
    ),
    "xtb_filled_to_singly_separation": ColumnInfo(
        "describe.xtb",
        "Lowest singly occupied level minus highest filled level, for rows whose partially occupied "
        "levels all hold one electron within 0.05. A separation of spin-restricted orbital energies, "
        "not a band gap.",
        "eV",
    ),
    "xtb_singly_to_empty_separation": ColumnInfo(
        "describe.xtb",
        "Lowest empty level minus highest singly occupied level, for the same rows. A separation of "
        "spin-restricted orbital energies, not a band gap.",
        "eV",
    ),
    "xtb_fractional_occupation_flag": ColumnInfo(
        "describe.xtb",
        "True when some level is neither filled, singly occupied nor empty within 0.05 electron; the "
        "frontier levels then depend on the electronic temperature.",
    ),
    "xtb_occupation_sensitivity": ColumnInfo(
        "describe.xtb",
        "How far xtb_gap moves when its occupation threshold is moved by 0.05 electron, up or down. "
        "Zero when no occupation lies that close to the threshold.",
        "eV",
    ),
    "xtb_spin_assumption": ColumnInfo(
        "describe.xtb",
        "Rule that fixed xtb_unpaired_electrons: high_spin or low_spin, followed by the transition and "
        "f-block metals for which the high_spin rule has no entry. A constraint on a spin-restricted "
        "calculation, not a magnetic configuration.",
    ),
    "xtb_reliability": ColumnInfo(
        "describe.xtb",
        "How well the frontier levels of the calculation are defined: ok (closed shell), limited (open "
        "shell with integer occupations, or thermally populated frontier levels), unreliable "
        "(fractional occupations, or occupations that contradict the imposed unpaired electrons), "
        "not_assessed (stored by an earlier version). Not a statement about agreement with DFT or "
        "experiment.",
    ),
    "xtb_reliability_reason": ColumnInfo("describe.xtb", "What xtb_reliability rests on, separated by ; ."),
    "xtb_orbital_analysis": ColumnInfo(
        "describe.xtb",
        "State of the orbital-character analysis of the row: ok (computed; a level set whose "
        "precondition is not met is still empty), off (describe.xtb.orbital_character: false), "
        "not_available (the calculation does not give what the analysis needs) or failed (one of its "
        "checks did not hold). Empty for a result stored before the analysis existed.",
    ),
    "xtb_orbital_analysis_reason": ColumnInfo(
        "describe.xtb", "Why xtb_orbital_analysis is not ok; empty when it is ok."
    ),
    **_orbital("filled", "the filled levels within 0.05 eV below the highest filled level"),
    **_orbital("empty", "the empty levels within 0.05 eV above the lowest empty level"),
    **_orbital(
        "singly",
        "all singly occupied levels (only when every partially occupied level is singly occupied)",
    ),
    "xtb_orbital_negative_population": ColumnInfo(
        "describe.xtb",
        "Largest sum of negative atomic Mulliken populations among the level sets of the row, as a "
        "positive number; 0 when no atom has a negative population. Mulliken populations are not "
        "probabilities: a value far from 0 means the fractions of that row are not shares of a density.",
    ),
    **_status("describe.xtb", "the xTB calculation ran"),
    **_stored("describe.xtb"),
    # --------------------------------------------------------------- score
    "linker_sa": ColumnInfo("score", "SA score of the linker, 1 (easy) to 10 (hard). Smaller is better."),
    "linker_sc": ColumnInfo("score", "SCScore of the linker, 1 (simple) to 5 (complex). Smaller is better."),
    "linker_size": ColumnInfo("score", "Heavy atoms of the linker. Smaller is better."),
    "linker_rotatable_bonds": ColumnInfo("score", "Rotatable bonds of the linker. Smaller is better."),
    "precedent_topology": ColumnInfo(
        "score", "Distinct synthesised MOFs in the reference with this topology. Larger is better."
    ),
    "precedent_node": ColumnInfo(
        "score",
        "Distinct synthesised MOFs in the reference with this primary metal. Information only: "
        "it does not separate synthesised from hypothetical MOFs.",
    ),
    "precedent_linker": ColumnInfo(
        "score", "Distinct synthesised MOFs in the reference with this linker. Larger is better."
    ),
    "precedent_pair": ColumnInfo(
        "score", "Distinct synthesised MOFs in the reference with this linker and metal. Larger is better."
    ),
    "score_aggregate": ColumnInfo(
        "score",
        "Weighted mean rank of the chosen components within one table: 1 for the best row, and no lower "
        "than 1 divided by the number of rows. "
        "Not a probability, and not comparable between tables.",
    ),
    "score_notes": ColumnInfo("score", "Why a component is empty for this row."),
    "sbu_family": ColumnInfo(
        "score",
        "Families of the secondary building units, separated by ; : metals, bridging atoms, binding groups, "
        "coordination numbers and connectivity, e.g. Zn4(mu4-O)(O2C)6 CN4,4,4,4 6-c. From bonds by "
        "covalent radii; a description, not an identification of a known SBU.",
    ),
    "sbu_n_families": ColumnInfo("score", "Number of different families in the structure."),
    "sbu_n_units": ColumnInfo("score", "Inorganic units per cell."),
    "sbu_nuclearity_max": ColumnInfo("score", "Metal atoms of the largest finite unit."),
    "sbu_connectivity_max": ColumnInfo("score", "Binding groups of linkers, most connected finite unit."),
    "sbu_infinite": ColumnInfo("score", "An inorganic unit is a rod, a layer or a framework itself."),
    "sbu_reason": ColumnInfo("score", "Why sbu_ values are empty or not defined for this row."),
    "linker_strain": ColumnInfo(
        "score",
        "Largest strain of a linker in the cell: MMFF94s energy with the heavy atoms where the structure has "
        "them minus the lowest energy found for the free linker. Mostly an artefact of the assembly for a "
        "structure that was not relaxed.",
        "kJ/mol",
    ),
    "linker_strain_mean": ColumnInfo("score", "Mean of the same over the linkers of the cell.", "kJ/mol"),
    "linker_strain_n": ColumnInfo("score", "Linkers evaluated."),
    "linker_strain_category": ColumnInfo("score", "ok or indeterminate. Never a reason to fail a row."),
    "linker_strain_reason": ColumnInfo("score", "Why the strain could not be determined."),
    "linker_strain_structure": ColumnInfo(
        "score", "The linkers were cut from the generated or the relaxed one."
    ),
    **_status("score", "at least one component was computed"),
    # ------------------------------------------ predict (optional; mofsift.predict.columns)
    **{
        name: ColumnInfo(_PREDICT_GROUP, description, unit)
        for name, (_, unit, description) in _PREDICT_COLUMNS.items()
    },
    # -------------------------------------------------------------- filter
    "filter_pass": ColumnInfo(
        "filter", "The row satisfies every filter of the config. Empty when there are no filters."
    ),
    "filter_rejected_by": ColumnInfo(
        "filter", "The filters the row did not satisfy, with the missing columns when undecided."
    ),
    **_status("filter", "the filters were applied"),
    # -------------------------------------------------------------- select
    **{
        name: ColumnInfo(_SELECT_GROUP, description, unit)
        for name, (_, unit, description) in _SELECT_COLUMNS.items()
    },
}

STATUS_COLUMNS = frozenset(c for c in COLUMN_INFO if c.endswith("_status"))


def json_type(dtype: Any) -> str:
    """Manifest type name of a pandas dtype."""
    name = str(dtype)
    if name in JSON_TYPES:
        return JSON_TYPES[name]
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    return "number" if pd.api.types.is_numeric_dtype(dtype) else "string"


def describe_columns(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Dictionary entries for the ID and every column of ``table``, in table order.

    A column that no stage of this version writes gets its type and nothing else.
    """
    entries: list[dict[str, Any]] = [
        {"name": "id", "type": "string", "group": "generate", "unit": None, "description": ID_DESCRIPTION}
    ]
    for name in table.columns:
        info = COLUMN_INFO.get(str(name))
        entries.append(
            {
                "name": str(name),
                "type": json_type(table[name].dtype),
                "group": info.group if info else None,
                "unit": info.unit if info else None,
                "description": info.description if info else None,
            }
        )
    return entries
