"""The chemistry checks on hand-built structures: every check, every category it can give.

The structures are in ``chem_fixtures.py``. Expected numbers are worked out in the tests from
the distances of the fixtures and from the tables of pymatgen and ASE that the checks name.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from chem_fixtures import (
    OCTAHEDRON,
    SQUARE,
    TETRAHEDRON,
    add_methyl,
    aqua,
    complex_,
    oxo_cluster,
    zinc_acetate,
    zinc_pyridine_chloride,
)
from conftest import methane
from mofsift.chemistry import CATEGORIES, CHECKS, CheckResult, ChemistryConfig, combine, geometry, oxidation
from mofsift.chemistry.checks import VALUE_COLUMNS, RowInfo, check_structure
from mofsift.chemistry.columns import COLUMNS
from mofsift.chemistry.environment import build_graph
from mofsift.chemistry.groups import carboxylates, perceive
from mofsift.chemistry.linkers import ExplicitConnectionPoints, LinkerError, linkers_per_cell, parse_linker

T = TETRAHEDRON
ACETIC = RowInfo(linker_smiles="CC(=O)O", expected_formula="C4H10O6Zn", composition_ok=True)


def run(atoms, info=None, **settings):
    return check_structure(atoms, ChemistryConfig(enabled=True, **settings), 1.2, info)


def category(atoms, check, info=None, **settings):
    result = run(atoms, info, **settings).checks[check]
    assert result.reason and ";" not in result.reason
    return result.category


# ------------------------------------------------------------------ whole structures
def test_a_clean_complex_passes_every_check_that_applies():
    result = run(zinc_pyridine_chloride())
    assert result.overall == CheckResult("pass", "7 check(s) passed, the others do not apply")
    assert {n for n, r in result.checks.items() if r.category == "not_applicable"} == {
        "functional_groups",
        "carboxylates",
        "carboxylate_count",
        "composition",
    }
    v = result.values
    assert (
        v["chem_metal_oxidation_states"] == "Zn:2"
        and v["chem_oxidation_state_source"] == "Zn:charge_counting"
    )
    assert v["chem_ligand_charge"] == -2 and v["chem_net_charge"] == 0  # two chlorides
    assert v["chem_coordination_numbers"] == "Zn:4x1" and v["chem_cn_min"] == v["chem_cn_max"] == 4
    assert v["chem_coordination_geometries"] == "Zn:Tetrahedron x1" and v["chem_csm_max"] < 0.5
    assert v["chem_donor_groups"] == "halide x2;pyridine-type N x2"
    assert v["chem_n_carboxylates"] == 0 and v["chem_n_carboxylates_expected"] is None


def test_with_the_information_of_the_table_all_eleven_checks_pass():
    result = run(zinc_acetate(), ACETIC)
    assert {r.category for r in result.checks.values()} == {"pass"}
    assert result.overall == CheckResult("pass", "every check passed")
    assert set(result.checks) == set(CHECKS) and set(result.values) == set(VALUE_COLUMNS)
    assert set(result.row()) == set(COLUMNS) - {
        "chem_method",
        "qc_chemistry_status",
        "qc_chemistry_skip_reason",
    }
    v = result.values
    assert (
        v["chem_n_carboxylates"] == v["chem_n_carboxylates_bound"] == v["chem_n_carboxylates_expected"] == 2
    )
    assert v["chem_donor_groups"] == "aqua x2;carboxylate O x2"
    # Zn-O 2.000 A over the covalent radii of ASE, 1.22 + 0.66 A
    assert v["chem_ml_ratio_min"] == v["chem_ml_ratio_max"] == round(2.0 / 1.88, 3) == 1.064


def test_a_structure_without_metal_is_not_applicable_where_a_metal_is_needed():
    result = run(methane())
    for name in ("charge_balance", "oxidation_states", "coordination_number", "coordination_geometry"):
        assert result.checks[name] == CheckResult("not_applicable", "no metal atom")
    assert (
        result.checks["node_linker"].category
        == result.checks["metal_ligand_distances"].category
        == "not_applicable"
    )
    assert result.checks["protonation"].category == "pass"
    assert result.overall.category == "pass" and result.values["chem_cn_min"] is None


def test_the_result_does_not_depend_on_the_order_of_the_atoms_or_on_a_second_call():
    atoms = zinc_acetate()
    order = np.random.default_rng(3).permutation(len(atoms))
    assert run(atoms[order], ACETIC).row() == run(atoms, ACETIC).row() == run(atoms, ACETIC).row()


# ---------------------------------------------------------------------- charge balance
def test_charge_balance_with_user_states_passes_or_fails_on_the_sum():
    atoms = zinc_acetate()
    ok = run(atoms, oxidation_states={"Zn": 2}).checks["charge_balance"]
    assert ok == CheckResult("pass", "neutral with the user-specified Zn +2: metals +2, ligands -2")
    bad = run(atoms, oxidation_states={"Zn": 1})
    assert bad.checks["charge_balance"] == CheckResult(
        "fail", "not neutral with the user-specified Zn +1: metals +1, ligands -2, net -1"
    )
    assert bad.values["chem_net_charge"] == -1 and bad.overall.category == "fail"


def test_charge_balance_from_charge_counting_never_fails():
    # two chlorides: Zn must be +2, which is frequent
    assert category(zinc_pyridine_chloride(), "charge_balance") == "pass"
    # four chlorides: Fe would have to be +4, which pymatgen does not list as frequent for Fe
    result = run(complex_("Fe", [("chloride", d, 2.25) for d in T]))
    assert result.checks["charge_balance"].category == "warning"
    assert "neutral only when Fe is +4" in result.checks["charge_balance"].reason
    assert result.values["chem_metal_oxidation_states"] == "Fe:4"
    # only neutral ligands: the metal would have to be 0
    assert category(aqua(), "charge_balance") == "warning"


def test_charge_balance_is_indeterminate_for_a_group_that_is_not_recognised():
    result = run(complex_("Zn", [("thiolate", d, 2.3) for d in T]), oxidation_states={"Zn": 2})
    check = result.checks["charge_balance"]
    assert check.category == "indeterminate" and "a terminal S atom (thiolate or thione)" in check.reason
    assert result.values["chem_ligand_charge"] is None and result.values["chem_net_charge"] is None


def test_an_over_bound_carboxylate_turns_a_charge_failure_into_a_warning():
    # a methyl carbon 1.5 A from the free oxygen of one acetate: the group now reads as an ester (charge 0)
    atoms = zinc_acetate()
    graph = build_graph(atoms, 1.2)
    free = next(o for g in carboxylates(graph) for o in g.oxygens if not graph.metal_neighbours(o))
    result = run(add_methyl(atoms, free, 0, 1.5), oxidation_states={"Zn": 2})
    assert result.values["chem_n_carboxylates_overbound"] == 1 and result.values["chem_ligand_charge"] == -1
    check = result.checks["charge_balance"]
    assert check.category == "warning" and "1 carboxylate group(s) are over-bound" in check.reason
    assert result.checks["carboxylates"].category == "warning"


def test_user_formal_charges_replace_the_built_in_ones_and_are_named():
    atoms = oxo_cluster()  # ZnO4: four bare oxygen atoms
    assert run(atoms).values["chem_ligand_charge"] == -8
    result = run(atoms, formal_charges={"O": -1}, oxidation_states={"Zn": 2})
    assert result.values["chem_ligand_charge"] == -4
    assert result.checks["charge_balance"].reason == (
        "not neutral with the user-specified Zn +2: metals +2, "
        "ligands -4 with user-specified charges for O, net -2"
    )


def test_count_charges_arithmetic():
    count = oxidation.count_charges
    assert count({"Zn": 4}, {}, -8).assigned == {"Zn": 2}  # Zn4O(CO2)6: -2 - 6
    mixed = count({"Fe": 2}, {}, -5)
    assert mixed.assigned == {} and float(mixed.mean_state) == 2.5 and mixed.balanced is None
    assert count({"Cu": 2, "Zn": 2}, {}, -8).assigned == {"Cu": 2, "Zn": 2}  # Cu 1, 2 or 3; Zn 2
    fixed = count({"Cu": 2, "Zn": 2}, {"Zn": 2}, -6)
    assert fixed.fixed == {"Zn": 2} and fixed.assigned == {"Cu": 1}
    assert (
        count({"Zn": 1}, {"Zn": 2}, -2).balanced is True and count({"Zn": 1}, {"Zn": 2}, -3).balanced is False
    )
    several = count({"Fe": 1, "Co": 1}, {}, -5)  # Fe 2 + Co 3 or Fe 3 + Co 2
    assert several.n_solutions == 2 and several.assigned == {} and several.balanced is True


# -------------------------------------------------------------------- oxidation states
def test_user_states_take_precedence_over_both_estimates():
    atoms = zinc_acetate()
    estimated = run(atoms).values
    assert estimated["chem_metal_oxidation_states"] == "Zn:2"
    assert estimated["chem_oxidation_state_source"] == "Zn:charge_counting"
    given = run(atoms, oxidation_states={"Zn": 1, "Cu": 2}).values  # Cu is not in the structure
    assert (
        given["chem_metal_oxidation_states"] == "Zn:1" and given["chem_oxidation_state_source"] == "Zn:user"
    )
    assert given["chem_bond_valence_states"] == estimated["chem_bond_valence_states"] == "Zn:2(1.00)"


def test_oxidation_state_categories():
    atoms = zinc_acetate()
    assert category(atoms, "oxidation_states") == "pass"
    # Zn(I) is listed as known by pymatgen but is not frequent in the ICSD
    known = run(atoms, oxidation_states={"Zn": 1}).checks["oxidation_states"]
    assert (
        known.category == "warning" and "Zn +1 (user) is not frequent for Zn in the ICSD (+2)" in known.reason
    )
    # Zn(V) is outside what is known: a contradiction in the user's own input
    impossible = run(atoms, oxidation_states={"Zn": 5}).checks["oxidation_states"]
    assert (
        impossible.category == "fail"
        and "outside the oxidation states known for Zn (+1 to +2)" in impossible.reason
    )
    # the same value as an estimate is only a warning (four oxides imply Zn +8)
    estimate = run(oxo_cluster()).checks["oxidation_states"]
    assert estimate.category == "warning" and "Zn +8 (charge_counting), an estimate" in estimate.reason


def test_oxidation_state_from_bond_valence_when_counting_is_impossible():
    result = run(complex_("Zn", [("thiolate", d, 2.3) for d in T]))
    assert result.values["chem_oxidation_state_source"] == "Zn:bond_valence"
    assert result.checks["oxidation_states"].category == "pass"


def test_oxidation_states_are_indeterminate_without_any_source():
    # gold has no bond-valence parameters in pymatgen and the thiolates are not recognised
    result = run(complex_("Au", [("thiolate", (1, 0, 0), 2.3), ("thiolate", (-1, 0, 0), 2.3)]))
    assert result.checks["oxidation_states"].category == "indeterminate"
    assert (
        result.values["chem_metal_oxidation_states"] is None
        and result.values["chem_bond_valence_sums"] is None
    )


def test_a_bond_valence_sum_far_from_the_icsd_mean_is_a_warning():
    # three waters at 2.0 A give a sum of 1.09; the ICSD mean for Zn(II) is 1.72 with spread 0.29
    result = run(aqua(directions=T[:3]), oxidation_states={"Zn": 2})
    mean, std, _ = oxidation.icsd_statistics("Zn")[2]
    assert abs(1.09 - mean) / std > oxidation.Z_LIMIT
    check = result.checks["oxidation_states"]
    assert check.category == "warning" and "standard deviations from the ICSD mean for Zn +2" in check.reason


def test_bond_valence_sum_equals_the_hand_calculation():
    # O'Keeffe-Brese parameters as stored in pymatgen: Zn c 1.66 r 1.07, O c 3.15 r 0.63
    r_zn, c_zn, r_o, c_o = 1.07, 1.66, 0.63, 3.15
    length = r_zn + r_o - r_zn * r_o * (math.sqrt(c_zn) - math.sqrt(c_o)) ** 2 / (c_zn * r_zn + c_o * r_o)
    expected = 4 * math.exp((length - 1.95) / 0.31)
    assert expected == pytest.approx(1.557, abs=1e-3)
    atoms = oxo_cluster(d=1.95)
    assert oxidation.bond_valence_sums(atoms, [0])[0] == pytest.approx(expected, rel=1e-9)
    assert run(atoms).values["chem_bond_valence_sums"] == "Zn:1.56(1.56-1.56)"


def test_state_probabilities_are_those_of_pymatgens_analyzer():
    from pymatgen.analysis.bond_valence import BVAnalyzer

    analyzer = BVAnalyzer(distance_scale_factor=1.0)
    site = SimpleNamespace(specie=SimpleNamespace(symbol="Fe"))
    near = [SimpleNamespace(specie=SimpleNamespace(symbol="O"), nn_distance=2.0) for _ in range(6)]
    from_pymatgen = analyzer._calc_site_probabilities(site, near)
    bv_sum = oxidation._bond_valence_module().calculate_bv_sum(site, near)
    ours = oxidation.state_probabilities("Fe", bv_sum)
    assert set(ours) == set(from_pymatgen) and sum(ours.values()) == pytest.approx(1.0)
    for state, p in from_pymatgen.items():
        assert ours[state] == pytest.approx(p, rel=1e-9)


def test_tables_read_from_pymatgen():
    assert oxidation.known_states("Zn") == (1, 2) and oxidation.frequent_states("Zn") == (2,)
    assert oxidation.frequent_states("Cu") == (1, 2, 3) and oxidation.frequent_states("Fe") == (2, 3)
    assert oxidation.frequent_states("Au") == (3,)  # no ICSD list: the common states are used
    assert oxidation.shannon_coordination_numbers("Zn", 2) == (4, 5, 6, 8)
    assert oxidation.shannon_coordination_numbers("Cu", 2) == (4, 5, 6)  # IV and IVSQ are both 4
    assert oxidation.shannon_coordination_numbers("Zn", 5) == ()
    assert oxidation.bond_valence_radius() == 4.0


# ------------------------------------------------------------- coordination number, geometry
def test_coordination_number_categories(monkeypatch):
    assert category(aqua(), "coordination_number") == "pass"
    assert category(aqua(directions=OCTAHEDRON, d=2.1), "coordination_number") == "pass"
    three = run(aqua(directions=T[:3])).checks["coordination_number"]
    assert (
        three.category == "warning" and "coordination number 3" in three.reason and "(4 to 8)" in three.reason
    )
    bare = run(complex_("Zn", extra=[("acetic_acid", (1, 0, 0), 2.0)]))
    assert bare.checks["coordination_number"] == CheckResult("fail", "1 Zn atom(s) without any donor atom")
    assert bare.values["chem_coordination_numbers"] == "Zn:0x1"
    monkeypatch.setattr(oxidation, "shannon_coordination_numbers", lambda symbol, state=None: ())
    unknown = run(aqua()).checks["coordination_number"]
    assert unknown == CheckResult("indeterminate", "no Shannon entry in pymatgen for Zn")


def test_the_first_shell_leaves_out_ligand_hydrogens_and_the_carbon_of_a_chelate():
    # La has a large covalent radius (2.07 A): its cutoffs are 2.86 A to H and 3.40 A to C. The hydrogens
    # of a water at 2.10 A (2.80 A away) and the carbon of a chelating acetate (2.82 A) are inside them.
    atoms = complex_("La", [("acetate", (1, 0, 0), 2.45), ("water", (-1, 0, 0), 2.1)])
    graph = build_graph(atoms, 1.2)
    assert sorted(graph.symbols[n.index] for n in graph.nonmetal_neighbours(0)) == [
        "C",
        "H",
        "H",
        "O",
        "O",
        "O",
    ]
    assert sorted(graph.symbols[n.index] for n in graph.first_shell(0)) == ["O", "O", "O"]
    assert run(atoms).values["chem_coordination_numbers"] == "La:3x1"


def test_coordination_geometry_categories():
    for directions, name in ((T, "Tetrahedron"), (SQUARE, "Square plane"), (OCTAHEDRON, "Octahedron")):
        result = run(aqua(directions=directions, d=2.1))
        assert result.checks["coordination_geometry"].category == "pass"
        assert result.values["chem_coordination_geometries"] == f"Zn:{name} x1"
        assert result.values["chem_csm_max"] == pytest.approx(0.0, abs=1e-6)
    one_sided = aqua(directions=[(1, 0.3, 2), (-1, 0.2, 2), (0.1, 1, 2), (0, -1, 2)])
    result = run(one_sided)
    assert result.checks["coordination_geometry"].category == "warning" and result.values["chem_csm_max"] > 10
    assert category(one_sided, "coordination_geometry", max_csm=50) == "pass"
    bare = complex_("Zn", extra=[("acetic_acid", (1, 0, 0), 2.0)])
    assert category(bare, "coordination_geometry") == "indeterminate"


def test_thresholds_named_after_chemenv_are_the_values_of_the_installed_library():
    cfg = ChemistryConfig()
    assert cfg.max_csm == geometry.chemenv_default_cutoff()
    assert cfg.near_contact_factor == geometry.chemenv_default_distance_cutoff()


# ------------------------------------------------------------------- donors, distances
def test_node_linker_categories():
    assert category(zinc_acetate(), "node_linker") == "pass"
    methyl = run(complex_("Zn", [("methyl", (1, 0, 0), 1.95), ("water", (-1, 0, 0), 2.0)]))
    assert methyl.checks["node_linker"] == CheckResult(
        "warning", "1 Zn-C bond(s) to a carbon atom bonded to a metal"
    )
    # a carbon with four hydrogens at 1.90 A, inside the sum of the covalent radii (1.98 A): no pair to give
    full = complex_("Zn", [("umbrella_methane", (1, 0, 0), 1.9), ("water", (-1, 0, 0), 2.0)])
    assert run(full).checks["node_linker"] == CheckResult(
        "fail", "1 Zn-C bond(s) to a C atom that already has 4 bonded non-metal atoms"
    )
    # the same contact at 2.20 A is a bond by the cutoff (2.38 A) but longer than the radii: unusual
    longer = complex_("Zn", [("umbrella_methane", (1, 0, 0), 2.2), ("water", (-1, 0, 0), 2.0)])
    assert category(longer, "node_linker") == "warning"
    bare = complex_("Zn", extra=[("acetic_acid", (1, 0, 0), 2.0)])
    assert run(bare).checks["node_linker"] == CheckResult("indeterminate", "no metal atom has a donor atom")


def test_metal_ligand_distance_categories():
    assert category(aqua(), "metal_ligand_distances") == "pass"
    # 1.45 A is 0.77 of the radii (short); 2.40 A is 1.28 of them: not a bond, a near contact
    atoms = complex_(
        "Zn",
        [
            ("water", SQUARE[0], 1.45),
            ("water", SQUARE[1], 2.4),
            ("water", SQUARE[2], 2.0),
            ("water", SQUARE[3], 2.0),
        ],
    )
    result = run(atoms)
    check = result.checks["metal_ligand_distances"]
    assert check.category == "warning"
    assert "1 metal-ligand bond(s) shorter than 0.8 x" in check.reason and "ratio 0.77" in check.reason
    assert "1 contact(s) between 1.2 and 1.4 x" in check.reason and "Zn-O 2.400 A" in check.reason
    v = result.values
    assert v["chem_ml_ratio_min"] == round(1.45 / 1.88, 3) and v["chem_n_near_contacts"] == 1
    assert v["chem_coordination_numbers"] == "Zn:3x1" and v["chem_ml_ratio_max"] <= 1.2
    relaxed = run(atoms, short_bond_ratio=0.7, near_contact_factor=1.25)
    assert relaxed.checks["metal_ligand_distances"].category == "pass"
    bare = complex_("Zn", extra=[("acetic_acid", (1, 0, 0), 2.0)])
    assert category(bare, "metal_ligand_distances") == "indeterminate"


# ------------------------------------------------------------------------ carboxylates
def test_carboxylate_states():
    atoms = zinc_acetate(extra=[("acetate_mono", (1, 0, 0), 2.0), ("acetic_acid", (-1, 0, 0), 2.0)])
    states = sorted(g.state for g in carboxylates(build_graph(atoms, 1.2)))
    assert states == ["bound", "bound", "dangling", "protonated"]
    result = run(atoms)
    v = result.values
    assert (v["chem_n_carboxylates"], v["chem_n_carboxylates_bound"]) == (4, 2)
    assert (v["chem_n_carboxylates_dangling"], v["chem_n_carboxylates_protonated"]) == (1, 1)
    assert v["chem_n_carboxylates_overbound"] == 0
    assert result.checks["carboxylates"] == CheckResult(
        "warning", "of 4 carboxylate group(s): 1 dangling (neither bonded to a metal nor protonated)"
    )
    assert result.checks["protonation"] == CheckResult("warning", "1 carboxylic acid group(s)")
    assert category(zinc_acetate(), "carboxylates") == "pass"
    assert run(aqua()).checks["carboxylates"] == CheckResult(
        "not_applicable", "no carboxylate group in the structure"
    )


def test_an_oxygen_with_hydrogen_and_metal_is_over_bound():
    atoms = complex_("Zn", [("acetate", (1, 0, 0), 2.0), ("water", (-1, 0, 0), 2.0)])
    graph = build_graph(atoms, 1.2)
    oxygen = carboxylates(graph)[0].oxygens[0]
    atoms.append("H")
    atoms.positions[-1] = atoms.positions[oxygen] + [0.0, 0.0, 0.96]  # out of the plane of the group
    (group,) = carboxylates(build_graph(atoms, 1.2))
    assert group.state == "over_bound" and "carries a hydrogen and is bonded to a metal" in group.detail
    result = run(atoms)
    assert result.checks["carboxylates"].category == "warning"
    assert result.checks["protonation"].category == "warning"
    assert result.checks["charge_balance"].category == "indeterminate"  # acid or contact: not decided


def test_carboxylate_count_categories():
    atoms = zinc_acetate()
    assert category(atoms, "carboxylate_count") == "not_applicable"  # no linker_smiles
    result = run(atoms, ACETIC)
    assert result.checks["carboxylate_count"] == CheckResult(
        "pass", "2 carboxylate group(s), as implied: 2 linker(s) with 1 acid group(s) each imply 2"
    )
    # the formula of the building blocks decides the number of linkers, not the structure
    more = run(atoms, RowInfo(linker_smiles="CC(=O)O", expected_formula="C8H20O12Zn2"))
    assert more.checks["carboxylate_count"] == CheckResult(
        "fail", "2 carboxylate group(s) missing: 2 found, 4 linker(s) with 1 acid group(s) each imply 4"
    )
    assert more.values["chem_n_carboxylates_expected"] == 4
    extra = run(atoms, RowInfo(linker_smiles="CCO")).checks["carboxylate_count"]  # ethanol has no acid group
    assert extra.category == "fail" and "duplicated or extra: 2 found" in extra.reason
    for smiles in ("OC(=O)CC(=O)O", "CC(=O)O;CCO", "not a smiles"):  # 4/3 linkers, two linkers, unreadable
        assert category(atoms, "carboxylate_count", RowInfo(linker_smiles=smiles)) == "indeterminate"
    assert category(atoms, "carboxylate_count", RowInfo(linker_smiles="[*]C")) == "not_applicable"
    assert (
        category(aqua(), "carboxylate_count", RowInfo(linker_smiles="CCO")) == "indeterminate"
    )  # no carbon at all


def test_functional_group_categories():
    atoms = zinc_acetate()
    assert category(atoms, "functional_groups") == "not_applicable"
    assert category(atoms, "functional_groups", ACETIC) == "pass"
    differs = run(atoms, RowInfo(linker_smiles="CCO")).checks["functional_groups"]
    assert differs == CheckResult(
        "warning",
        "differs from 2 x the linker: 2 x C(C,H,H,O) expected and not found, "
        "2 x C(C,O,O) found and not expected",
    )
    for smiles in ("OC(=O)CC(=O)O", "CC(=O)O;CCO", "not a smiles", "[*]C"):
        assert category(atoms, "functional_groups", RowInfo(linker_smiles=smiles)) == "indeterminate"


def test_linker_parsing():
    bdc = parse_linker("O=C(O)c1ccc(C(=O)O)cc1")
    assert bdc.n_acid_groups == 2 and bdc.counts == {"C": 8}
    assert bdc.environments == {
        ("C", ("C", "C", "C")): 2,
        ("C", ("C", "C", "H")): 4,
        ("C", ("C", "O", "O")): 2,
    }
    assert linkers_per_cell(bdc, {"C": 24, "H": 12, "O": 13, "Zn": 4}) == 3  # MOF-5
    amino = parse_linker("Nc1cc(C(=O)O)ccc1C(=O)O")
    assert amino.counts == {"C": 8, "N": 1} and amino.environments[("N", ("C", "H", "H"))] == 1
    with pytest.raises(LinkerError, match="different numbers of linkers"):
        linkers_per_cell(amino, {"C": 24, "N": 2})
    with pytest.raises(ExplicitConnectionPoints):
        parse_linker("[*]c1ccc([*])cc1")
    assert parse_linker("OC(=O)C(=O)O").n_acid_groups == 2 and parse_linker("OC=O").n_acid_groups == 0


# -------------------------------------------------------------------------- protonation
def test_protonation_categories():
    assert category(zinc_acetate(), "protonation") == "pass"
    hydride = complex_(
        "Zn", [("hydride", SQUARE[0], 1.6), ("hydroxide", SQUARE[2], 1.95), ("water", SQUARE[1], 2.0)]
    )
    assert run(hydride).checks["protonation"] == CheckResult("warning", "1 hydride(s) on a metal")
    no_h = oxo_cluster()
    assert category(no_h, "protonation") == "indeterminate"
    # the building blocks say that no hydrogen belongs there
    assert category(no_h, "protonation", RowInfo(expected_formula="O4Zn")) == "pass"
    crowded = methane()
    crowded.append("C")
    crowded.positions[-1] = crowded.positions[1] + [0.63, 0.63, 0.63]  # a second carbon on one hydrogen
    check = run(crowded).checks["protonation"]
    assert (
        check.category == "fail" and "hydrogen atom(s) bonded to more than one non-metal atom" in check.reason
    )


# -------------------------------------------------------------------------- composition
def test_composition_repeats_the_result_of_qc():
    atoms = zinc_acetate()
    assert (
        category(atoms, "composition", RowInfo(expected_formula="C4H10O6Zn", composition_ok=True)) == "pass"
    )
    assert (
        category(atoms, "composition", RowInfo(expected_formula="C4H9O6Zn", composition_ok=False)) == "fail"
    )
    assert category(atoms, "composition", RowInfo(expected_formula="C4H10O6Zn")) == "indeterminate"
    assert category(atoms, "composition") == "not_applicable"


# ------------------------------------------------------------------- group perception
@pytest.mark.parametrize(
    ("ligands", "charge", "kinds"),
    [
        (
            [("water", T[0], 2.0), ("hydroxide", T[1], 1.95), ("oxo", T[2], 1.9)],
            -3,
            {"aqua", "hydroxo", "oxo"},
        ),
        ([("chloride", T[0], 2.2), ("pyridine", T[1], 2.05)], -1, {"halide", "pyridine-type N"}),
        ([("acetate", T[0], 2.0), ("acetic_acid", T[1], 2.0)], -1, {"carboxylate O", "carboxylic acid O"}),
        ([("trifluoroacetate_mono", T[0], 2.0)], -1, {"carboxylate O", "organic F"}),
    ],
)
def test_ligand_charges_of_recognised_groups(ligands, charge, kinds):
    found = perceive(build_graph(complex_("Zn", ligands), 1.2))
    assert found.total_charge == charge and not found.notes
    assert kinds <= set(found.kinds)


def test_small_anions_and_rings():
    from ase import Atoms

    def charge(symbols, positions):
        atoms = Atoms(symbols, positions=np.array(positions, dtype=float) + 10.0, cell=[25.0] * 3, pbc=True)
        return perceive(build_graph(atoms, 1.2))

    cyanide = charge("ZnCN", [(0, 0, 0), (1.95, 0, 0), (3.10, 0, 0)])
    assert cyanide.total_charge == -1 and cyanide.groups == {"cyanide": 1}
    nitrate = charge("ZnONOO", [(0, 0, 0), (2.0, 0, 0), (3.25, 0, 0), (3.875, 1.08, 0), (3.875, -1.08, 0)])
    assert nitrate.total_charge == -1 and nitrate.groups == {"nitrate": 1}
    # imidazolate C3N2H3: a regular pentagon of radius 1.17 A, hydrogens 1.08 A further out
    angles = np.radians([90, 162, 234, 306, 18])
    ring = [(1.17 * np.cos(a), 1.17 * np.sin(a), 0) for a in angles]
    hydrogens = [(2.25 * np.cos(a), 2.25 * np.sin(a), 0) for a in angles[[0, 2, 3]]]
    imidazolate = charge("CNCCN" + "HHH", ring + hydrogens)
    assert imidazolate.total_charge == -1 and imidazolate.groups == {"azolate": 1}
    # with a hydrogen on one nitrogen the ring is neutral imidazole
    imidazole = charge(
        "CNCCN" + "HHHH", [*ring, *hydrogens, (2.2 * np.cos(angles[1]), 2.2 * np.sin(angles[1]), 0)]
    )
    assert imidazole.total_charge == 0 and "azole N" in imidazole.kinds


# ------------------------------------------------------------------------- categories
def test_the_overall_category_is_the_most_severe_one():
    def results(*categories):
        return {f"check{i}": CheckResult(c, "because") for i, c in enumerate(categories)}

    assert combine(results("pass", "not_applicable")).category == "pass"
    assert combine(results("pass", "indeterminate")).category == "indeterminate"
    assert combine(results("indeterminate", "warning", "pass")).category == "warning"
    assert combine(results("warning", "fail", "indeterminate")) == CheckResult(
        "fail", "fail: check1 / warning: check0 / indeterminate: check2"
    )
    assert combine(results("not_applicable")) == CheckResult(
        "not_applicable", "no check applies to this structure"
    )
    assert set(CATEGORIES) == {"pass", "warning", "fail", "indeterminate", "not_applicable"}
    with pytest.raises(ValueError, match="unknown category"):
        CheckResult("ok", "x")
    with pytest.raises(ValueError, match="needs a reason"):
        CheckResult("pass", " ")
    with pytest.raises(ValueError, match="must not contain"):
        CheckResult("pass", "a; b")
