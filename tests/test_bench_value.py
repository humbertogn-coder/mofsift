"""The study of what a relaxation adds (``benchmarks/mof45/relaxation_value.py``) and the count of the
data that could train a potential (``finetuning_inventory.py``): their measures, on made-up structures."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ase import Atoms

from bench_helpers import ROOT, reference_checkout  # puts benchmarks/mof45 on the path

import finetuning_inventory as inventory  # isort: skip
import relaxation_value as value  # isort: skip

DATA_DOCS = ROOT / "docs" / "data"


def chain(shift=0.0, cell=5.6):
    atoms = Atoms("C4", positions=[[shift + 1.4 * i, 5, 5] for i in range(4)], cell=[5.6, 10, 10], pbc=True)
    atoms.set_cell([cell, 10, 10], scale_atoms=True)
    atoms.wrap()
    return atoms


def test_displacements_ignore_a_common_shift_the_cell_faces_and_a_pure_strain():
    assert value.displacement(chain(), chain(shift=3.1)) == pytest.approx((0, 0), abs=1e-9)
    assert value.displacement(chain(), chain(cell=6.0)) == pytest.approx((0, 0), abs=1e-9)
    moved = chain()
    moved.positions[0, 1] += 0.4
    rms, largest = value.displacement(chain(), moved)
    assert largest == pytest.approx(0.3) and rms == pytest.approx(np.sqrt((0.3**2 + 3 * 0.1**2) / 4))


def test_bond_errors_use_the_bonds_of_the_reference():
    reference = Atoms(
        "ZnOCH", positions=[[5, 5, 5], [6.95, 5, 5], [8.2, 5, 5], [9.3, 5, 5]], cell=[20] * 3, pbc=True
    )
    other = reference.copy()
    other.positions[0, 0] -= 0.1  # the metal bond is longer by 0.1
    other.positions[3, 0] += 0.5  # a bond of H does not count
    found = value.bond_length_errors(reference, other)
    assert found["metal"] == pytest.approx(0.1) and found["organic"] == pytest.approx(0.0, abs=1e-9)
    assert value.bond_length_errors(chain(), chain())["metal"] is None


def test_atoms_grouped_by_element_go_back_to_the_order_of_the_cif():
    cif = Atoms("OZnO", positions=[[1, 0, 0], [2, 0, 0], [3, 0, 0]], cell=[9] * 3)
    grouped = cif[[0, 2, 1]]
    back = value.in_order_of(cif, grouped)
    assert back.get_chemical_symbols() == ["O", "Zn", "O"] and np.allclose(back.positions, cif.positions)


def test_pairs_are_counted_and_a_small_sample_gives_no_number():
    rows = [{"a": 2.0 + i, "b": 1.0} for i in range(6)] + [{"a": 1.0, "b": None}]
    found = value.paired(rows, "a", "b")
    assert (found["n_pairs"], found["n_missing"], found["n_closer_after"]) == (6, 1, 6)
    assert found["mae_before"] == 4.5 and found["mean_change"] == -3.5
    low, high = found["mean_change_ci95"]
    assert low < -3.5 < high
    assert "no statistic" in value.paired(rows[:3], "a", "b")["reason"]
    gaps = [{"dft_gap_eV": g, "x": g + 0.5} for g in (1.0, 1.2, 1.5, 2.0, 2.2)] + [{"dft_gap_eV": 1.0}]
    for row in gaps:
        row.update(topology="pcu", metal="Zn", node_block="N16")
    agreement = value.gap_agreement(gaps, "x")
    assert agreement["within_node"]["spearman_after_removing_the_node_means"] == 1.0
    assert agreement["mae_eV"] == 0.5 and agreement["spearman"] == 1.0 and agreement["n_missing"] == 1


def test_frameworks_of_one_node_do_not_count_as_independent():
    """Five nodes with ten frameworks each: four nodes gain 1, one loses 1, without any scatter inside."""
    rows = [
        {"topology": "t", "metal": str(node), "node_block": "n", "a": 3.0, "b": 4.0 if node == 0 else 2.0}
        for node in range(5)
        for _ in range(10)
    ]
    found = value.paired(rows, "a", "b")
    assert found["mean_change"] == -0.6 and found["n_nodes"] == 5
    assert found["mean_change_ci95"][1] < -0.3  # fifty rows look like enough
    assert found["mean_change_ci95_by_node"][1] > 0  # five nodes are not
    one_node = [r | {"metal": "0"} for r in rows]
    assert value.paired(one_node, "a", "b")["mean_change_ci95_by_node"] is None


def test_a_number_that_only_tells_the_metals_apart_is_found_out():
    rows = [
        {"topology": "pcu", "metal": m, "node_block": m, "x": level, "dft_gap_eV": level + 0.1 * k}
        for m, level in (("Zn", 3.0), ("Cu", 1.0))
        for k in range(4)
    ]
    found = value.gap_agreement(rows, "x")
    assert found["spearman"] > 0.8 and found["within_node"]["n"] == 8
    assert found["within_node"]["spearman_after_removing_the_node_means"] is None  # no order at all
    assert found["mean_dft_gap_of_the_others_with_the_same_node"]["mae_eV"] == pytest.approx(0.1333, abs=1e-3)


def test_the_controls_are_chosen_by_net_and_size_only():
    def fact(kind, topology, n, known=True):
        return {
            "class": kind,
            "topology": topology,
            "n_atoms": n,
            "dft_structure": "repository" if known else None,
        }

    facts = {
        "bad": fact("structural", "pcu", 50, False),
        "worse": fact("structural", "pcu", 52, False),
        "near": fact("accepted", "pcu", 53),
        "nearer_without_structure": fact("accepted", "pcu", 50, False),
        "far": fact("accepted", "pcu", 90),
        "other_net": fact("accepted", "cds", 50),
    }
    assert value.controls(facts) == ["bad", "worse", "near", "far"]
    disturbed = value.perturbed(chain(), 1)
    assert np.allclose(disturbed.positions, value.perturbed(chain(), 1).positions)
    assert not np.allclose(disturbed.cell.array, chain().cell.array)


def test_the_committed_results_say_what_they_rest_on():
    result = json.loads((DATA_DOCS / "relaxation_value_mof45.json").read_text("utf-8"))
    assert result["population"]["frameworks"] == 45 and result["population"]["labels_with_dft_volume"] == 36
    assert result["population"]["by_class"] == {
        "accepted": 36,
        "structural": 5,
        "electronic": 3,
        "walltime_or_budget": 1,
    }
    assert any("DFT savings" in text for text in result["not_measured"])
    counted = json.loads((DATA_DOCS / "finetuning_inventory_mof45.json").read_text("utf-8"))
    assert counted["training_frames_available_here"] == 0
    assert set(counted["raw_output_files_in_the_repository"].values()) == {0}


def _rows(name):
    """Cells of the Markdown table after the marker ``table:NAME`` of the page."""
    page = (ROOT / "docs" / "relaxation-value.md").read_text("utf-8")
    lines = page.split(f"<!-- table:{name} -->\n")[1].splitlines()
    table = [[c.strip() for c in line.strip("|").split("|")] for line in lines[: lines.index("")]]
    return table[2:]


def test_the_page_shows_the_numbers_of_the_result_file():
    result = json.loads((DATA_DOCS / "relaxation_value_mof45.json").read_text("utf-8"))
    against, described = (
        result["geometry_against_dft"],
        result["descriptors_against_the_same_at_the_dft_geometry"],
    )
    expected = [
        (result["volume_error_pct"]["all_labels"], 2, 2),
        (against["rmsd"], 3, 3),
        (against["metal_bond_error"], 3, 3),
        (against["organic_bond_error"], 3, 3),
        (described["pld"], 2, 2),
        (described["lcd"], 2, 2),
    ]
    for cells, (found, digits, _) in zip(_rows("geometry"), expected, strict=True):
        assert int(cells[1]) == found["n_pairs"], cells
        assert float(cells[2]) == pytest.approx(found["mae_before"], abs=0.51 * 10**-digits), cells
        assert float(cells[3]) == pytest.approx(found["mae_after"], abs=0.51 * 10**-digits), cells
        change, interval = cells[4].split(" (")
        shown = [float(change), *map(float, interval.strip(")").split(" to "))]
        wanted = [found["mean_change"], *found["mean_change_ci95"]]
        assert shown == pytest.approx(wanted, abs=0.51 * 10**-digits), cells
        assert cells[5] == f"{found['n_closer_after']} of {found['n_pairs']}"
        between_nodes = [float(x) for x in cells[6].strip("*").split(" to ")]
        assert between_nodes == pytest.approx(found["mean_change_ci95_by_node"], abs=0.51 * 10**-digits), (
            cells
        )
        assert found["n_nodes"] == 6
    pld = described["pld"]["mean_change_ci95_by_node"]
    assert pld[0] < 0 < pld[1], "the page says that the PLD does not improve in general"
    nodes = list(result["volume_error_pct"]["by_node_after_seeing_the_data"].values())
    shown = sorted((int(n), float(a), float(b)) for _, n, a, b in _rows("nodes"))
    wanted = sorted((v["n_pairs"], *(round(x, 2) for x in v["mean_abs_errors"])) for v in nodes)
    for one, other in zip(shown, wanted, strict=True):
        assert one == pytest.approx(other, abs=0.011)
    probes = {p["id"]: p for p in result["probes"]["structural_failures"]}
    for name, dft, start, disturbed, end, energy in _rows("collapses"):
        probe = probes.pop(name.strip("`"))
        change = probe["volume_change_pct"]
        numbers = [float(t.split()[0]) for t in (dft, start, disturbed, end, energy)]
        assert numbers == pytest.approx(
            [
                change["dft"],
                change["potential_from_as_assembled"],
                change["potential_from_disturbed_starts"][0],
                change["potential_from_the_dft_geometry"],
                probe["energy_above_the_minimum_found_from_as_assembled_meV_per_atom"][
                    "relaxed_from_the_dft_geometry"
                ],
            ],
            abs=0.051,
        )
    assert not probes
    gaps = result["xtb_gap_against_the_dft_gap"]
    for cells, (shell, spin) in zip(
        _rows("xtb"),
        (("closed_shell", "high_spin"), ("open_shell", "high_spin"), ("open_shell", "low_spin")),
        strict=True,
    ):
        before, after = gaps[shell][f"{spin}_as_assembled"], gaps[shell][f"{spin}_relaxed"]
        assert int(cells[1]) == before["n_pairs"] == after["n_pairs"] and after["n_missing"] == 0
        wanted = [before["mae_eV"], after["mae_eV"], before["spearman"], after["spearman"]]
        assert [float(c) for c in cells[2:]] == pytest.approx(wanted, abs=0.0051)


def test_the_second_engine_started_from_the_same_place():
    one, two = (
        json.loads((DATA_DOCS / f"relaxation_value_mof45{suffix}.json").read_text("utf-8"))
        for suffix in ("", "_chgnet_d3")
    )
    assert two["engine"] == "chgnet_d3" and one["protocol"] == two["protocol"]
    for result in (one, two):
        assert result["population"]["relaxed"] == 45
        assert result["structural_failures"]["flagged"]["relax_pass_false"]["k"] == 0

    def found(result, name):
        if name == "volume":
            return result["volume_error_pct"]["all_labels"]
        return {
            **result["geometry_against_dft"],
            **result["descriptors_against_the_same_at_the_dft_geometry"],
        }[name]

    for cells, name in zip(_rows("d3"), ("volume", "rmsd", "metal_bond_error", "pld", "lcd"), strict=True):
        a, b = found(one, name), found(two, name)
        assert a["mae_before"] == b["mae_before"] and int(cells[1]) == a["n_pairs"]
        digits = len(cells[2].split(".")[1])
        wanted = [a["mae_before"], a["mae_after"], b["mae_after"]]
        assert [float(c) for c in cells[2:]] == pytest.approx(wanted, abs=0.51 * 10**-digits), name


@pytest.mark.reference
def test_the_inventory_is_that_of_the_reference_repository():
    import import_mof45 as source

    paths = (*source.NEEDED_PATHS, "runs")
    tree = source.ArchiveTree(reference_checkout(), source.DEFAULT_COMMIT, paths)
    committed = json.loads((DATA_DOCS / "finetuning_inventory_mof45.json").read_text("utf-8"))
    assert json.loads(json.dumps(inventory.inventory(tree))) == committed
