"""Periodic dimensionality: the method, its invariances, the policies and the qc columns."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from ase import Atoms

import periodic_structures as ps
from conftest import methane, write_cif
from mofsift import generate, qc
from mofsift.config import ConfigError, DimensionalityConfig, QCConfig, parse_config
from mofsift.describe import relax
from mofsift.qc import check_atoms
from mofsift.qc.dimensionality import (
    analyse,
    analyse_atoms,
    assess,
    lattice_basis,
    periodic_bonds,
    saturation_index,
)

# name: (builder, label, rank, periodic networks, finite components, interpenetration candidate)
EXPECTED = {
    "benzene in a box": (ps.benzene_box, "0D", 0, 0, 1, False),
    "polyethylene chain": (ps.polyethylene, "1D", 1, 1, 0, False),
    "graphene": (ps.graphene_sheet, "2D", 2, 1, 0, False),
    "graphite": (ps.graphite, "2D", 2, 2, 0, False),
    "copper slab with vacuum": (ps.copper_slab, "2D", 2, 1, 0, False),
    "diamond": (ps.diamond, "3D", 3, 1, 0, False),
    "lonsdaleite": (ps.lonsdaleite, "3D", 3, 1, 0, False),
    "cyanide framework": (ps.cyanide_framework, "3D", 3, 1, 0, False),
    "two interpenetrated frameworks": (ps.interpenetrated, "3D", 3, 2, 0, True),
    "the same in the primitive cell": (ps.interpenetrated_primitive, "3D", 3, 2, 0, True),
    "framework with a guest": (ps.framework_with_guest, "0D+3D", 3, 1, 1, False),
    "framework with a chain": (ps.framework_with_chain, "1D+3D", 3, 2, 0, True),
}


def _facts(result):
    return (
        result.label,
        result.periodic_rank,
        result.n_periodic_networks,
        result.n_finite_components,
        result.interpenetration_candidate,
    )


# ------------------------------------------------------------ the integer algebra
def test_lattice_basis_is_the_hermite_normal_form():
    # the same lattice from three sets of generators: all points (x, y, 0) with x + y even
    for generators in ([(1, 1, 0), (1, -1, 0)], [(2, 0, 0), (1, 1, 0)], [(0, 2, 0), (1, -1, 0), (3, 1, 0)]):
        assert lattice_basis(generators) == ((1, 1, 0), (0, 2, 0))
    assert lattice_basis([]) == () and lattice_basis([(0, 0, 0)]) == ()
    assert lattice_basis([(0, 0, -3)]) == ((0, 0, 3),)
    assert lattice_basis([(4, 0, 0), (6, 0, 0), (0, 3, 3)]) == ((2, 0, 0), (0, 3, 3))  # gcd(4, 6) = 2
    assert lattice_basis([(1, 0, 0), (0, 1, 0), (0, 0, 1), (5, -7, 2)]) == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    # entries above a pivot are reduced into [0, pivot)
    assert lattice_basis([(1, 5, 0), (0, 3, 0)]) == ((1, 2, 0), (0, 3, 0))
    big = 10**30  # Python integers: no overflow
    assert lattice_basis([(big, 0, 0), (big + 1, 0, 0)]) == ((1, 0, 0),)
    with pytest.raises(ValueError, match="three integer components"):
        lattice_basis([(1, 2)])


def test_saturation_index_counts_the_copies_of_a_network():
    assert saturation_index(()) == 1
    assert saturation_index(((1, 2, 3),)) == 1 and saturation_index(((2, 4, 6),)) == 2
    assert saturation_index(((1, 0, 0), (0, 1, 0))) == 1
    assert saturation_index(((1, 1, 0), (0, 2, 0))) == 2  # the checkerboard: half of the points of the plane
    assert saturation_index(((1, 0, 0), (0, 1, 0), (0, 0, 1))) == 1
    assert saturation_index(((2, 0, 0), (0, 2, 0), (0, 0, 2))) == 8
    assert saturation_index(lattice_basis([(-1, 1, 1), (1, -1, 1), (1, 1, -1)])) == 4  # fcc in a cubic cell


def test_rank_and_multiplicity_from_a_bond_list():
    # one atom bonded to its own images: the offsets are the translations of the network
    chain = analyse(1, [0], [0], [(1, 0, 0)])
    assert _facts(chain) == ("1D", 1, 1, 0, False) and chain.components[0].basis == ((1, 0, 0),)
    sheet = analyse(1, [0, 0], [0, 0], [(1, 0, 0), (0, 1, 0)])
    assert _facts(sheet) == ("2D", 2, 1, 0, False)
    cubic = analyse(1, [0, 0, 0], [0, 0, 0], [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    assert _facts(cubic) == ("3D", 3, 1, 0, False)
    # bonded only to every second image along x: two nets that pass through each other
    doubled = analyse(1, [0, 0, 0], [0, 0, 0], [(2, 0, 0), (0, 1, 0), (0, 0, 1)])
    assert _facts(doubled) == ("3D", 3, 2, 0, True) and doubled.components[0].multiplicity == 2
    # a ring that closes inside the cell is finite, whatever cells its bonds visit on the way
    ring = analyse(3, [0, 1, 2], [1, 2, 0], [(1, 0, 0), (0, 1, 0), (-1, -1, 0)])
    assert _facts(ring) == ("0D", 0, 0, 1, False)
    # the same ring closed one cell further along z is a chain along z
    helix = analyse(3, [0, 1, 2], [1, 2, 0], [(1, 0, 0), (0, 1, 0), (-1, -1, 1)])
    assert _facts(helix) == ("1D", 1, 1, 0, False) and helix.components[0].basis == ((0, 0, 1),)
    # a bond listed in one direction, in both, or twice gives the same answer
    assert analyse(2, [0, 1], [1, 0], [(0, 0, 0), (1, 0, 0)]) == analyse(
        2, [0, 1, 1, 0, 0], [1, 0, 0, 1, 1], [(0, 0, 0), (1, 0, 0), (0, 0, 0), (-1, 0, 0), (0, 0, 0)]
    )


@pytest.mark.parametrize(
    "first, second, networks, flagged",
    [
        ([(1, 0, 0), (0, 1, 0), (0, 0, 1)], [(1, 0, 0), (0, 1, 0), (0, 0, 1)], 2, True),  # two frameworks
        ([(1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 0, 1)], 2, True),  # a chain through a framework
        ([(1, 0, 0), (0, 1, 0)], [(0, 1, 0), (0, 0, 1)], 2, True),  # inclined sheets
        ([(1, 0, 0), (0, 1, 0)], [(1, 0, 0), (0, 1, 0)], 2, False),  # parallel sheets: stacked, or not
        # parallel sheets, the second with twice the period along x: it stands for two sheets in one plane
        ([(1, 0, 0), (0, 1, 0)], [(2, 0, 0), (0, 1, 0)], 3, False),
        ([(1, 0, 0), (0, 1, 0)], [(0, 0, 1)], 2, True),  # a chain through the sheets
        ([(1, 0, 0), (0, 1, 0)], [(1, 1, 0)], 2, False),  # a chain that lies in the plane of the sheets
        ([(1, 0, 0)], [(0, 1, 0)], 2, False),  # crossed chains need not touch each other
        ([(1, 0, 0), (0, 1, 0), (0, 0, 1)], [], 1, False),  # a framework and a molecule
    ],
)
def test_interpenetration_candidate_needs_translations_that_span_three_dimensions(
    first, second, networks, flagged
):
    # atom 0 and atom 1 are not bonded to each other; each is bonded to its own images
    pairs = [(0, s) for s in first] + [(1, s) for s in second]
    result = analyse(2, [a for a, _ in pairs], [a for a, _ in pairs], [s for _, s in pairs])
    assert result.interpenetration_candidate is flagged
    assert result.n_periodic_networks == networks and result.n_finite_components == (not second)


def test_three_sets_of_crossed_chains_are_not_flagged():
    result = analyse(3, [0, 1, 2], [0, 1, 2], [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    assert _facts(result) == ("1D", 1, 3, 0, False)


# ----------------------------------------------------------- representative structures
@pytest.mark.parametrize("name", EXPECTED)
def test_representative_structures(name):
    build, *facts = EXPECTED[name]
    assert _facts(analyse_atoms(build())) == tuple(facts)


def test_every_bond_of_the_framework_crosses_the_cell_boundary_in_its_direction():
    atoms = ps.cyanide_framework()
    i, j, d, offsets = periodic_bonds(atoms, 1.2)
    assert len(i) == 18  # 9 bonds, each in both directions: Fe-C, C-N and N-Fe along x, y and z
    crossing = {tuple(s) for a, b, s in zip(i.tolist(), j.tolist(), offsets.tolist(), strict=True) if a < b}
    assert crossing == {(0, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, -1)}  # N to the Fe of the next cell
    assert sorted({round(float(x), 2) for x in d}) == [1.16, 1.9, 2.0]
    result = analyse_atoms(atoms)
    assert result.components[0].basis == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    # without the three bonds across the faces nothing is periodic
    inside = (offsets == 0).all(axis=1)
    assert _facts(analyse(7, i[inside], j[inside], offsets[inside])) == ("0D", 0, 0, 1, False)


def test_degenerate_inputs():
    one = Atoms("C", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    assert _facts(analyse_atoms(one)) == ("0D", 0, 0, 1, False)
    apart = Atoms("C2", positions=[[0, 0, 0], [5, 5, 5]], cell=[10, 10, 10], pbc=True)
    assert _facts(analyse_atoms(apart)) == ("0D", 0, 0, 2, False)
    assert _facts(analyse(4, [], [], np.zeros((0, 3), dtype=int))) == ("0D", 0, 0, 4, False)
    # one atom in a cell so small that it is bonded to its own images in every direction
    packed = Atoms("C", positions=[[0, 0, 0]], cell=[1.5, 1.5, 1.5], pbc=True)
    assert _facts(analyse_atoms(packed)) == ("3D", 3, 1, 0, False)
    with pytest.raises(ValueError, match="at least one atom"):
        analyse(0, [], [], [])
    with pytest.raises(ValueError, match="the structure has 2 atoms"):
        analyse(2, [0], [2], [(0, 0, 0)])


# ------------------------------------------------------------------- invariances
@pytest.mark.parametrize("name", EXPECTED)
def test_the_result_does_not_depend_on_how_the_crystal_is_written_down(name):
    build, label, rank, networks, finite, flagged = EXPECTED[name]
    atoms = build()
    moved = atoms.copy()
    moved.positions += [0.37, -1.91, 12.3]  # a rigid translation; atoms leave the cell
    wrapped = moved.copy()
    wrapped.wrap()
    for other in (ps.reordered(atoms), ps.lattice_shifted(atoms), ps.sheared(atoms), moved, wrapped):
        assert _facts(analyse_atoms(other)) == (label, rank, networks, finite, flagged)
    # a supercell: rank, label and flag stay; frameworks keep their number, the rest is counted per cell
    big = analyse_atoms(ps.supercell(atoms))
    assert (big.label, big.periodic_rank, big.interpenetration_candidate) == (label, rank, flagged)
    if rank == 3 and label == "3D":
        assert big.n_periodic_networks == networks
    diagonal = analyse_atoms(atoms.repeat((2, 2, 2)))
    assert (diagonal.label, diagonal.periodic_rank) == (label, rank)
    assert diagonal.n_finite_components == 8 * finite


def test_primitive_and_conventional_cells_agree():
    from ase.build import bulk

    for symbol, lattice, a in (("C", "diamond", 3.567), ("Cu", "fcc", 3.61), ("Fe", "bcc", 2.87)):
        primitive = analyse_atoms(bulk(symbol, lattice, a=a))
        conventional = analyse_atoms(bulk(symbol, lattice, a=a, cubic=True))
        assert _facts(primitive) == _facts(conventional) == ("3D", 3, 1, 0, False)
    # two nets related by the centring translation: two components in the conventional cell, one
    # component that stands for two nets in the primitive cell
    conventional, primitive = (
        analyse_atoms(ps.interpenetrated()),
        analyse_atoms(ps.interpenetrated_primitive()),
    )
    assert [c.multiplicity for c in conventional.components] == [1, 1]
    assert [c.multiplicity for c in primitive.components] == [2]
    assert _facts(conventional) == _facts(primitive) == ("3D", 3, 2, 0, True)


def test_the_components_do_not_depend_on_the_order_of_the_atoms():
    atoms = ps.framework_with_guest()
    order = np.random.default_rng(3).permutation(len(atoms))
    first, second = analyse_atoms(atoms), analyse_atoms(atoms[order])
    as_sets = lambda result, back: sorted(  # noqa: E731
        (sorted(int(back[a]) for a in c.atoms), c.rank, c.multiplicity, c.basis) for c in result.components
    )
    assert as_sets(first, np.arange(len(atoms))) == as_sets(second, order)


# ------------------------------------- comparison with established implementations
def _ase_histogram(n_atoms, i, j, offsets):
    """Number of components of rank 0, 1, 2, 3 from ASE's rank determination algorithm."""
    from ase.geometry.dimensionality.rank_determination import RDA

    rda = RDA(n_atoms)
    for a, b, s in zip(i, j, offsets, strict=True):
        rda.insert_bond(int(a), int(b), tuple(int(x) for x in s))
    return tuple(rda.check())


def _pymatgen_ranks(n_atoms, i, j, offsets):
    """Rank of every component from pymatgen's implementation of the same algorithm."""
    from pymatgen.analysis.dimensionality import get_structure_components
    from pymatgen.analysis.graphs import StructureGraph
    from pymatgen.core import Lattice, Structure

    # the positions play no part in the algorithm: any structure with the right number of sites will do
    structure = Structure(Lattice.cubic(10.0), ["C"] * n_atoms, np.random.default_rng(0).random((n_atoms, 3)))
    edges = {}
    for a, b, s in zip(i, j, offsets, strict=True):
        edges[(int(a), int(b), (0, 0, 0), tuple(int(x) for x in s))] = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = StructureGraph.from_edges(structure, edges)
        return sorted(int(c["dimensionality"]) for c in get_structure_components(graph))


def _once(i, j, offsets):
    """Each bond of a list that holds both directions, once."""
    keep = [
        k
        for k, (a, b, s) in enumerate(zip(i, j, offsets, strict=True))
        if a < b or (a == b and tuple(s) > (0, 0, 0))
    ]
    return [i[k] for k in keep], [j[k] for k in keep], [offsets[k] for k in keep]


@pytest.mark.parametrize("name", EXPECTED)
def test_ranks_agree_with_ase_and_pymatgen_on_the_same_bonds(name):
    atoms = EXPECTED[name][0]()
    i, j, _, offsets = periodic_bonds(atoms, 1.2)
    i, j, offsets = _once(i.tolist(), j.tolist(), offsets.tolist())
    ours = sorted(c.rank for c in analyse(len(atoms), i, j, offsets).components)
    assert _pymatgen_ranks(len(atoms), i, j, offsets) == ours
    assert _ase_histogram(len(atoms), i, j, offsets) == tuple(ours.count(rank) for rank in range(4))


def test_ranks_agree_with_ase_and_pymatgen_on_random_bond_graphs():
    rng = np.random.default_rng(20261224)
    seen = set()
    for _ in range(150):
        n_atoms = int(rng.integers(1, 6))
        n_bonds = int(rng.integers(0, 7))
        i = rng.integers(0, n_atoms, n_bonds).tolist()
        j = rng.integers(0, n_atoms, n_bonds).tolist()
        offsets = rng.integers(-2, 3, (n_bonds, 3)).tolist()
        bonds = {  # no bond of an atom with itself in the same cell, and no bond twice
            (a, b, tuple(s)) for a, b, s in zip(i, j, offsets, strict=True) if a != b or any(s)
        }
        bonds = sorted(b for b in bonds if (b[1], b[0], tuple(-x for x in b[2])) not in bonds or b[0] <= b[1])
        i, j, offsets = [b[0] for b in bonds], [b[1] for b in bonds], [b[2] for b in bonds]
        ours = sorted(c.rank for c in analyse(n_atoms, i, j, offsets).components)
        assert _pymatgen_ranks(n_atoms, i, j, offsets) == ours, bonds
        # ASE: the ranks that occur agree; its number of components does not always (see the next test)
        histogram = _ase_histogram(n_atoms, i, j, offsets)
        assert {rank for rank in range(4) if histogram[rank]} == set(ours), bonds
        seen.update(ours)
    assert seen == {0, 1, 2, 3}  # the sample holds every rank


def test_where_the_established_implementations_differ_by_design():
    # They give one rank per component of the cell. Two nets in a primitive cell are one such
    # component of rank 3: only the multiplicity shows that there are two.
    atoms = ps.interpenetrated_primitive()
    i, j, _, offsets = periodic_bonds(atoms, 1.2)
    i, j, offsets = _once(i.tolist(), j.tolist(), offsets.tolist())
    assert _pymatgen_ranks(7, i, j, offsets) == [3] and _ase_histogram(7, i, j, offsets) == (0, 0, 0, 1)
    ours = analyse(7, i, j, offsets)
    assert [c.rank for c in ours.components] == [3] and ours.n_periodic_networks == 2

    # ASE starts from the atoms joined inside the cell and merges what its search finds to be
    # connected through the boundary. On a graph without a bond inside the cell it can leave
    # apart atoms that belong to one network. Here every translation maps the network onto
    # itself (the basis is the identity), so there is one network; a search of the infinite
    # graph confirms it, and ASE reports two components of rank 3.
    bonds = [
        (0, 0, (-1, 2, 0)),
        (0, 2, (1, 1, 0)),
        (2, 0, (-2, -2, 1)),
        (2, 1, (1, 2, -2)),
        (2, 2, (-2, 0, 1)),
        (2, 2, (0, -2, -1)),
    ]
    i, j, offsets = [b[0] for b in bonds], [b[1] for b in bonds], [b[2] for b in bonds]
    ours = analyse(3, i, j, offsets)
    assert _facts(ours) == ("3D", 3, 1, 0, False)
    assert ours.components[0].basis == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    assert _pymatgen_ranks(3, i, j, offsets) == [3]
    assert _ase_histogram(3, i, j, offsets) == (0, 0, 0, 2)
    neighbours = {0: [], 1: [], 2: []}
    for a, b, s in bonds:
        neighbours[a].append((b, s))
        neighbours[b].append((a, tuple(-x for x in s)))
    reached, queue = {(0, (0, 0, 0))}, [(0, (0, 0, 0))]
    while queue:  # every image within 8 cells of the origin that is bonded, along some path, to atom 0
        a, t = queue.pop()
        for b, s in neighbours[a]:
            node = (b, (t[0] + s[0], t[1] + s[1], t[2] + s[2]))
            if node not in reached and max(abs(x) for x in node[1]) <= 8:
                reached.add(node)
                queue.append(node)
    assert {(1, (0, 0, 0)), (2, (0, 0, 0)), (0, (1, 0, 0)), (0, (0, 1, 0)), (0, (0, 0, 1))} <= reached


# ---------------------------------------------------------------------- policies
def test_default_policy_accepts_sheets_and_frameworks_only():
    verdict = {name: check_atoms(build()).passed for name, (build, *_) in EXPECTED.items()}
    assert verdict == {
        "benzene in a box": False,
        "polyethylene chain": False,
        "graphene": True,
        "graphite": True,  # stacked sheets are how every layered material is built
        "copper slab with vacuum": True,
        "diamond": True,
        "lonsdaleite": True,
        "cyanide framework": True,
        "two interpenetrated frameworks": True,  # interpenetration is allowed by default
        "the same in the primitive cell": True,
        "framework with a guest": False,  # a detached fragment fails by default
        "framework with a chain": False,  # a 1D network is not an accepted dimension
    }
    result = check_atoms(ps.benzene_box())
    assert result.reasons == ["0D: 1 finite component(s) and no periodic network; accepted: 2D, 3D"]
    assert result.dimensionality_pass is False and result.dimensionality_reason == result.reasons[0]
    assert check_atoms(ps.polyethylene()).reasons == ["1D bonded network (chain); accepted: 2D, 3D"]
    assert check_atoms(ps.framework_with_guest()).reasons == [
        "1 finite component(s) next to the periodic network (guest molecules or detached fragments)"
    ]
    assert check_atoms(ps.framework_with_chain()).reasons == [
        "1 1D network(s) next to the 3D network; accepted: 2D, 3D"
    ]
    good = check_atoms(ps.diamond())
    assert (good.dimensionality, good.periodic_rank, good.n_periodic_networks) == ("3D", 3, 1)
    assert good.dimensionality_pass is True and good.dimensionality_reason is None


def test_accepted_dimensions():
    only_3d = QCConfig(dimensionality={"accepted_dimensions": [3]})
    assert check_atoms(ps.diamond(), only_3d).passed
    assert check_atoms(ps.graphene_sheet(), only_3d).reasons == ["2D bonded network (sheet); accepted: 3D"]
    everything = QCConfig(dimensionality={"accepted_dimensions": [0, 1, 2, 3]})
    for build, *_ in EXPECTED.values():
        if build is not ps.framework_with_guest:  # the guest is a matter of guest_policy
            assert check_atoms(build(), everything).passed
    # with chains accepted, a chain through a framework is an interpenetration candidate and nothing more
    chains_too = QCConfig(dimensionality={"accepted_dimensions": [1, 3]})
    threaded = check_atoms(ps.framework_with_chain(), chains_too)
    assert threaded.passed and threaded.interpenetration_candidate is True
    # molecules accepted: several molecules are a molecular crystal, not a framework with guests
    molecular = QCConfig(dimensionality={"accepted_dimensions": [0]})
    two = methane() + methane(center=(2.0, 2.0, 2.0))
    assert check_atoms(two, molecular).passed and check_atoms(two, molecular).n_finite_components == 2
    assert check_atoms(ps.diamond(), molecular).reasons == ["3D bonded network (framework); accepted: 0D"]


def test_guest_policy():
    atoms = ps.framework_with_guest()
    text = "1 finite component(s) next to the periodic network (guest molecules or detached fragments)"
    fail = check_atoms(atoms, QCConfig(dimensionality={"guest_policy": "fail"}))
    assert not fail.passed and fail.dimensionality_pass is False and fail.dimensionality_reason == text
    report = check_atoms(atoms, QCConfig(dimensionality={"guest_policy": "report"}))
    assert report.passed and report.reasons == [] and report.dimensionality_pass is True
    assert report.dimensionality_reason == f"note: {text}"
    ignore = check_atoms(atoms, QCConfig(dimensionality={"guest_policy": "ignore"}))
    assert ignore.passed and ignore.dimensionality_pass is True and ignore.dimensionality_reason is None
    for result in (fail, report, ignore):  # the facts are the same under every policy
        assert (result.dimensionality, result.n_finite_components, result.n_components) == ("0D+3D", 1, 2)
    # a single atom without a bond is a finite component as well
    lone = ps.cyanide_framework()
    lone.append("O")
    lone.positions[-1] = [2.53, 2.53, 2.53]
    result = check_atoms(lone)
    assert result.n_isolated_atoms == 1 and result.n_finite_components == 1 and not result.passed


def test_allow_interpenetration():
    strict = QCConfig(dimensionality={"allow_interpenetration": False})
    for build in (ps.interpenetrated, ps.interpenetrated_primitive):
        assert check_atoms(build()).passed
        refused = check_atoms(build(), strict)
        assert refused.reasons == ["interpenetration candidate: 2 periodic networks (3D)"]
        assert refused.interpenetration_candidate is True and refused.dimensionality_pass is False
    # stacked sheets are not a candidate, so the key does not touch them
    assert check_atoms(ps.graphite(), strict).passed
    assert check_atoms(ps.graphite(), strict).interpenetration_candidate is False


def test_assess_reports_every_reason_at_once():
    # a chain and a molecule next to two frameworks, with everything refused
    pairs = [(0, (1, 0, 0)), (0, (0, 1, 0)), (0, (0, 0, 1))]
    pairs += [(1, (1, 0, 0)), (1, (0, 1, 0)), (1, (0, 0, 1)), (2, (0, 0, 1))]
    result = analyse(4, [a for a, _ in pairs], [a for a, _ in pairs], [s for _, s in pairs])
    assert _facts(result) == ("0D+1D+3D", 3, 3, 1, True)
    cfg = DimensionalityConfig(accepted_dimensions=[3], allow_interpenetration=False)
    reasons, notes = assess(result, cfg)
    assert reasons == [
        "1 1D network(s) next to the 3D network; accepted: 3D",
        "interpenetration candidate: 3 periodic networks (0D+1D+3D)",
        "1 finite component(s) next to the periodic network (guest molecules or detached fragments)",
    ]
    assert notes == []
    # with fragments=False only the rank of the main network is judged
    assert assess(result, cfg, fragments=False) == ([], [])
    assert assess(result, DimensionalityConfig(accepted_dimensions=[2]), fragments=False) == (
        ["3D bonded network (framework); accepted: 2D"],
        [],
    )


# ------------------------------------------- the key of earlier versions, and switching off
def test_require_single_framework_true_keeps_its_strict_meaning():
    strict = QCConfig(require_single_framework=True)
    for build, count in ((ps.graphite, 2), (ps.interpenetrated, 2), (ps.framework_with_guest, 2)):
        result = check_atoms(build(), strict)
        assert result.reasons == [f"{count} connected components"]
        assert result.dimensionality_pass is True  # the dimension is accepted; the count is what fails
    assert check_atoms(ps.diamond(), strict).passed
    # the dimensionality is judged as well: a molecule in a box no longer passes
    assert check_atoms(ps.benzene_box(), strict).reasons == [
        "0D: 1 finite component(s) and no periodic network; accepted: 2D, 3D"
    ]
    # guest_policy and allow_interpenetration cannot relax the strict rule
    lenient = QCConfig(
        require_single_framework=True,
        dimensionality={"guest_policy": "ignore", "allow_interpenetration": True},
    )
    assert check_atoms(ps.framework_with_guest(), lenient).reasons == ["2 connected components"]


def test_require_single_framework_false_keeps_its_lenient_meaning():
    lenient = QCConfig(require_single_framework=False)
    for build in (ps.graphite, ps.interpenetrated, ps.framework_with_guest, ps.framework_with_chain):
        result = check_atoms(build(), lenient)
        assert result.passed and result.dimensionality_pass is True and result.dimensionality_reason is None
    # ... whatever the new keys say about fragments and interpenetration
    both = QCConfig(
        require_single_framework=False,
        dimensionality={"guest_policy": "fail", "allow_interpenetration": False},
    )
    assert (
        check_atoms(ps.framework_with_guest(), both).passed and check_atoms(ps.interpenetrated(), both).passed
    )
    # the dimension of the main network is still judged
    assert not check_atoms(ps.benzene_box(), lenient).passed


def test_switched_off_gives_the_behaviour_of_the_previous_version():
    off = QCConfig(dimensionality={"enabled": False})
    assert off.fragment_rule() == "single" and QCConfig().fragment_rule() == "policies"
    assert QCConfig(require_single_framework=False).fragment_rule() == "none"
    assert (
        QCConfig(require_single_framework=True, dimensionality={"enabled": False}).fragment_rule() == "single"
    )
    for build in (
        ps.benzene_box,
        ps.polyethylene,
        ps.graphene_sheet,
        ps.diamond,
    ):  # the audit: all four passed
        result = check_atoms(build(), off)
        assert result.passed
        # nothing was computed, so nothing is reported
        assert result.dimensionality is None and result.periodic_rank is None
        assert result.n_periodic_networks is None and result.n_finite_components is None
        assert result.interpenetration_candidate is None
        assert result.dimensionality_pass is None and result.dimensionality_reason is None
    for build in (ps.graphite, ps.interpenetrated, ps.framework_with_guest):  # and these three failed
        assert check_atoms(build(), off).reasons == ["2 connected components"]
    none = QCConfig(require_single_framework=False, dimensionality={"enabled": False})
    assert check_atoms(ps.framework_with_guest(), none).passed


def test_config_keys_are_validated(minimal_dict):
    cfg = parse_config(minimal_dict)
    dim = cfg.qc.dimensionality
    assert (dim.enabled, dim.accepted_dimensions, dim.allow_interpenetration, dim.guest_policy) == (
        True,
        [2, 3],
        True,
        "fail",
    )
    assert cfg.qc.require_single_framework is None
    for value, message in (
        ([], "give at least one dimension"),
        ([3, 3], "each dimension may appear once"),
        ([4], r"qc\.dimensionality\.accepted_dimensions"),
    ):
        minimal_dict["qc"] = {"dimensionality": {"accepted_dimensions": value}}
        with pytest.raises(ConfigError, match=message):
            parse_config(minimal_dict)
    minimal_dict["qc"] = {"dimensionality": {"guest_policy": "keep"}}
    with pytest.raises(ConfigError, match=r"qc\.dimensionality\.guest_policy"):
        parse_config(minimal_dict)
    # a config written for an earlier version is still valid, and a dump of a config reads back
    minimal_dict["qc"] = {"require_single_framework": True}
    assert parse_config(minimal_dict).qc.fragment_rule() == "single"
    assert parse_config(cfg.model_dump(mode="json")) == cfg


# ------------------------------------------------------------------ valence rules
def test_a_carbon_between_a_non_metal_and_a_metal_is_complete():
    # the audit: the carbon of a cyanide bridge failed with "fewer than 2 ... non-metal neighbours"
    result = check_atoms(ps.cyanide_framework())
    assert result.passed and result.n_bad_c == 0
    chain = Atoms("FeCN", positions=[[0, 0, 0], [1.9, 0, 0], [3.06, 0, 0]], cell=[5.06, 12, 12], pbc=True)
    result = check_atoms(chain, QCConfig(dimensionality={"accepted_dimensions": [1]}))
    assert result.passed and result.n_bad_c == 0 and result.dimensionality == "1D"
    # a carbon with one neighbour and no metal is still incomplete, and so is one between two metals
    lone = Atoms("CN", positions=[[5, 5, 5], [6.16, 5, 5]], cell=[10, 10, 10], pbc=True)
    assert check_atoms(lone).n_bad_c == 1
    between = Atoms("ZnCZn", positions=[[3.1, 5, 5], [5, 5, 5], [6.9, 5, 5]], cell=[10, 10, 10], pbc=True)
    assert check_atoms(between).n_bad_c == 1


def test_a_metal_near_a_hydrogen_is_a_contact_unless_it_is_closer_than_a_bond():
    # the audit: CH4 with K placed 2.7 A from one H failed (the K-H cutoff is 1.2 x 2.34 = 2.81 A)
    molecular = QCConfig(dimensionality={"accepted_dimensions": [0]})
    atoms = methane()
    direction = (atoms.positions[1] - atoms.positions[0]) / np.linalg.norm(
        atoms.positions[1] - atoms.positions[0]
    )
    near = atoms.copy()
    near.append("K")
    near.positions[-1] = atoms.positions[1] + 2.7 * direction
    result = check_atoms(near, molecular)
    assert result.passed and result.n_bad_h == 0 and result.n_components == 1  # still one bonded piece
    # closer than the sum of the covalent radii (2.34 A) it counts as a second bond of the hydrogen
    close = atoms.copy()
    close.append("K")
    close.positions[-1] = atoms.positions[1] + 2.2 * direction
    assert check_atoms(close, molecular).n_bad_h == 1
    # a hydrogen bonded to one metal and nothing else is accepted, as before; between two metals it is not
    hydride = Atoms("ZnH", positions=[[5, 5, 5], [6.6, 5, 5]], cell=[10, 10, 10], pbc=True)
    assert check_atoms(hydride, molecular).n_bad_h == 0
    bridge = Atoms("ZnHZn", positions=[[3.4, 5, 5], [5, 5, 5], [6.6, 5, 5]], cell=[10, 10, 10], pbc=True)
    assert check_atoms(bridge, molecular).n_bad_h == 1
    # no hydrogen at all is not a failure of the valence rule
    bare = ps.benzene_box()
    del bare[[a.index for a in bare if a.symbol == "H"]]
    assert check_atoms(bare, molecular).passed


# --------------------------------------------------------------------- the stage
@pytest.fixture
def mixed_cifs(tmp_path):
    folder = tmp_path / "cifs"
    write_cif(folder / "diamond.cif", ps.diamond())
    write_cif(folder / "graphite.cif", ps.graphite())
    write_cif(folder / "benzene.cif", ps.benzene_box())
    write_cif(folder / "guest.cif", ps.framework_with_guest())
    write_cif(folder / "twofold.cif", ps.interpenetrated())
    return folder


def _qc_table(folder, workdir, **qc_keys):
    cfg = parse_config(
        {"project": "t", "generate": {"source": "cifs", "cif_dir": str(folder)}, "qc": qc_keys}
    )
    return qc.run(generate.run(cfg, workdir).table, cfg, workdir).set_index("name")


def test_the_stage_writes_the_columns_and_qc_pass_follows_them(tmp_path, mixed_cifs):
    t = _qc_table(mixed_cifs, tmp_path / "work")
    assert t["qc_dimensionality"].to_dict() == {
        "benzene": "0D",
        "diamond": "3D",
        "graphite": "2D",
        "guest": "0D+3D",
        "twofold": "3D",
    }
    assert t["qc_periodic_rank"].tolist() == [0, 3, 2, 3, 3]
    assert t["qc_n_periodic_networks"].tolist() == [0, 1, 2, 1, 2]
    assert t["qc_n_finite_components"].tolist() == [1, 0, 0, 1, 0]
    assert t["qc_interpenetration_candidate"].tolist() == [False, False, False, False, True]
    assert t["qc_dimensionality_pass"].tolist() == [False, True, True, False, True]
    assert t["qc_pass"].tolist() == [False, True, True, False, True]
    assert (
        t.loc["benzene", "qc_reasons"]
        == "0D: 1 finite component(s) and no periodic network; accepted: 2D, 3D"
    )
    assert t.loc["benzene", "qc_dimensionality_reason"] == t.loc["benzene", "qc_reasons"]
    assert t.loc["guest", "qc_reasons"].startswith("1 finite component(s) next to the periodic network")
    assert pd.isna(t.loc["diamond", "qc_dimensionality_reason"]) and pd.isna(t.loc["diamond", "qc_reasons"])
    # columns of earlier versions keep their meaning
    assert t["qc_n_components"].tolist() == [1, 1, 2, 2, 2]
    assert str(t["qc_periodic_rank"].dtype) == "Int64" and str(t["qc_dimensionality_pass"].dtype) == "boolean"


def test_the_stage_follows_the_config(tmp_path, mixed_cifs):
    report = _qc_table(mixed_cifs, tmp_path / "a", dimensionality={"guest_policy": "report"})
    assert report.loc["guest", "qc_pass"] == True  # noqa: E712 (pandas boolean)
    assert report.loc["guest", "qc_dimensionality_reason"].startswith("note: 1 finite component(s)")
    assert pd.isna(report.loc["guest", "qc_reasons"])
    only_3d = _qc_table(
        mixed_cifs,
        tmp_path / "b",
        dimensionality={"accepted_dimensions": [3], "allow_interpenetration": False},
    )
    assert only_3d["qc_pass"].to_dict() == {
        "benzene": False,
        "diamond": True,
        "graphite": False,
        "guest": False,
        "twofold": False,
    }
    off = _qc_table(mixed_cifs, tmp_path / "c", dimensionality={"enabled": False})
    columns = [
        c for c in qc.COLUMNS if "dimensionality" in c or c.startswith(("qc_periodic", "qc_n_periodic"))
    ]
    columns += ["qc_n_finite_components", "qc_interpenetration_candidate"]
    assert len(columns) == 7 and off[columns].isna().all().all()  # not computed is empty, never zero
    assert off["qc_pass"].to_dict() == {  # the rule of the previous version
        "benzene": True,
        "diamond": True,
        "graphite": False,
        "guest": False,
        "twofold": False,
    }
    assert off.loc["graphite", "qc_reasons"] == "2 connected components"


def test_the_relaxation_check_uses_the_same_rules():
    limits = {"max_volume_change": 20.0, "max_angle_change_allowed": 10.0}
    assert relax.assess(0.0, 0.0, ps.diamond(), qc=QCConfig(), **limits) == []
    # a framework that came apart into molecules in the relaxation no longer passes
    assert relax.assess(0.0, 0.0, ps.benzene_box(), qc=QCConfig(), **limits) == [
        "after relaxation: 0D: 1 finite component(s) and no periodic network; accepted: 2D, 3D"
    ]
    molecular = QCConfig(dimensionality={"accepted_dimensions": [0]})
    assert relax.assess(0.0, 0.0, ps.benzene_box(), qc=molecular, **limits) == []
    # a note is not a reason
    report = QCConfig(dimensionality={"guest_policy": "report"})
    assert relax.assess(0.0, 0.0, ps.framework_with_guest(), qc=report, **limits) == []
