"""Readers of VASP output files, on synthetic files with hand-checkable content (``dft_fixtures``).

OUTCAR and ``vasprun.xml`` are tested here on synthetic fragments: the reference study keeps
none of these files in its repository.
"""

from __future__ import annotations

import numpy as np
import pytest

from dft_fixtures import eigenval_text, oszicar_text, outcar_text, two_dimers, vasprun_text, write_poscar
from mofsift.chem import is_metal
from mofsift.dft import outputs
from mofsift.dft.outputs import OccupationRule, OutputError


# ------------------------------------------------------------------------------ OSZICAR
def test_oszicar_energies_steps_and_magnetisation(tmp_path):
    path = tmp_path / "OSZICAR"
    path.write_text(
        oszicar_text([(12, -473.36038, -473.36030, 2.0), (7, -473.40929, -473.40921, -0.0001)]), newline="\n"
    )
    osz = outputs.parse_oszicar(path)
    assert [s.index for s in osz.steps] == [1, 2] and osz.unfinished_electronic_steps == 0
    assert [s.electronic_steps for s in osz.steps] == [12, 7]
    assert osz.last.free_energy == pytest.approx(-473.40929, abs=1e-8)
    assert osz.last.energy == pytest.approx(-473.40921, abs=1e-8)
    assert osz.steps[0].magnetization == 2.0 and osz.last.magnetization == -0.0001
    assert osz.steps_at_limit(12) == 1 and osz.steps_at_limit(7) == 2 and osz.steps_at_limit(60) == 0


def test_oszicar_number_formats_of_vasp(tmp_path):
    path = tmp_path / "OSZICAR"
    path.write_text(
        "       N       E                     dE             d eps       ncg     rms          ort\n"
        "DAV:   1     0.383413622322E+04    0.38341E+04   -0.18363E+05   992   0.134E+03\n"
        "CGA:  47    -0.489975575854E+03   -0.13727E-05   -0.14044E-05   992   0.408E-05-0.454E-06\n"
        "SDA:  48    -0.489975576209E+03   -0.35483E-06   -0.34819E-06   992   0.303E-05-0.123E-06\n"
        "   1 F= -.49363958E+03 E0= -.49363945E+03  d E =-.245708E-03  mag=    16.0000\n",
        newline="\n",
    )
    step = outputs.parse_oszicar(path).last
    assert (step.free_energy, step.energy, step.magnetization, step.electronic_steps) == (
        -493.63958,
        -493.63945,
        16.0,
        48,
    )
    assert step.energy_change == pytest.approx(-2.45708e-4)
    path.write_text(
        "   1 F= -.10000000E+02 E0= -.10000000E+02  d E =0.000000E+00\n", newline="\n"
    )  # ISPIN = 1: no mag
    assert outputs.parse_oszicar(path).last.magnetization is None


def test_oszicar_cut_inside_an_scf_cycle(tmp_path):
    path = tmp_path / "OSZICAR"
    path.write_text(oszicar_text([(5, -10.0, -10.0, 1.0)], unfinished=9), newline="\n")
    osz = outputs.parse_oszicar(path)
    assert len(osz.steps) == 1 and osz.unfinished_electronic_steps == 9
    path.write_text(oszicar_text([], unfinished=37), newline="\n")
    with pytest.raises(
        OutputError, match=r"no finished ionic step \(the run stopped after 37 electronic steps\)"
    ):
        outputs.parse_oszicar(path)
    path.write_text("", newline="\n")
    with pytest.raises(OutputError, match="OSZICAR is empty"):
        outputs.parse_oszicar(path)
    with pytest.raises(OutputError, match="OSZICAR not found"):
        outputs.parse_oszicar(tmp_path / "nowhere" / "OSZICAR")


# ----------------------------------------------------------------------------- EIGENVAL
# two spins, two k-points, three bands (eV). Highest occupied: -1.0 (up, k2); lowest empty: 0.5 (down, k1).
ENERGIES = np.array(
    [
        [[-5.0, -2.0, 1.0], [-4.0, -1.0, 2.0]],  # spin up:   k1, k2
        [[-5.5, 0.5, 1.5], [-4.5, 0.75, 2.5]],  # spin down: k1, k2
    ]
)
OCCUPIED = np.array(
    [
        [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    ]
)


def _eig(tmp_path, energies=ENERGIES, occupations=OCCUPIED, electrons=6):
    path = tmp_path / "EIGENVAL"
    path.write_text(eigenval_text(energies, occupations, electrons), newline="\n")
    return outputs.parse_eigenval(path)


def test_eigenval_band_edges_overall_and_per_spin(tmp_path):
    eig = _eig(tmp_path)
    assert (eig.n_spins, eig.n_kpoints, eig.n_bands, eig.n_electrons) == (2, 2, 3, 6)
    assert eig.weights.tolist() == [0.5, 0.5]
    edges = outputs.band_edges(eig)
    # overall: vbm -1.0 (up, k2), cbm 0.5 (down, k1): gap 1.5, indirect
    assert (edges["all"].vbm, edges["all"].cbm, edges["all"].gap, edges["all"].direct) == (
        -1.0,
        0.5,
        1.5,
        False,
    )
    # spin up: vbm -1.0 (k2), cbm 1.0 (k1): 2.0, indirect. spin down: vbm -4.5 (k2), cbm 0.5 (k1): 5.0
    assert (edges["up"].vbm, edges["up"].cbm, edges["up"].gap, edges["up"].direct) == (-1.0, 1.0, 2.0, False)
    assert (edges["down"].vbm, edges["down"].cbm, edges["down"].gap) == (-4.5, 0.5, 5.0)
    assert outputs.fractional_states(eig) == 0


def test_eigenval_agrees_with_the_reader_of_pymatgen(tmp_path):
    from pymatgen.io.vasp.outputs import Eigenval

    eig = _eig(tmp_path)
    theirs = Eigenval(str(tmp_path / "EIGENVAL"), occu_tol=1e-8)
    gap, cbm, vbm, direct = theirs.eigenvalue_band_properties
    ours = outputs.band_edges(eig, OccupationRule(1e-8, None))["all"]
    assert (ours.gap, ours.cbm, ours.vbm, ours.direct) == (gap, cbm, vbm, direct)
    separate = Eigenval(
        str(tmp_path / "EIGENVAL"), occu_tol=1e-8, separate_spins=True
    ).eigenvalue_band_properties
    both = outputs.band_edges(eig, OccupationRule(1e-8, None))
    assert separate[0] == (both["up"].gap, both["down"].gap)
    assert theirs.nelect == eig.n_electrons and theirs.nkpt == eig.n_kpoints and theirs.nbands == eig.n_bands


def test_the_occupation_rule_is_exact(tmp_path):
    rule = OccupationRule(1e-8, 4)
    occ = np.array([0.0, 0.000004, 0.00004, 0.00005, 0.00006, 0.5, 0.99994, 0.999995, 1.0])
    assert rule.rounded(occ).tolist() == [0.0, 0.0, 0.0, 0.0001, 0.0001, 0.5, 0.9999, 1.0, 1.0]
    assert rule.occupied(occ).tolist() == [False, False, False, True, True, True, True, True, True]
    assert OccupationRule(1e-8, None).occupied(occ).tolist() == [False] + [True] * 8
    assert outputs.HALF_RULE.occupied(occ).tolist() == [False] * 6 + [True] * 3  # strictly above 0.5
    assert rule.text() == "occupied when the occupation, rounded to 4 decimals, is above 1e-08"

    # A band holding 3e-6 electron above the gap: empty by the rule of the study (four decimals),
    # occupied when the printed value is taken literally. Gap 1.5 against 0.5.
    occupations = OCCUPIED.copy()
    occupations[1, 0, 1] = 0.000003
    eig = _eig(tmp_path, occupations=occupations)
    assert outputs.band_edges(eig, rule)["all"].gap == 1.5
    literal = outputs.band_edges(eig, OccupationRule(1e-8, None))["all"]
    assert (literal.vbm, literal.cbm, literal.gap) == (0.5, 0.75, 0.25)
    assert (
        outputs.fractional_states(eig, rule) == 0
        and outputs.fractional_states(eig, OccupationRule(1e-8, None)) == 1
    )


def test_fractional_occupations_and_the_half_rule(tmp_path):
    occupations = OCCUPIED.copy()
    occupations[0, 1, 1] = 0.69  # the state at -1.0
    occupations[1, 0, 1] = 0.37  # the state at 0.5
    eig = _eig(tmp_path, occupations=occupations)
    assert outputs.fractional_states(eig) == 2
    # study rule: both partly filled states count as occupied: vbm 0.5, cbm 0.75
    assert outputs.band_edges(eig)["all"].gap == 0.25
    # threshold 0.5: the state with 0.37 is empty: vbm -1.0, cbm 0.5
    assert outputs.band_edges(eig, outputs.HALF_RULE)["all"].gap == 1.5


def test_a_metal_has_zero_gap_and_a_full_channel_has_none(tmp_path):
    occupations = OCCUPIED.copy()
    occupations[0, 0, 2] = 1.0  # the state at 1.0 is filled: above the lowest empty state (0.5)
    edges = outputs.band_edges(_eig(tmp_path, occupations=occupations))
    assert (edges["all"].vbm, edges["all"].cbm, edges["all"].gap) == (1.0, 0.5, 0.0)
    full = outputs.band_edges(_eig(tmp_path, occupations=np.ones_like(OCCUPIED)))
    assert full["all"].gap is None and full["all"].cbm is None and full["all"].vbm == 2.5


def test_eigenval_without_spin_and_without_occupations(tmp_path):
    eig = _eig(tmp_path, energies=ENERGIES[:1], occupations=OCCUPIED[:1])
    edges = outputs.band_edges(eig)
    assert set(edges) == {"all"} and edges["all"].gap == 2.0 and eig.n_spins == 1
    old = _eig(tmp_path, occupations=None)
    assert old.occupations is None and old.energies[1, 1, 2] == 2.5
    with pytest.raises(OutputError, match="EIGENVAL has no occupations"):
        outputs.band_edges(old)


def test_a_truncated_eigenval_is_an_error_not_a_gap(tmp_path):
    text = eigenval_text(ENERGIES, OCCUPIED)
    path = tmp_path / "EIGENVAL"
    lines = text.splitlines(keepends=True)
    path.write_text("".join(lines[:-2]), newline="\n")
    with pytest.raises(OutputError, match="cut short: band 2 of 3 at k-point 2 of 2"):
        outputs.parse_eigenval(path)
    path.write_text("".join(lines[:11]), newline="\n")  # header and the first k-point only
    with pytest.raises(OutputError, match="cut short: 1 of 2 k-points are complete"):
        outputs.parse_eigenval(path)
    path.write_text("".join(lines[:3]), newline="\n")
    with pytest.raises(OutputError, match="the header cannot be read"):
        outputs.parse_eigenval(path)
    with pytest.raises(OutputError, match="EIGENVAL not found"):
        outputs.parse_eigenval(tmp_path / "missing")


# ---------------------------------------------------------------------- POSCAR, CONTCAR
def test_contcar_and_its_failure_modes(tmp_path):
    atoms = two_dimers()
    write_poscar(tmp_path / "CONTCAR", atoms)
    read = outputs.read_poscar(tmp_path / "CONTCAR")
    assert len(read) == 8 and read.cell.volume == pytest.approx(1728.0) and read.pbc.all()
    lines = (tmp_path / "CONTCAR").read_text().splitlines(keepends=True)
    (tmp_path / "CONTCAR").write_text("".join(lines[:7]), newline="\n")  # the header a stopped job leaves
    with pytest.raises(OutputError, match=r"CONTCAR is cut short \(7 lines, no atom positions\)"):
        outputs.read_poscar(tmp_path / "CONTCAR")
    (tmp_path / "CONTCAR").write_text("".join(lines[:12]), newline="\n")  # some positions missing
    with pytest.raises(OutputError, match="CONTCAR cannot be read"):
        outputs.read_poscar(tmp_path / "CONTCAR")
    (tmp_path / "CONTCAR").write_text("", newline="\n")
    with pytest.raises(OutputError, match="CONTCAR is empty"):
        outputs.read_poscar(tmp_path / "CONTCAR")


# ------------------------------------------------------------------------------- OUTCAR
def test_outcar_fragment(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        outcar_text(
            earlier_forces=[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            forces=[[0.03, 0.04, 0.0], [0.0, 0.0, -0.01]],
            moments=[0.54, -0.54, 0.02],
            reached=True,
            elapsed=7200.0,
            cores=48,
            nelm=120,
        ),
        newline="\n",
    )
    out = outputs.parse_outcar(path)
    assert out.reached_required_accuracy and out.finished
    assert out.forces.tolist() == [[0.03, 0.04, 0.0], [0.0, 0.0, -0.01]]  # the last block
    assert out.fmax == pytest.approx(0.05)  # |(0.03, 0.04, 0)|
    assert out.site_moments == [0.54, -0.54, 0.02]
    assert (out.elapsed_seconds, out.cores, out.nelm) == (7200.0, 48, 120)
    summary = outputs.moment_summary(["Cu", "Cu", "O"], out.site_moments, is_metal)
    assert summary["sum_abs"] == pytest.approx(1.10) and summary["sum_abs_metal"] == pytest.approx(1.08)
    assert summary["max_abs_nonmetal"] == 0.02 and summary["metal_moments"] == [0.54, -0.54]


def test_outcar_of_a_job_that_was_cut(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        outcar_text(forces=[[0.3, 0.0, 0.4]], finished=False, reached=False, moments=None), newline="\n"
    )
    out = outputs.parse_outcar(path)
    assert not out.finished and not out.reached_required_accuracy
    assert out.fmax == pytest.approx(0.5) and out.site_moments is None and out.elapsed_seconds is None
    path.write_text(" vasp.6.3.2 (synthetic)\n", newline="\n")
    bare = outputs.parse_outcar(path)
    assert bare.forces is None and bare.fmax is None and bare.cores is None and bare.nelm is None
    path.write_text("", newline="\n")
    with pytest.raises(OutputError, match="OUTCAR is empty"):
        outputs.parse_outcar(path)
    with pytest.raises(OutputError, match="OUTCAR not found"):
        outputs.parse_outcar(tmp_path / "x" / "OUTCAR")


# -------------------------------------------------------------------------- vasprun.xml
def test_vasprun_fragment_through_pymatgen(tmp_path):
    path = tmp_path / "vasprun.xml"
    path.write_text(vasprun_text(scf_steps=2, nelm=4, energy=-1.25), newline="\n")
    run = outputs.parse_vasprun(path)
    assert run.converged_electronic and run.ionic_steps == 1 and run.nelm == 4
    assert run.energy == -1.25
    # up: -5.0 full, -3.0 empty; down: -4.5 full, -2.0 empty
    assert (run.vbm, run.cbm, run.gap, run.direct) == (-4.5, -3.0, 1.5, True)
    path.write_text(vasprun_text(scf_steps=4, nelm=4), newline="\n")
    assert outputs.parse_vasprun(path).converged_electronic is False  # all NELM steps were used


def test_vasprun_cut_short_or_absent(tmp_path):
    path = tmp_path / "vasprun.xml"
    path.write_text(vasprun_text(cut=True), newline="\n")
    with pytest.raises(OutputError, match=r"vasprun\.xml holds no finished ionic step"):
        outputs.parse_vasprun(path)
    path.write_text("<modeling>\n", newline="\n")
    with pytest.raises(OutputError, match=r"vasprun\.xml"):
        outputs.parse_vasprun(path)
    with pytest.raises(OutputError, match=r"vasprun\.xml not found"):
        outputs.parse_vasprun(tmp_path / "none.xml")
