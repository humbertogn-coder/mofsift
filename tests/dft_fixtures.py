"""Synthetic VASP files for the tests of ``mofsift.dft``.

Everything here is **invented**: the numbers are chosen so that the expected results can be
worked out by hand, and no file is the output of a calculation or a copy of a file of the
reference study. The texts follow the layout of the files VASP 6 writes closely enough for the
readers; the OUTCAR and ``vasprun.xml`` texts are fragments that hold only what is read. No
pseudopotential data appears anywhere: the stand-in for a POTCAR is a file of title lines.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from ase import Atoms


def oszicar_text(
    steps: Sequence[tuple[int, float, float, float | None]],
    unfinished: int = 0,
    algorithm: str = "DAV",
) -> str:
    """An OSZICAR. ``steps``: (electronic steps, F, E0, mag) per ionic step; ``unfinished``: electronic
    steps written after the last ionic step, as in a run that was stopped inside an SCF cycle."""
    head = "       N       E                     dE             d eps       ncg     rms          rms(c)\n"
    lines = []

    def electronic(count: int, energy: float) -> None:
        lines.append(head)
        for n in range(1, count + 1):
            lines.append(
                f"{algorithm}: {n:3d}    {energy:19.12E}   -0.10000E-03   -0.10000E-04  1000   0.100E-02\n"
            )

    for index, (count, free, e0, mag) in enumerate(steps, start=1):
        electronic(count, free)
        tail = "" if mag is None else f"  mag= {mag:10.4f}"
        lines.append(f"{index:4d} F= {free:.8E} E0= {e0:.8E}  d E ={free - e0:.6E}{tail}\n")
    if unfinished:
        electronic(unfinished, -1.0)
    return "".join(lines)


def eigenval_text(energies: np.ndarray, occupations: np.ndarray | None, n_electrons: int = 4) -> str:
    """An EIGENVAL. Arrays of shape (spins, k-points, bands); ``occupations=None`` leaves the columns out."""
    energies = np.asarray(energies, dtype=float)
    spins, n_k, n_bands = energies.shape
    out = [
        f"    1    1    1    {spins}\n",
        "  0.1000000E+02  0.5000000E-09  0.5000000E-09  0.5000000E-09  0.5000000E-15\n",
        "  1.000000000000000E-004\n",
        "  CAR \n",
        " synthetic test file\n",
        f"{n_electrons:7d}{n_k:7d}{n_bands:7d}\n",
    ]
    for k in range(n_k):
        out.append(" \n")
        out.append(f"  {k / max(n_k, 1):.7E}  0.0000000E+00  0.0000000E+00  {1 / n_k:.7E}\n")
        for band in range(n_bands):
            row = f"{band + 1:5d}" + "".join(f"  {energies[s, k, band]:14.6f}" for s in range(spins))
            if occupations is not None:
                row += "".join(f"  {np.asarray(occupations)[s, k, band]:9.6f}" for s in range(spins))
            out.append(row + "\n")
    return "".join(out)


def write_poscar(path: Path, atoms: Atoms) -> None:
    from ase.io import write

    path.parent.mkdir(parents=True, exist_ok=True)
    write(str(path), atoms, format="vasp", direct=True)


def outcar_text(
    *,
    forces: Sequence[Sequence[float]] | None = None,
    moments: Sequence[float] | None = None,
    reached: bool = False,
    finished: bool = True,
    elapsed: float | None = 3600.0,
    cores: int | None = 4,
    nelm: int | None = 60,
    earlier_forces: Sequence[Sequence[float]] | None = None,
) -> str:
    """A fragment of an OUTCAR with the lines the reader looks for (synthetic)."""
    out = [" vasp.6.3.2 (synthetic fragment for tests)\n"]
    if cores is not None:
        out.append(f" running on {cores:4d} total cores\n")
    if nelm is not None:
        out.append(f"   NELM   = {nelm:6d};   NELMIN=  2; NELMDL= -5     # of ELM steps\n")

    def force_block(rows: Sequence[Sequence[float]]) -> None:
        out.append(" POSITION                                       TOTAL-FORCE (eV/Angst)\n")
        out.append(" -----------------------------------------------------------------------------------\n")
        for row in rows:
            out.append(
                "      0.00000      0.00000      0.00000    " + "".join(f"{x:14.6f}" for x in row) + "\n"
            )
        out.append(" -----------------------------------------------------------------------------------\n")
        out.append("    total drift:                                0.000000      0.000000      0.000000\n")

    if earlier_forces is not None:
        force_block(earlier_forces)
    if moments is not None:
        out.append("\n magnetization (x)\n\n")
        out.append("# of ion       s       p       d       tot\n")
        out.append("------------------------------------------\n")
        for index, moment in enumerate(moments, start=1):
            out.append(f"{index:5d}        0.000   0.000  {moment:6.3f}  {moment:6.3f}\n")
        out.append("--------------------------------------------------\n")
        out.append(f"tot          0.000   0.000  {sum(moments):6.3f}  {sum(moments):6.3f}\n\n")
    if forces is not None:
        force_block(forces)
    if reached:
        out.append(" reached required accuracy - stopping structural energy minimisation\n")
    if finished:
        out.append(" General timing and accounting informations for this job:\n")
        if elapsed is not None:
            out.append(f"                         Elapsed time (sec):  {elapsed:10.3f}\n")
    return "".join(out)


_BASIS = """   <crystal>
    <varray name="basis">
     <v>5.0 0.0 0.0</v>
     <v>0.0 5.0 0.0</v>
     <v>0.0 0.0 5.0</v>
    </varray>
   </crystal>
   <varray name="positions">
    <v>0.0 0.0 0.0</v>
   </varray>"""
_SCSTEP = """  <scstep>
   <energy>
    <i name="e_fr_energy">{energy:.8f}</i>
    <i name="e_wo_entrp">{energy:.8f}</i>
    <i name="e_0_energy">{energy:.8f}</i>
   </energy>
  </scstep>
"""


def vasprun_text(*, scf_steps: int = 2, nelm: int = 4, energy: float = -1.25, cut: bool = False) -> str:
    """A minimal ``vasprun.xml`` that pymatgen reads (synthetic): one H atom, one k-point, two bands.

    Spin up: -5.0 (full) and -3.0 (empty); spin down: -4.5 (full) and -2.0 (empty). Highest
    occupied -4.5, lowest empty -3.0, gap 1.5 eV. ``cut=True`` ends the file before the eigenvalues,
    as a job stopped by its time limit leaves it.
    """
    text = f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<!-- SYNTHETIC fragment written for the mofsift tests; not the output of a calculation -->
<modeling>
 <generator>
  <i name="program" type="string">vasp </i>
  <i name="version" type="string">6.3.2  </i>
 </generator>
 <incar>
  <i type="int" name="NELM">{nelm}</i>
  <i type="int" name="ISPIN">2</i>
 </incar>
 <kpoints>
  <varray name="kpointlist">
   <v>0.0 0.0 0.0</v>
  </varray>
  <varray name="weights">
   <v>1.0</v>
  </varray>
 </kpoints>
 <parameters>
  <separator name="electronic">
   <i type="int" name="NELM">{nelm}</i>
   <i type="int" name="ISPIN">2</i>
  </separator>
 </parameters>
 <atominfo>
  <atoms>1</atoms>
  <types>1</types>
  <array name="atoms">
   <dimension dim="1">ion</dimension>
   <field type="string">element</field>
   <field type="int">atomtype</field>
   <set>
    <rc><c>H </c><c>1</c></rc>
   </set>
  </array>
  <array name="atomtypes">
   <dimension dim="1">type</dimension>
   <field type="int">atomspertype</field>
   <field type="string">element</field>
   <field>mass</field>
   <field>valence</field>
   <field type="string">pseudopotential</field>
   <set>
    <rc><c>1</c><c>H </c><c>1.0</c><c>1.0</c><c>SYNTHETIC</c></rc>
   </set>
  </array>
 </atominfo>
 <structure name="initialpos">
{_BASIS}
 </structure>
 <calculation>
{_SCSTEP.format(energy=energy) * scf_steps}  <structure>
{_BASIS}
  </structure>
  <energy>
   <i name="e_fr_energy">{energy:.8f}</i>
   <i name="e_wo_entrp">{energy:.8f}</i>
   <i name="e_0_energy">{energy:.8f}</i>
  </energy>
  <eigenvalues>
   <array>
    <dimension dim="1">band</dimension>
    <dimension dim="2">kpoint</dimension>
    <dimension dim="3">spin</dimension>
    <field>eigene</field>
    <field>occ</field>
    <set>
     <set comment="spin 1">
      <set comment="kpoint 1">
       <r>-5.0000 1.0000</r>
       <r>-3.0000 0.0000</r>
      </set>
     </set>
     <set comment="spin 2">
      <set comment="kpoint 1">
       <r>-4.5000 1.0000</r>
       <r>-2.0000 0.0000</r>
      </set>
     </set>
    </set>
   </array>
  </eigenvalues>
 </calculation>
 <structure name="finalpos">
{_BASIS}
 </structure>
</modeling>
"""
    return text[: text.index("<eigenvalues>")] if cut else text


def potcar_titles_text(datasets: Sequence[str]) -> str:
    """A stand-in for a POTCAR: only title lines, with an invented date. Holds no pseudopotential."""
    out = []
    for name in datasets:
        out.append(f"  PAW_PBE {name} 01Jan1900\n")
        out.append(f"   TITEL  = PAW_PBE {name} 01Jan1900\n")
        out.append("   (synthetic test file: no pseudopotential data)\n")
        out.append("End of Dataset\n")
    return "".join(out)


def two_dimers(metal: str = "Cu", separation: float = 2.6) -> Atoms:
    """Two isolated metal pairs in a 12 x 12 x 12 angstrom cell, each bridged by one oxygen, plus H and C.

    Atom order (as a CIF may list them): O, M, M, H, M, M, O, C. Pair one: atoms 1 and 2; pair
    two: atoms 4 and 5; the pairs are 6 angstrom apart.
    """
    s = separation
    return Atoms(
        ["O", metal, metal, "H", metal, metal, "O", "C"],
        positions=[
            (s / 2, 1.5, 0.0),
            (0.0, 0.0, 0.0),
            (s, 0.0, 0.0),
            (9.0, 9.0, 9.0),
            (0.0, 0.0, 6.0),
            (s, 0.0, 6.0),
            (s / 2, 1.5, 6.0),
            (9.0, 9.0, 8.0),
        ],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def square_of_metals(metal: str = "Fe", side: float = 3.0) -> Atoms:
    """Four metal atoms on the corners of a square in a 12 angstrom cubic cell (fourfold symmetry)."""
    c = 6.0 - side / 2
    return Atoms(
        [metal] * 4,
        positions=[(c, c, 6.0), (c + side, c, 6.0), (c + side, c + side, 6.0), (c, c + side, 6.0)],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def toy_framework(metal: str = "Cu", a: float = 4.0, repeat: tuple[int, int, int] = (1, 1, 1)) -> Atoms:
    """A three-dimensional net of one metal and three bridging oxygens (the ReO3 arrangement).

    Every metal has six oxygen neighbours at ``a / 2`` and every oxygen two metals; the structure
    passes the structural checks of mofsift. ``repeat`` makes a supercell.
    """
    half = a / 2
    cell = Atoms(
        [metal, "O", "O", "O"],
        positions=[(0, 0, 0), (half, 0, 0), (0, half, 0), (0, 0, half)],
        cell=[a, a, a],
        pbc=True,
    )
    return cell.repeat(repeat)


def scaled(atoms: Atoms, volume_factor: float) -> Atoms:
    """The same structure with the cell volume multiplied by ``volume_factor``."""
    out = atoms.copy()
    out.set_cell(out.cell.array * volume_factor ** (1 / 3), scale_atoms=True)
    return out


# Two spins, two k-points, three bands (eV). Highest occupied state -1.0 (spin up, second k-point),
# lowest empty state 0.5 (spin down, first k-point): gap 1.5 eV, indirect.
EIGEN_ENERGIES = np.array(
    [
        [[-5.0, -2.0, 1.0], [-4.0, -1.0, 2.0]],
        [[-5.5, 0.5, 1.5], [-4.5, 0.75, 2.5]],
    ]
)
EIGEN_OCCUPATIONS = np.array(
    [
        [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    ]
)


def write_static_outputs(
    folder: Path,
    *,
    energy: float,
    magnetization: float = 0.0,
    scf_steps: int = 20,
    cbm_shift: float = 0.0,
    occupations: np.ndarray | None = None,
    geometry: Atoms | None = None,
) -> None:
    """Synthetic OSZICAR and EIGENVAL (and POSCAR) of a static stage. ``cbm_shift`` raises the lowest
    empty state (0.5 eV), so the gap is ``min(1.5 + cbm_shift, 1.75)``: the next empty state is at 0.75."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "OSZICAR").write_text(oszicar_text([(scf_steps, energy, energy, magnetization)]), newline="\n")
    energies = EIGEN_ENERGIES.copy()
    energies[1, 0, 1] += cbm_shift
    (folder / "EIGENVAL").write_text(
        eigenval_text(energies, EIGEN_OCCUPATIONS if occupations is None else occupations), newline="\n"
    )
    if geometry is not None:
        write_poscar(folder / "POSCAR", geometry)
