"""Readers of VASP output files: OSZICAR, EIGENVAL, CONTCAR, OUTCAR and ``vasprun.xml``.

Each reader returns what the file says and nothing more. A file that is absent, empty or cut
short raises :class:`OutputError` with the reason; the caller records the reason and leaves the
values missing. No value is estimated from another file.

OSZICAR, EIGENVAL and CONTCAR are read by code of this module (the formats are fixed-column
text; a test compares the EIGENVAL reader with that of pymatgen). ``vasprun.xml`` is read with
pymatgen, as the reference study did. OUTCAR is read line by line for a few lines that say what
no other file says: the message of ionic convergence, the last forces, the last moments per
atom, the elapsed time and the number of cores.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

MIN_CONTCAR_LINES = 9
"""A CONTCAR with fewer lines holds no atom (a job that ended before the first ionic step)."""


class OutputError(ValueError):
    """An output file is absent, empty, cut short or not what its name says."""


def _read_text(path: Path, what: str) -> str:
    if not path.is_file():
        raise OutputError(f"{what} not found")
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as err:
        raise OutputError(f"{what} cannot be read ({err.strerror or err})") from err
    if not text.strip():
        raise OutputError(f"{what} is empty")
    return text


# -------------------------------------------------------------------------------- OSZICAR
@dataclass(frozen=True)
class IonicStep:
    index: int
    free_energy: float
    """``F``: the free energy, eV per cell."""
    energy: float
    """``E0``: the energy extrapolated to zero smearing, eV per cell."""
    energy_change: float
    magnetization: float | None
    """``mag``: total magnetisation of the cell in Bohr magnetons; None when the line has none."""
    electronic_steps: int
    """Number of the last electronic step before the line."""


@dataclass
class Oszicar:
    steps: list[IonicStep]
    unfinished_electronic_steps: int
    """Electronic steps written after the last ionic step: the run stopped inside an SCF cycle."""

    @property
    def last(self) -> IonicStep:
        return self.steps[-1]

    def steps_at_limit(self, nelm: int) -> int:
        """Ionic steps whose SCF cycle used all ``nelm`` electronic steps."""
        return sum(1 for step in self.steps if step.electronic_steps >= nelm)


_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"
_IONIC_RE = re.compile(
    rf"^\s*(\d+)\s+F=\s*({_NUMBER})\s+E0=\s*({_NUMBER})\s+d\s*E\s*=\s*({_NUMBER})(?:\s+mag=\s*({_NUMBER}))?"
)
_ELECTRONIC_RE = re.compile(r"^\s*[A-Z]{3}:\s+(\d+)\s")


def _float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def parse_oszicar(path: str | Path) -> Oszicar:
    """Energies, magnetisation and electronic step count of every finished ionic step.

    An electronic step is a line ``DAV:``, ``RMM:``, ``CGA:``, ``SDA:`` ... followed by its number;
    VASP counts them through one SCF cycle whatever the algorithm, and that number is compared
    with NELM. Raises when no ionic step was finished.
    """
    text = _read_text(Path(path), "OSZICAR")
    steps: list[IonicStep] = []
    electronic = 0
    for line in text.splitlines():
        match = _ELECTRONIC_RE.match(line)
        if match:
            electronic = int(match.group(1))
            continue
        match = _IONIC_RE.match(line)
        if match:
            steps.append(
                IonicStep(
                    index=int(match.group(1)),
                    free_energy=_float(match.group(2)),
                    energy=_float(match.group(3)),
                    energy_change=_float(match.group(4)),
                    magnetization=_float(match.group(5)) if match.group(5) is not None else None,
                    electronic_steps=electronic,
                )
            )
            electronic = 0
    if not steps:
        raise OutputError(
            "OSZICAR holds no finished ionic step"
            + (f" (the run stopped after {electronic} electronic steps)" if electronic else "")
        )
    return Oszicar(steps, electronic)


# ------------------------------------------------------------------------------- EIGENVAL
@dataclass
class Eigenval:
    n_electrons: int
    energies: np.ndarray
    """Shape (spins, k-points, bands), eV."""
    occupations: np.ndarray | None
    """Same shape, between 0 and 1 for each spin channel; None when the file has no occupations."""
    weights: np.ndarray

    @property
    def n_spins(self) -> int:
        return int(self.energies.shape[0])

    @property
    def n_kpoints(self) -> int:
        return int(self.energies.shape[1])

    @property
    def n_bands(self) -> int:
        return int(self.energies.shape[2])


def parse_eigenval(path: str | Path) -> Eigenval:
    """Eigenvalues and occupations of every k-point (of the irreducible set VASP used) and band."""
    lines = _read_text(Path(path), "EIGENVAL").splitlines()
    try:
        ispin = int(lines[0].split()[3])
        n_electrons, n_kpoints, n_bands = (int(x) for x in lines[5].split()[:3])
    except (IndexError, ValueError) as err:
        raise OutputError(
            "EIGENVAL: the header cannot be read (the file is cut short or is not an EIGENVAL)"
        ) from err
    if ispin not in (1, 2) or n_kpoints < 1 or n_bands < 1:
        raise OutputError(f"EIGENVAL: header with ISPIN {ispin}, {n_kpoints} k-points, {n_bands} bands")
    energies = np.empty((ispin, n_kpoints, n_bands))
    occupations = np.empty((ispin, n_kpoints, n_bands))
    weights = np.empty(n_kpoints)
    has_occupations = True
    pos = 6
    for k in range(n_kpoints):
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        head = lines[pos].split() if pos < len(lines) else []
        if len(head) != 4:
            raise OutputError(f"EIGENVAL is cut short: {k} of {n_kpoints} k-points are complete")
        weights[k] = float(head[3])
        pos += 1
        for band in range(n_bands):
            row = lines[pos].split() if pos < len(lines) else []
            pos += 1
            if len(row) == 1 + 2 * ispin:
                values = [float(x) for x in row[1:]]
                energies[:, k, band] = values[:ispin]
                occupations[:, k, band] = values[ispin:]
            elif len(row) == 1 + ispin:
                energies[:, k, band] = [float(x) for x in row[1:]]
                has_occupations = False
            else:
                raise OutputError(
                    f"EIGENVAL is cut short: band {band + 1} of {n_bands} at k-point {k + 1} of {n_kpoints}"
                )
    return Eigenval(n_electrons, energies, occupations if has_occupations else None, weights)


@dataclass(frozen=True)
class OccupationRule:
    """When a state counts as occupied.

    The occupation is first rounded to ``decimals`` decimals (half up, as a fixed-point print
    does; ``None`` = not rounded) and is occupied when the result is **greater than**
    ``threshold``. The rule of the reference study is ``threshold = 1e-8`` on the occupations of
    ``vasprun.xml``, which are printed with four decimals: ``OccupationRule(1e-8, 4)``, the same
    as "an occupation of at least 0.00005". EIGENVAL prints six decimals.
    """

    threshold: float = 1e-8
    decimals: int | None = 4

    def rounded(self, occupations: np.ndarray) -> np.ndarray:
        if self.decimals is None:
            return occupations
        scale = 10.0**self.decimals
        return np.floor(occupations * scale + 0.5) / scale

    def occupied(self, occupations: np.ndarray) -> np.ndarray:
        return self.rounded(occupations) > self.threshold

    def text(self) -> str:
        shown = "as printed" if self.decimals is None else f"rounded to {self.decimals} decimals"
        return f"occupied when the occupation, {shown}, is above {self.threshold:g}"


STUDY_RULE = OccupationRule(1e-8, 4)
HALF_RULE = OccupationRule(0.5, None)


@dataclass(frozen=True)
class Edges:
    """Band edges under one occupation rule. ``None`` where there is no such state."""

    vbm: float | None
    cbm: float | None
    gap: float | None
    """``max(cbm - vbm, 0)``; None when a channel has no occupied or no empty state."""
    direct: bool | None
    """The two edges are at the same k-point."""


def _edges(energies: np.ndarray, occupied: np.ndarray) -> Edges:
    """Edges over the given arrays of shape (..., k-points, bands), all leading axes pooled."""
    if not occupied.any() or occupied.all():
        vbm = float(energies[occupied].max()) if occupied.any() else None
        cbm = float(energies[~occupied].min()) if not occupied.all() else None
        return Edges(vbm, cbm, None, None)
    e_occ = np.where(occupied, energies, -np.inf)
    e_emp = np.where(occupied, np.inf, energies)
    vbm, cbm = float(e_occ.max()), float(e_emp.min())
    k_axis = energies.ndim - 2
    k_vbm = np.unravel_index(int(e_occ.argmax()), energies.shape)[k_axis]
    k_cbm = np.unravel_index(int(e_emp.argmin()), energies.shape)[k_axis]
    return Edges(vbm, cbm, max(cbm - vbm, 0.0), bool(k_vbm == k_cbm))


def band_edges(eig: Eigenval, rule: OccupationRule = STUDY_RULE) -> dict[str, Edges]:
    """Edges of the whole calculation (``all``: both spin channels pooled) and of each channel.

    ``all`` is what ``eigenvalue_band_properties`` of pymatgen returns with ``occu_tol`` equal
    to the threshold: the highest occupied and the lowest empty state over all k-points and both
    spins, the gap being their difference or zero when it is negative. Raises when the file has
    no occupations.
    """
    if eig.occupations is None:
        raise OutputError(
            "EIGENVAL has no occupations (written by an old VASP): the band edges are not defined"
        )
    occupied = rule.occupied(eig.occupations)
    out = {"all": _edges(eig.energies, occupied)}
    if eig.n_spins == 2:
        out["up"] = _edges(eig.energies[0], occupied[0])
        out["down"] = _edges(eig.energies[1], occupied[1])
    return out


def fractional_states(eig: Eigenval, rule: OccupationRule = STUDY_RULE) -> int:
    """States neither empty nor full: rounded occupation above the threshold and below 1 - threshold."""
    if eig.occupations is None:
        raise OutputError("EIGENVAL has no occupations")
    occ = rule.rounded(eig.occupations)
    return int(((occ > rule.threshold) & (occ < 1.0 - rule.threshold)).sum())


# -------------------------------------------------------------------- POSCAR and CONTCAR
def read_poscar(path: str | Path, what: str | None = None) -> Atoms:
    """A POSCAR or CONTCAR as atoms. Raises for a file that is absent or holds no positions."""
    path = Path(path)
    what = what or path.name
    text = _read_text(path, what)
    if len(text.splitlines()) < MIN_CONTCAR_LINES:
        raise OutputError(f"{what} is cut short ({len(text.splitlines())} lines, no atom positions)")
    from ase.io import read

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = read(str(path), format="vasp")
    except Exception as err:  # ASE raises several kinds of error on a damaged file
        raise OutputError(f"{what} cannot be read ({type(err).__name__})") from err
    if not isinstance(atoms, Atoms) or len(atoms) == 0:
        raise OutputError(f"{what} holds no atoms")
    if not np.isfinite(atoms.positions).all() or abs(float(atoms.cell.volume)) < 1e-6:
        raise OutputError(f"{what} holds no usable cell or positions")
    atoms.pbc = True
    return atoms


# --------------------------------------------------------------------------------- OUTCAR
@dataclass
class Outcar:
    reached_required_accuracy: bool
    """VASP wrote "reached required accuracy": the ionic loop met EDIFFG."""
    finished: bool
    """The timing summary at the end of the file is there: VASP ended by itself."""
    forces: np.ndarray | None
    """Forces of the last ionic step, eV/angstrom, shape (atoms, 3)."""
    site_moments: list[float] | None
    """Last "magnetization (x)" table: total moment per atom, Bohr magnetons."""
    elapsed_seconds: float | None
    cores: int | None
    nelm: int | None

    @property
    def fmax(self) -> float | None:
        """Largest norm of a force on an atom in the last ionic step, eV/angstrom."""
        if self.forces is None or not len(self.forces):
            return None
        return float(np.linalg.norm(self.forces, axis=1).max())


_DASHES = re.compile(r"^\s*-{5,}\s*$")


def parse_outcar(path: str | Path) -> Outcar:
    """The few facts read from an OUTCAR (see the module docstring). The file is read line by line."""
    path = Path(path)
    if not path.is_file():
        raise OutputError("OUTCAR not found")
    reached = finished = False
    forces: list[list[float]] | None = None
    moments: list[float] | None = None
    elapsed: float | None = None
    cores: int | None = None
    nelm: int | None = None
    n_lines = 0
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = iter(handle)
            for line in lines:
                n_lines += 1
                if "reached required accuracy" in line:
                    reached = True
                elif "General timing and accounting" in line:
                    finished = True
                elif "TOTAL-FORCE (eV/Angst)" in line:
                    block: list[list[float]] = []
                    next(lines, None)
                    for row in lines:
                        if _DASHES.match(row):
                            break
                        parts = row.split()
                        if len(parts) < 6:
                            block = []
                            break
                        block.append([float(x) for x in parts[3:6]])
                    forces = block or forces
                elif line.strip() == "magnetization (x)":
                    table: list[float] = []
                    started = False
                    for row in lines:
                        if _DASHES.match(row):
                            if started:
                                break
                            started = True
                            continue
                        parts = row.split()
                        if started and parts and parts[0].isdigit():
                            table.append(float(parts[-1]))
                    moments = table or moments
                elif "Elapsed time (sec):" in line:
                    elapsed = float(line.split(":")[1])
                elif "total cores" in line and "running on" in line:
                    match = re.search(r"running on\s+(\d+)\s+total cores", line)
                    cores = int(match.group(1)) if match else cores
                elif nelm is None and "NELM" in line:
                    match = re.search(r"NELM\s*=\s*(\d+)", line)
                    nelm = int(match.group(1)) if match else None
    except (OSError, ValueError) as err:
        raise OutputError(f"OUTCAR cannot be read ({type(err).__name__}: {err})") from err
    if n_lines == 0:
        raise OutputError("OUTCAR is empty")
    return Outcar(
        reached_required_accuracy=reached,
        finished=finished,
        forces=np.asarray(forces, dtype=float) if forces else None,
        site_moments=moments,
        elapsed_seconds=elapsed,
        cores=cores,
        nelm=nelm,
    )


# ---------------------------------------------------------------------------- vasprun.xml
@dataclass
class VasprunSummary:
    converged_electronic: bool
    ionic_steps: int
    energy: float
    """``final_energy`` of pymatgen: the energy extrapolated to zero smearing, eV per cell."""
    gap: float | None
    vbm: float | None
    cbm: float | None
    direct: bool | None
    efermi: float | None
    nelm: int | None
    notes: list[str] = field(default_factory=list)
    steps: list[IonicStep] = field(default_factory=list)
    """The ionic steps as an OSZICAR would list them; the magnetisation is not in ``vasprun.xml``."""


def _steps_of(ionic_steps: Sequence[Any]) -> list[IonicStep]:
    out: list[IonicStep] = []
    for number, step in enumerate(ionic_steps, start=1):
        energy = float(step["e_0_energy"])
        out.append(
            IonicStep(
                index=number,
                free_energy=float(step["e_fr_energy"]),
                energy=energy,
                energy_change=energy - out[-1].energy if out else 0.0,
                magnetization=None,
                electronic_steps=len(step["electronic_steps"]),
            )
        )
    return out


def parse_vasprun(path: str | Path, occupation_threshold: float = 1e-8) -> VasprunSummary:
    """What the reference study read from ``vasprun.xml``, with pymatgen and the same options.

    ``parse_potcar_file=False``: no POTCAR is looked for. The gap is
    ``Vasprun.eigenvalue_band_properties`` with ``occu_tol = occupation_threshold``.
    """
    path = Path(path)
    if not path.is_file():
        raise OutputError("vasprun.xml not found")
    from pymatgen.io.vasp import Vasprun

    notes: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run = Vasprun(
                str(path),
                parse_potcar_file=False,
                parse_dos=False,
                exception_on_bad_xml=False,
                occu_tol=occupation_threshold,
            )
        if any("XML is malformed" in str(w.message) for w in caught):
            notes.append("vasprun.xml is cut short; pymatgen read the steps that are complete")
        steps = len(run.ionic_steps)
        if steps == 0:
            raise OutputError("vasprun.xml holds no finished ionic step")
        converged = bool(run.converged_electronic)
        energy = float(run.final_energy)
        nelm = run.parameters.get("NELM")
    except OutputError:
        raise
    except Exception as err:  # pymatgen raises many kinds of error on a damaged file
        if isinstance(err, IndexError):  # what it does with a file cut inside the first SCF cycle
            raise OutputError("vasprun.xml holds no finished ionic step") from err
        raise OutputError(f"vasprun.xml cannot be read ({type(err).__name__})") from err
    gap = vbm = cbm = direct = None
    try:
        g, c, v, d = run.eigenvalue_band_properties
        if np.isfinite([g, c, v]).all():
            gap, cbm, vbm, direct = float(g), float(c), float(v), bool(d)
        else:
            notes.append("vasprun.xml: no occupied or no empty state")
    except Exception:  # a run cut short has no final eigenvalues
        notes.append("vasprun.xml holds no final eigenvalues")
    return VasprunSummary(
        converged_electronic=converged,
        ionic_steps=steps,
        energy=energy,
        gap=gap,
        vbm=vbm,
        cbm=cbm,
        direct=direct,
        efermi=float(run.efermi) if run.efermi is not None else None,
        nelm=int(nelm) if nelm is not None else None,
        notes=notes,
        steps=_steps_of(run.ionic_steps),
    )


def moment_summary(symbols: Sequence[str], moments: Sequence[float], is_metal: Any) -> dict[str, Any]:
    """Sums of the site moments over metal and non-metal atoms (Bohr magnetons)."""
    m = np.asarray(list(moments), dtype=float)
    metal = np.array([bool(is_metal(s)) for s in symbols], dtype=bool)
    other = np.abs(m[~metal])
    return {
        "sum_abs": float(np.abs(m).sum()),
        "sum_abs_metal": float(np.abs(m[metal]).sum()),
        "sum_abs_nonmetal": float(other.sum()),
        "max_abs_nonmetal": float(other.max()) if other.size else 0.0,
        "metal_moments": [float(x) for x in m[metal]],
    }
