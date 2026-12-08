"""Pre-relaxation with a machine-learned interatomic potential.

An assembled structure is a geometric construction: bond lengths at the node-linker
junctions are off and the cell is only roughly right. A short relaxation with a universal
potential removes most of that at a cost of minutes, not of DFT hours, and shows which
frameworks do not keep their shape.

What is done, and what the numbers are:

* The pretrained CHGNet model, on the CPU, with the FIRE optimiser of ASE. With
  ``relax_cell`` the cell is relaxed together with the atoms (``FrechetCellFilter``).
  These are the settings of the pre-relaxation step of MOF_3D_Generator (MIT).
* The relaxed structure is written next to the stored result, with the atoms in the same
  order as in the input.
* ``relax_pass`` is a screen. It is true when the cell volume and the cell angles changed
  by less than the limits of the config and the relaxed structure still passes the
  structural checks of the qc stage. It says nothing about synthesis, and a potential
  trained mostly on inorganic crystals is not a proof of stability for a framework.
* ``relax_converged`` only says whether the optimiser reached ``fmax`` within
  ``max_steps``. With ``relax_cell`` its criterion includes the stress on the cell, so the
  forces on the atoms (``relax_fmax_final``) can be below ``fmax`` in a run that is not
  converged. It is not part of ``relax_pass``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from mofsift.config import QCConfig
from mofsift.describe.cache import CACHE_DIR
from mofsift.describe.isolate import run_worker
from mofsift.qc.checks import check_atoms

SUBSTAGE = "relax"
COLUMNS = {
    "relax_model": "string",
    "relax_converged": "boolean",
    "relax_n_steps": "Int64",
    "relax_fmax_initial": "Float64",
    "relax_fmax_final": "Float64",
    "relax_energy_change": "Float64",
    "relax_volume": "Float64",
    "relax_density": "Float64",
    "relax_volume_change": "Float64",
    "relax_max_angle_change": "Float64",
}
"""What one relaxation produces; stored per structure."""
DERIVED = {
    "relax_pass": "boolean",
    "relax_reasons": "string",
    "descriptor_structure": "string",
}
"""Worked out from the stored numbers and the config each time the table is written."""

GENERATED, RELAXED = "generated", "relaxed"
OPTIMIZER = "FIRE"
_AVOGADRO = 6.02214076e23


def settings(model: str, fmax: float, max_steps: int, relax_cell: bool) -> dict[str, Any]:
    """Everything that changes the relaxed structure; part of the cache key."""
    return {
        "model": model,
        "optimizer": OPTIMIZER,
        "fmax": float(fmax),
        "max_steps": int(max_steps),
        "relax_cell": bool(relax_cell),
    }


def relaxed_path(workdir: str | Path, record_id: str) -> Path:
    """Where the relaxed structure of a record is kept in the work folder."""
    return Path(workdir) / CACHE_DIR / SUBSTAGE / f"{record_id}.cif"


def cell_change(before: Atoms, after: Atoms) -> tuple[float, float]:
    """(change of the volume in percent, largest change of a cell angle in degrees)."""
    v0, v1 = float(before.cell.volume), float(after.cell.volume)
    angles0, angles1 = before.cell.cellpar()[3:], after.cell.cellpar()[3:]
    return 100.0 * (v1 / v0 - 1.0), float(np.abs(np.asarray(angles1) - np.asarray(angles0)).max())


def density(atoms: Atoms) -> float:
    """Density in g/cm3."""
    return float(atoms.get_masses().sum() / _AVOGADRO / (float(atoms.cell.volume) * 1e-24))


def assess(
    volume_change: float,
    max_angle_change: float,
    relaxed: Atoms,
    *,
    max_volume_change: float,
    max_angle_change_allowed: float,
    qc: QCConfig,
    bonds: Sequence[Sequence[int]] | None = None,
) -> list[str]:
    """Why a relaxed structure does not have ``relax_pass``; empty when it has.

    ``bonds`` is the bond list of the building blocks. The relaxation keeps the order of the
    atoms, so the list still applies, and a contact between atoms that are not bonded in the
    building blocks shows that the framework has changed.
    """
    reasons: list[str] = []
    if abs(volume_change) > max_volume_change:
        reasons.append(f"volume changed by {volume_change:+.1f} % (limit {max_volume_change:g} %)")
    if max_angle_change > max_angle_change_allowed:
        reasons.append(
            f"a cell angle changed by {max_angle_change:.1f} degrees (limit {max_angle_change_allowed:g})"
        )
    reasons += [f"after relaxation: {reason}" for reason in check_atoms(relaxed, qc, bonds=bonds).reasons]
    return reasons


def compute_chgnet(
    cif: Path, options: dict[str, Any], timeout: float | None = None, *, target: Path
) -> dict[str, Any]:
    """One relaxation in its own process; the relaxed structure is written to ``target``.

    Raises ``WorkerError`` on failure.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cif": str(cif), "target": str(target), **options}
    return run_worker("mofsift.describe.relax_worker", payload, timeout=timeout)
