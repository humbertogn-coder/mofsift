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

import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from mofsift.config import QCConfig
from mofsift.describe.cache import CACHE_DIR
from mofsift.describe.isolate import run_worker
from mofsift.io.tables import sha256_file
from mofsift.qc.checks import check_atoms

SUBSTAGE = "relax"
ALGORITHM_VERSION = 1
"""Raised when a change of this sub-stage changes a stored value (see docs/reproducibility.md)."""
CHECK_VERSION = 2
"""Version of the rule behind ``relax_pass``. 2: the limits are compared with the change of the
cell worked out from the two structure files, not with the stored values rounded to 0.01."""
MODEL_NAME = "CHGNet"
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


def _beyond(value: float, limit: float, sign: str) -> str:
    """``value`` with one decimal, or with as many as it takes to show that it is beyond ``limit``.

    20.004 against a limit of 20 is written 20.004, not 20.0.
    """
    for digits in range(1, 9):
        text = format(value, f"{sign}.{digits}f")
        if abs(float(text)) > limit:
            return text
    return format(value, f"{sign}.9g")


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
        shown = _beyond(volume_change, max_volume_change, "+")
        reasons.append(f"volume changed by {shown} % (limit {max_volume_change:g} %)")
    if max_angle_change > max_angle_change_allowed:
        shown = _beyond(max_angle_change, max_angle_change_allowed, "")
        reasons.append(f"a cell angle changed by {shown} degrees (limit {max_angle_change_allowed:g})")
    reasons += [f"after relaxation: {reason}" for reason in check_atoms(relaxed, qc, bonds=bonds).reasons]
    return reasons


def installed_models() -> list[dict[str, Any]] | None:
    """The pretrained CHGNet models of the installed package, identified without importing it.

    One entry per checkpoint file ``pretrained/<version>/*.pth.tar``: name, version, the file
    and its SHA-256. None when chgnet is not installed or ships no such file. Importing
    chgnet loads PyTorch, which takes seconds; reading the files does not.
    """
    try:
        spec = importlib.util.find_spec("chgnet")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    models = []
    for folder in spec.submodule_search_locations:
        for file in sorted(Path(folder).glob("pretrained/*/*.pth.tar")):
            models.append(
                {
                    "name": MODEL_NAME,
                    "version": file.parent.name,
                    "file": f"{file.parent.name}/{file.name}",
                    "checksum": sha256_file(file),
                    "checksum_of": "checkpoint file",
                }
            )
    return models or None


def model_identity(relax_model: Any) -> dict[str, Any] | None:
    """The model behind a ``relax_model`` value such as ``CHGNet 0.3.0``, with its checksum.

    The checksum is the SHA-256 of the checkpoint file from which the installed chgnet loads
    that version of the model; it is None when the package holds no file, or more than one,
    for the version. The weights in memory are not hashed.
    """
    if not isinstance(relax_model, str) or not relax_model.startswith(f"{MODEL_NAME} "):
        return None
    version = relax_model.removeprefix(f"{MODEL_NAME} ").strip()
    files = [m for m in installed_models() or [] if m["version"] == version]
    if len(files) == 1:
        return dict(files[0])
    return {"name": MODEL_NAME, "version": version, "checksum": None}


def record_provenance(values: dict[str, Any]) -> dict[str, Any]:
    """What is known about the calculation that gave ``values``, beyond the backend version.

    Called by the stage for the relaxations of ``compute_chgnet`` and stored in the record:
    the identity of the model that the worker loaded (see ``model_identity``) and the device.
    """
    return {"model": model_identity(values.get("relax_model")), "device": "cpu"}


def compute_chgnet(
    cif: Path, options: dict[str, Any], timeout: float | None = None, *, target: Path
) -> dict[str, Any]:
    """One relaxation in its own process; the relaxed structure is written to ``target``.

    Raises ``WorkerError`` on failure.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cif": str(cif), "target": str(target), **options}
    return run_worker("mofsift.describe.relax_worker", payload, timeout=timeout)
