"""Pre-relaxation with an interatomic potential, behind one interface.

An assembled structure is a geometric construction: bond lengths at the node-linker
junctions are off and the cell is only roughly right. A short relaxation with a universal
potential removes most of that at a cost of minutes, not of DFT hours, and shows which
frameworks do not keep their shape.

What is done, and what the numbers are:

* One procedure for every backend (``relax_worker``): an ASE calculator, the FIRE optimiser
  of ASE, and with ``relax_cell`` the cell relaxed together with the atoms
  (``FrechetCellFilter``). The backend only supplies the calculator (``relax_backends``):
  ``chgnet`` (the default: the pretrained CHGNet model, on the CPU; these are the settings of
  the pre-relaxation step of MOF_3D_Generator, MIT), ``mace`` (a MACE model file) or
  ``calculator`` (a function of the user that returns an ASE calculator).
* The relaxed structure is written next to the stored result, with the atoms in the same
  order as in the input.
* ``relax_pass`` is a screen. It is true when the cell volume and the cell angles changed
  by less than the limits of the config and the relaxed structure still passes the
  structural checks of the qc stage. It says nothing about synthesis, and a relaxation with
  any of these potentials is not a proof of stability for a framework: on the reference set
  of the study the CHGNet pre-relaxation passed all five frameworks that then collapsed in
  DFT (``docs/relaxation-validation.md``).
* ``relax_converged`` only says whether the optimiser reached ``fmax`` within
  ``max_steps``. With ``relax_cell`` its criterion includes the stress on the cell, so the
  forces on the atoms (``relax_fmax_final``) can be below ``fmax`` in a run that is not
  converged. It is not part of ``relax_pass``.
* ``relax_backend`` and ``relax_model_checksum`` are read from the provenance of the stored
  record each time the table is written (:data:`RECORDED`); ``relax_n_metal_coordination_changed``
  is a reported quantity that no rule uses (:func:`metal_coordination_change`).
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms

from mofsift.chem import is_metal
from mofsift.config import QCConfig, RelaxConfig
from mofsift.describe import relax_backends
from mofsift.describe.cache import CACHE_DIR
from mofsift.describe.isolate import run_worker
from mofsift.io.tables import sha256_file
from mofsift.qc.checks import check_atoms
from mofsift.qc.dimensionality import periodic_bonds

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
RECORDED = {
    "relax_backend": "string",
    "relax_model_checksum": "string",
}
"""Read from the provenance of the stored record each time the table is written
(:func:`recorded_columns`). Empty where the record does not tell: a result stored before the
provenance was recorded, or made by a backend that a caller supplied without naming it."""
REPORTED = {
    "relax_n_metal_coordination_changed": "Int64",
    "relax_n_bonds_broken": "Int64",
    "relax_n_bonds_formed": "Int64",
    "relax_cell_mode": "string",
    "relax_warnings": "string",
}
"""Worked out from the two structure files, the config and the stored numbers each time the table
is written, and used by no rule (:func:`metal_coordination_change`, :func:`bond_changes`,
:func:`warnings_of`)."""
CELL_VARIABLE, CELL_FIXED = "variable", "fixed"
BACKENDS = relax_backends.BACKENDS

GENERATED, RELAXED = "generated", "relaxed"
OPTIMIZER = "FIRE"
_AVOGADRO = 6.02214076e23


def settings(model: str, fmax: float, max_steps: int, relax_cell: bool) -> dict[str, Any]:
    """The settings of the chgnet backend with its default model; part of the cache key."""
    return {
        "model": model,
        "optimizer": OPTIMIZER,
        "fmax": float(fmax),
        "max_steps": int(max_steps),
        "relax_cell": bool(relax_cell),
    }


def settings_of(cfg: RelaxConfig) -> dict[str, Any]:
    """Everything in the config that changes the relaxed structure; part of the cache key.

    For the chgnet backend with the default model this is :func:`settings`, key for key, so the
    results stored before the backends existed are still found. Another backend, or a named
    version of the CHGNet model, adds its keys. The model file of the mace and calculator
    backends is not part of the key: a model is identified by its checksum, which is recorded
    with the result and compared when the result is read again
    (``describe.reuse.model_changed``). The name of a MACE foundation model is part of the key.
    """
    common = settings(cfg.model, cfg.fmax, cfg.max_steps, cfg.relax_cell)
    if cfg.backend == relax_backends.CHGNET:
        return {**common, **({"model_version": cfg.model_version} if cfg.model_version else {})}
    del common["model"]  # the key of the chgnet backend; the other backends name theirs below
    if cfg.backend == relax_backends.MACE:
        # a model that is only named has no checksum before it is fetched: the name is a setting
        named = {"model_name": cfg.model_name} if cfg.model_name else {}
        return {"backend": cfg.backend, **named, **common, "device": cfg.device, "precision": cfg.precision}
    return {
        "backend": cfg.backend,
        "calculator": cfg.calculator,
        "calculator_kwargs": dict(cfg.calculator_kwargs),
        **common,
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
    The other backends say these things themselves (``relax_backends``), and what a backend
    says replaces what is returned here.
    """
    return {
        "model": model_identity(values.get("relax_model")),
        "device": "cpu",
        "precision": "float32",  # the parameters of the pretrained models, and PyTorch's default
        "capabilities": {"energy": True, "forces": True, "stress": True},
        "optimizer": optimizer_provenance(),
    }


def optimizer_provenance() -> dict[str, Any]:
    """The optimiser behind every backend; its tolerances are in the ``settings`` of the record."""
    try:
        version = importlib.metadata.version("ase")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - ase is a core dependency
        version = None
    return {"name": OPTIMIZER, "package": "ase", "version": version}


def recorded_columns(record: Mapping[str, Any]) -> dict[str, Any]:
    """The columns of :data:`RECORDED` for one stored record; a column it does not tell is left out.

    ``relax_backend`` is the name the backend recorded for itself; a record of the chgnet
    package without that name (every relaxation stored before the backends existed) is a
    result of the chgnet backend. ``relax_model_checksum`` is the recorded SHA-256 of the
    model file.
    """
    info = record.get("provenance")
    if not isinstance(info, Mapping):
        return {}
    out: dict[str, Any] = {}
    named, package, model = info.get("relax_backend"), info.get("backend"), info.get("model")
    if isinstance(named, str) and named in BACKENDS:
        out["relax_backend"] = named
    elif isinstance(package, Mapping) and package.get("name") == relax_backends.CHGNET:
        out["relax_backend"] = relax_backends.CHGNET
    if isinstance(model, Mapping) and isinstance(model.get("checksum"), str):
        out["relax_model_checksum"] = model["checksum"]
    return out


def metal_coordination_change(before: Atoms, after: Atoms, bond_factor: float) -> int | None:
    """Number of metal atoms whose count of bonded neighbours differs between two structures.

    The two structures must hold the same atoms in the same order (the relaxation keeps the
    order). A bond is that of the structural checks: two atoms closer than ``bond_factor``
    times the sum of their covalent radii, counted once per periodic image. None when the
    structure holds no metal atom.

    Reported, not used. On the reference set of the study a change of this number between the
    assembled and the CHGNet structure was found in 4 of 5 frameworks that failed structurally
    in DFT and in 2 of 35 accepted ones; the count depends on the bond factor and rests on
    five failures (``docs/relaxation-validation.md``). It is not a validated criterion.
    """
    symbols = after.get_chemical_symbols()
    if before.get_chemical_symbols() != symbols:
        raise ValueError("the two structures must hold the same atoms in the same order")
    metal = np.array([is_metal(symbol) for symbol in symbols], dtype=bool)
    if not metal.any():
        return None

    def coordination(atoms: Atoms) -> np.ndarray:
        first, _, _, _ = periodic_bonds(atoms, bond_factor)  # every bond is listed from both ends
        return np.bincount(np.asarray(first, dtype=int), minlength=len(symbols))

    return int((coordination(before)[metal] != coordination(after)[metal]).sum())


def bond_changes(before: Atoms, after: Atoms, bond_factor: float) -> tuple[int, int]:
    """(bonds that are gone, bonds that are new) in ``after``, for the same atoms in the same order.

    A bond is that of the structural checks and is counted once per cell. It is followed across
    cell boundaries: an atom that left the cell on one side and came back on the other keeps its
    bonds. No atom may move by half a cell, which no relaxation of a framework does.
    """
    if before.get_chemical_symbols() != after.get_chemical_symbols():
        raise ValueError("the two structures must hold the same atoms in the same order")
    moved = np.rint(before.get_scaled_positions(wrap=False) - after.get_scaled_positions(wrap=False))
    moved = moved.astype(int)

    def bonds(atoms: Atoms, shift: np.ndarray) -> set[tuple[int, ...]]:
        first, second, _, offsets = periodic_bonds(atoms, bond_factor)
        first, second = np.asarray(first, dtype=int), np.asarray(second, dtype=int)
        offsets = np.asarray(offsets, dtype=int) - shift[second] + shift[first]
        return {
            (int(i), int(j), *(int(x) for x in s)) for i, j, s in zip(first, second, offsets, strict=True)
        }

    old, new = bonds(before, np.zeros_like(moved)), bonds(after, moved)
    return len(old - new) // 2, len(new - old) // 2  # every bond is listed from both ends


def warnings_of(values: Mapping[str, Any], max_steps: int) -> list[str]:
    """What to look at in a relaxed row; empty when nothing stands out.

    Three separate things: the optimiser did not finish (numerical), the cell or the contacts
    changed beyond the limits (``relax_pass`` false), and the bond network is not the one that
    went in. None of them says that a framework is stable, or that it is not.
    """

    def given(name: str) -> Any:
        value = values.get(name)
        return None if value is None or pd.isna(value) else value

    out = []
    if given("relax_converged") is not None and not given("relax_converged"):
        out.append(f"not converged within {max_steps} steps")
    if given("relax_pass") is not None and not given("relax_pass"):
        out.append(f"deformed: {given('relax_reasons')}")
    broken, formed = given("relax_n_bonds_broken") or 0, given("relax_n_bonds_formed") or 0
    if broken or formed:
        text = f"bond network changed: {broken} bond(s) gone, {formed} new"
        metals = given("relax_n_metal_coordination_changed")
        out.append(text + (f" ({metals} metal atom(s) affected)" if metals else ""))
    return out


def compute_chgnet(
    cif: Path, options: dict[str, Any], timeout: float | None = None, *, target: Path
) -> dict[str, Any]:
    """One relaxation with CHGNet in its own process; the relaxed structure is written to ``target``.

    Returns :data:`COLUMNS` and nothing else; what produced them is added by
    :func:`record_provenance`. ``options`` are the settings of the chgnet backend
    (:func:`settings_of`). Raises ``WorkerError`` on failure.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cif": str(cif), "target": str(target), **options}
    if options.get("model_version"):
        payload["backend"] = {"backend": relax_backends.CHGNET, "model_version": options["model_version"]}
    return run_worker("mofsift.describe.relax_worker", payload, timeout=timeout)


def compute(
    cif: Path,
    options: dict[str, Any],
    timeout: float | None = None,
    *,
    target: Path,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    """One relaxation with the backend of ``spec`` in its own process (``relax_backends.spec_of``).

    Returns :data:`COLUMNS` and ``provenance``: what the backend says about itself (the
    package and its version, the model and the checksum of its file, device and precision, or
    the calculator factory and its arguments). Raises ``WorkerError`` on failure.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cif": str(cif),
        "target": str(target),
        **options,
        "backend": dict(spec),
        "report_provenance": True,
    }
    return run_worker("mofsift.describe.relax_worker", payload, timeout=timeout)
