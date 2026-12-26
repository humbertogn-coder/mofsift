"""Worker process of the relaxation: ``python -m mofsift.describe.relax_worker in.json out.jsonl``.

One procedure for every backend (``relax_backends``): the backend gives an ASE calculator,
and the optimisation, the checks and the output are the same for all of them. The input
holds the settings of the calculation; ``backend`` (default: the chgnet backend with the
default model of the installed package) holds what the backend needs; with
``report_provenance`` the worker also reports what the backend says about itself.
"""

from __future__ import annotations

import os
import sys
import warnings


def main(argv: list[str]) -> int:
    import numpy as np

    from mofsift.describe.failures import GEOMETRY_NONCONVERGENCE, MISSING_DEPENDENCY
    from mofsift.describe.isolate import failure, worker_io
    from mofsift.describe.relax import cell_change, density
    from mofsift.describe.relax_backends import CHGNET, BackendError, capabilities, load
    from mofsift.io.structures import read_structure

    payload, emit = worker_io(argv)
    warnings.simplefilter("ignore")
    spec = dict(payload.get("backend") or {"backend": CHGNET})
    try:
        from ase.filters import FrechetCellFilter
        from ase.io import write
        from ase.optimize import FIRE
    except ImportError as err:
        emit(failure(f"ase cannot be imported: {err}", MISSING_DEPENDENCY))
        return 0

    start = read_structure(payload["cif"])
    atoms = start.copy()
    try:
        loaded = load(spec)
    except BackendError as err:  # no calculator: the reason says what is missing and how to provide it
        emit(failure(err.reason, err.category))
        return 0
    except Exception as err:  # a model that the backend cannot load reports it in many ways
        text = " ".join(str(err).split())
        emit(failure(f"the relaxation failed: {text[:200] or type(err).__name__}", error=err))
        return 0
    relax_cell = bool(payload["relax_cell"])
    can = capabilities(loaded.calculator)
    unknown = loaded.missing_elements(start.get_chemical_symbols())
    if unknown:
        emit(failure(f"the relaxation failed: {loaded.relax_model} does not know {', '.join(unknown)}"))
        return 0
    if can["forces"] is False:
        emit(
            failure(
                f"the relaxation failed: the calculator {loaded.relax_model} gives no forces; no "
                "relaxation is possible with it"
            )
        )
        return 0
    no_stress = (
        f"the relaxation failed: the calculator {loaded.relax_model} gives no stress, which "
        "relax_cell: true needs; set describe.relax.relax_cell: false to relax the atoms in the fixed cell"
    )
    if relax_cell and can["stress"] is False:
        emit(failure(no_stress))
        return 0
    if relax_cell:  # some calculators say nothing about themselves and refuse when asked
        try:
            atoms.calc = loaded.calculator
            atoms.get_stress()
        except NotImplementedError:
            emit(failure(no_stress))
            return 0
        except Exception:  # any other problem is reported below, where the calculation starts
            pass
    try:
        atoms.calc = loaded.calculator
        energy_start = float(atoms.get_potential_energy())
        fmax_start = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        moved = FrechetCellFilter(atoms) if relax_cell else atoms
        optimizer = FIRE(moved, logfile=None)
        converged = bool(optimizer.run(fmax=float(payload["fmax"]), steps=int(payload["max_steps"])))
        energy_end = float(atoms.get_potential_energy())
        fmax_end = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        n_steps = int(optimizer.nsteps)
    except Exception as err:  # the model and the optimiser report problems in many ways
        text = " ".join(str(err).split())
        emit(failure(f"the relaxation failed: {text[:200] or type(err).__name__}", error=err))
        return 0

    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        emit(failure("the relaxation failed: the structure is no longer finite", GEOMETRY_NONCONVERGENCE))
        return 0
    if not all(np.isfinite(x) for x in (energy_start, energy_end, fmax_start, fmax_end)):
        # the structure is finite, the numbers of the calculator are not: a failure of the backend
        emit(
            failure("the relaxation failed: the calculator returned an energy or a force that is not finite")
        )
        return 0
    # Without the calculator, and with no more digits than a relaxation to fmax can give.
    relaxed = start.copy()
    relaxed.set_cell(np.round(atoms.cell.array, 6), scale_atoms=False)
    relaxed.set_positions(np.round(atoms.positions, 6))
    relaxed.wrap()
    target = str(payload["target"])
    tmp = f"{target}.{os.getpid()}.tmp"
    write(tmp, relaxed, format="cif")
    os.replace(tmp, target)

    volume_change, angle_change = cell_change(start, relaxed)
    emit(
        {
            "relax_model": loaded.relax_model,
            "relax_converged": converged,
            "relax_n_steps": n_steps,
            "relax_fmax_initial": round(fmax_start, 4),
            "relax_fmax_final": round(fmax_end, 4),
            "relax_energy_change": round((energy_end - energy_start) / len(atoms), 5),
            "relax_volume": round(float(relaxed.cell.volume), 3),
            "relax_density": round(density(relaxed), 5),
            "relax_volume_change": round(volume_change, 2),
            "relax_max_angle_change": round(angle_change, 2),
        }
    )
    if payload.get("report_provenance"):
        emit({"provenance": {**loaded.provenance, "capabilities": can}})
    emit({"done": True})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
