"""Worker process for CHGNet: ``python -m mofsift.describe.relax_worker in.json out.jsonl``."""

from __future__ import annotations

import os
import sys
import warnings


def main(argv: list[str]) -> int:
    import numpy as np

    from mofsift.describe.failures import GEOMETRY_NONCONVERGENCE, MISSING_DEPENDENCY
    from mofsift.describe.isolate import failure, worker_io
    from mofsift.describe.relax import cell_change, density
    from mofsift.io.structures import read_structure

    payload, emit = worker_io(argv)
    warnings.simplefilter("ignore")
    try:
        from ase.filters import FrechetCellFilter
        from ase.io import write
        from ase.optimize import FIRE
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
    except ImportError as err:
        emit(failure(f"chgnet cannot be imported: {err}", MISSING_DEPENDENCY))
        return 0

    start = read_structure(payload["cif"])
    atoms = start.copy()
    try:
        model = CHGNet.load(verbose=False, use_device="cpu")
        atoms.calc = CHGNetCalculator(model=model, use_device="cpu")
        energy_start = float(atoms.get_potential_energy())
        fmax_start = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        moved = FrechetCellFilter(atoms) if payload["relax_cell"] else atoms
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
            "relax_model": f"CHGNet {model.version}",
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
    emit({"done": True})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
