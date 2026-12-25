"""Worker process for tblite: ``python -m mofsift.describe.xtb_worker in.json out.jsonl``."""

from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    import numpy as np

    from mofsift.describe.isolate import worker_io
    from mofsift.describe.xtb import (
        ANGSTROM_TO_BOHR,
        KELVIN_TO_HARTREE,
        descriptors,
        unpaired_electrons,
    )
    from mofsift.describe.xtb_orbitals import ANALYSIS_NOT_AVAILABLE, ANALYSIS_OFF
    from mofsift.io.structures import read_structure

    payload, emit = worker_io(argv)
    try:
        from tblite.interface import Calculator
    except ImportError as err:
        emit({"error": f"tblite cannot be imported: {err}"})
        return 0

    atoms = read_structure(payload["cif"])
    symbols = atoms.get_chemical_symbols()
    uhf = unpaired_electrons(symbols, atoms.numbers.tolist(), payload["spin"])
    keywords = {"uhf": uhf}
    if payload["periodic"]:
        keywords.update(lattice=atoms.cell.array * ANGSTROM_TO_BOHR, periodic=np.array([True, True, True]))
    analyse = bool(payload.get("orbital_character", True))
    try:
        calc = Calculator(payload["method"], atoms.numbers, atoms.positions * ANGSTROM_TO_BOHR, **keywords)
        calc.set("temperature", float(payload["electronic_temperature"]) * KELVIN_TO_HARTREE)
        calc.set("max-iter", int(payload["max_iterations"]))
        calc.set("verbosity", 0)
        if analyse:
            calc.set("save-integrals", 1)  # keeps the overlap matrix; the calculation itself is the same
        result = calc.singlepoint()
        orbitals, note = None, (ANALYSIS_OFF, "switched off (describe.xtb.orbital_character: false)")
        if analyse:
            try:
                orbital_map = np.asarray(calc.get("orbital-map"), dtype=int)
                orbitals = {
                    "coefficients": result.get("orbital-coefficients"),
                    "overlap": result.get("overlap-matrix"),
                    "atom_of_orbital": np.asarray(calc.get("shell-map"), dtype=int)[orbital_map],
                    "l_of_orbital": np.asarray(calc.get("angular-momenta"), dtype=int)[orbital_map],
                }
            except Exception as err:  # a tblite that does not give one of them: the levels still count
                text = " ".join(str(err).split())[:160] or type(err).__name__
                note = (
                    ANALYSIS_NOT_AVAILABLE,
                    f"tblite did not give the coefficients or the overlap: {text}",
                )
        # the legacy columns, the occupation-class columns, the orbital character and stored_extra;
        # a ValueError (non-finite levels, no separable levels) is reported like any other failure below
        values = descriptors(
            result.get("orbital-energies"),
            result.get("orbital-occupations"),
            symbols=symbols,
            unpaired=uhf,
            spin=payload["spin"],
            orbitals=orbitals,
            orbital_note=None if orbitals is not None else note,
        )
    except Exception as err:  # tblite reports SCF and parameter problems as RuntimeError
        text = " ".join(str(err).split())
        emit({"error": f"xTB failed: {text[:200] or type(err).__name__}"})
        return 0
    emit(values)
    emit({"done": True})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
