"""Optional interface to density-functional calculations with VASP.

What it does: it writes the input folders of VASP runs for chosen rows of a table
(``mofsift dft prepare``), reads what finished runs left behind (``mofsift dft parse``),
decides with a named rule set which runs give an accepted band gap, and compares the
magnetic solutions found for one framework (``mofsift dft compare``).

What it does not do, by design:

* It never writes, reads into a result, stores or prints a ``POTCAR``. It writes a
  ``POTCAR.spec`` that names one dataset per element; the user builds the file from a
  licensed copy of the VASP library, and ``mofsift dft check-potcar`` compares the titles
  of that file with the spec.
* It never submits a job and never contacts a cluster. It writes a job script from a
  template; the user submits it by hand.
* ``mofsift run`` never calls it, and no pipeline table is changed by it. Results go to
  tables of their own in ``<workdir>/dft/``.

Modules: :mod:`~mofsift.dft.presets` (the settings of the reference study, tag by tag with
their source), :mod:`~mofsift.dft.inputs` (INCAR, KPOINTS, POSCAR, ``POTCAR.spec``),
:mod:`~mofsift.dft.magnetism` (initial moments, configurations, comparison of solutions),
:mod:`~mofsift.dft.prepare`, :mod:`~mofsift.dft.outputs` (OSZICAR, EIGENVAL, CONTCAR, OUTCAR,
``vasprun.xml``), :mod:`~mofsift.dft.rules` (acceptance), :mod:`~mofsift.dft.results`
(the result tables and their column dictionary), :mod:`~mofsift.dft.cli`.

Nothing here is imported by the pipeline; importing :mod:`mofsift.dft` is cheap.
"""

from __future__ import annotations

from mofsift.dft.config import DftConfig

__all__ = ["DftConfig"]
