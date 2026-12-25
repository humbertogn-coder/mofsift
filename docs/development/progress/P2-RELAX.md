# P2-RELAX and P2-ORB: relaxation backends, orbital character

Branch `feat/relax`, merged with `dev/platform`. This page was written at integration (2026-12-25)
from the code, the documentation and the tests of the branch; its developer was cut off before
writing one.

## Status per part

| Part | Status | What was really run |
|---|---|---|
| One relaxation interface (`describe/relax_backends.py`) | TESTED | real optimisations with ASE calculators through the `calculator` backend |
| Backend `chgnet` | TESTED | chgnet 0.4.2, test tier `relax`; settings and stored results of the earlier version reused |
| Backend `mace` | IMPLEMENTED | **no MACE model was loaded or run**: mace-torch 0.3.17 could not be imported with PyTorch 2.16.0. Tested against a stand-in package only; no `mace` extra is declared |
| Backend `calculator` | TESTED | ASE calculators, failing and invalid factories |
| Orbital character of the xTB frontier levels | conventions VALIDATED, columns TESTED | tblite 0.8.0: orthonormality, density matrix and electron count on ethylene; symmetry-determined populations of ethylene, benzene and water. Not compared with a DFT density of states |

## Decisions

- The relaxation stays at algorithm version 1; xTB goes to 3 and reads 1 and 2. A stored result of an
  older version keeps its values, and its new columns are empty.
- No download of weights without `allow_model_download: true`.
- The change of metal coordination is a reported column (`relax_n_metal_coordination_changed`), not a
  criterion: its support is one data set with five failures
  ([relaxation-validation.md](../../relaxation-validation.md)).
- The window for near-degenerate levels is 0.05 eV; the study used 0.25 eV.

## Cost of the orbital analysis

204 atoms, 780 orbitals: at most 0.013 s and 1 MB on a single point of 13 to 16 s.

## Limits and next steps

GPU, Windows and macOS were not tried. Run the `mace` adapter once with a working pair of mace-torch and
PyTorch before relying on it. Compare the orbital columns with the study's archived DFT densities of
states before drawing conclusions from them.
