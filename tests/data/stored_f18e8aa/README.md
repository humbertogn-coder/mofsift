# A work folder written by mofsift at `f18e8aa`

Made on 2026-12-24 with the code of `dev/platform` at `f18e8aa` (before the relaxation backends and
the orbital-character columns), chgnet 0.4.2 (model 0.3.0), PyTorch 2.16.0 and tblite 0.8.0:
`mofsift run config.yaml` on one structure, a methane molecule with one stretched C-H bond in a
10 angstrom box. Atoms only were relaxed (`relax_cell: false`); pore geometry was switched off.

Kept here: the config, the input structure, the table that the describe stage read
(`work/02_qc.csv`) and the one it wrote (`work/03_describe.csv`), and the stored results under
`work/describe/` (relaxation of algorithm version 1 with its relaxed structure and its check,
xTB of algorithm version 2).

`tests/test_stored_results.py` assembles the table again from a copy of this folder and requires
that nothing is computed, that no stored file changes and that every column of the old table keeps
its value. Do not regenerate these files with a later version: their purpose is to be old.
