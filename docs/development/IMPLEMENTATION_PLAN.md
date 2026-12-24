# Implementation plan

Branch `dev/platform` (from `main` at `ccd3f77`). Nothing is pushed. The reference repository is read-only.

## How the work is organised

- Each work package is developed on its own branch `feat/<name>` in its own working tree and merged into
  `dev/platform` after its tests pass. Integration (merges, generated files, changelog, version) is central.
- Generated files are regenerated after every merge, never merged by hand: `python -m mofsift.config >
  src/mofsift/schemas/config.schema.json`, `python -m mofsift.export.schemas src/mofsift/schemas`,
  `python -m mofsift.docgen docs`.
- Every package records its state in `progress/<task>.md` (see [PROGRESS.md](PROGRESS.md)).
- Checks for every merge: core tier on Python 3.11, 3.12, 3.13 with `PYTHONUNBUFFERED` unset; `ruff check .`;
  `ruff format --check .`; external tier where the tools are installed; `python -m build`.

## Phase 1: reliability (target 0.1.0)

| Task | Content | Depends on |
|---|---|---|
| P1-STRUCT | Periodic dimensionality (5.1); geometry hash, structure groups, duplicates (5.6); CIF with several blocks or partial occupancy reported; valence rule revised | - |
| P1-CHEM | Optional chemistry checks (5.2) | bond graph of qc |
| P1-XTB | xTB frontier quantities, regression tests, reliability (5.3) | - |
| P1-STORE | Provenance and integrity of stored results (5.4); failure categories, retry (5.5); manifest reports the tools that computed the values | - |
| P1-REL | Release readiness (5.7): external tier green in a current environment, build requirements, exact schema test, sdist content, CI jobs, documentation statements listed in the audit | the four above |

## Phase 2: benchmark and relaxation (target 0.2.0)

| Task | Content |
|---|---|
| P2-BENCH | Import script and manifest for the reference data set (MOF45); electronic benchmark of xTB against the archived DFT labels; CHGNet validation from the archived pre-relaxation logs |
| P2-RELAX | Relaxation behind one interface (ASE calculators); CHGNet kept; adapters for MACE and user calculators; model and weight provenance |
| P2-ORB | Orbital-character descriptors from tblite (populations, participation ratios), with the conventions checked |
| P2-SA | Secondary-building-unit families; linker strain (`score.strain`) |

## Phase 3: prediction (target 0.3.0)

| Task | Content |
|---|---|
| P3-FEAT | Feature registry; preset `mofal_c` (64 descriptors) checked against the reference code |
| P3-ML | `mofsift.predict`: data sets, ExtraTrees preset, baselines, grouped splits, evaluation, spreads, conformal intervals, applicability; `train`, `predict`, `evaluate` |

## Phase 4: selection (target 0.4.0)

| Task | Content |
|---|---|
| P4-SEL | `mofsift.select`: strategies, constraints, reasons; acquisition preset; exact replay of the three historical batches from the archived rankings; retrospective comparison on the completed pool |
| P4-COST | Cost records and simple cost baselines |

## Phase 5: DFT (target 0.5.0)

| Task | Content |
|---|---|
| P5-PREP | VASP inputs (POSCAR, INCAR, KPOINTS, `POTCAR.spec`), spin starts, Slurm script, dry run; no POTCAR, no submission |
| P5-MAG | Magnetic configurations within a budget; comparison of solutions |
| P5-PARSE | Parsing of OSZICAR, EIGENVAL, CONTCAR (in the reference repository) and of OUTCAR, `vasprun.xml` (Zenodo only); acceptance rules; check against the archived tables |

## Phase 6: campaigns (target 1.0.0)

| Task | Content |
|---|---|
| P6-CAMP | `mofsift campaign`: snapshots, data and model versions, replay, stopping rules; never starts external jobs |

## Final

| Task | Content |
|---|---|
| F-AUDIT | Independent review; `FINAL_AUDIT.md`, `VALIDATION_REPORT.md`, `REMAINING_WORK.md` |

## Rules that hold for every task

No silent change of an existing column. No fabricated value, reference or test result. Missing stays missing. New
tools are optional extras. No POTCAR, no job submission, no upload, no release. Tests are not weakened to make an
implementation pass; a test that encoded an environment-dependent value is rewritten to test the property it meant.
