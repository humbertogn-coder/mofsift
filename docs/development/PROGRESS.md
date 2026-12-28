# Progress

Statuses: PENDING, IN_PROGRESS, IMPLEMENTED (code and tests exist), TESTED (its tests and the whole core tier pass
after integration), VALIDATED (checked against independent data), BLOCKED, DEFERRED.

"Implemented" and "tested" say nothing about scientific validity; only VALIDATED does, and each task page says
against what. A task can be TESTED as software and unvalidated as science; the last column says which.

| Task | Priority | Status | Validated against | Page |
|---|---|---|---|---|
| A-AUDIT initial audit, plan, assumptions | P0 | TESTED | - | [INITIAL_AUDIT.md](INITIAL_AUDIT.md) |
| P1-STRUCT dimensionality, identity, duplicates | P0 | TESTED | periodic rank: pymatgen and ASE on the same bonds; 131 frameworks of the reference catalogue. Not: experimental structures | [progress/P1-STRUCT.md](progress/P1-STRUCT.md) |
| P1-CHEM chemistry checks | P1 | TESTED | not validated (a plausibility run on the 131 catalogue frameworks, which were also used to correct two rules) | [progress/P1-CHEM.md](progress/P1-CHEM.md) |
| P1-XTB xTB frontier quantities | P0 | TESTED | regression vectors and tblite calculations; not against DFT (that is P2-ELEC) | [progress/P1-XTB.md](progress/P1-XTB.md) |
| P1-STORE stored results, failures, retry | P0 | TESTED | a work folder of the previous version: same values, nothing recomputed | [progress/P1-STORE.md](progress/P1-STORE.md) |
| P1-REL integration, release readiness | P0 | TESTED | CI green on Linux, Windows and macOS (December 27); WSL, cluster, Zeo++ binary not run | [progress/P1-REL.md](progress/P1-REL.md) |
| P2-BENCH reference benchmark, CHGNet validation | P1 | VALIDATED (counts, tables) | counts and tables against the reference repository at v1.1 and main; CHGNet analysis from archived data, 5 positives only | [progress/P2-BENCH.md](progress/P2-BENCH.md) |
| P2-ELEC electronic benchmark (xTB against DFT labels) | P1 | VALIDATED (computation) | 36 labels; negative result for open-shell frameworks | [../benchmarks.md](../benchmarks.md) |
| P2-RELAX relaxation interface | P1 | TESTED | chgnet and ASE calculators run; **mace never run** | [progress/P2-RELAX.md](progress/P2-RELAX.md) |
| P2-ORB orbital character | P2 | TESTED | conventions of tblite on molecules; not against DFT | [progress/P2-RELAX.md](progress/P2-RELAX.md) |
| P2-SA SBU families, linker strain | P2 | TESTED | families: 130 of 131 catalogue nodes; strain: not validated | [../score.md](../score.md) |
| P3-FEAT feature preset | P1 | VALIDATED | code of the study, bit for bit | [progress/P3-ML.md](progress/P3-ML.md) |
| P3-ML prediction | P1 | TESTED | the surrogate of iteration 0 reproduced on QMOF; hold-out error and coverage on QMOF | [progress/P3-ML.md](progress/P3-ML.md) |
| P4-SEL selection | P1 | VALIDATED (replay) | the three batches of the study; no rule shown to beat random | [progress/P4-SEL.md](progress/P4-SEL.md) |
| P4-COST cost records | P2 | TESTED | - | [progress/P4-SEL.md](progress/P4-SEL.md) |
| P5-PREP VASP inputs | P2 | VALIDATED (inputs) | archived inputs of the study; never run with VASP | [progress/P5-DFT.md](progress/P5-DFT.md) |
| P5-MAG magnetic configurations | P2 | TESTED | archived MAGMOM lines | [progress/P5-DFT.md](progress/P5-DFT.md) |
| P5-PARSE DFT parsing | P2 | VALIDATED | 45 frameworks, from the raw outputs alone; one VASP version, one protocol | [progress/P5-DFT.md](progress/P5-DFT.md) |
| P6-CAMP campaigns | P2 | TESTED | synthetic tables; one real round up to the VASP inputs | [../campaigns.md](../campaigns.md) |
| P7-API Python interface, example structures, portability | P0 | TESTED | same files as the command line, byte for byte; core tier green on Windows and macOS in CI | [PYTHON_API_REPORT.md](PYTHON_API_REPORT.md) |
| P7-VALUE value of the relaxation, count for fine-tuning | P1 | VALIDATED (computation) | 45 frameworks relaxed again, against 36 DFT structures; forces and pressure at 301 DFT geometries; 5 collapses only; mace never run | [../relaxation-value.md](../relaxation-value.md) |
| P7-CAMP advanced campaign example | P2 | TESTED | synthetic data only | [../../examples/advanced_campaign](../../examples/advanced_campaign/README.md) |
| F-AUDIT final audit | P0 | TESTED | 24 findings, all addressed | [FINAL_AUDIT.md](FINAL_AUDIT.md) |

## Tests

See [validation.md](../validation.md#tests). Baseline before the work (`ccd3f77`): core 499 passed;
external 16 passed, 2 failed.

## Decisions waiting for the owner

1. `qc.dimensionality.accepted_dimensions` defaults to `[2, 3]`; the brief's example has `[3]`.
2. `describe.reuse.algorithm_changed` defaults to `keep`: stored xTB results of the earlier version are not
   recomputed unasked, and their new columns are empty until `--force --only xtb`.
3. The benchmark folder commits a manifest and a table derived from the study's published data (CC BY 4.0), and
   two items derived from folders the licence file of the reference does not name (see P2-BENCH). Confirm before
   the branch is pushed.
4. xTB: the occupation tolerance (0.05 electron) and the three reliability categories.
5. Chemistry: whether three-coordinate metals and near contacts should warn by default (45 of 131 catalogue
   frameworks get an overall warning).
6. Final names of the benchmark (`MOF45`) and of the presets (`mofal_...`).
7. Whether the finding on xTB (it does not order open-shell frameworks by their DFT gap) changes its place as the
   main electronic descriptor of the screening.

## Log

- 2026-12-24: audit of both repositories; baseline core tier 499 passed (Python 3.12), external tier 16 passed and 2
  failed with current package versions; branch `dev/platform` created from `ccd3f77`.
- 2026-12-24: phase 1 (P1-STRUCT, P1-CHEM, P1-XTB, P1-STORE) and P2-BENCH developed on five branches and merged;
  release-readiness package; test table above.
- 2026-12-25: electronic benchmark run (89 calculations); selection, prediction, DFT interface, relaxation
  backends and orbital character merged; building units, linker strain and campaigns added; final audit and
  corrections.
- 2026-12-26: branch `feat/python-api`: causes of the Windows failures isolated, `mofsift.screen`, the relaxation study with
  CHGNet and CHGNet + D3(BJ), the advanced campaign example, installation from the wheel measured.
