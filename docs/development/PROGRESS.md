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
| P1-REL integration, release readiness | P0 | TESTED | Linux only; Windows, macOS, WSL, cluster, Zeo++ binary, CI not run | [progress/P1-REL.md](progress/P1-REL.md) |
| P2-BENCH reference benchmark, CHGNet validation | P1 | VALIDATED (counts, tables) | counts and tables against the reference repository at v1.1 and main; CHGNet analysis from archived data, 5 positives only | [progress/P2-BENCH.md](progress/P2-BENCH.md) |
| P2-ELEC electronic benchmark (xTB against DFT labels) | P1 | IN_PROGRESS | - | |
| P2-RELAX relaxation interface | P1 | PENDING | | |
| P2-ORB orbital character | P2 | PENDING | | |
| P2-SA SBU families, linker strain | P2 | PENDING | | |
| P3-FEAT feature preset | P1 | PENDING | | |
| P3-ML prediction | P1 | PENDING | | |
| P4-SEL selection | P1 | PENDING | | |
| P4-COST cost records | P2 | PENDING | | |
| P5-PREP VASP inputs | P2 | PENDING | | |
| P5-MAG magnetic configurations | P2 | PENDING | | |
| P5-PARSE DFT parsing | P2 | PENDING | | |
| P6-CAMP campaigns | P2 | PENDING | | |
| F-AUDIT final audit | P0 | PENDING | | |

## Tests on `dev/platform` after phase 1 (2026-12-24)

| Tier | Environment | Result |
|---|---|---|
| Core | Python 3.12, development environment | 906 passed, 7 skipped |
| Core, installed as CI does (`.[dev]`) | Python 3.11, 3.12, 3.13 | 905 passed, 8 skipped, each |
| `reference` | Python 3.12, reference checkout | 7 passed |
| External (PORMAKE, pyzeo, tblite) | Python 3.12 | 24 passed, 0 failed |
| `relax` (chgnet 0.4.2, CPU) | Python 3.12 | 3 passed |
| Lint, format | ruff 0.17.8 | clean |
| Build | hatchling 1.27.0; wheel installed on Python 3.13 | built, `twine check` passed, CLI run from the wheel |

Baseline before the work (`ccd3f77`): core 499 passed; external 16 passed, 2 failed.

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

## Log

- 2026-12-24: audit of both repositories; baseline core tier 499 passed (Python 3.12), external tier 16 passed and 2
  failed with current package versions; branch `dev/platform` created from `ccd3f77`.
- 2026-12-24: phase 1 (P1-STRUCT, P1-CHEM, P1-XTB, P1-STORE) and P2-BENCH developed on five branches and merged;
  release-readiness package; test table above.
