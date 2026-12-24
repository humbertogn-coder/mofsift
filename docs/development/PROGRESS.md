# Progress

Statuses: PENDING, IN_PROGRESS, IMPLEMENTED (code and tests exist), TESTED (its tests and the whole core tier pass
after integration), VALIDATED (checked against independent data), BLOCKED, DEFERRED.

"Implemented" and "tested" say nothing about scientific validity; only VALIDATED does, and each task page says
against what.

| Task | Priority | Status | Page |
|---|---|---|---|
| A-AUDIT initial audit, plan, assumptions | P0 | TESTED | [INITIAL_AUDIT.md](INITIAL_AUDIT.md) |
| P1-STRUCT dimensionality, identity | P0 | PENDING | |
| P1-CHEM chemistry checks | P1 | PENDING | |
| P1-XTB xTB frontier quantities | P0 | PENDING | |
| P1-STORE stored results, failures, retry | P0 | PENDING | |
| P1-REL release readiness | P0 | PENDING | |
| P2-BENCH reference benchmark | P1 | PENDING | |
| P2-RELAX relaxation interface | P1 | PENDING | |
| P2-ORB orbital character | P2 | PENDING | |
| P2-SA SBU families, linker strain | P2 | PENDING | |
| P3-FEAT feature preset | P1 | PENDING | |
| P3-ML prediction | P1 | PENDING | |
| P4-SEL selection | P1 | PENDING | |
| P4-COST cost records | P2 | PENDING | |
| P5-PREP VASP inputs | P2 | PENDING | |
| P5-MAG magnetic configurations | P2 | PENDING | |
| P5-PARSE DFT parsing | P2 | PENDING | |
| P6-CAMP campaigns | P2 | PENDING | |
| F-AUDIT final audit | P0 | PENDING | |

## Log

- 2026-12-24: audit of both repositories; baseline core tier 499 passed (Python 3.12), external tier 16 passed and 2
  failed with current package versions; branch `dev/platform` created from `ccd3f77`.
