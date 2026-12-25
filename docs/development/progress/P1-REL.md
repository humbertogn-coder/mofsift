# P1-REL: integration of phase 1 and release readiness

Branch `dev/platform`. Written 2026-12-24.

## Status

**TESTED** for what can be run on the development machine (Linux, 2 cores); the numbers are below.
Not run anywhere: Windows, macOS, WSL, a Slurm cluster, the Zeo++ binary, the CI workflow itself
(the branch has not been pushed). These remain open in [docs/releasing.md](../../releasing.md).

## Integration

The five branches were merged into `dev/platform` in this order: `feat/store`, `feat/xtb`,
`feat/struct`, `feat/chem`, `feat/bench`. Generated files were regenerated after every merge.
Conflicts in shared files were additive (config sections, column entries, template lines,
changelog blocks). Three points needed a decision:

1. **`describe.reuse.algorithm_changed` defaults to `keep`.** See the integration notes of
   [P1-STORE](P1-STORE.md). Reason: with the default of the branch (`recompute`), raising xTB to
   algorithm version 2 would have repeated every stored xTB calculation of an existing work
   folder at the next `mofsift describe` on a machine with tblite, without being asked.
2. **Test files written against the methane stand-in.** The stand-in is periodic in no
   direction and fails the new default (`accepted_dimensions: [2, 3]`). Test files that P1-STORE,
   P1-XTB and P1-CHEM added (`test_store.py`, `test_retry.py`, `test_store_cli.py`,
   `test_xtb_stage.py`, `test_chemistry_stage.py`) take `MOLECULE_QC` from `conftest.py` in their
   `qc` sections, as P1-STRUCT did for the earlier files. No assertion was changed.
3. **The CHGNet analysis of P2-BENCH pins its qc settings** and a test compares them with the
   defaults. The pinned `require_single_framework: true` became `null` (the present default,
   fragments decided by `qc.dimensionality`); the result file was regenerated from the reference
   checkout and no number changed.

Tests changed at integration, and why:

| Test | Change | Reason |
|---|---|---|
| `test_store.py`, `test_retry.py`: helper `_run` | pins a stand-in method of xTB (algorithm version 1, four required columns) | the store tests assumed that xTB is at version 1 without optional columns |
| `test_store.py::test_a_changed_algorithm_is_computed_again_...` and `..._follows_the_stricter_setting` | set `algorithm_changed: recompute` explicitly | they test the `recompute` path, which is no longer the default |
| `test_store.py::test_the_policy_can_keep_or_refuse_...` | one block added that asserts the new default | new default |
| `test_store.py::test_the_policy_keys_are_validated` | expected default `keep` | new default |
| `test_store_cli.py::test_a_work_folder_of_an_earlier_version_keeps_working` | expected messages name "algorithm version 1, now 2" | true for xTB records of the earlier version; the test still asserts that nothing is computed |

## Release readiness (brief 5.7)

| Item | State |
|---|---|
| Build with the declared minimum of the build backend | fixed: `hatchling>=1.27`; built with exactly 1.27.0 (`python -m build --no-isolation`), wheel and sdist; `twine check` passed for both |
| Wheel installed in a clean environment (Python 3.13) | `mofsift --version`, `init`, `doctor`, and a run from two CIFs with `qc.chemistry` and `qc.duplicates` on, `validate` of the bundle: all ran |
| sdist content | holds `benchmarks/mof45/`, not `docs/development/` |
| Data files in the wheel | three schemas, the precedent reference, the SCScore weights with licence |
| `scipy` | declared |
| Config schema test | exact comparison; every config key must have a line in the template |
| The two failing tests with the real tools | rewritten to the property they meant (see the changelog); both pass |
| Documentation statements listed by the audit (section 10) | corrected, except the two history lines of the changelog, which describe the state at their time |
| CI | weekly scheduled run, core tier on macOS, `twine check`, sdist content check added. **Not run.** |
| Extras | unchanged; `ml` (scikit-learn, shap) stays reserved for the prediction stage |
| Slurm examples | unchanged; not run |

Not done, and why: merging the duplicated helpers the audit lists in its section 4, parsing each
CIF once per stage, and several cores for qc and generate (performance; no result changes).

## Tests executed (2026-12-24, after the last merge and the changes above)

| Tier | Environment | Result |
|---|---|---|
| Core, development environment | Python 3.12, every optional tool but chgnet | 906 passed, 7 skipped (the `reference` tests) |
| Core, as CI installs it (`.[dev]` only) | Python 3.11 | 905 passed, 8 skipped |
| Core, as CI installs it | Python 3.13 | 905 passed, 8 skipped |
| Core, as CI installs it | Python 3.12 | 905 passed, 8 skipped |
| `reference` (`MOFSIFT_REFERENCE_REPO` set) | Python 3.12 | 7 passed |
| External: PORMAKE 0.2.3, pyzeo 0.2.0, tblite 0.8.0 | Python 3.12 | 24 passed, 0 failed (baseline before the work: 16 passed, 2 failed) |
| `relax`: chgnet 0.4.2 on the CPU | Python 3.12, separate environment | 3 passed |
| `ruff check .`, `ruff format --check .` | ruff 0.17.8 | clean |

## Limits

- The numbers above are from one machine. Windows and macOS are covered by CI jobs that have not
  run on this branch.
- `mofsift describe --retry-failed` was tested with stand-in backends and with tblite on small
  cells, not on a cluster where the scheduler ends a job.
