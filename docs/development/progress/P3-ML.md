# P3-ML: feature preset, prediction, uncertainty, applicability, evaluation

Branch `feat/ml`, merged into `dev/platform`. This page was written at integration (2026-12-25)
from the code, the documentation and the tests of the branch; its developer was cut off before
writing one.

## Status per part

| Part | Status | Validated against, or blocked by |
|---|---|---|
| A. Feature registry, preset `mofal_c` (64 descriptors) | VALIDATED | the study's own code on its 131 catalogue frameworks, name by name and in order (`reference`-marked test) |
| B. Models, model folders and cards, splits, metrics, conformal intervals, applicability | TESTED | synthetic data and hand-computed values. The preset `mofal_extra_trees` equals the study's training code on the same synthetic rows |
| C. `mofsift train`, `predict`, `evaluate`, stage `predict` | TESTED | command-line tests; a joint run with `select` (`tests/test_predict_select.py`) |
| D. Retrospective evaluation of the archived predictions | VALIDATED (computation), 36 selected labels | numbers in [uncertainty.md](../../uncertainty.md) |
| E. Reproduction of the study's surrogate on QMOF | **BLOCKED** | needs the QMOF table (`MOFSIFT_QMOF_CSV`), which is not on the development machine; script and test exist, never run on the real table |
| F. Documentation | done | `machine-learning.md`, `uncertainty.md`, limitations, migration, changelog |

No model has been trained on real data with mofsift. Interval coverage was measured on synthetic
data only.

## Numbers of part D

- Error of the archived surrogate on labels it was not trained with: 0.42, 0.40, 0.38 and 0.37 eV
  for iterations 0 to 3 (36, 30, 25 and 18 labels).
- Frozen against retrained model on labels neither had seen: differences of -0.011 to -0.017 eV.
  No practically relevant gain from retraining is shown.
- The mean DFT gap per metal known at the time had a smaller error than each retrained surrogate
  (by 0.14 to 0.19 eV, intervals excluding zero).
- Of 15 labels below 0.5 eV the frozen model predicts 4 below 0.5 eV.
- `sigma_tree`: 21 of 36 labels within one, 33 of 36 within two; no relation with the absolute
  error is shown. The applicability flag does not separate the errors on this set.

## Limits

One label per framework and four metals; the labelled frameworks were chosen, not sampled. A model
folder holds a joblib file, which runs code when loaded. Not run: Windows, macOS.

## Next

Run `benchmarks/mof45/reproduce_surrogate.py` where the QMOF table is; only then can the
statement "reproduces the study's surrogate" be made.
