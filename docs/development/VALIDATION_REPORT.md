# What is validated, and against what

"Tested" means that the software does what its documentation says. "Validated" means compared with independent
data. A feature can be the first without the second. Details are on the pages named.

## Validated

| What | Against | Result |
|---|---|---|
| Reference data set (45 frameworks, 36 labels, 9 without, 25 spin runs) | tables of the reference study, v1.1 and main | all counts and values agree |
| Periodic rank | pymatgen and ASE on the same bonds; 131 catalogue frameworks | agree |
| Building-unit families | node descriptions of the study, 131 frameworks | 130 agree |
| Feature preset `mofal_c` (64) | code of the study, 131 frameworks | equal bit for bit |
| Model preset `mofal_extra_trees` | the study's surrogate of iteration 0: trained again on 20,372 QMOF rows, 131 archived predictions | equal to 1e-15 eV, spreads and applicability flags too |
| Acquisition rule and batch rules | the three archived batches | reproduced row for row |
| Reading OUTCAR, vasprun.xml, OSZICAR, EIGENVAL, CONTCAR; acceptance rules | raw outputs of all 45 frameworks | 45 of 45 decisions, 36 of 36 labels, after one correction made on these data; [dft.md](../dft.md#validation-against-the-raw-outputs) lists 11 differing values and their causes |
| Written VASP inputs | 117 archived stage folders | all differences explained; [dft.md](../dft.md) |
| Orbital populations of tblite | ethylene, benzene, water, where symmetry fixes the answer | agree |

## Negative results, to be read before using a number

| Question | Answer on the data available |
|---|---|
| Do the xTB columns order open-shell frameworks by their DFT gap? | **No.** Spearman -0.11 [-0.49, 0.40] (28 labels, assembled) and -0.02 [-0.42, 0.38] (27, relaxed); the error of `xtb_gap` is twice that of a constant ([benchmarks.md](../benchmarks.md)) |
| Does the CHGNet pre-relaxation foresee the DFT collapses? | **No.** `relax_pass` flags 0 of 5 ([relaxation-validation.md](../relaxation-validation.md)) |
| Does any selection rule beat random selection on the completed pool? | **Not shown.** 3 low-gap frameworks against 3.08 expected ([candidate-selection.md](../candidate-selection.md)) |
| Does the surrogate recognise low gaps? | **Rarely.** 153 of 1,674 QMOF rows below 0.5 eV; 16 with whole metals held out ([machine-learning.md](../machine-learning.md#on-the-qmof-table)) |
| Does the conformal interval cover new metals? | **Not as promised.** 82 % at a nominal 90 % with whole metals held out; 90.5 % in a random split |
| Did retraining help the study's surrogate? | **Not in a relevant amount**: 0.01 to 0.02 eV at an error of 0.4 eV. The mean gap per metal did better ([uncertainty.md](../uncertainty.md)) |

## Not validated

- xTB gaps in general: eight closed-shell labels of one node are too few.
- Chemistry checks: a plausibility run on the catalogue that was also used to correct two rules.
- Linker strain: no comparison with DFT or with synthesis outcomes.
- Prediction for hypothetical frameworks: the preset was evaluated on held-out QMOF rows only
  ([machine-learning.md](../machine-learning.md#on-the-qmof-table)).
- The `mace` backend: no model was ever loaded.
- Everything on Windows, macOS, WSL and a cluster; the Zeo++ binary; the CI workflow of this branch.

## Tests

Linux, 2026-12-25, after the last change of code. "Core" runs without any optional tool.

| Tier | Environment | Result |
|---|---|---|
| Core | Python 3.12 with PORMAKE, pyzeo, tblite, scikit-learn | 1358 passed, 16 skipped |
| Core, installed as in CI (`.[dev]`) | Python 3.11, 3.12, 3.13 | 1298 passed, 34 skipped, each |
| Core | Python 3.12, pandas 2.2.3, scikit-learn | 1357 passed, 17 skipped |
| External tools (PORMAKE, pyzeo, tblite) | Python 3.12 | 31 passed |
| `relax` (chgnet 0.4.2, CPU) | Python 3.12 | 5 passed, 5 skipped (files that need scikit-learn) |
| `reference` (checkout of the study) | Python 3.12 | 15 passed, 1 skipped (needs `qmof.csv`) |
| The same with `qmof.csv` (`tests/test_bench_reproduce.py`) | Python 3.12 | passed |
| `ruff check`, `ruff format --check` | ruff 0.17.8 | clean |
| Build | hatchling 1.27.0 | wheel and sdist, `twine check` passed |

Skipped tests need a package or a data set that the environment does not have; the reasons are printed.
