# What is validated, and against what

"Tested" means that the software does what its documentation says. "Validated" means compared with data that did not
come from mofsift. A feature can be the first without the second, and neither means that a method predicts a property.
Details are on the pages named.

## Maturity of each part

| Word | Meaning |
|---|---|
| **Core** | Works with the plain install. Covered by tests on Linux, Windows and macOS |
| **Optional** | Needs an extra package. Run with the real tool, on Linux |
| **Experimental** | Works and is tested. What it is worth for a decision is not established, and it may change |
| **Not yet tested** | Written, and never run with the real program |

| Part | Maturity |
|---|---|
| Reading CIF files, structural checks, composition, filters, provenance, export, `validate`, `merge` | Core |
| Assembly with PORMAKE; pore geometry with pyzeo (Zeo++); xTB with tblite; relaxation with CHGNet | Optional |
| Synthetic-accessibility components; chemistry checks; linker strain | Experimental |
| Prediction, uncertainty, batch selection, campaigns; VASP inputs and outputs | Experimental |
| Relaxation with MACE; the Zeo++ `network` program; a Slurm job array; the VASP job script; WSL | Not yet tested |

## Validated

| What | Against | Result |
|---|---|---|
| Reference data set (45 frameworks, 36 labels, 9 without, 25 spin runs) | tables of the reference study, v1.1 and main | all counts and values agree |
| Periodic rank | pymatgen and ASE on the same bonds; 131 catalogue frameworks | agree |
| Building-unit families | node descriptions of the study, 131 frameworks | 130 agree |
| Feature preset `mofal_c` (64) | code of the study, 131 frameworks | equal bit for bit |
| Model preset `mofal_extra_trees` | the study's surrogate of iteration 0: trained again on 20,372 QMOF rows, 131 archived predictions | equal to 1e-15 eV, spreads and applicability flags too |
| Acquisition rule and batch rules | the three archived batches | reproduced row for row |
| Reading OUTCAR, vasprun.xml, OSZICAR, EIGENVAL, CONTCAR; acceptance rules | raw outputs of all 45 frameworks | 45 of 45 decisions to accept or not, and 36 of 36 labels, after one correction made on these data. The *class* of the exclusion agrees for 8 of 9: the study gave that of the nickel framework by hand; [dft.md](dft.md#validation-against-the-raw-outputs) lists 11 differing values and their causes |
| Written VASP inputs | 117 archived stage folders | all differences explained; [dft.md](dft.md) |
| Orbital populations of tblite | ethylene, benzene, water, where symmetry fixes the answer | agree |

## Negative results, to be read before using a number

| Question | Answer on the data available |
|---|---|
| Do the xTB columns order open-shell frameworks by their DFT gap? | **No.** Spearman -0.11 [-0.49, 0.40] (28 labels, assembled) and -0.02 [-0.42, 0.38] (27, relaxed); the error of `xtb_gap` is twice that of a constant ([benchmarks.md](benchmarks.md)) |
| Does the CHGNet pre-relaxation foresee the DFT collapses? | **No.** `relax_pass` flags 0 of 5 ([relaxation-validation.md](relaxation-validation.md)) |
| Does any selection rule beat random selection on the completed pool? | **Not shown.** The study chose 8 of 26 eligible frameworks. 3 of the 8 have a gap below 0.5 eV, against 3.08 expected from a random 8, with the labels as published ([candidate-selection.md](candidate-selection.md)) |
| Does the surrogate recognise low gaps? | **Rarely.** 153 of 1,674 QMOF rows below 0.5 eV; 16 with whole metals held out ([machine-learning.md](machine-learning.md#on-the-qmof-table)) |
| Does the conformal interval cover new metals? | **Not as promised.** 82 % at a nominal 90 % with whole metals held out; 90.5 % in a random split |
| Did retraining help the study's surrogate? | **Not in a relevant amount**: 0.01 to 0.02 eV at an error of 0.4 eV. The mean gap per metal did better ([uncertainty.md](uncertainty.md)) |

## Not validated

- xTB gaps in general: eight closed-shell labels of one node are too few.
- Chemistry checks: a plausibility run on the catalogue that was also used to correct two rules.
- Linker strain: no comparison with DFT or with synthesis outcomes.
- Prediction for hypothetical frameworks: the preset was evaluated on held-out QMOF rows only
  ([machine-learning.md](machine-learning.md#on-the-qmof-table)).
- The `mace` backend: no model was ever loaded.
- WSL, a cluster, the Zeo++ binary; PORMAKE and CHGNet on Windows.

## Three kinds of evidence

| Kind | What it shows | Where |
|---|---|---|
| Tests with stand-ins | The logic of mofsift, failures included | most of the core tier; all of MACE; the Zeo++ binary; the VASP job script |
| Runs with the real tool | That the tool is called correctly | PORMAKE, pyzeo, tblite, CHGNet, scikit-learn |
| Comparison with DFT | How good the numbers are, for the set that was compared | the [MOF45 benchmark](benchmarks.md): 45 frameworks, six nodes with labels |

## Tests

The jobs are defined in [`ci.yml`](../.github/workflows/ci.yml). They run on every pull request, on every change of
`main`, and once a week with the newest versions of all dependencies. Whether they pass is on the page of the
[runs on `main`](https://github.com/humbertogn-coder/mofsift/actions/workflows/ci.yml?query=branch%3Amain) and next to
every commit, not here. Before you rely on a commit, look at its own run.

| Job in `ci.yml` | System | What it runs |
|---|---|---|
| `tests` | Linux with Python 3.11, 3.12 and 3.13; Windows and macOS with Python 3.12 | the core tier: everything that needs no optional tool |
| `ml` | Linux | the same with scikit-learn and pyarrow: prediction, selection and campaigns, which `tests` skips in part |
| `external` | Linux | PORMAKE, pyzeo and tblite for real, and three example runs |
| `relax` | Linux | real relaxations with CHGNet |
| `build` | Linux | wheel and sdist, installed and used outside the repository |
| `lint` | Linux | ruff |

A green core tier on Windows and macOS says that the core works there. It says nothing on the optional tools on those
systems. Tests that need the reference study (`reference`) or `qmof.csv` run on the development machine only.
