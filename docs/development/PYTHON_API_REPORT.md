# From a folder of CIF files to a reproducible decision: report

Branch `feat/python-api`, from `fix/ci` (`0cf55f1`), which is `main` (`e9c91a1`) plus one commit. Development machine:
Linux x86_64, two CPU cores, 7 GB. December 26, 2026. Nothing was pushed, published or submitted.

## Where it started

| | |
|---|---|
| `main` on GitHub | `e9c91a1`, the reference commit |
| `fix/ci` on GitHub | `0cf55f1`: help output on GitHub, names of failed tests; not merged when this was written |
| CI run 51757298274 | **not read**: GitHub answers 403 to this machine. The failures were taken from the list in the task and reproduced |
| Zenodo 25618593 | **not read**: the host is blocked here. The README of the reference repository (commit `17fea4a`) says it is version 1.1 of the raw data: the four archives of version 1.0 unchanged, plus the magnetic controls |
| `MOF_3D_Generator` | read only. Benchmark at tag v1.1 (`5c27865`); one table at `17fea4a`, checked against the structures of v1.1 for the 18 labels both have |

## The three CI problems

| Problem | Cause | Correction | State |
|---|---|---|---|
| Help of `evaluate`, messages of `--retry-failed` (Linux, Windows) | Typer forces colours on GitHub, and colour codes split the words; a narrow terminal cuts option names | The tests fix the colour switch and the width before Typer is loaded. The warning about model files is unchanged and still tested | reproduced here with `GITHUB_ACTIONS=true` and with 40 columns, corrected, verified here. **Pending on GitHub** |
| `test_bench_import.py` (Windows) | Git for Windows sets `core.autocrlf=true`; `git archive` then writes CRLF, and every checksum of a text file differs. A real fault of the script and not of the test | `import_mof45.py` reads commits without conversion; a new test sets `autocrlf` on any system | reproduced here by an emulation (CRLF on write, `autocrlf=true`), corrected, verified here. **Pending on Windows** |
| Two tests of `test_dft_prepare.py` (Windows) | Test files written with CRLF break the stand-in for VASP; `bash` on the PATH of a Windows runner can be the launcher of WSL | LF in the test files; the bash of Git for Windows is looked for by its place. The skip on Windows that `fix/ci` had added is **removed**: the script runs there, refuses `EDIT_` values and runs its stages in order | the first cause reproduced and corrected here; the second is reasoned from the documentation of the runner. **Pending on Windows** |
| macOS | the job was cancelled | none | **pending**: no result exists |

The emulation is two properties of Windows on Linux, not Windows. Three tests fail only under the emulation, because it also
writes CRLF into Unix scripts that Windows never runs.

## What changed for a user

- `mofsift.screen`, `mofsift.load`, `Screening`, `example_cifs`, `example_expected`: [../python.md](../python.md).
- `mofsift example`; `generate.cif_dir` may be one file; files written by an earlier run are not read as input.
- Relaxation: capability check, four columns, more provenance: [../relax.md](../relax.md).
- `predict` notes when the training rows were described on another geometry.
- `examples/advanced_campaign`, `examples/slurm/smoke_test.slurm`.
- No config key was added or renamed. Earlier config files give the same tables plus four empty columns.
  All changes: [../migration.md](../migration.md).

## Scientific evidence

[../relaxation-value.md](../relaxation-value.md), with the result files in `docs/data/`. In short:

1. CHGNet repairs assembled bonds (0.054 to 0.006 angstrom) and halves the volume error (6.8 to 3.5 %, 36 labels),
   except for the Co4 and Fe4 clusters, where it makes it worse.
2. It found 0 of 5 collapses, and now it is known why: the potential holds the collapsed structures and puts all five
   *below* the open ones, by 3 to 33 meV/atom, but a relaxation stops in the open minimum. The same holds, by 0.1 to
   10 meV/atom, for the accepted controls: a lower minimum is not a criterion yet.
3. xTB: the relaxation helps for the closed shell (0.47 to 0.18 eV, 8 labels, one node). For unpaired electrons it changes
   nothing. `low_spin` gives a rank correlation of 0.70 that comes from the metals alone (-0.11 within a node).
4. CHGNet with D3(BJ) dispersion, which needs no training, lowers the volume error further (3.5 to 2.8 %) and finds none of
   the collapses either. A fine-tuned model has to beat this one.
5. Fine-tuning: not recommended now. 0 usable frames in the repository; 1,599 ionic steps from 31 relaxations of 25
   parents, 124 of them more than 1 meV/atom apart.

Not shown: any saving of DFT time (a hypothesis); anything about MACE; anything beyond these 45 frameworks.

## Installation, measured

From the wheel, in a new environment outside the repository (Python 3.13, package index close to the machine):

| | Time | Size |
|---|---|---|
| `pip install mofsift` (core) | 12 s | 0.56 GB |
| First example, from `import` to the exported bundle | 4.5 s (2 s the second time) | |
| `pip install "mofsift[all]"` on top | 5 s | 1.2 GB |
| Tutorial, nine candidates with pores and xTB | 2 min | |
| Second example of the Python page, with CHGNet, pores and xTB (existing environment) | 3 min 20 s | 5.9 GB, with the PyTorch found there |

The goal, a useful table in under ten minutes, is met on this machine by a wide margin. With an ordinary connection the
download decides: 160 MB for the core. The `relax` extra was not installed again from the wheel, to avoid
downloading PyTorch twice.

## Tests

@@TESTS@@

## Redistribution

| What | Where it goes | State |
|---|---|---|
| Example structures and their results | wheel, sdist | made for this purpose with PORMAKE (MIT); MIT |
| Precedent counts from QMOF; SCScore code and weights | wheel, sdist | CC BY 4.0 and MIT, attributed |
| `benchmarks/mof45/manifest.json`, `frameworks.csv` | sdist | CC BY 4.0 tables, plus one category (`dft_start`) from folders the licence does not name: **owner decides** |
| `docs/data/relaxation_value_mof45*.json` | sdist | computed here from CC BY 4.0 structures; the comparison with the DFT geometry uses `runs/`, which the licence does not name, as means and, for ten frameworks, as volume changes: **owner decides** |
| `docs/data/finetuning_inventory_mof45.json` | sdist | counts of files in `runs/`: **owner decides** |
| One row per framework (`relaxation_value_mof45.csv`) | not committed | for the same reason |
| `qmof.csv`, raw VASP outputs, POTCAR | nowhere | |

## Pending

1. A CI run of this branch: Windows and macOS above all.
2. Decisions of the owner: the licence of the numbers marked above; whether `low_spin` is worth a note in the config;
   whether a search for collapsed minima (compressed or sheared starts) should be built and tested on new frameworks.
3. Read the raw outputs of Zenodo 25618593 (needs the owner's permission for the download) before any thought of
   fine-tuning, and to complete the 18 labels without structure.
4. MACE: a model file and a mace-torch that imports.
5. By a person: the smoke test on Grace, WSL, the Zeo++ binary, the VASP job script.

**A release is not recommended on this evidence**: the tests are local.
