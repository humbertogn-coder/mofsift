# From a folder of CIF files to a reproducible decision: report

> **Later (December 27, 2026).** The branch was merged as `730a5fa`. The continuous integration is green in all nine
> jobs, Windows and macOS included: what this page calls pending there is done. The statement on the PLD below is
> withdrawn: between nodes the change cannot be told from zero ([../relaxation-value.md](../relaxation-value.md#geometry)).
> The current state is in [../validation.md](../validation.md).

Branch `feat/python-api`, from `fix/ci` (`0cf55f1`), which is `main` (`e9c91a1`) plus one commit. Development machine:
Linux x86_64, two CPU cores, 7 GB. December 26, 2026. Nothing was pushed, published or submitted.

## Where it started

| | |
|---|---|
| `main` on GitHub | `e9c91a1`, the reference commit |
| `fix/ci` on GitHub | `0cf55f1`: help output on GitHub, names of failed tests; not merged when this was written |
| CI run 51757298274 | **not read**: GitHub answers 403 to this machine. The failures were taken from the list in the task and reproduced |
| Zenodo 25618593 | read on December 26, 2026 from a copy the owner gave (the host is blocked here): the four archives of version 1.0 and the two of the magnetic controls. [What it gave](#the-raw-outputs) |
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

1. CHGNet repairs assembled bonds (0.063 to 0.006 angstrom), brings the pore diameters closer to DFT and halves the volume error (6.8 to 3.5 %, 36 labels),
   except for the Co4 and Fe4 clusters, where it makes it worse.
2. It found 0 of 5 collapses, and now it is known why: the potential holds the collapsed structures and puts all five
   *below* the open ones, by 3 to 33 meV/atom, but a relaxation stops in the open minimum, which for two of the five at
   least is not a minimum of DFT. The same order of energies holds, by 0.1 to
   10 meV/atom, for the accepted controls: a lower minimum is not a criterion yet.
3. xTB: the relaxation helps for the closed shell (0.47 to 0.18 eV, 8 labels, one node). For unpaired electrons it changes
   nothing. `low_spin` gives a rank correlation of 0.70 that comes from the metals alone (-0.11 within a node).
4. CHGNet with D3(BJ) dispersion, which needs no training, lowers the volume error further (3.5 to 2.8 %) and finds none of
   the collapses either. A fine-tuned model has to beat this one.
5. Fine-tuning: nothing for mofsift to ship. The raw outputs hold 2,084 usable steps, which are 274 distinct geometries of
   41 frameworks in 10 families: enough for a test with families left out, not for a product.

### The raw outputs

- The readers of `OUTCAR` and `vasprun.xml` read all 136 and 134 of 136 files (two runs have no finished step), and
  the rules give 45 of 45 decisions and 36 of 36 labels from the files alone ([../dft.md](../dft.md#validation-against-the-raw-outputs)).
- **One fault found and corrected**: a relaxation without `OSZICAR` was rejected although its `vasprun.xml` was complete.
  Two labels of the study are such runs. Two columns now say where steps and energies come from.
- All 36 DFT geometries are in the comparison, 18 before. The change of the PLD can now be told from zero (withdrawn, see the note at the top).
- At the end of all 42 DFT relaxations CHGNet wants to expand the cell, by 2.6 kB on average; D3 removes half.
- Three labels are not the lowest solution known ([../magnetism.md](../magnetism.md#lower-solutions-found-after-the-labels)).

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

All on Linux, on this machine, on the commit before the last (which changed this page only). QMOF, the wheel and the smoke test
were last run before the raw outputs were read; nothing they use has changed since except the DFT parser in the wheel.

| What | Command | Result |
|---|---|---|
| Core tier as in CI, `.[dev]` only | `pytest -m "not external"` on Python 3.11, 3.12, 3.13 | 1348 passed, 36 skipped, on each |
| Core tier with the optional tools, as on GitHub and with 60 columns | `GITHUB_ACTIONS=true COLUMNS=60 pytest -m "not external and not relax"` | 1410 passed, 17 skipped |
| The same with pandas 2.2.3 | | 1409 passed, 18 skipped |
| The same with CRLF on write and `core.autocrlf=true` | emulation, not Windows | 1407 passed, 3 failed: Unix scripts with CRLF, skipped or written otherwise on Windows |
| Real PORMAKE, pyzeo, tblite; the tutorial; the advanced campaign | `pytest -m "external and not relax"` | 34 passed |
| Real CHGNet | `pytest -m relax` | 6 passed, 5 skipped (modules that need scikit-learn, not installed there) |
| Reference repository at v1.1 | `pytest -m reference` | 16 passed, 1 skipped |
| Surrogate of the study on QMOF | `test_bench_reproduce.py` with `qmof.csv` | 4 passed |
| Lint, format | `ruff check .`, `ruff format --check .` | clean |
| Wheel and sdist, `twine check`, clean environment | `python -m build` | built, passed; first example and `mofsift example` run |
| `examples/slurm/smoke_test.slurm` | with `bash`, not submitted | passed |

Skips are optional packages, the reference repository and `qmof.csv` where the run did not give them. Three kinds of evidence,
not to be mixed: tests with stand-ins (most of the core tier, all of MACE), integration with the real program (external,
relax), and validation against DFT (the benchmark only).

| Platform | State |
|---|---|
| Linux, Python 3.11 to 3.13 | verified here; GitHub pending |
| Windows | two causes corrected and emulated; **not run** |
| macOS | **not run**, cancelled in the last known CI run |
| WSL, Grace, Slurm, VASP, Zeo++ binary, MACE, GPU | **not run** |

## Redistribution

| What | Where it goes | State |
|---|---|---|
| Example structures and their results | wheel, sdist | made for this purpose with PORMAKE (MIT); MIT |
| Precedent counts from QMOF; SCScore code and weights | wheel, sdist | CC BY 4.0 and MIT, attributed |
| `benchmarks/mof45/manifest.json`, `frameworks.csv` | sdist | CC BY 4.0 tables, plus one category (`dft_start`) from folders the licence does not name: **owner decides** |
| `docs/data/relaxation_value_mof45*.json` | sdist | computed here from CC BY 4.0 structures; the comparison with the DFT geometry uses `runs/`, which the licence does not name, as means and, for ten frameworks, as volume changes. The same DFT geometries are in the Zenodo record under CC BY 4.0; what is left are the archived CHGNet structures: **owner decides** |
| `docs/data/finetuning_inventory_mof45.json` | sdist | counts of files in `runs/`: **owner decides** |
| One row per framework (`relaxation_value_mof45.csv`) | not committed | for the same reason |
| `docs/data/raw_outputs_mof45.json`, `potential_errors_mof45.json` | sdist | computed from the Zenodo record, CC BY 4.0, named in the files |
| `qmof.csv`, raw VASP outputs, POTCAR | nowhere | |

## Pending

1. A CI run of this branch: Windows and macOS above all.
2. Decisions of the owner: the licence of the numbers marked above; whether `low_spin` is worth a note in the config;
   whether a search for collapsed minima (compressed or sheared starts) should be built and tested on new frameworks.
3. New DFT, if the owner wants it: relax the three frameworks with a lower magnetic solution again in that solution;
   control the magnetic state of the other open-shell labels; single points away from the minima.
4. MACE: a model file and a mace-torch that imports.
5. By a person: the smoke test on Grace, WSL, the Zeo++ binary, the VASP job script.

**A release is not recommended on this evidence**: the tests are local.
