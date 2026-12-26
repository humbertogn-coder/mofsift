# Remaining work

The newest list of what is pending is at the end of [PYTHON_API_REPORT.md](PYTHON_API_REPORT.md#pending); this page is older
(2026-12-25) and still holds where the two do not differ.

## Before a release 0.1.0

1. Decisions of the owner (list in [PROGRESS.md](PROGRESS.md)); above all, whether the items derived from folders
   the licence file of the reference does not name may be published.
2. Push the branch and get the CI green: it has new jobs (macOS, weekly run) that have never run.
3. The open boxes of [releasing.md](../releasing.md): one cluster run, one under WSL, the Zeo++ binary, Windows.
4. A review by the authors of the scientific pages: `electronic-descriptors`, `benchmarks`, `chemistry`, `dft`,
   `magnetism`, `uncertainty`.

**Recommended version:** 0.1.0 for the pipeline (phase 1 and the benchmark), with prediction, selection, DFT and
campaigns announced as experimental. The numbers 0.2 to 1.0 of the brief mark validated features, and those are not.

## Needs a cluster (HPRC)

- The describe stage as a job array, and `--retry-failed` after a scheduler time limit.
- The VASP job script, once, by hand.

## Needs data that is not on the development machine

- The Zenodo archive (10.5281/zenodo.25618593, version 1.1): the readers of OUTCAR and `vasprun.xml`; the 18 pool frameworks.
- A working pair of mace-torch and PyTorch, and a MACE model.

## Needs new DFT calculations

- Any statement on xTB gaps of closed-shell frameworks beyond Zn4O.
- Any statement that a selection rule helps: batches with a random part, or another completed pool.
- Linker strain and the coordination-change criterion of the relaxation: more collapses than five.

## Known gaps in the software

- Several different linkers in one framework: strain is `indeterminate`.
- No automatic stopping rule on model improvement, on purpose ([campaigns.md](../campaigns.md#stopping-rules)).
- MOF Discovery Studio reads the new columns through the column dictionary; it has no views for predictions,
  campaigns or magnetic solutions. No change was made there.
- No separate `benchmark` extra: the benchmark scripts need the core package only.
- qc and generate use one core and read a CIF more than once; the duplicated helpers named by the first audit.

## What can be used now

Generating or importing structures, structural checks, dimensionality and duplicates, composition, pore geometry,
bundles, provenance and retry: usable by others from a checkout. xTB columns: with `xtb_reliability` and the
benchmark page at hand. Chemistry checks, prediction, selection, DFT input and campaigns: usable, experimental.

## Reproducing the numbers

```bash
git clone https://github.com/humbertogn-coder/MOF_3D_Generator
pip install -e ".[dev,generate,zeo,xtb,ml,parquet]"
pytest -m "not external and not relax"
pytest -m "external and not relax"
MOFSIFT_REFERENCE_REPO=$PWD/MOF_3D_Generator pytest -m reference     # every committed result file
```

The xTB benchmark is computed again with the commands in [benchmarks.md](../benchmarks.md).
