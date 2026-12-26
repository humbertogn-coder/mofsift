# MOF45: a reference benchmark built from a published study

The DFT calculations of the study behind mofsift, as a benchmark: 45 hypothetical frameworks
computed with PBE-D3(BJ), 36 accepted band-gap labels, 9 frameworks without a label and the cost of
all of them. The name is provisional. Documentation: [docs/benchmarks.md](../../docs/benchmarks.md)
and [docs/relaxation-validation.md](../../docs/relaxation-validation.md).

| Part of the split | Primary frameworks | Accepted labels | Without a label | Spin runs |
|---|---|---|---|---|
| Iteration 0 | 11 | 6 | 5 | 4 |
| Iteration 1 | 8 | 6 | 2 | 3 |
| Iteration 2 | 8 | 6 | 2 | 3 |
| Pool completion | 18 | 18 | 0 | 15 |
| **Total** | **45** | **36** | **9** | **25** |

A spin run is a further electronic solution of a primary framework at the same geometry. It is a
sibling of that framework, never an observation of its own; for 13 labels the accepted gap is the
gap of such a run, and the manifest names it.

## What is in this folder

| File | What it is |
|---|---|
| `import_mof45.py` | Reads one commit of the reference repository, verifies the counts and writes the manifest, the table and the geometry file |
| `manifest.schema.json` | JSON Schema of the manifest (`schema_version` 1.0) |
| `manifest.json`, `frameworks.csv` | The import of tag v1.1 (commit `5c27865`); generated, committed, and compared byte for byte with a new import by a test |
| `chgnet_validation.py` | Archived CHGNet pre-relaxation against DFT structural failure; result in `docs/data/relaxation_validation_mof45.json` |
| `prepare_xtb_benchmark.py`, `xtb_benchmark.py` | Input and statistics of the electronic benchmark (xTB against the DFT gaps); result in `docs/data/xtb_benchmark_mof45.json` |
| `surrogate_evaluation.py` | Archived predictions of the study's four surrogate models against the 36 accepted DFT gaps, without retraining; result in `docs/data/surrogate_evaluation_mof45.json`, discussed in `docs/uncertainty.md`. Reads `data/al` at commit `3cadf19` and needs `mofsift[ml]` for nothing (statistics from `mofsift.predict.metrics`) |
| `reproduce_surrogate.py` | Trains the study's surrogate again on the QMOF table and compares with the archived predictions of iteration 0. Needs `qmof.csv` (not redistributed) and scikit-learn; run: identical |
| `relaxation_value.py` | All 45 frameworks relaxed again with mofsift from the assembled structures; geometry, pores and xTB against the DFT geometry, the five collapses, by task; results in `docs/data/relaxation_value_mof45.json` and `..._chgnet_d3.json`, discussed in `docs/relaxation-value.md` |
| `chgnet_d3.py` | CHGNet plus the D3(BJ) term as a calculator for `describe.relax` (needs `dftd3`) |
| `finetuning_inventory.py` | What the archived runs hold for training a potential: a count; result in `docs/data/finetuning_inventory_mof45.json` |
| `raw_outputs.py` | The readers and rules of `mofsift.dft` on the raw VASP outputs of the study (Zenodo 10.5281/zenodo.25618593), against its tables, and a count of the steps usable for a potential; result in `docs/data/raw_outputs_mof45.json` |
| `potential_errors.py` | CHGNet, alone and with D3(BJ), against DFT forces, pressure and energies along the relaxations; result in `docs/data/potential_errors_mof45.json` |
| `mof45_stats.py` | Exact binomial intervals, bootstrap intervals, ROC-AUC, enrichment |
| `replay_selection.py` | The three batch selections of the study chosen again with `mofsift.select`, from what was known at each iteration; result in `docs/data/selection_replay_mof45.json` |
| `selection_retrospective.py` | What other selection rules would have chosen from the completed pool of iteration 2, against random selection; result in `docs/data/selection_retrospective_mof45.json` |

Nothing here is imported by the `mofsift` package. The scripts need a mofsift environment (numpy,
scipy, ASE, PyYAML, jsonschema; pandas for the electronic benchmark).

```bash
git clone https://github.com/humbertogn-coder/MOF_3D_Generator
python benchmarks/mof45/import_mof45.py --source MOF_3D_Generator --out mof45            # import
python benchmarks/mof45/import_mof45.py --source MOF_3D_Generator --out benchmarks/mof45 --check
python benchmarks/mof45/chgnet_validation.py --source MOF_3D_Generator --out mof45 --markdown
MOFSIFT_REFERENCE_REPO=$PWD/MOF_3D_Generator python -m pytest -m reference                # the tests on the real data
```

The scripts read the commit from the git objects (`git archive`) and never write into the
reference repository.

## What is redistributed, and what is not

The licence file of the reference repository releases its code under MIT and the data files of
`data/catalogue`, `data/al`, `data/dft` and `results` under CC BY 4.0. It does not name
`data/prerelaxed`, `data/xtb`, `data/pormake_audit` or `runs`. The boundary drawn here:

- **Committed to mofsift**: the scripts, their tests, the schema, and `manifest.json` and
  `frameworks.csv`, which are derived from the CC BY 4.0 tables. Changes with respect to the
  tables: values were selected, renamed, rounded and joined per framework; failure classes, the
  relation between a label and the run it comes from, energy differences between spin solutions,
  gap ranges and sums of core-hours were added.
- **Referenced, not copied**: every structure file, by path and SHA-256. No coordinates are in
  this repository.
- **Generated on request, not committed** (listed in `.gitignore`): `geometry_changes.json` and
  `chgnet_criteria.csv`, which hold numbers computed from files of the folders the licence does not
  name (volume and angle changes, the CHGNet screen of every framework).
- **Two things that do come from those folders**, stated so that the owner can decide: the manifest
  says for each framework which geometry its DFT relaxation started from (a category, found by
  comparing the DFT input with the CIF and with the CHGNet structure), and the result file of the
  relaxation validation holds aggregate counts and the CHGNet volume and angle change of the five
  frameworks that failed in DFT.

## Attribution and citation

Data: C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena, *Active learning for low-band-gap 3D
metal-organic frameworks (code and data)*, <https://github.com/humbertogn-coder/MOF_3D_Generator>,
tag v1.1 (commit `5c27865be4b548d89ea48546e67f584bdf86c728`), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); modified as described above.

Its `CITATION.cff` asks: "If you use this code or data, please cite the article and this
repository." The article is named in the README of the repository as the manuscript *Active
learning guided screening of three-dimensional metal-organic frameworks: prospective DFT validation
and the limits of band gap prediction*, by the same authors; the repository gives no journal
reference for it. The same README gives the DOI `10.5281/zenodo.25217915` for the raw VASP outputs.
The attribution is repeated inside `manifest.json`.
