# mofsift documentation

New here? Two ways in, one pipeline:

- **From Python**, with your own CIF files: [python.md](python.md), ten lines and ten seconds.
- **From a config file**, assembling the structures: the [tutorial](tutorial.md), nine candidates from config
  to bundle in about two minutes of computing, with every output shown.

## Learn

| Page | What it covers |
|---|---|
| [tutorial.md](tutorial.md) | A first screening from start to finish, and the variation that starts from your own CIF files |
| [python.md](python.md) | `mofsift.screen`: from a folder of CIF files to a table; every argument, one stage at a time, changing the method |
| [examples.md](examples.md) | Twelve worked examples, from a first screening to the replay of a campaign, and which of them were run |
| [install.md](install.md) | Installing mofsift and its tools on Linux, macOS, Windows, WSL and a Slurm cluster |
| [cli.md](cli.md) | The command line: four structures in three commands, the smallest config, every command, exit codes |
| [running.md](running.md) | The commands for a Windows laptop and for a cluster, in order |

## The stages

```
config.yaml -> generate -> qc -> describe -> score -> (predict) -> filter -> (select) -> export
```

| Page | Stage |
|---|---|
| [generate-and-qc.md](generate-and-qc.md) | Building structures from PORMAKE blocks or SMILES linkers, or reading your own CIFs; the structural checks |
| [dimensionality.md](dimensionality.md) | In how many directions the bonded network is periodic (molecule, chain, sheet, framework), guests and interpenetration; the geometry hash and the search for duplicate structures |
| [chemistry.md](chemistry.md) | Optional chemistry checks in qc: charge balance, oxidation states, coordination, carboxylate groups, each with a category and a reason |
| [describe.md](describe.md) | Composition, pore geometry (Zeo++) and xTB proxies; stored results and cluster job arrays |
| [relax.md](relax.md) | Optional pre-relaxation with a machine-learned potential (CHGNet): which frameworks keep their shape, and descriptors on the relaxed structure |
| [score.md](score.md) | The synthetic-accessibility components and the precedent reference |
| [machine-learning.md](machine-learning.md) | Optional prediction with a surrogate model: feature sets, model presets, `train`, `predict` and `evaluate`, model folders, the `predict` stage, a worked example on synthetic data |
| [export.md](export.md) | Filters, the bundle, `validate` and `merge`, and the JSON Schemas |
| [candidate-selection.md](candidate-selection.md) | Optional stage `select`: choosing a batch under a strategy, caps, forced rows and a budget, with a reason for every row; the acquisition rule of the reference study, the replay of its three batches and what a comparison of rules on its completed pool shows |
| [dft.md](dft.md) | Optional, outside the pipeline: VASP input folders for chosen rows (no POTCAR, no submission), reading finished runs, acceptance rules, validation against archived runs |
| [campaigns.md](campaigns.md) | Optional: rounds of select, compute outside, ingest and retrain, with frozen snapshots, a journal and a replay |
| [magnetism.md](magnetism.md) | Initial magnetic moments, collinear configurations and their enumeration, comparison of the solutions found, and how to word what they show |
| [reproducibility.md](reproducibility.md) | Stored results: what a record holds, when it is reused, archived or computed again, where a value came from, moving a work folder between machines |

## Reference

| Page | Content |
|---|---|
| [config.md](config.md) | Every key of the config file, with type and default (generated from the code) |
| [columns.md](columns.md) | Every column of the tables, with unit and meaning (generated from the code) |
| `mofsift COMMAND --help` | The options of each command |
| `src/mofsift/schemas/` | JSON Schemas of the config, of the manifest and of a record |

## Judge the numbers

| Page | Content |
|---|---|
| [validation.md](validation.md) | What is core, optional, experimental or never run; what was validated and against what; negative results |
| [limitations.md](limitations.md) | What the structures, the descriptors and the scores do not tell you. Read it before using a number |
| [electronic-descriptors.md](electronic-descriptors.md) | The xTB columns: definitions, which column answers which question, the spin assumption, and the measurements behind them |
| [uncertainty.md](uncertainty.md) | What stands next to a prediction: the two spreads of an ensemble, conformal intervals, the applicability flag, and what none of them is; the archived predictions of the reference study against its 36 DFT labels |
| [score-validation.md](score-validation.md) | How well each score component separates synthesised from hypothetical MOFs, and how much that depends on the comparison set |
| [relaxation-value.md](relaxation-value.md) | Whether relaxing first is worth it, task by task: geometry, pores, xTB, collapses, cost; and whether a potential should be fine-tuned with the study's DFT data |
| [relaxation-validation.md](relaxation-validation.md) | Whether the CHGNet pre-relaxation would have flagged the frameworks that collapsed in DFT, on the 45 frameworks of the reference study |
| [benchmarks.md](benchmarks.md) | The MOF45 reference benchmark: what it holds, how to import it, the analyses built on it, licence and citation |

## Help and project

| Page | Content |
|---|---|
| [troubleshooting.md](troubleshooting.md) | Common messages and what to do about them |
| [migration.md](migration.md) | What a user of an earlier version must know |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Reporting a problem, setting up for development, the rules of the code |
| [releasing.md](releasing.md) | The steps of a release, for maintainers |
| [release-notes-0.1.0.md](release-notes-0.1.0.md) | Draft of the notes of the first release, which has not happened |
| [../CHANGELOG.md](../CHANGELOG.md) | What changed |

## Looking at results

A bundle is plain files (CSV, JSON, CIF) and can be read with any tool. Two ready-made ways:

- **In a browser:** the Bundles page of
  [MOF Discovery Studio](https://github.com/humbertogn-coder/MOF_Discovery_Studio) opens the
  folder of a bundle, with a table, the meaning of every column and the structures in 3D
  ([tutorial, step 6](tutorial.md#6-look-at-it-in-a-browser)).
- **From Python:** `mofsift.export.read_bundle` returns the manifest and the table as a pandas
  DataFrame ([tutorial, step 8](tutorial.md#8-use-the-result-from-python)).
