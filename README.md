# mofsift

**Config-driven screening of hypothetical metal–organic frameworks (MOFs) for electronic properties.**

One config file declares a set of building blocks; mofsift turns it into a filtered, described and
scored table of hypothetical MOFs, plus a bundle that a static viewer can display.

```
config.yaml -> generate -> qc -> describe -> score -> filter -> export -> viewer
               (PORMAKE)  (QC)  (Zeo++, xTB)  (components)        (JSON + CIF)
```

Most open MOF workflows target gas adsorption. mofsift targets **electronic properties**
(band gap and related proxies).

**Why it exists.** Screening hypothetical MOFs means chaining several tools: one to assemble
structures, checks that throw out the broken ones, fast descriptors, some estimate of whether a
linker is realistic, and a great deal of bookkeeping about what was computed with which version
and what was skipped. mofsift does the chaining and the bookkeeping. Every candidate keeps a row
from start to finish, with a status and a reason for each stage, a value that was not computed
stays empty, and the result is a folder that explains itself. It is meant for choosing what
deserves a DFT calculation, not for replacing one.

> **Status: pre-alpha, no release yet** (version `0.1.0.dev0`). Every stage of the pipeline runs:
> `generate`, `qc`, `describe` (composition, pore geometry, xTB, and an optional pre-relaxation),
> `score` (synthetic-accessibility components), `filter` and `export`. The automated tests cover
> Linux (Python 3.11 to 3.13; with PORMAKE, pyzeo and tblite on 3.12) and, for the parts that need
> none of the optional tools, Windows and macOS. What has not been run anywhere yet (a cluster job array,
> WSL, the Zeo++ binary, the CI job with CHGNet) is listed in [docs/releasing.md](docs/releasing.md).
> Prediction, selection, the DFT interface and campaigns are **experimental**: what is validated, and
> against what, is in [docs/development/VALIDATION_REPORT.md](docs/development/VALIDATION_REPORT.md).

## From a folder of CIF files to a decision

```bash
git clone https://github.com/humbertogn-coder/mofsift && pip install ./mofsift
```

```python
import mofsift as ms

ms.example_cifs("cifs")  # four small structures that ship with mofsift; or use your own folder
run = ms.screen("cifs/", workdir="work", descriptors=["composition"])

print(run.table[["id", "formula", "qc_pass"]])
print(run.summary())  # what passed, what was left out, and why
run.export("results/")  # table, structures and a manifest that explains itself
```

The core install is enough for that, on Linux, macOS and Windows, without a network. With the
optional tools, the same call relaxes the structures first and adds pore geometry and electronic proxies:

```python
run = ms.screen("cifs/", workdir="work_relaxed", relax="chgnet", descriptors=["zeo", "xtb"])
```

No code to connect PORMAKE, ASE, Zeo++, tblite or CHGNet is needed. The call and the command line are one
pipeline: `mofsift run work/screen.yaml` repeats it. All arguments: **[docs/python.md](docs/python.md)**.

| You want to | Go to |
|---|---|
| Check a first set of structures | the example above, then [docs/python.md](docs/python.md) |
| Assemble MOFs and learn what each number means | the [tutorial](docs/tutorial.md): nine candidates in about two minutes of computing |
| Know whether relaxing first is worth it | [docs/relaxation-value.md](docs/relaxation-value.md) |
| Run a campaign: model, batch, VASP inputs, next round | [examples/advanced_campaign](examples/advanced_campaign/README.md) (experimental) |

All the documentation: [docs/](docs/README.md).

## Read this first

- All structures are **hypothetical**. Passing the structural checks does not make a framework
  stable or synthesisable.
- The optional pre-relaxation is a **screen** with a machine-learned potential. A framework that
  keeps its shape in it is not thereby stable.
- A low band gap is **not** electrical conductivity.
- xTB band gaps are **proxies**. On the 45-framework reference set, `xtb_gap` of frameworks with
  unpaired electrons did not order them by their DFT gap better than chance, and its error was
  larger than that of a constant ([docs/benchmarks.md](docs/benchmarks.md)); only eight closed-shell
  labels, of one node, could be tested. For cells with
  unpaired electrons the legacy column `xtb_gap` is not a gap at all: use the columns that say
  which levels they separate ([docs/electronic-descriptors.md](docs/electronic-descriptors.md)).
  `high_spin` and `low_spin` fix a number of unpaired electrons; they are not magnetic states.
- The structural and chemistry checks grade a geometry. Oxidation states are **estimates**, and
  a structure that passes every check is not thereby synthesisable.
- The synthetic-accessibility components are reported separately. An optional rank-based
  summary exists; it is an indicator, never a probability.

More in [docs/limitations.md](docs/limitations.md).

## Install

Python 3.11–3.13. What each extra adds, its size, and what still needs a binary or model weights:
[docs/install.md](docs/install.md#what-each-extra-installs). On Linux, macOS or WSL, everything but PyTorch:

```bash
pip install -e ".[all]"          # PORMAKE, pyzeo (Zeo++), tblite (xTB), pyarrow, and the ml extra
```

Pore geometry (Zeo++) and the xTB electronic proxies are the descriptors this package exists
for. They are optional only in the sense that a run does not crash without them: the stage is
skipped and the table says why. Smaller installs:

```bash
pip install -e .                 # core: config, structure I/O, QC, SMILES linkers, linker scores
pip install -e ".[generate]"     # + PORMAKE (structure assembly)
pip install -e ".[zeo,xtb]"      # + pyzeo and tblite
pip install -e ".[relax]"        # + chgnet for the optional pre-relaxation (brings PyTorch, several GB)
pip install -e ".[all,dev]"      # everything except chgnet, plus pytest and ruff
```

`pyzeo` and `tblite` have no Windows wheels. On Windows the core tier and PORMAKE work natively;
run the geometry and xTB stages under WSL or on a cluster. Conda users: `environment.yml`
(everything, Linux) and `environment-min.yml` (core only, any OS).

## Quickstart on the command line

```bash
mofsift init                  # writes a commented example config: mofsift.yaml
mofsift doctor mofsift.yaml   # tools found, config valid, how many candidates, which stages run
mofsift run mofsift.yaml      # generate, qc, describe, score, filter, export
mofsift validate export/demo_irmof    # check the bundle that was written
```

The example config assembles two IRMOF-type frameworks with PORMAKE (Zn4O node on the `pcu` net
with BDC and BPDC) and checks them; it takes a few seconds. The result you keep or share is the
**bundle**:

```
export/demo_irmof/
  manifest.json          what is in the bundle and what produced it: config, filters, tool
                         versions, checksums, and what every column means
  candidates.csv         the rows that passed the filters, every column
  candidates.json        the same rows as JSON records, for a viewer
  structures/<id>.cif    one CIF per record
```

The steps on the way are in `work/`, and every row stays there, rejected or not:

```
work/
  01_generate.csv        one row per candidate: id, blocks, formula, path of the CIF, status
  02_qc.csv              the same rows plus the check results and qc_pass
  03_describe.csv        the same rows plus composition, pore geometry and xTB columns
  04_score.csv           the same rows plus the synthetic-accessibility components
  05_filter.csv          the same rows plus filter_pass and the filters each row failed
  describe/              one stored result per structure and sub-stage (reused on later runs);
                         with the pre-relaxation on, also the relaxed structures
  run.log                what ran, what was skipped, and why
  *.meta.json            what produced each table (versions, config hash, counts)
  structures/<id>.cif    one CIF per structure
  structures/<id>.build.json   bond list and node misfit of structures assembled by PORMAKE
  blocks/<name>.xyz      building blocks made from SMILES linkers, in PORMAKE's format
```

`qc` also says in how many directions each bonded network is periodic (a molecule in a box and
a chain fail by default; sheets and frameworks pass; guests and interpenetration are reported),
gives every structure a `geometry_hash`, and can search for rows that hold the same structure
(`qc.duplicates`): [docs/dimensionality.md](docs/dimensionality.md). Optional chemistry checks
(charge balance, coordination, carboxylates, protonation, metal-ligand distances) grade each
structure as `pass`, `warning`, `fail`, `indeterminate` or `not_applicable` without changing
`qc_pass` unless asked to: [docs/chemistry.md](docs/chemistry.md).

Stages can also be run one at a time (`mofsift generate`, `qc`, `describe`, `score`, `filter`,
`export`). Structures and descriptor results that already exist in the work folder are reused;
`--force` computes them again.

### Descriptors

`mofsift describe` adds composition descriptors, pore geometry from Zeo++ (LCD, PLD, accessible
surface and volume) and periodic GFN-xTB levels and gap. By default only structures that passed
qc get the last two. Every result is stored per structure, so an interrupted run continues, and
a table can be split over cluster jobs (`--block 3/20`) and assembled afterwards, even on a
machine without the tools. If pyzeo or tblite is missing the stage is skipped with a warning.
Columns, settings and what the xTB numbers mean: [docs/describe.md](docs/describe.md).

Each stored result records what produced it (tool and version, algorithm version, settings,
checksum of the structure), is validated when it is read, and is reused, shown as an archived
result or computed again according to `describe.reuse`. A failure has a category (`timeout`,
`memory_error`, `electronic_nonconvergence`, ...) and a history, and
`mofsift describe CONFIG --retry-failed` or `--retry-reason timeout` computes failures again
without touching what succeeded: [docs/reproducibility.md](docs/reproducibility.md).

Optionally, the structures are **relaxed first** with a machine-learned potential (CHGNet). The
relaxation marks the frameworks that do not keep their shape (`relax_pass`), and pore geometry
and xTB are then computed on the relaxed structure; `descriptor_structure` says for every row
which geometry was used, and `relax_warnings` what to look at. It is off unless the config sets `describe.relax.enabled: true`, and it
needs `pip install -e ".[relax]"`. See [docs/relax.md](docs/relax.md).
Installing the tools (Linux, Windows with WSL, clusters): [docs/install.md](docs/install.md).

### Synthetic-accessibility components

`mofsift score` adds separate, named components: SA score, SCScore, size and rotatable bonds of
the linker, and how many distinct synthesised MOFs in a reference built from the QMOF database
share the candidate's topology, metal, linker, and metal-linker pair. None is a probability.
How well each one separates synthesised from hypothetical MOFs is measured and reported in
[docs/score-validation.md](docs/score-validation.md); details in [docs/score.md](docs/score.md).

### Prediction (optional)

`mofsift train` fits a surrogate model to a labelled table you provide and writes it with a model
card; with `predict.enabled: true` its predictions become columns of the run (`prediction`, two
ensemble spreads, a conformal interval, an applicability flag) that filters can use;
`mofsift evaluate` compares predictions with labels. Needs `pip install "mofsift[ml]"`. mofsift
ships no trained model, a spread is not a calibrated uncertainty, and a model file runs code when
it is loaded: [docs/machine-learning.md](docs/machine-learning.md),
[docs/uncertainty.md](docs/uncertainty.md).

### Filters, bundles, merging

```yaml
filter:
  - "qc_pass == True"
  - "xtb_gap_closed_shell < 1.5"      # empty, and so not passed, where the gap is not a HOMO-LUMO gap
```

A row is exported when every filter is true for it. A filter that cannot be decided because a
value is missing (no xTB result, for example) does not pass, and the table says which value was
missing; nothing is guessed. `mofsift validate DIR` checks a bundle anywhere, without the config
or the work folder. `mofsift merge A B --out C` joins bundles (several configs shown as one set,
or one config computed on two machines) and stops on values that disagree.
Details: [docs/export.md](docs/export.md).

The commands for Windows, a Slurm cluster and GitHub are collected in
[docs/running.md](docs/running.md).

### After the screening (optional)

| Step | Command | Page |
|---|---|---|
| Predict a property with a model you trained | `mofsift train`, `predict`, `evaluate` | [machine-learning.md](docs/machine-learning.md), [uncertainty.md](docs/uncertainty.md) |
| Choose a batch under caps and a budget | `mofsift select` | [candidate-selection.md](docs/candidate-selection.md) |
| Write VASP inputs, read finished runs | `mofsift dft prepare`, `parse`, `compare` | [dft.md](docs/dft.md), [magnetism.md](docs/magnetism.md) |
| Keep the record of several rounds | `mofsift campaign` | [campaigns.md](docs/campaigns.md) |

All are off unless you use them. mofsift ships no trained model and no pseudopotential, and it
never submits a job.

### Linkers from SMILES

Linkers can be PORMAKE's bundled blocks, SMILES, or both in the same run:

```yaml
generate:
  source: pormake
  topologies: [pcu]
  nodes: [N16]
  edges: [E14]
  linkers:
    smiles:
      bdc_nh2: "Nc1cc(C(=O)O)ccc1C(=O)O"    # carboxylic acids are found automatically
      core: "[*]c1ccc([*])cc1"              # or mark the connection points with [*]
    smiles_file: linkers.smi                # one "SMILES name" per line
```

A linker with two connection points is used as an edge; with three or more, as an organic node.
Details and caveats: [docs/generate-and-qc.md](docs/generate-and-qc.md#linkers-from-smiles).

### Starting from your own CIFs

No PORMAKE needed:

```yaml
project: my_structures
generate:
  source: cifs
  cif_dir: my_cifs/          # searched recursively; relative to the config file
```

Each file gets an ID from its content, is copied unchanged to `work/structures/`, and goes
through the same checks. What the checks cover, and every column, is described in
[docs/generate-and-qc.md](docs/generate-and-qc.md).

### Exit codes

0 = done; 1 = a core dependency is broken, a stage cannot run (for example PORMAKE is needed
and missing, or `qc` was called before `generate`), or `validate` found problems; 2 = the config
is invalid or names something that does not exist (a block, a folder, a column in a filter).

A missing optional tool is not an error: the stage that needs it is skipped and the reason is
recorded. Set `enabled: true` together with `on_missing: error` to make a tool mandatory.

## Design rules

- **Every stage only adds columns** and writes `<stage>_status` and `<stage>_skip_reason`.
  Stages never drop rows; filtering is a separate, explicit step.
- **No silent fallbacks.** A value that was not computed is missing, never a default number.
- **Deterministic.** The same config and seed give the same record IDs everywhere, and the same
  tables in the same software environment. A record ID names a design (topology and building
  blocks, or the text of a file); the same framework reached by two designs has two IDs, which
  `geometry_hash` and `qc.duplicates` bring together (see the note on coordinates in
  [docs/generate-and-qc.md](docs/generate-and-qc.md#reruns)).
- **Unknown config keys are errors**, with a suggestion when the key looks like a typo.
- **Filters cannot run code.** Only comparisons, `and`/`or`/`not`, arithmetic and `in` are allowed.
- **A bundle explains itself.** Its manifest carries the config, the filters, the tool versions,
  a checksum of every file and the meaning of every column.

## Roadmap

| # | Milestone | Status |
|---|---|---|
| 1 | Skeleton: install, `init`, `doctor`, config validation, CI | done |
| 2 | Generate (PORMAKE blocks, linkers from SMILES, or existing CIFs) + QC | done |
| 3 | Describe: composition, pore geometry (pyzeo), xTB (tblite) | done |
| 4 | Score: linker and precedent components, with a published validation benchmark | done |
| 5 | Filter and export: table + viewer bundle + manifest; `merge`; `validate` | done |
| 6 | Viewer for bundles: the Bundles section of [MOF Discovery Studio](https://github.com/humbertogn-coder/MOF_Discovery_Studio) | done |
| 7 | Tutorial, reference pages, contribution guide, release checklist | done |
| 8 | Optional pre-relaxation with a machine-learned potential (CHGNet) | done |
| 9 | Reliability: periodic dimensionality, chemistry checks, xTB columns by occupation class, provenance of stored results, failure categories and retry, structure identity | done |
| 10 | First release (0.1.0), after the checks in [docs/releasing.md](docs/releasing.md) | next |
| 11 | Reference benchmark from the study data; relaxation validated against DFT failures | done: import, CHGNet analysis, xTB benchmark |
| 12 | Relaxation backends, orbital character, prediction, candidate selection, DFT preparation and parsing, campaigns | written, experimental; what is validated and what is not: [docs/development/VALIDATION_REPORT.md](docs/development/VALIDATION_REPORT.md) |
| 13 | Python interface (`mofsift.screen`), example structures in the package, value of the relaxation by task, advanced campaign example | done; see [docs/development](docs/development/PYTHON_API_REPORT.md) |

## Development

```bash
pip install -e ".[dev]"
pytest            # tests that need an optional tool are marked "external" and skip without it
pip install -e ".[dev,generate]" && pytest -m external   # the tests that build with PORMAKE
ruff check .
ruff format --check .
python -m mofsift.config > src/mofsift/schemas/config.schema.json   # after changing the config model
python -m mofsift.export.schemas src/mofsift/schemas                # after changing a column or the manifest
python -m mofsift.docgen docs                                       # after either: docs/config.md, docs/columns.md
```

How to report a problem, the rules of the code and what a change needs:
[CONTRIBUTING.md](CONTRIBUTING.md).

## Origin, licence and citation

The general-purpose parts of this package derive from the research code
[MOF_3D_Generator](https://github.com/humbertogn-coder/MOF_3D_Generator)
(C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena; MIT). The package itself (`src/mofsift`)
holds no study-specific catalogue, DFT result, prediction or trained model. The folder
[benchmarks/mof45/](benchmarks/mof45/README.md), which is not part of the installed package,
holds a manifest and one table derived from the study's published data (CC BY 4.0, with
attribution), and the scripts that rebuild them from a checkout of that repository.

MIT licence; see [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).

mofsift builds on PORMAKE, Zeo++ (via pyzeo), tblite, RDKit, ASE and pymatgen. Please cite
them when you use the corresponding stages.

Included third-party data: precedent counts derived from the QMOF database (A. S. Rosen et al.,
Matter 2021, 4, 1578; npj Comput. Mater. 2022, 8, 195), which is distributed under CC BY 4.0, in
`src/mofsift/score/data/`. The file holds counts computed by mofsift, not the original data.

Included third-party code: SCScore (C. W. Coley et al., MIT licence), code and model weights, in
`src/mofsift/score/_scscore/` with its licence and source.
