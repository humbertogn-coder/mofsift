# Using mofsift from Python

From a folder of CIF files to a table you can decide with, without connecting any program yourself.

```bash
git clone https://github.com/humbertogn-coder/mofsift.git && cd mofsift
python -m pip install .        # there is no release on PyPI yet
```

## The first example

Runs with the core install, without a network, in about ten seconds of computing:

```python
import mofsift as ms

ms.example_cifs("cifs")  # four small structures that ship with mofsift

run = ms.screen("cifs/", workdir="work", descriptors=["composition"])

print(run.table[["id", "formula", "qc_pass"]])
print(run.summary())
run.export("results/")
```

Three of the four structures pass the structural checks. The fourth is damaged on purpose, stays in
`run.table` like the others, and `run.summary()` says why it is not in the export:

```
  selected:          3 of 4 (qc_pass == True)
    left out: damaged_zn4o_bdc: 1 pair(s) closer than 0.7 A; 1 heavy-heavy or H-H pair(s) closer than 1 A
```

With your own structures: `ms.screen("my_folder/")`, or `ms.screen("one_file.cif")` for a single
file. Subfolders are searched, spaces in the path are fine, and a file that cannot be read costs one row.

## Pore geometry, xTB, and a relaxation first

```python
import mofsift as ms

run = ms.screen(
    "cifs/",
    workdir="work_relaxed",
    relax="chgnet",
    descriptors=["zeo", "xtb"],
)

print(run.summary())
run.export("results_relaxed/")
```

This needs `python -m pip install ".[relax,zeo,xtb]"` in the clone (PyTorch, several GB; no pyzeo or tblite on
Windows: [install.md](install.md)). The three intact example structures take about three minutes on two
CPU cores. What each number is computed on is in the column `descriptor_structure`; both geometries are
kept: `run.structure(id, "initial")` and `run.structure(id, "relaxed")` are `ase.Atoms` objects.

A tool that you ask for and that is not installed stops the call before anything is computed, with the
command that installs it. `on_missing="skip"` goes on without it: its columns stay empty and the
table says why.

## `ms.screen(source, ...)`

| `source` | Meaning |
|---|---|
| a folder, or one `.cif` file | your structures |
| a `.yaml` file | a complete [config](config.md); everything else is written there, not in the call |
| a mapping | the `generate` section: structures are assembled with PORMAKE (below) |

| Argument | Default | Meaning |
|---|---|---|
| `workdir` | `"work"` | Tables, structures and stored results. Called again with the same folder, it computes only what changed |
| `descriptors` | composition | `"zeo"` (pore geometry), `"xtb"` (electronic proxies), or both; composition is always there |
| `relax` | none | `"chgnet"`; `"module:function"`, a function that returns an ASE calculator; or a mapping with the keys of `describe.relax`, such as `{"backend": "mace", "model_path": "my.model"}` ([relax.md](relax.md)) |
| `filters` | `qc_pass == True` | Expressions over the columns. A row is *selected* when all are true. No row is removed from the table |
| `exclude_deformed` | `False` | A relaxed structure beyond the limits stays, with a warning, and is described as given. `True` computes no descriptor for it and leaves it out of the selection |
| `on_missing` | `"error"` | `"skip"` goes on without a missing tool |
| `project` | name of the folder | Name of the bundle |
| `settings` | none | Any other key of the config, nested as in the file: `{"describe": {"xtb": {"method": "GFN2-xTB"}}}` |
| `progress` | `True` | One line on standard error per slow calculation |

It returns a `Screening`:

| | |
|---|---|
| `table` | Every structure, one row each, whatever happened to it |
| `selected`, `excluded` | The rows that pass the filters; the others, each with the filter it missed and the reason |
| `problems` | One line per structure and stage that was skipped, failed, rejected or needs a look, with the category of the failure |
| `summary()` | The above in a few lines of text |
| `columns` | Stage, unit and meaning of every column |
| `export(folder)` | Writes the selected rows as a bundle ([export.md](export.md)): table, records, structure files, manifest. MOF Discovery Studio reads it |
| `structure(id, which)`, `structure_path(id, which)` | `"initial"`, `"relaxed"` or `"descriptor"` (the one the descriptors read) |
| `record(id, stage)`, `timings` | What one calculation rests on: settings, program, model and checksum, forces, time, failure (`stage`: `"relax"`, `"zeo"`, `"xtb"`); the seconds of all of them |
| `warnings`, `versions`, `config`, `config_path`, `workdir` | What to be careful about, what produced the tables, the settings behind them |

`ms.load(...)` takes the same arguments and computes nothing: it gives back the `Screening` with the
tables that are already on disk, and `run.warnings` says when they were made with other settings.

The errors are `ms.ConfigError` (an argument or a config that makes no sense, with a suggestion),
`ms.GenerateError` (nothing to read, or an unknown building block), `ms.MissingToolError`, and
`ms.RunnerError`, its parent, for a stage that cannot run.

## One stage at a time

```python
import mofsift as ms

run = ms.load("cifs/", workdir="work", descriptors=["zeo"], on_missing="skip")

run.generate()  # reads the files, or assembles structures
run.qc()  # structural checks
run.relax()  # only the relaxation; does nothing unless relax= was given
run.describe()  # the descriptors
run.score()  # synthetic-accessibility components of the linkers
run.filter()  # marks the rows; run.selected
run.export("results/")
```

Each call returns the table so far. `run.describe(only=["xtb"])`, `run.describe(retry_failed=True)` and
`force=True` do what the options of the same name do on the command line.

## From building blocks

```python
import mofsift as ms

run = ms.screen({"topologies": ["pcu"], "nodes": ["N16"], "edges": ["E14"]}, workdir="work_built")
```

Needs `mofsift[generate]`. This combination is checked: node `N16` of PORMAKE is the Zn4O(CO2)6 cluster
with six connections, `pcu` is a net of six-connected vertices, `E14` is the BDC linker. **A metal does
not name a node.** A node is a block with a number of connections and a shape, and it has to fit the
vertices of the net; the names are those of PORMAKE's library, and a pair that does not fit is
reported and not built. Linkers can be SMILES:
`{"topologies": ["pcu"], "nodes": ["N16"], "linkers": {"smiles": {"bdc_nh2": "Nc1cc(C(=O)O)ccc1C(=O)O"}}}`
([generate-and-qc.md](generate-and-qc.md)).

## Changing the method

An example with every choice written out:

```python
run = ms.screen(
    "cifs/",
    workdir="work_mine",
    relax={"backend": "chgnet", "fmax": 0.03, "relax_cell": False},
    descriptors=["zeo", "xtb"],
    filters=["qc_pass == True", "relax_converged == True", "pld > 6"],
    settings={"describe": {"xtb": {"method": "GFN2-xTB"}, "geometry": {"probe_radius": 1.2}}},
)
run.config.describe.relax  # every parameter, defaults included
run.columns  # units and meanings
```

## The same run on the command line

`screen` writes its arguments as a config, `work/screen.yaml`, and calls the stages the command line calls.
There is no second pipeline: `mofsift run work/screen.yaml` gives the same IDs, tables and stored
results, and a test compares the files byte for byte. The reverse is `ms.screen("mofsift.yaml")`.

```bash
mofsift example demo                  # the four example structures and a config
mofsift run demo/example.yaml
```

Send `screen.yaml` with the results: it is what somebody needs to repeat your decision.

`import mofsift` imports none of the scientific packages; they are loaded when a run needs them.
