# The command line

`mofsift` runs the same pipeline as [`mofsift.screen`](python.md), from a config file in YAML. Use it for
runs you keep, for clusters, and when you want one stage at a time.

## Four structures in three commands

```bash
mofsift example demo
mofsift run demo/example.yaml
mofsift validate demo/export/example_cifs
```

`mofsift example` writes four small CIF files and a config. One file is damaged on purpose. The run ends with

```
filter: 4 row(s): 3 satisfy every filter, 1 do not
    qc_pass == True: 3 true, 1 false
export: 3 of 4 row(s), 3 structure file(s)
```

and `validate` with `valid bundle of project example_cifs (3 record(s), 3 structure file(s))`. The row that was
left out is still in `demo/work/05_filter.csv`, with the reason in `qc_reasons`.

## The smallest config

```yaml
project: my_structures
generate:
  source: cifs
  cif_dir: my_cifs/          # a folder, searched recursively, or one CIF file; relative to this file
filter:
  - "qc_pass == True"
```

Every other key has a default: [config.md](config.md). A key that does not exist is an error, with a suggestion.

## Commands

| Command | What it does |
|---|---|
| `mofsift example FOLDER` | Writes the four example structures and their config |
| `mofsift init` | Writes a commented config, `mofsift.yaml`, that assembles two frameworks |
| `mofsift doctor CONFIG` | Says which tools were found and which stages will run. Computes nothing |
| `mofsift run CONFIG` | All stages: generate, qc, describe, score, filter, export |
| `mofsift generate`, `qc`, `describe`, `score`, `filter`, `export` | One stage. Each needs the ones before it |
| `mofsift validate FOLDER` | Checks a bundle: checksums, table, records, structure files |
| `mofsift merge A B --out C` | Joins bundles and stops where their values disagree |
| `mofsift train`, `predict`, `evaluate` | A surrogate model on your own labelled table (experimental): [machine-learning.md](machine-learning.md) |
| `mofsift select CONFIG` | A batch under caps and a budget (experimental): [candidate-selection.md](candidate-selection.md) |
| `mofsift dft prepare`, `parse`, `compare` | VASP inputs and finished runs (experimental). Submits nothing: [dft.md](dft.md) |
| `mofsift campaign` | The record of several rounds (experimental): [campaigns.md](campaigns.md) |

`mofsift COMMAND --help` lists the options.

## Running again

A second `mofsift run` computes only what is missing: structures and descriptor results in the work folder are
reused. `mofsift run CONFIG --force` computes everything again, and `mofsift describe CONFIG --retry-failed` only
what failed.

## What the exit code means

| Code | Meaning |
|---|---|
| 0 | Done. A missing optional tool is not an error: its stage is skipped and the table says why |
| 1 | A stage could not run, or `validate` found a problem |
| 2 | The config is invalid, or names something that does not exist |
