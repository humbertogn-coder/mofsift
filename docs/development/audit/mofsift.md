# Audit of `mofsift` before the platform extension

Audit date 2026-12-24. Repository `/home/claude/work/mofsift`, branch `dev/platform`, commit `ccd3f77`, version `0.1.0.dev0`, 127 tracked
files; nothing tracked was changed. Paths are relative to the repository; `file:N` is a line number at that commit. Everything was run
with `.venv/bin/python` (Python 3.12.3, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, ase 3.30.0, pymatgen 2026.10.24, rdkit 2026.9.3,
pormake 0.2.3, jax 0.12.2, pyzeo 0.2.0, tblite 0.8.0, scikit-learn 1.10.0; **chgnet and torch absent**), `PYTHONUNBUFFERED` unset, two
OpenMP threads. Experiment scripts and work folders were kept outside the repository. A statement that was not run or read directly is
marked **inferred**.

Baseline reproduced: `pytest -q -m "not external and not relax"` gives 499 passed, 21 deselected (26 s); `ruff check` and
`ruff format --check` are clean on the tracked files; the five generated files of section 2.5 are byte-identical to a fresh generation.
**Not reproduced: the external tier.** `pytest -m "external and not relax"` gives 16 passed, **2 failed** (section 7.5).

## 0. Main points

1. For open-shell cells `xtb_gap`, `xtb_homo` and `xtb_lumo` are not what the documentation says. On the tutorial's own copper framework
   the reported 0.0253 eV separates the 8th and 9th of twelve singly occupied levels, split by occupation noise below 5e-7 (5b).
2. A stored descriptor is keyed on settings and file bytes only. A change of the code that computes a column, of a tool version or of
   the set of stored columns does not invalidate it, and the status stays `ok` (7.1, 7.2).
3. The tool versions in `.meta.json` and in a manifest are those of the machine that wrote the table, not of the run that computed the
   values; they are listed even for sub-stages that never ran (7.3).
4. `qc_pass` is true for isolated molecules, chains and sheets; interpenetration and a guest molecule fail with the same reason (5a).
5. The external test tier is red in the audit environment; the build fails with the lowest declared `hatchling` (7.5, 11).

## 1. Existing capabilities

Test counts are test functions; "ext" is the tier marked `external` (needs PORMAKE, pyzeo and tblite).

| Stage | Modules (`src/mofsift/`) | What it computes | Optional tool | Tests (`tests/`) |
|---|---|---|---|---|
| generate | `generate/{stage,enumerate,pormake_adapter,linkers}.py`, `ids.py` | Enumeration topology x nodes x one edge, matched by coordination number; PORMAKE build to `structures/<id>.cif` + `<id>.build.json` (bond list, node RMSD); SMILES linkers to PORMAKE blocks (RDKit ETKDGv3, MMFF94/UFF, lowest of 10 conformers); or existing CIFs copied byte for byte; record IDs | pormake (not for `source: cifs`) | `test_generate` 17, `test_enumerate` 7, `test_linkers` 12, `test_ids` 8; ext `test_pormake_external` 12 |
| qc | `qc/{checks,stage}.py` | Close pairs, heavy/H-H overlaps, non-bonded contacts (needs the bond list), one connected component and no isolated atom, H and C valence, formula equals sum of blocks, node RMSD limit; density, volume, cell; `qc_n_short_bonds` (reported only) | none | `test_qc_checks` 10, `test_qc_stage` 8 |
| describe.composition | `describe/composition.py`, `chem.py` | 15 columns from the formula: primary metal, metal and C/H/N/O/heteroatom fractions, mean and spread of Z and of Pauling electronegativity, `has_open_shell_3d_metal` | none (pymatgen for electronegativity) | `test_composition` 5, `test_chem` 5 |
| describe.relax | `describe/{relax,relax_worker}.py` | CHGNet + ASE FIRE (+ `FrechetCellFilter`), CPU; relaxed CIF; volume and angle change; `relax_pass` (limits + qc again); `descriptor_structure` | chgnet (off by default) | `test_relax` 19 (stand-in backend); `test_relax_external` 3 (`relax` marker; not runnable here) |
| describe.geometry | `describe/{geometry,zeo_worker}.py` | LCD, PLD, LCD along the free path, accessible surface and volume; Zeo++ `-ha` setting with a recorded fallback | pyzeo, or the `network` binary | `test_describe_helpers` (parsers, fallback, stand-in binary); ext `test_describe_external` |
| describe.xtb | `describe/{xtb,xtb_worker}.py` | One Gamma-point GFN1/GFN2-xTB single point with a fixed number of unpaired electrons; `xtb_gap`, `xtb_homo`, `xtb_lumo`, `xtb_unpaired_electrons` | tblite | `test_describe_helpers` 2 (`unpaired_electrons`, `frontier_levels`); ext: MOF-5 only, plus the tutorial |
| describe machinery | `describe/{stage,cache,isolate}.py` | Per-structure store, `--only`, `--block I/N`, `--force`, one process per calculation with partial results | | `test_describe_stage` 10, `test_describe_helpers` 5 |
| score | `score/{stage,linker,reference}.py`, `score/_scscore/` | SA score, SCScore, heavy atoms and rotatable bonds of the linker; precedent counts (topology, metal, linker, pair) from a QMOF-derived reference; optional rank aggregate | none | `test_score` 8, `test_linker_scores` 5 |
| filter | `filters.py`, `filtering/stage.py` | Three-valued boolean expressions over columns (AST whitelist); `filter_pass`, `filter_rejected_by` | | `test_filters` 13, `test_filter_stage` 6 |
| export, validate, merge | `export/{bundle,schemas,validate,merge}.py` | Bundle (table, JSON records, CIFs, manifest with column dictionary and SHA-256 of every file); validation; merge with conflict detection | pyarrow (parquet) | `test_export` 19, `test_validate` 14, `test_merge` 9, `test_schema` 7 |
| orchestration | `runner.py`, `cli.py`, `plan.py`, `tools.py`, `config.py`, `stages.py`, `io/`, `columns.py`, `docgen.py` | Work tables `01`..`05` + `.meta.json`, `run.log`, `doctor`, stage plans, tool detection, config validation, generated reference pages | | `test_run_cli` 28, `test_cli` 11, `test_plan` 11, `test_tools` 10, `test_config` 21, `test_stages` 9, `test_tables` 6, `test_columns` 3, `test_docs` 15 |

Line coverage, measured with a `sys.monitoring` line tracer (coverage.py is not installed): core tier 92.1 % of 5,777 executable lines;
core + external 94.4 %. The three worker modules are 0 % in-process (they run as subprocesses: `xtb_worker` and `zeo_worker` only in
the external tier, `relax_worker` only with chgnet).

## 2. Architecture notes for a contributor

### 2.1 Stages and tables

- There is no stage registry. Each stage has a hand-written `run_<stage>` in `runner.py`, a `_do_<stage>` and a command in `cli.py`, a
  file name in `io/tables.py:20`, entries in `runner.py:31-42` and a branch in `stage_config_hash` (`runner.py:54`); `run_all`
  (`cli.py:526`) lists the stages again.
- `stages.py:3` states the contract `run(table, cfg, workdir) -> table`. Only `qc.run` has that signature and the `@stage` decorator;
  `describe.run`, `score.run` and `filtering.run` return result objects and call `check_contract`; `generate.run` creates the table.
- The chain is fixed (`01` -> `02` -> `03` -> `04` -> `05`), and a stage refuses an input that already holds one of its columns. A stage
  cannot be run on its own output; a column belongs to exactly one stage.
- Statuses are the closed set `ok | skipped | failed` (`stages.py:28`). Every column whose name ends in `_status` is treated as one:
  `columns.py:217`, the candidate schema (`export/schemas.py:49`), `export/merge.py:71`, `tests/test_columns.py:30`. A Phase 1 column
  with the values pass/warning/fail/indeterminate/not_applicable must not end in `_status`; failure categories need their own column.
- `qc` is not stored per structure; every call recomputes it. After a change of a qc rule the later tables are reported as stale by
  `chain_warnings` (`runner.py:413`) through `input_sha256`.

### 2.2 Columns, config, plan

- A column needs its dtype in the stage's `COLUMNS` dict, registered at import (`io/tables.py:37`; only `string`, `Int64`, `Float64`,
  `boolean`), and an entry in `columns.COLUMN_INFO`. A new group also needs a title in `docgen.py:38` (otherwise `docgen.py:229` raises)
  and its name in `tests/test_columns.py:17-26`. `tests/test_columns.py:12` requires `set(COLUMN_INFO) == set(column_types())`.
- Config: pydantic models, `extra="forbid"`, a `description` on every field (tested). `config_hash` covers the full dump with defaults,
  so **any new key changes the hash of every existing config** and the `stage_config_hash` of its section; `mofsift export` then
  warns that the old table predates the config (`runner.py:427-432`). Stored results are unaffected unless the key enters a
  `settings()` function.
- `plan.plan_stages(cfg, available)` gives one `StagePlan` per stage and sub-stage; `available` is keyed by the tool **names** of
  `tools.default_tools`. `describe.run` indexes `plans["describe.<name>"]`. A new tool also needs its version added by hand in
  `runner.py:303-305`.
- `templates.EXAMPLE_CONFIG` (`mofsift init`) is maintained by hand and tested for validity only; `generate.linkers.connection_distance`
  and `generate.linkers.conformers` do not appear in it (61 of 63 leaf keys do).

### 2.3 The per-structure store

- `work/describe/<sub-stage>/<id>.json` = `{key, status, values, settings, seconds[, reason][, artifact_sha256]}` (`describe/cache.py:44`,
  temporary file + `os.replace`). `key` = SHA-256 of `{substage, settings, structure_sha256}` (`cache.py:24`). `load` accepts a file
  whose key matches and whose status is `ok` or `failed` (`cache.py:39`); nothing else is checked.
- `describe/stage.py:204` (`_slow_substage`) is generic: skip reasons, choice of structure (relaxed or generated), computation when the
  call may (`--only`, `--block`, plan), storing, and copying `stored["values"]` into the row (`stage.py:304`). A backend is
  `f(cif, settings, timeout[, target=])` returning a dict; a column that is `None` makes the row `failed` with the partial values kept
  (`stage.py:285-296`).
- Workers run as `python -m mofsift.describe.<name>_worker in.json out.jsonl` (`isolate.run_worker`): JSON lines, `{"error": ...}`,
  final `{"done": true}`.
- `relax_pass`, `relax_reasons`, `descriptor_structure` are derived at assembly and stored in `describe/relax_check/<id>.json`, keyed on
  the limits, the whole `qc` section, the relaxed file and the bond-list file (`stage.py:325-360`).
- A new slow sub-stage touches: its module and worker, `SUBSTAGES`/`VALUE_COLUMNS`/`default_backends`/`run` in `describe/stage.py`,
  `plan.py`, `tools.py`, `config.py`, `runner.py:303`, `columns.py`, `docgen.py:38`, `tests/test_columns.py`, `templates.py`, the `--only`
  lists of `examples/slurm/*.slurm`, and the generated files.

### 2.4 Export bundle

- Manifest `schema_version` `1.0.0` (`export/bundle.py:38`). The manifest schema accepts `1.x.y` and extra keys, and the candidate schema
  accepts extra scalar properties, so new columns and manifest keys stay readable by a 1.x reader.
- `export/validate.py:40` rejects `POTCAR*`, `WAVECAR*`, `CHGCAR*`, `*.pkl`, `*.pickle` and `*.joblib` anywhere in a bundle, and
  `CONTRIBUTING.md:67,103` and `docs/limitations.md:109` put trained models and DFT automation out of scope. Phases 3 and 5 conflict
  with both; this needs an explicit decision.

### 2.5 Generated files

| File | Command | Test that it is current |
|---|---|---|
| `src/mofsift/schemas/config.schema.json` | `python -m mofsift.config > src/mofsift/schemas/config.schema.json` | `tests/test_schema.py:24`: **property names and `required` only** |
| `src/mofsift/schemas/candidate.schema.json`, `manifest.schema.json` | `python -m mofsift.export.schemas src/mofsift/schemas` | `tests/test_schema.py:55`, exact |
| `docs/config.md`, `docs/columns.md` | `python -m mofsift.docgen docs` | `tests/test_docs.py:47`, exact |
| `src/mofsift/score/data/qmof_precedent.json.gz` | `python scripts/build_precedent_reference.py path/to/qmof.csv` | none (`qmof.csv` is not in the repository); `tests/test_score.py:78` checks `n_mofs > 10000` |
| `docs/data/score_validation_qmof.json` and the numbers of `docs/score-validation.md` | `python scripts/validate_score_components.py path/to/qmof.csv [out.json]` | none |

Run: a copy of the generated config schema with a changed default (`XtbConfig.max_atoms`), a removed enum value (`XtbConfig.spin`) and a
changed description still satisfies the comparison of `tests/test_schema.py:24-29`. Vendored, not generated: the SCScore weights
(SHA-256 checked by `tests/test_linker_scores.py:33`, not at load time).

## 3. Missing capabilities, by phase

**Phase 1**
- Dimensionality: none. `qc/checks.py:120-123` counts the components of a graph without periodic image offsets; there is no column for
  0D/1D/2D/3D, interpenetration or guests (`docs/limitations.md:12`). PORMAKE's CIF carries the image of every bond
  (`_geom_bond_site_symmetry_2`; 18 of the 64 bonds of MOF-5 cross a cell boundary), but `build.json` stores index pairs only.
- Chemical consistency: none. No oxidation states, coordination numbers, carboxylate binding modes or metal-ligand distances; the only
  bond-length table is `MIN_BOND` (seven organic pairs, `checks.py:41-49`); no five-value result vocabulary.
- xTB frontier descriptors: one threshold; no Fermi level, no count or energy range of partially occupied levels, no separate edges
  for doubly occupied, singly occupied and empty levels, no total energy, no charge, no spin-polarised option.
- Cache integrity and provenance: no version of code, algorithm, tool or model in the key or the file; no schema version; no check of
  stored values (section 7).
- Failure categories and retry: reasons are free text cut to 200 characters (`isolate.py:37-43`); no category column; no
  `--retry-failed` or `--retry-reason`; `--force` recomputes every selected row.
- Identity: one `id` (hash of the design for `pormake`, of the file text for `cifs`); no `structure_id` or `geometry_hash`; duplicates
  are found only among byte-identical input CIFs (`generate/stage.py:363-365`).
- Release readiness: the four open items of `docs/releasing.md:9-18`, and sections 7.5, 10 and 11.

**Phase 2**
- Reference benchmark and electronic benchmark: no code reads an external property table or joins it to candidates; `scripts/` holds
  the precedent reference and the score validation only. CIF input does not detect disorder, several data blocks or solvent (6.4).
- CHGNet validation: three tests with the real model, none against reference geometries; the CI job has never run.
- General relaxation backend: `RelaxConfig.model` is `Literal["chgnet"]` (`config.py:232`); `relax_worker.py` hard-wires CHGNet, FIRE,
  `FrechetCellFilter` and the CPU. The only abstraction is the `backends["relax"]` callable.
- Orbital-character descriptors: none (the reference repository has `xtb.frontier_populations` and `pdos.py`).
- SBU families: none; a node is a PORMAKE block name and `precedent_node` works at the level of the metal element.
- Linker strain: `score.strain.enabled` must stay false (`config.py:295-305`); no code.

**Phases 3 to 6**
- Phase 3: the extra `ml` (scikit-learn, shap) is declared and installed by `all`; no module imports either package. No feature
  matrix, training or prediction stage, model file format, uncertainty or applicability-domain column.
- Phase 4: no selection and no notion of a budget; the only ranking is `score_aggregate`. Phase 5: no VASP input, magnetism or parsing
  code. Phase 6: a work folder belongs to one config and one linear pass; no round, state or job tracking beyond `run.log`.

## 4. Logic that exists twice

| What | Where | Note |
|---|---|---|
| Density and Avogadro constant | `qc/checks.py:39,172`; `describe/relax.py:62,88-90` | same formula |
| `_value(row, column)` (missing to `None`) | `qc/stage.py:95`; `describe/stage.py:130`; `score/stage.py:58` | identical |
| "Row has a structure" | `qc/stage.py:114-116` (inline); `describe/stage.py:135` | same condition |
| Atomic write (temporary file + `os.replace`) | `cache.py:48`; `io/tables.py:86`; `runner.py:128`; `generate/stage.py:87`; `bundle.py:105,131,213,291`; `relax_worker.py:56` | some temporary names carry the PID, others not |
| Normalise line endings, then hash | `ids.py:62`; `generate/pormake_adapter.py:145-146` | the second ignores a bare `\r` |
| Version of an installed distribution | `runner.py:104`; `pormake_adapter.py:67`; `generate/stage.py:334-338`; `tools.py` (`PythonTool.version`) | four implementations |
| "Path stays inside the folder" | `runner.py:443`; `bundle.py:81`; regex `export/schemas.py:38` | three definitions |
| Typed CSV reading; UTC time stamp; project-name pattern | `io/tables.py:93`, `bundle.py:136`; `runner.py:126,139`, `bundle.py:74`; `config.py:43`, `export/schemas.py:140` | |
| Sets of special metals | `composition.py:38-41` (d block; Ti-Cu); `xtb.py:34` (Mn-Cu) | disagree (5c) |
| Neighbour lists in one qc call | `checks.py:110`, `:120`, `:134`, `:78` | four passes per structure |
| Order and names of stages and groups | `runner.py:31-42`; `io/tables.py:20`; `describe/stage.py:48`; `docgen.py:38`; `tests/test_columns.py:17` | edited by hand |

## 5. Scientific assumptions

### 5a. QC connectivity and dimensionality

Run: `mofsift.qc.check_atoms` with the default `QCConfig` on structures built with ASE (MOF-5 from PORMAKE).

| Structure | Actual | Atoms | `n_components` | `passed` | Reasons |
|---|---|---|---|---|---|
| Benzene in a 20 A box | 0D | 12 | 1 | **True** | |
| Methane; ethane (15 A box) | 0D | 5; 8 | 1 | **True** | |
| trans-(CH)x chain; carbon chain C2 (15 A vacuum) | 1D | 4; 2 | 1 | **True** | |
| Graphene, 20 A vacuum (1x1 and 3x3) | 2D | 2; 18 | 1 | **True** | |
| Diamond; fcc Cu | 3D | 8; 4 | 1 | True | |
| Graphite, two sheets per cell | 2 x 2D | 4 | 2 | False | `2 connected components` |
| MOF-5 (pcu, N16, E14), with its bond list | 3D | 53 | 1 | True | |
| Two MOF-5 nets, the second shifted by half the body diagonal | 2 x 3D | 106 | 2 | False | `2 connected components` |
| MOF-5 + one CH4 in the pore | 3D + guest | 58 | 2 | False | `2 connected components` |
| MOF-5 with every H removed | 3D | 41 | 1 | **True** | |
| C6 ring (benzene without H) in a box | 0D | 6 | 1 | **True** | |
| Fe-C#N-Fe chain (cyanide bridge) | 1D | 3 | 1 | False | `1 C atom(s) with fewer than 2 or more than 4 non-metal neighbours` |
| CH4 with K placed 2.7 A from one H | 0D | 6 | 1 | False | `1 H atom(s) without exactly one neighbour` |

- 0D, 1D and 2D structures pass: the graph merges all periodic images of an atom, so its components say nothing on dimensionality.
- Interpenetration and a guest give the same count and reason; `require_single_framework: false` accepts both.
- Missing hydrogens are not caught by the valence rule (a carbon needs 2 to 4 non-metal neighbours, `checks.py:128`), only by the
  composition check, which exists for PORMAKE structures.
- False failures: carbon bound to one non-metal and a metal (cyanide, carbonyl, acetylide); hydrogen near a metal with a large
  covalent radius. The bond cutoff is 1.2 x the sum of ASE's covalent radii (`checks.py:120`): K-H 2.81 A, Cs-H 3.30 A, La-H 2.86 A,
  K-O 3.23 A, Ba-C 3.49 A (for comparison Zn-O 2.26 A, Cu-Cu 3.17 A, Zn-Zn 2.93 A).
- The reference structure of the test suite is 0D: `tests/conftest.py:27-28`, "a methane molecule in a periodic box: the smallest
  structure that passes every check", used directly or through fixtures in 11 test files.

### 5b. `frontier_levels` (`describe/xtb.py:50-66`)

`threshold = 0.5 * occ.max()`; a level is "filled" when `occ > threshold` (strict). Run with energies `[-0.2, -0.19, -0.1, 0.0]` Ha
(0.01 Ha = 0.2721 eV, 0.09 Ha = 2.4490 eV):

| Occupations | Threshold | gap (eV) | homo (eV) | lumo (eV) |
|---|---|---|---|---|
| A `[2, 1, 1, 0]` | 1.0 | **0.2721** | -5.4423 | -5.1702 |
| B `[2, 1.00001, 0.99999, 0]` | 1.0 | **2.4490** | -5.1702 | -2.7211 |
| `[2, 2, 0, 0]`; smeared `[2, 1.6, 0.4, 0]`, `[2, 1.01, 0.99, 0]`, `[1.9, 1.6, 0.4, 0.1]` | 1.0 (0.95) | 2.4490 | -5.1702 | -2.7211 |
| all <= 1: `[1, 1, 0, 0]`, `[1, 0.6, 0.4, 0]` | 0.5 | 2.4490 | -5.1702 | -2.7211 |
| all <= 1: `[1, 0.5, 0.5, 0]`, `[1, 0, 0, 0]` | 0.5 | 0.2721 | -5.4423 | -5.1702 |
| all <= 1: `[1, 1, 1, 0]` | 0.5 | 2.7211 | -2.7211 | 0.0000 |
| `[1, 1, 1, 1]`, `[0, 0, 0, 0]`, a NaN occupation | | `ValueError` | | |
| two channels, alpha `[1, 1, 1, 0]` and beta `[1, 0, 0, 0]` on shifted energies | 0.5 | **-2.1769** | -2.7211 | -4.8980 |
| a NaN energy in a filled level | 1.0 | returns `(nan, nan, -2.7211)` | | |

- Discontinuity: with a doubly occupied level present the threshold is exactly 1.0, the occupation of a singly occupied level.
  `1.0 > 1.0` is false and `1.00001 > 1.0` is true, so a change of 1e-5 in two occupations moves both edges by one level and the gap
  from 0.27 to 2.45 eV (A against B).
- Smearing: fractional occupations are cut at half the largest occupation and nothing records that partially occupied levels exist.
  `[2, 1.01, 0.99, 0]`, two levels sharing two electrons, is reported as a 2.45 eV gap.
- All occupations <= 1: the threshold is 0.5 and a singly occupied level counts as filled, the opposite of the first rule. What
  `xtb_homo` means therefore depends on whether any level holds two electrons.
- A negative gap and non-finite levels are returned without an error; `xtb_worker.py:45-47` would round and emit them.

Run with tblite 0.8.0, GFN1-xTB, isolated molecules:

| System | uhf, T | Occupations at the edge | gap / homo / lumo (eV) |
|---|---|---|---|
| O2 | 2, 500 K | `2, 2, 1, 1, 0` exactly | 5.3078 / -19.5420 / -14.2342 |
| O2 | 0, 500 K | the same levels and occupations | 5.3078 / -19.5420 / -14.2342 |
| O2 | 2, 3000 K | `1.0000258, 1.0000258, 5e-15` | **16.9926** / -14.2342 / +2.7584 |
| NO | 1, 500 K | `2, 2, 2, 0.5, 0.5, 0` | 6.0619 / -16.2458 / -10.1839 |
| CH3; H atom | 1, 500 K | `2, 1, 0`; `1, 0` | 4.3355 (doubly occupied to singly occupied); 8.7516 (singly occupied to empty) |

Run on the tutorial's copper framework `nbo__N409__E14` (C96H48Cu12O48, 204 atoms, built here; `mofsift run` gives `xtb_gap` 0.0253,
`xtb_homo` -10.1668, `xtb_lumo` -10.1415, 12 unpaired electrons, 14.5 s), then tblite called directly on the same file:

| uhf, T | Energy (Ha) | Partially occupied levels | Counted filled / empty | gap / homo / lumo (eV) |
|---|---|---|---|---|
| 12, 500 K (default) | -508.054877 | 12, at -10.4948 ... -9.9877 eV, occupations 1.000678 ... 0.999988 | 8 / 4 | 0.0253 / -10.1668 / -10.1415 |
| 12, 300 K | -508.054872 | 12, occupations 1.000005 ... 1.000000 | 8 / 4 | 0.0253 / -10.1676 / -10.1423 |
| 12, 1500 K | -508.060047 | 24 | 6 / 18 | 0.2349 / -10.3731 / -10.1382 |
| 10, 500 K | -508.075477 | 12, occupations 1.205 ... 0.761 | 6 / 6 | 0.2779 / -10.3693 / -10.0914 |
| 0 (`low_spin`), 500 K | -508.124021 | 6, occupations 0.113 ... 0.033 | 0 / 6 | 0.2418 / -10.2790 / -10.0372 |

- At the default settings the highest level with occupation above 1.5 lies at -11.1319 eV, the twelve singly occupied levels span
  -10.4948 to -9.9877 eV, and the lowest empty level lies at -8.9921 eV. Doubly occupied to lowest singly occupied: 0.637 eV. Highest
  singly occupied to lowest empty: 0.996 eV. Doubly occupied to empty: 2.140 eV. The reported 0.0253 eV is none of these.
- The 7th and 8th of the twelve levels have occupations that exceed 1 by less than 5e-7; smearing noise of that size sets the split.
- `docs/describe.md:117-118,129-130`, `docs/tutorial.md:166-169`, `docs/limitations.md:83-84`, `columns.py:175-176` and `xtb.py:9-13` say
  that `xtb_homo` is the highest doubly occupied level and that the open-shell gap is the distance from the doubly to the singly
  occupied levels. For this row both statements are false. The unit test asserts `[2, 1, 1, 0]` only
  (`tests/test_describe_helpers.py:211`); the tutorial test allows 0.3 eV (`tests/test_tutorial_external.py:37`).

### 5c. The `spin: high_spin` rule (`describe/xtb.py:34-47`)

- Known metals: Mn 5, Fe 4, Co 3, Ni 2, Cu 1 (high-spin M(II)), added over all atoms (all centres parallel). Every other element
  contributes 0, including Ti, V and Cr, which `has_open_shell_3d_metal` flags (`composition.py:40`), and every 4d, 5d and 4f metal.
- Electrons = sum of the atomic numbers (`xtb.py:39`): a neutral cell; no charge is passed to tblite (`xtb_worker.py:29-33`).
- Parity: when `electrons - u` is odd, `u` becomes 1 if it was 0 and `u - 1` otherwise (`xtb.py:45-46`); it is never raised.
  `low_spin` is `electrons % 2`.

| Composition | Electrons | `high_spin` | `low_spin` | Remark |
|---|---|---|---|---|
| Zn4O13C24H12 (MOF-5 cell) | 380 | 0 | 0 | |
| Cu2O8C4; Cu12O48C96H48 | 146; 1356 | 2; 12 | 0 | parallel sum |
| Mn2O6C8H2; Co2O6C8H2; Ni2O6C8H2 | 148; 152; 154 | 10; 6; 4 | 0 | |
| Fe3O13C6 (Fe(III) oxo node) | 218 | 12 | 0 | high-spin Fe(III) would be 15 |
| Cr3O13C6; V2O10C4; Ti8O36C48H28 | 212; 150; 780 | 0 | 0 | no rule; Cr(III) would be 9 |
| Zr6O32C48H28; Gd2O12C12; Ru2O8C4; Mo2O8C4 | 812; 296; 176; 172 | 0 | 0 | no rule; Gd(III) would be 14 |
| FeCl3; CoCl3; MnO2 | 77; 78; 41 | 3; 2; 5 | 1; 0; 1 | Fe(III) d5 is 5; Mn(IV) d3 is 3 |
| CuCl; CuH | 46; 30 | 0 | 0 | 1 lowered to 0 |
| NO; CH3; O2 | 15; 9; 16 | 1; 1; 0 | 1; 1; 0 | 0 raised to 1; the triplet of O2 is not represented |

- The calculation is spin-restricted without spin polarisation, so `uhf` changes occupations only. For O2 the levels are identical
  for uhf 0 and 2. For the copper framework the `high_spin` configuration lies **0.0691 Ha (1.88 eV per cell) above** the uhf 0
  result (5b): the default selects the higher-energy configuration of the model that is run.
- Run: Zn4Cu2O13C24H12 gives `has_open_shell_3d_metal` False (primary metal Zn) and 2 unpaired electrons; Cr3O13C6 gives True and 0.

### 5d. Other findings

- Units: `ANGSTROM_TO_BOHR = 1/0.52917721067` (CODATA 2014; 4e-10 from the 2018 value); `KELVIN_TO_HARTREE` and `HARTREE_TO_EV` agree
  with CODATA 2018; the density formula is correct. No unit error found.
- Metal / non-metal split (`chem.py:8-16`): a metal is any string that is not one of 22 non-metals. Run: `is_metal` is True for Ge, Sb,
  Po and also for `"X"`, `"D"`, `"Q"`, `"zn"`; GeC4H12 gets `primary_metal` Ge and `metal_fraction` 0.0588, SbC18H15 gets Sb.
- Composition: `has_open_shell_3d_metal` looks at the primary metal only. Mean and spread of the electronegativity are empty when an
  element has no Pauling value in pymatgen (He, Ne, Ar here; the list may change with pymatgen, **inferred**). `heteroatom_fraction`
  counts N, O, S, F, Cl, Br, I and not P, B, Si, Se. Spreads are population standard deviations weighted by atom count.
- `score_aggregate`: `rank(pct=True)` gives 1/n for the worst row, not 0. Run: four rows give 1.0, 0.75, 0.5, 0.25; 5,000 tied rows
  give 0.5001.
- Zeo++ accuracy, run on the MOF-5 built here: `OCC` ends the process (`Unable to add edge because nodes have not been added`), `DEF`
  gives LCD 13.6119 / PLD 9.9498 A, off gives 13.8406 / 9.9351 A: 0.23 A between settings on one structure (the tutorial quotes
  13.26 A with `OCC`). `zeo_high_accuracy` records the setting.
- `relax_pass` tests volume and angles (`relax.py:110-112`); a change of the lengths at constant volume and angles passes (**inferred**).
- `xtb_gap`, `xtb_homo` and `xtb_lumo` are rounded separately to 4 decimals: in 4,881 of 20,000 random cases `xtb_gap` differs from
  `xtb_lumo - xtb_homo` by 1e-4.

## 6. Numerical weaknesses and silent-failure risks

Each item leaves the status at `ok` unless stated.

1. Open-shell frontier levels (5b); stored results reused after a change of code, tool or column set (7.2); tool versions that do
   not belong to the stored values (7.3).
2. A failed row keeps its partial values: `lcd` is filled while `describe_geometry_status` is `failed` (`describe/stage.py:295,304`;
   asserted in `tests/test_describe_stage.py:143`). A filter such as `lcd > 10` selects that row.
3. `describe.<name>.max_atoms` is skipped when the table has no `n_atoms` (`stage.py:259`). Run: a table with `id` and `cif_path` only,
   `xtb.max_atoms: 1` and a five-atom structure called the backend and returned `ok`.
4. CIF reading (`io/structures.py:23-25`, warnings suppressed). Run: a file with two data blocks (Cu4, then CH4) is read as CH4; a site
   shared by Zn 0.5 and Cu 0.5 is read as one Cu, and an O with occupancy 0.25 as a full atom.
5. `relax_volume_change` and `relax_max_angle_change` are rounded to 2 decimals (`relax_worker.py:71-72`) before the comparison with
   the limits. Run: 20.004 % against a limit of 20 gives a reason unrounded and none as stored.
6. `qc_min_distance` is empty when no pair is closer than 3.0 A (`checks.py:38,111`). A pair of an atom with its own image is dropped
   by `i < j` (`checks.py:112`): one C in a 0.6 A cell gives `min_distance` 0.6 and `n_close_pairs` 0.
7. Float comparisons: merge and validate use a relative tolerance of 1e-12 (`merge.py:89`, `validate.py:160`) on values rounded to 3-5
   decimals, so a last-digit difference between two machines is a conflict (CI merges with `--on-conflict first`, `ci.yml:79`).
   Filters compare floats exactly.
8. Library defaults that fix the numbers and are not recorded: the model that `CHGNet.load()` returns (`relax_worker.py:32`; the key
   holds `"model": "chgnet"`, the version is a value column only); tblite accuracy, mixer and guess; Zeo++ atomic radii; ASE covalent
   radii and CIF reader defaults; RDKit ETKDGv3 and the MMFF variant.
9. One bad stored file stops the stage. Run: text in `values.xtb_gap` of one file makes `describe.run` raise `ValueError ... Error
   while type casting for column 'xtb_gap'`; `runner.py:256-257` turns that into "describe cannot run" (read, not run).

Checked and not a problem: 400,000 floats written to and read from a work table are bit-identical (pandas 3.1.2).

## 7. Reproducibility

### 7.1 The key of a stored result

| Included | Omitted |
|---|---|
| sub-stage name | mofsift version; any algorithm or schema version |
| relax: `model` ("chgnet"), `optimizer` ("FIRE"), `fmax`, `max_steps`, `relax_cell` | versions of tblite, pyzeo/Zeo++, chgnet, torch, ase; identity of the model weights |
| geometry: `probe_radius`, `high_accuracy`, `fallback`, sample counts | the backend (`tool: pyzeo` or `zeopp`): both give the same key (run) |
| xtb: `method`, `periodic`, `spin`, `electronic_temperature`, `max_iterations` | time limits, `max_atoms`, thread count, platform |
| SHA-256 of the bytes of the structure file that was read | the geometry itself; the record ID (file name only) |

The stored file holds `key, status, values, settings, seconds` (+ `reason`, `artifact_sha256`): no version, time or host. The only
per-structure tool version is `pormake_version` in `<id>.build.json`, and `_reuse` (`generate/stage.py:106`) does not compare it.

### 7.2 When the code changes (run with stand-in backends, three structures)

| Experiment | Result |
|---|---|
| Backend returns gap 2.5; then a backend that returns 0.3 ("new algorithm"), same settings | 0 calls; table still 2.5; `computed 0, from_cache 3` |
| One stored file without `xtb_lumo` (as if the column were added later) | 0 calls; status `ok`; `xtb_gap` 2.5, `xtb_lumo` empty |
| `values.xtb_gap` edited to 99.0 in the file | 0 calls; table shows 99.0, status `ok` |
| All rows failed with "stopped after 1 min (time limit)"; then `timeout_minutes: 600` | 0 calls; rows stay `failed` with the old reason |
| The same, then `--force --only xtb` | 3 calls: every selected row is recomputed, not only the failed ones |

### 7.3 Provenance, time stamps, environment

- `runner.py:303` writes the installed versions of ase, pymatgen, pyzeo and tblite into `03_describe.meta.json` at assembly. Run: a
  config with geometry and xtb disabled gave a manifest with `"pyzeo": "0.2.0"` and `"tblite": "0.8.0"`. In the documented cluster
  workflow (blocks computed on one machine, table assembled on another) the versions are those of the assembling machine.
- Time stamps: `finished_utc` in every `.meta.json` (copied into the manifest under `stages`), `created_utc` in the manifest, every
  line of `run.log`. Tables and stored values carry none; stored files carry `seconds`.
- Environment-dependent content: `tools.python` in the manifest (`bundle.py:388`, the exporting interpreter); the config with its paths
  as written; the absolute path of the bundle in `run.log`.

### 7.4 Identity

- Run: one config with PORMAKE's E14 and three spellings of terephthalic acid gives **four record IDs for one framework** (all
  C24H12O13Zn4 on pcu with N16): `ms-678e...` (E14), `ms-53eb...` (`bdc`), `ms-9d81...` (`bdc2`, the same canonical SMILES as `bdc`),
  `ms-06fd...` (`[*]` form). Nothing marks them as duplicates.
- The block name is part of the ID (`ids.py:24`), and the "content hash" of a SMILES linker is a hash of the recipe (canonical SMILES,
  mode, seed, distance, conformers; `linkers.py:254-262`), not of coordinates. Run: `bdc` and `bdc2` have the same recipe and cell
  (12.972 A) and different coordinates, up to 1.09 A between an atom and the nearest atom of the same element in the other framework.
- The recipe contains RDKit's canonical SMILES. `score/reference.py:181` notes that it can change between RDKit versions, while
  `README.md:207` and `docs/limitations.md:37` say record IDs are the same everywhere (**inferred**: one RDKit version available).
- `source: cifs`: the ID is a hash of the text. Run: LF and CRLF copies share the ID; one added comment line, or the same atoms in
  another order, give another ID. The file is copied byte for byte, so the CRLF copy has the same ID and another stored-result key.
- PORMAKE's CIF header contains `Type (np.int64(0), np.int64(0))`, the NumPy 2 form of a scalar. The file hash, and with it every key
  and the merge comparison, depends on the NumPy major version at equal coordinates (**inferred** for NumPy 1).

### 7.5 Determinism across environments

- Within this environment two builds of pcu/N16/E14 are byte-identical (run).
- `tests/test_describe_external.py::test_mof5_descriptors` fails: `lcd` is 13.6119, the test requires `< 13.5` (line 44).
  `::test_a_zeopp_crash_costs_one_row_not_the_run` fails: `zeo_high_accuracy` is `DEF`, expected `OCC` (line 98). Both fail again when
  run alone. Record `ms-678e931c571c8679` therefore takes another Zeo++ path here than where the tutorial was written (13.26 A). Its
  `xtb_gap` agrees with 2.86 eV within 0.02 eV, so whether the geometry or the pyzeo build differs was not isolated.
- Commit `ccd3f77` already adapted a test to a conformer changed by RDKit 2026.09.3. No dependency has an upper bound, there is no
  constraints file, and CI installs the newest versions.

## 8. Performance

Measured, one process, synthetic table of 2,000 copies of the 53-atom MOF-5 cell (cell scaled in steps of 1e-5), stand-in backends
for geometry and xTB:

| Step | Time | Per row |
|---|---|---|
| generate, `source: cifs` | 28.4 s | 14.2 ms |
| qc | 40.2 s | 20.1 ms |
| describe, instant backends (compute + store) | 1.32 s | 0.66 ms |
| describe again (assemble from the store); `--block 1/20` on the finished folder | 0.85 s; 0.89 s | 0.43 ms; 0.44 ms |
| score, no linker; filter, two expressions | 0.93 s; 0.02 s | 0.47 ms; 0.008 ms |

Also measured: `score.run` on 5,000 rows that share one linker 5.9 s (1.19 ms per row; `linker_scores` 0.70 ms per call, not memoised by
SMILES); `load_reference` 0.85 s per process (it canonicalises 4,115 linkers again); start-up of a worker process 0.8-0.9 s; real
xTB on 204 atoms 14.5 s; pyzeo on MOF-5 0.8 s (`OCC`, off) and 7.0 s (`DEF`).

- In a profile of qc on 300 rows, 7.4 of 10.7 s is `ase.io.read` of the CIF (symmetry expansion). Each structure is parsed again by
  generate (`cifs`), qc, every worker and the relax check.
- generate, qc, score, filter and export run in one process, row by row (`iterrows` at `qc/stage.py:112`,
  `describe/stage.py:167,240,381`, `score/stage.py:148`). Only describe can be split, and only over separate processes with `--block`.
- Every describe call, each array task included, walks the whole table, hashes every structure file once per sub-stage and opens
  every stored file: N x T x 0.44 ms for N rows and T tasks (**inferred**: about 12 CPU hours for 100,000 rows and 1,000 tasks).
- The geometry worker builds the Zeo++ network three times per structure (`zeo_worker.py:38-44`). Nothing quadratic in the number of
  rows was found.

## 9. Missing tests

- `frontier_levels`: fractional occupations, occupations at the threshold, all occupations <= 1, two-channel input, non-finite input,
  negative gap.
- `unpaired_electrons`: metals outside the rule, several metals, the downward parity correction, charged cells. Real xTB on an
  open-shell structure is run by the tutorial test only, with 0.3 eV tolerance.
- qc: dimensionality, interpenetration against a guest, metal-bound carbon, large-radius metals, cells shorter than a cutoff, CIFs
  with partial occupancy or several data blocks.
- Store: a file whose columns differ from the current code, edited or non-numeric values, two processes writing one record, a
  changed time limit.
- Generated and coupled files: defaults, limits, enums and descriptions of the config schema (`tests/test_schema.py:24`); the
  `mofsift init` template against the list of config keys.
- Lines executed by neither tier: `io/structures.py:30,33` (no atoms, no cell); `describe/stage.py:119-120` (choice of the `zeopp`
  backend), `267-270` (structure file missing), `287`, `359-360`; `generate/linkers.py:129-143` (embedding and force-field fallbacks);
  `qc/stage.py:91-92`; `export/bundle.py:130,142-149` (parquet errors); `tools.py:173-174`.
- Platform: the Windows job runs the core tier; the signal test and the stand-in Zeo++ binary test are skipped there
  (`tests/test_describe_helpers.py:57,158`). Nothing runs on macOS. `relax_worker.py` is executed only by a CI job that has never run.

## 10. Documentation inconsistencies

| Statement | Where | What the code does |
|---|---|---|
| `xtb_homo` is the highest doubly occupied level; the open-shell gap is doubly to singly occupied | `docs/describe.md:117,129`, `docs/tutorial.md:166`, `docs/limitations.md:83`, `columns.py:175` | section 5b |
| "`linker_smiles` is known only for linkers given as SMILES, not for PORMAKE's bundled edges" | `docs/limitations.md:38` | metal-free PORMAKE blocks get a SMILES (`pormake_adapter.py:188`); line 104 of the same page says so |
| `tools`: "versions of the programs that produced the numbers" | `docs/export.md:105` | section 7.3 |
| `score_aggregate` runs from 0 to 1 | `columns.py:202`, `docs/score.md:73`, `score/stage.py:115` | the lowest value is 1/n |
| "The run stops when the largest force on an atom is below `fmax`" | `docs/relax.md:71` | with `relax_cell` the criterion includes the cell stress (same page, line 110) |
| Record IDs are the same everywhere | `README.md:207`, `docs/limitations.md:37` | section 7.4 |
| Everything in the manifest except the time stamp follows from the table | `export/bundle.py:12`, `docs/export.md:114` | `tools.python` is the exporting interpreter |
| `all` installs "PORMAKE, pyzeo, tblite, scikit-learn, pyarrow" | `README.md:53`, `environment.yml:1` | also shap; neither scikit-learn nor shap is used |
| "The tests run on Linux with every tool" | `README.md:26` | the CHGNet job has never run (`docs/releasing.md:17`); two external tests fail here |
| "Every stage is a function `run(table, cfg, workdir) -> table`"; "stage-specific adapters ... implement `run`" | `stages.py:3`; `tools.py:4` | only qc (2.1); no adapter implements `run` |
| pymatgen is used for "structure I/O" | `tools.py` (`default_tools`) | structures are read with ASE; pymatgen supplies electronegativities |
| A new config key needs a line in the template | `CONTRIBUTING.md:79-80` | two keys are absent (2.2) |
| "`describe` stage with three sub-stages"; "Added later: a job with the Zeo++ binary ..., and a docs build" | `CHANGELOG.md:72`; `.github/workflows/ci.yml:113` | four sub-stages; both jobs still absent |

Reserved and documented as such: `tools.xtb`, `score.strain`, the `ml` extra. Version strings agree in `__init__.py`, `CITATION.cff` and
`README.md` (tested).

## 11. Packaging and CI

- Built here: wheel 6.40 MB, 60 files, of which 6.18 MB is the SCScore weight file. Data files present in the wheel: the three
  schemas, `score/data/qmof_precedent.json.gz`, and the `_scscore` weights, licence and README.
- **`requires = ["hatchling>=1.24"]` (`pyproject.toml:2`) is too low.** Run: with hatchling 1.24.2 the build stops with
  `TypeError: Field project.license-files must be a table`; it works with 1.33.0.
- The sdist includes all of `docs/` (`pyproject.toml:72-75`): the one built here contains `docs/development/_audit_reference.md`, and it
  will contain this file. `scipy` is imported directly (`qc/checks.py:32-33`) and is not a declared dependency; it arrives through ASE.
- Extras: `generate`; `zeo` and `xtb` (both empty on Windows); `relax` (not in `all`); `ml` (scikit-learn, shap; unused); `parquet`;
  `all` = generate + zeo + xtb + ml + parquet; `dev` = pytest, ruff, build (no coverage tool, no twine). No upper bounds, no lock file.
- CI jobs: `lint` (newest ruff, unpinned); `tests` (core tier, Linux 3.11-3.13 and Windows 3.12, CLI smoke test); `external` (Linux
  3.12, `.[dev,all]`, `pytest -m external`, two example runs, validate, merge); `relax` (CPU torch + chgnet, `pytest -m relax`); `build`
  (wheel installed in a clean environment; `init`, `doctor`, schemas found).
- Not covered: macOS (`docs/install.md` lists it as supported); WSL; the real Zeo++ binary (`docs/install.md:107`); PORMAKE on Windows;
  the external tier on 3.11 and 3.13; tests run from the built wheel or sdist; `twine check`; a scheduled run that would show
  dependency drift; a release workflow. The `relax` job has never been executed (`docs/releasing.md:17`).
- With the package versions of the audit environment the `external` job would fail (7.5) (**inferred**: CI resolves its own versions).

## 12. Problems to fix in Phase 1

**P0**
1. Redefine the xTB frontier descriptors with explicit occupation classes, because noise below 5e-7 now sets the reported levels (5b).
2. Put code, tool and schema versions into the stored result and its key and validate values on load, because results survive code
   and column changes with status `ok` (7.1, 7.2).
3. Record tool and model versions with each stored result, because the manifest now describes the assembling machine (7.3).
4. Add periodic dimensionality per component to qc and tell interpenetration from guests, because 0D to 2D structures pass (5a).
5. Make the external tier pass in a pinned environment, because two of its tests fail with current package versions (7.5).

**P1**
6. Store a failure category and allow a retry by category, because a time-limit failure is permanent short of `--force` (7.2).
7. Add a geometry hash and a structure identity and report duplicates, because one framework gets four record IDs (7.4).
8. Record which rule set the unpaired electrons and flag rows without a rule, because Ti, V, Cr and heavier metals get 0 and the
   default lies 0.069 Ha above the uhf 0 result on the copper example (5c).
9. Detect several data blocks and partial occupancy in a CIF, because both are flattened silently (6.4).
10. Revise the valence rules, because cyanide carbon and K...H contacts fail while a hydrogen-free MOF-5 passes (5a).
11. Compare the `relax_pass` limits with unrounded values, because 20.004 % passes a limit of 20 (6.5).
12. Count the atoms of the structure when `n_atoms` is absent, because `max_atoms` is otherwise ignored (6.3).
13. Compare the packaged config schema with the generated one exactly, because the present test sees names only (2.5).
14. Raise the `hatchling` requirement, because the declared minimum cannot build the package (11).

**P2**
15. Exclude `docs/development/` from the sdist, declare `scipy`, and drop or use the `ml` extra (11).
16. Correct the statements listed in section 10.
17. Put the geometry backend into the key or a column, because pyzeo and the binary share stored results (7.1).
18. Replace the 0D methane fixture before the dimensionality check lands, because 11 test files depend on it (5a).
19. Merge the duplicated helpers of section 4 when the store and the stage list are changed.
20. Reject non-finite xTB levels and derive the gap from the rounded edges (5b, 5d).
21. Parse each CIF once per stage and let qc and generate use several cores, because CIF parsing is 70 % of qc time (8).
22. Add a macOS job and a scheduled CI run and pin the linter, because dependency drift already broke tests twice (7.5, 11).
