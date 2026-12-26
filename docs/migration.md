# Moving from an earlier version

What changes for a work folder, a config or a script written for an earlier version of mofsift.
One section per topic.

## Stored results, failures and retry

**Work folders keep working.** The results in `work/describe/` of version 0.1.0.dev0 are found
and used; nothing is computed again. Such a result does not say what produced it, so its row
gets `describe_<sub-stage>_origin` = `no_provenance` and an empty `describe_<sub-stage>_backend`,
and `mofsift describe` prints one warning per sub-stage. To replace these results by ones of the
present version, set `describe.reuse.no_provenance: recompute` (they are then computed again
where the tool is installed) or use `--force`.

**New columns** in `03_describe.csv` and the tables after it. No existing column changed its
name or meaning; the new ones stand after the status columns of their sub-stage, so column
positions shift:

| Column | For |
|---|---|
| `describe_composition_failure_category` | composition |
| `describe_<sub-stage>_failure_category`, `describe_<sub-stage>_origin`, `describe_<sub-stage>_backend` | `relax`, `geometry`, `xtb` |

**New config keys**, all with defaults that keep the earlier behaviour for existing folders:
`describe.reuse.algorithm_changed`, `backend_changed`, `model_changed`, `no_provenance`,
`backend_missing`, and `describe.retry.max_attempts`. Because the config has new keys, its hash
changed: `mofsift export` on a work folder made before the update warns that `03_describe.csv`
was made before `describe` in the config was changed. Run `mofsift describe` and the stages
after it once; nothing is computed, the tables get the new columns.

**What behaves differently:**

- A stored file that is damaged, was edited by hand or lacks a value is no longer shown as
  `ok`. It is computed again where that is possible and is a `failed` row otherwise
  (`the stored result cannot be used: ...`). A file that is not valid JSON used to be ignored
  without a word; it is now reported in the same way.
- A failure that was stopped by `timeout_minutes` is computed again by itself once the limit is
  raised. This holds for failures stored from this version on, which record the limit; for
  older ones use `--retry-reason timeout`.
- `relax_pass`: the limits `max_volume_change` and `max_angle_change` are applied to the exact
  change of the cell, not to the stored values rounded to 0.01. A structure whose change lay
  within 0.005 above a limit used to pass and no longer does. The checks are worked out again
  the next time the table is written; no relaxation is repeated.
- `describe.<sub-stage>.max_atoms` is applied also when the table has no `n_atoms` column (a
  table of your own entered at qc): the atoms of the structure file are counted. Such
  structures used to be computed whatever their size.
- `tools` in `03_describe.meta.json` and in the manifest lists, for relaxation, pore geometry
  and xTB, the versions that computed the values, read from the stored results. It used to list
  what was installed on the machine that wrote the table, also for sub-stages that were
  disabled. Results without provenance add no entry.
- After a pyzeo or tblite update, or with `describe.geometry.tool` changed between `pyzeo` and
  `zeopp`, stored results are still reused (as before), and the call now says so
  (`archived: made by ..., installed is ...`). Set `describe.reuse.backend_changed: recompute`
  to compute them again.
- The reason of a worker that ended with a Python error now names the error
  (`the calculation stopped (exit code 1): StructureError: ...`) where it used to quote a line
  of the traceback.

**New options:** `mofsift describe --retry-failed` and `--retry-reason CATEGORY[,CATEGORY]`
([describe.md](describe.md#failures-and-retries)).

**For code that calls mofsift:** `describe.run` has the new keyword arguments `retry`,
`installed` and `modules`; `WorkerError` has a `category`; a backend may return `stored_extra`
and `provenance` next to its values. `describe.cache.load` and `store` are unchanged; the
records of the slow sub-stages are read with `cache.read_record` and checked with
`cache.check_record`.

## DFT interface

Nothing changes for an existing work folder, table or bundle. The DFT interface is a set of new
commands (`mofsift dft prepare`, `parse`, `compare`, `check-potcar`, `preset`) and a new, optional
config section `dft`; `mofsift run` and the six stages neither read the section nor call the
commands, and no existing column, table or bundle changed its meaning ([dft.md](dft.md)).

- **Config hash.** The config has a new section, so `config_hash` of every config changed (it
  covers all keys with their defaults). The hashes of the stages (`stage_config_hash`) did not:
  no table is reported as out of date because of it.
- **New files**, only when you call the commands: `work/dft/runs/<id>/<run>/` (input folders),
  `work/dft/results.csv` and `work/dft/labels.csv`. Their columns (`dft_...`) are documented in
  [dft.md](dft.md); they are not columns of the pipeline tables and are not exported in a bundle.
- **`mofsift dft prepare` without options** reads `work/06_select.csv` and its column
  `select_selected`, which the select stage writes. Until that stage exists in your version, name
  the rows with `--ids`, `--ids-file` or `--where`.
- **POTCAR.** mofsift writes `POTCAR.spec` and never a `POTCAR`. `mofsift validate` rejects a bundle
  that holds a `POTCAR`, as before.
- **Scope.** CONTRIBUTING no longer puts all DFT automation out of scope: writing inputs and
  reading results are in; submitting jobs, pseudopotential files and results of a study are not.
- The optional-dependency group `dft` exists and is empty: the interface needs the core only.

## xTB descriptors

- **Nothing you have changes value.** `xtb_gap`, `xtb_homo`, `xtb_lumo` and
  `xtb_unpaired_electrons` are computed and rounded exactly as before. Filters and scripts that
  use them give the same result.
- **What they mean was described wrongly.** Earlier pages said that `xtb_homo` is the highest
  doubly occupied level and that, with unpaired electrons, `xtb_gap` is the distance from the
  doubly to the singly occupied levels. That holds only when the singly occupied levels carry an
  occupation of exactly 1. In general the levels are split by occupation noise of about 1e-5, and
  `xtb_gap` of a row with unpaired electrons is a spacing between two levels chosen by that noise
  (0.025 eV for the copper framework of the tutorial, whose doubly-to-singly occupied separation
  is 0.637 eV). Such values must not be used as gaps, also not in tables you already exported.
  The three columns are now documented as legacy quantities
  ([electronic-descriptors.md](electronic-descriptors.md)).
- **New columns** next to them: `xtb_gap_closed_shell`, `xtb_frontier_separation`,
  `xtb_filled_to_singly_separation`, `xtb_singly_to_empty_separation`,
  `xtb_fractional_occupation_flag`, `xtb_occupation_sensitivity`, `xtb_spin_assumption`,
  `xtb_reliability` and `xtb_reliability_reason`. A filter such as
  `xtb_gap < 1.5 and xtb_unpaired_electrons == 0` can become `xtb_gap_closed_shell < 1.5`: the
  column is empty for every row where the gap is not a HOMO-LUMO gap, including closed-shell rows
  whose frontier levels are thermally populated (below about 0.3 eV at 500 K), which the old
  filter kept.
- **Stored results are reused.** An xTB result in `work/describe/xtb/` written by an earlier
  version keeps its legacy values. Its new columns are empty, except `xtb_spin_assumption`
  (from the stored settings) and `xtb_reliability`, which is `not_assessed` with the reason.
  Such rows have `describe_xtb_origin` = `archived` or `no_provenance`. To fill the new columns,
  compute those rows again: `mofsift describe CONFIG --only xtb --force` (about 15 s for
  200 atoms), or set `describe.reuse.algorithm_changed: recompute`, which does the same for
  every result of an older algorithm version wherever the tool is installed.
- **A note in the output.** `mofsift describe` prints a note, and a bundle carries a notice, when
  a table holds rows computed with unpaired electrons. Nothing fails because of it.
- **The config is unchanged.** No key was added; `describe.xtb.spin` keeps its values. Its
  description now says that `high_spin` and `low_spin` are constraints on the number of unpaired
  electrons of a spin-restricted calculation and not magnetic configurations.
- **Non-finite levels fail the row.** A calculation that returns a non-finite orbital energy or
  occupation is now `failed` with the reason `xTB failed: non-finite orbital energies` (or
  `occupations`); before, such a value could reach the table.

## Relaxation backends and orbital character

**Relaxation: nothing you have changes.** `describe.relax` still runs the pretrained CHGNet model
by default, with the same settings, and gives the same numbers: on the development machine a
relaxation stored by the earlier version and the same relaxation computed again by this one have
identical values and an identical relaxed structure file. A stored relaxation is found and
reused; it is a result of the present algorithm version (`describe_relax_origin` stays
`current`), and nothing is computed again.

- **New config keys** of `describe.relax`, all optional: `backend` (`chgnet`, the default; `mace`;
  `calculator`), `model_version`, `model_path`, `model_name`, `allow_model_download`, `device`,
  `precision`, `calculator`, `calculator_kwargs` ([relax.md](relax.md)). A config that names none
  of them has the same relaxation settings as before. `model: chgnet` keeps its meaning and its
  only value; it is the potential of the chgnet backend and the other backends do not read it.
- **A key that the chosen backend does not read is rejected**, for example `model_path` with
  `backend: chgnet`. No earlier config can contain such a key.
- **mofsift does not download model weights** unless the config says
  `allow_model_download: true`. The CHGNet models are files of the chgnet package and were never
  downloaded.
- **Three new columns**, after `descriptor_structure`: `relax_backend` and
  `relax_model_checksum`, read from the stored record (so they are also filled for relaxations
  you already have, where the record tells: `chgnet` and the checksum of the checkpoint file for
  every relaxation stored with provenance), and `relax_n_metal_coordination_changed`, a reported
  quantity that is **not** part of `relax_pass` and not a validated criterion. `relax_pass` and
  every existing column are computed as before.
- **For code that calls mofsift:** `relax.compute_chgnet` and `relax.settings` are unchanged;
  `relax.settings_of(cfg.describe.relax)` gives the settings of any backend, `relax.compute` runs
  one, and `describe.run` and `describe.default_backends` take `config_dir`, the folder against
  which `model_path` is resolved (default: the current folder).

**xTB: the sub-stage is at algorithm version 3**, which adds 30 columns on where the frontier
levels sit ([electronic-descriptors.md](electronic-descriptors.md#orbital-character-of-the-frontier-levels)):
`xtb_orbital_analysis`, `xtb_orbital_analysis_reason`, `xtb_orbital_negative_population`, and
for each of the level sets `filled`, `empty` and `singly` the columns `xtb_<set>_n_averaged`,
`_metal_fraction`, `_metal_d_fraction`, `_carbon_fraction`, `_nitrogen_fraction`,
`_oxygen_fraction`, `_other_fraction`, `_dominant_element` and `_ipr`.

- **Nothing you have changes value, and nothing is computed again.** An xTB result stored by the
  earlier version (algorithm version 2, or 1) is reused with every value it holds. The new
  columns are empty for it, `xtb_orbital_analysis` included: they need the orbital coefficients
  of the calculation, which were not kept.
- **One cell does change:** `describe_xtb_origin` of such a row was `current` and is now
  `archived`, because the result is one of an older algorithm version, and `mofsift describe`
  prints one warning that says how many rows are. This is the designed meaning of the column,
  not a change of the result.
- **To fill the new columns** compute those rows again: `mofsift describe CONFIG --only xtb
  --force` (about 15 s for 200 atoms), or set `describe.reuse.algorithm_changed: recompute`.
  A table that mixes rows of both kinds is consistent: the values that both versions compute are
  computed in the same way.
- **One new config key**, `describe.xtb.orbital_character` (default `true`). It enters the
  settings of a stored result only when it is `false`, so existing results are found. The
  analysis added no measurable time or memory on a 204-atom framework.
- **For code that calls mofsift:** `xtb.OPTIONAL_COLUMNS` now also holds the orbital-character
  columns; `xtb.CLASS_COLUMNS` and `xtb.ORBITAL_COLUMNS` name the two groups.
  `xtb.recompute_from_stored` returns the orbital-character columns as the result holds them: they
  cannot be derived from the stored levels.

The config has new keys, so its hash changed: as after every such update, `mofsift export` on a
work folder made before it asks for `mofsift describe` and the stages after it to be run once.
Nothing is computed; the tables get the new columns.

## Structural checks (dimensionality, identity)

### `qc_pass` now depends on the periodic dimensionality

Earlier versions counted the connected components of the bonds in one unit cell. That count does
not tell a framework from a molecule: benzene in a box, a polymer chain and graphene passed, while
graphite, two interpenetrated frameworks and a framework with one guest molecule failed with the
same reason, `2 connected components`. The qc stage now works out in how many directions each
bonded network is periodic ([dimensionality.md](dimensionality.md)), and `qc_pass` uses it.

With a config that does not mention the keys below, these verdicts change:

| Structure | Before | Now | Reason now |
|---|---|---|---|
| Molecule or cluster in a box (0D) | pass | **fail** | `0D: 1 finite component(s) and no periodic network; accepted: 2D, 3D` |
| Chain (1D) | pass | **fail** | `1D bonded network (chain); accepted: 2D, 3D` |
| Several sheets per cell (graphite) | fail | **pass** | |
| Two interpenetrated frameworks | fail | **pass** | `qc_interpenetration_candidate` is true |
| Framework with a guest or a detached fragment | fail | fail | `1 finite component(s) next to the periodic network (guest molecules or detached fragments)` instead of `2 connected components` |
| Building blocks that did not join into a network | fail | fail | `0D: 24 finite component(s) and no periodic network; ...` instead of `24 connected components` |
| One sheet (2D), one framework (3D) | pass | pass | |

On the 131 assembled frameworks of the reference catalogue of MOF_3D_Generator no verdict
changes: all are one 3D network, and all pass before and after.

Why the default changed: a check that passes a molecule as a framework is wrong for every user,
and the screening rests on `qc_pass`. Sheets are accepted by default because two-dimensional
frameworks are a main class of conducting MOFs and PORMAKE builds two-dimensional nets;
interpenetration is accepted because it is common in real frameworks and is now reported in its
own column; a detached fragment still fails, because in an assembled structure it is an assembly
error.

To choose otherwise:

```yaml
qc:
  dimensionality:
    accepted_dimensions: [3]        # frameworks only
    allow_interpenetration: false   # fail interpenetration candidates
    guest_policy: report            # accept solvent and counter-ions of experimental CIFs, with a note
```

To get the verdicts of the earlier version exactly:

```yaml
qc:
  dimensionality:
    enabled: false
```

### `qc.require_single_framework`

The key is still accepted and keeps both of its meanings. Its default changed from `true` to
`null` (not given).

| In the config | Effect |
|---|---|
| not given | New: `qc.dimensionality.guest_policy` and `allow_interpenetration` decide on components next to the main network. With `qc.dimensionality.enabled: false` the earlier rule (`true`) applies |
| `true` | As before: more than one connected component, or an atom without a bond, fails (`N connected components`, `N isolated atom(s)`). In addition the network must have an accepted dimension, so a molecule in a box no longer passes |
| `false` | As before: no number of components fails, whatever `guest_policy` and `allow_interpenetration` say. The network must still have an accepted dimension |

A config written by `mofsift init` of an earlier version contains `require_single_framework:
true` and therefore keeps the strict rule; remove the line to use the new keys. The template
written by this version no longer contains it.

### Valence check

Two failures that were wrong no longer occur. Rows that failed for one of them now pass:

- a carbon with one non-metal neighbour that also binds a metal (cyanide, carbonyl, acetylide)
  was counted in `qc_n_bad_c`;
- a hydrogen with its one non-metal neighbour and a metal within 1.2 times the sum of the covalent
  radii (K-H up to 2.8 A) was counted in `qc_n_bad_h`. The metal now counts only when it is closer
  than the plain sum of the radii.

No structure that passed this check before fails it now. The catalogue check above shows no
change of `qc_n_bad_h` or `qc_n_bad_c` on the 131 frameworks.

### New columns in `02_qc.csv` and in bundles

`qc_dimensionality`, `qc_periodic_rank`, `qc_n_periodic_networks`, `qc_n_finite_components`,
`qc_interpenetration_candidate`, `qc_dimensionality_pass`, `qc_dimensionality_reason`,
`qc_structure_notes`, `geometry_hash`, and (empty unless `qc.duplicates.enabled`) `structure_id`,
`duplicate_of`, `duplicate_kind`, `composition_group`, `conformation_group`, `duplicate_note`.
They stand between the existing columns of the qc stage, before `qc_status`. A table written by
an earlier version does not have them: run `mofsift qc` again (about 0.1 s per structure of 100
atoms, most of it reading the file) and the stages after it.

The new keys change the hash of the `qc` section, so `mofsift export` reports a `02_qc.csv` of an
earlier version as older than its config, and a stored relaxation check is worked out again.

### Reading CIF files

The structure read from a file is the same as before. Two things are new: a file with several
data blocks or partly occupied sites is reported (`qc_structure_notes`, and a note of the generate
stage), and a file without atoms gives the reason `the file contains no atoms` where earlier
versions gave `StopIteration`.

The description of `id` in the column dictionary now says that it identifies the design. Its
value has not changed.

## Chemistry checks

New in this version: `qc.chemistry` ([chemistry.md](chemistry.md)). It is off by default.

- **No existing column changes.** With `qc.chemistry.enabled: false` (the default) the qc table
  has the same columns and values as before, and nothing of the module is computed.
- **`qc_pass` and `qc_reasons` change only when you ask for it.** With the checks enabled they
  are still those of the structural checks, unless `qc.chemistry.affects_qc_pass` names a check;
  then a row can get `qc_pass` false with a reason that starts with `chemistry:`.
- **New columns** (only with `enabled: true`): the `chem_` columns, `qc_chemistry_status` and
  `qc_chemistry_skip_reason`, in the new group `qc.chemistry` of the column dictionary. A reader
  of bundles that follows the manifest needs no change; the candidate schema lists them.
- **The config hash changes.** The new section is part of the `qc` section, so the hash of
  every config, and the hash of its `qc` part, differ from those of the previous version even
  when the section is not used. `mofsift export` therefore warns that a `02_qc.csv` written by
  the previous version predates the config; rerun `mofsift qc` (seconds) or ignore the warning.
  The stored check of a relaxed structure (`work/describe/relax_check/`) is keyed on the `qc`
  section and is worked out again at the next `mofsift describe`; no relaxation is repeated.
- **A filter on a `chem_` column** passes `mofsift doctor` whether or not the checks are
  enabled, because the column is known; with the checks disabled the filter step then stops,
  since the table has no such column.

## Selection

**Nothing changes unless you turn it on.** The new stage `select` ([candidate-selection.md](candidate-selection.md))
is off by default (`select.enabled: false`): `mofsift run` does not run it, no table is written
and the bundle is what it was.

- **Config.** A new section `select`. Because the config has a new section, the `config_hash` in
  manifests written from now on differs from the one of the same file under an earlier version.
  The hashes of the other stages did not change, so no existing table is reported as out of date.
- **With `select.enabled: true`:** `mofsift run` runs `select` between `filter` and `export`;
  `mofsift select CONFIG` runs it alone. It reads `work/05_filter.csv` and writes
  `work/06_select.csv` with every row and twelve new columns (`select_selected`,
  `select_eligible`, `select_score`, `select_rank`, `select_batch_position`, `select_strategy`,
  `select_batch`, `select_reason`, `select_cost`, `select_cost_unit`, `select_status`,
  `select_skip_reason`). `mofsift export` then reads `06_select.csv` and needs it: run
  `mofsift select` after `mofsift filter`. The exported rows are the same as before (those that
  pass the filters); the selection is a column, not a filter.
- **Bundles** keep `schema_version` 1.0.0. The new columns are in the column dictionary of the
  manifest and in `candidate.schema.json`; a reader that does not know them can ignore them.
- **Filters** cannot name a `select_` column: the selection runs after them. `mofsift doctor`
  reports such a filter as an error, as it does for any column no earlier stage writes.
- `mofsift doctor CONFIG` lists the stage `select` only when it is enabled.

## Prediction

**Nothing changes unless you turn it on.** The new stage `predict` is off by default
(`predict.enabled: false`). With it off no table is written, `filter` reads `04_score.csv` as
before, `mofsift run` and `mofsift doctor` behave and print as before, and bundles have the same
content.

**New commands**: `mofsift train`, `mofsift predict` and `mofsift evaluate`
([machine-learning.md](machine-learning.md)). They need scikit-learn
(`pip install "mofsift[ml]"`); without it they say so, and everything else works.

**New config section** `predict` with the keys `enabled`, `model`, `on_missing_feature`,
`interval_level`, `applicability` and `on_version_mismatch`. Because the config has a new
section, the config hash recorded in manifests changed; the hashes of the single stages did not,
so no table of an existing work folder is reported as out of date.

**With `predict.enabled: true`:**

- A new work table `work/04a_predict.csv` (the score table plus the prediction columns) and its
  `.meta.json`, between `04_score.csv` and `05_filter.csv`.
- `filter` reads `04a_predict.csv` instead of `04_score.csv`, so `05_filter.csv` and the bundle
  carry the prediction columns, and filters can use them. Run `mofsift predict` before
  `mofsift filter`; `mofsift run` does it in order.
- The manifest of a bundle lists the stage `predict` with the name of the model, the SHA-256 of
  its estimator file and model card, and the checksum of its training data.
- 21 new columns, all starting with `prediction` or `predict_`
  ([columns.md](columns.md)). No existing column changed.

**What stays as it was:** `mofsift validate` rejects model files (`*.joblib`, `*.pkl`,
`*.pickle`) in a bundle. A trained model is never part of a bundle; the manifest names it.

**A filter on a prediction column with the stage off** used to be reported when `mofsift filter`
ran ("unknown column"). `mofsift doctor` and `mofsift run` now report it before any stage runs.

**`mofsift doctor`** lists scikit-learn as used by `predict, train, evaluate` (it said
`surrogate (deferred)`).

**Loading a model runs code.** A model folder holds a joblib (pickle) file. Use only models you
trained yourself or received from a source you trust.

## Campaigns, building units, linker strain

- `mofsift campaign` is new and separate: it reads the config and the work folder and writes only into
  the campaign folder (and, with `prepare`, the DFT folder).
- `score.strain.enabled: true` used to be an error and now computes the strain. `score.sbu` is a new
  section. With both off, which is the default, the score table has the same columns as before; the hash
  of the `score` section changed, so `mofsift export` reports `04_score.csv` as made with another config
  until `mofsift score` is run again. Nothing slow is repeated.

## The Python interface, and more columns of the relaxation

- `import mofsift` used to load nothing but the version. It still loads nothing else; `mofsift.screen`,
  `load`, `example_cifs` and the names in `mofsift.__all__` are loaded when they are first used
  ([python.md](python.md)). The functions of `mofsift.runner` are as before.
- `generate.cif_dir` also accepts one `.cif` file. CIF files inside the work folder or the export folder of the
  run are no longer read as input when these lie within `cif_dir`.
- Two new columns in the DFT tables: `dft_energy_source` and `dft_relax_steps_source`. A run without `OSZICAR` whose
  `vasprun.xml` is complete is now read from that file; before, it was rejected.
- Four new columns: `relax_n_bonds_broken`, `relax_n_bonds_formed`, `relax_cell_mode`, `relax_warnings`, all
  empty without a relaxation. They are worked out from the stored structures: nothing is relaxed again.
- `only_relax_passed` is `true` in a config file as before. `mofsift.screen` sets it to `false`, so a deformed
  structure is described as given, with a warning; `exclude_deformed=True` gives the behaviour of the config.
- The record of a new relaxation also names the optimiser with its version, the precision and what the calculator
  can do. Records without them stay valid and are reused.
- A tool the config does not use is no longer imported by `mofsift run` and `mofsift describe`; with chgnet
  installed and no relaxation asked for, they start several seconds sooner.
- A model card holds `training_data.input_structures`. A model trained before has none and works as before.
