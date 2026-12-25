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
