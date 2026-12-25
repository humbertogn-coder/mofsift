# Migration notes

What changes for tables, configs and bundles made with an earlier version of mofsift. One section
per subject.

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
