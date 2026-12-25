# P1-STORE: stored results, failures and retry

Branch `feat/store` (from `dev/platform` at `17a5e3b`). Brief sections 5.4 and 5.5; audit items 0.2, 0.3,
6.3, 6.5, 6.9, 7.1 to 7.3 and 12.2, 12.3, 12.6, 12.11, 12.12, 12.17.

## Status

**TESTED** on the branch (its own tests and the whole core tier pass before integration); not yet integrated.
Nothing here is VALIDATED in the sense of PROGRESS.md: the package changes no computed number, so there is no
independent data to validate against. What was checked against a real artefact is the backward compatibility
(a work folder written by `dev/platform` before the change, below) and the model identification against the
installed chgnet 0.4.2.

## Tests executed (2026-12-24, Linux, Python 3.12.3, `PYTHONUNBUFFERED` unset)

| Check | Result |
|---|---|
| `pytest -q -m "not external and not relax"` | **637 passed**, 21 deselected (baseline 499; 138 more: 132 in four new test files, 6 parametrised documentation tests for the two new pages) |
| `pytest -q -m "external and not relax"` | **16 passed, 2 failed**: `test_mof5_descriptors` and `test_a_zeopp_crash_costs_one_row_not_the_run`, the two baseline failures; no new failure. Run once, before the last change of the branch (the `record_provenance` hook, which only the relaxation uses); not repeated after it |
| `pytest -q -m relax` with real chgnet 0.4.2 and torch 2.16.0 | **2 passed, 1 skipped** (the skipped one needs PORMAKE, which the environment used did not have). Run in a private environment that sees the packages of `/home/claude/work/envs/relax`; nothing was installed into that shared environment |
| `ruff check .` and `ruff format --check .` | clean (120 files) |
| Generated files (`config.schema.json`, `candidate.schema.json`, `docs/config.md`, `docs/columns.md`) | regenerated on the branch; their tests pass. To be regenerated again after the merge |

The first run of the relax tier failed one existing assertion (`set(values) == set(relax.COLUMNS)` for
`relax.compute_chgnet`): the model identity had been added to the return value of that function. It was moved
to a hook of the module (`relax.record_provenance`), the function returns what it returned before, and the
tier passes.

### Backward compatibility, measured

A work folder was produced with `examples/pormake_small.yaml` by the unchanged code (6 candidates; pore
geometry for 4, xTB for 3; pyzeo 0.2.0, tblite 0.8.0). After the change, `mofsift describe` on a copy of it:

- `describe.geometry`: computed 0, reused 4; `describe.xtb`: computed 0, reused 3;
- all 85 columns of the old `03_describe.csv` are identical in the new one (values, missing cells, types;
  `pandas.testing.assert_frame_equal`); 10 columns were added;
- `describe_geometry_origin` and `describe_xtb_origin` are `no_provenance` for the 4 and 3 rows;
  `describe_*_backend` is empty for them;
- the 7 stored files are byte-identical to before (SHA-256);
- one warning per sub-stage (`... come from stored results without provenance`), also in the manifest of the
  bundle written afterwards, which `mofsift validate` accepts; the manifest names no pyzeo or tblite version.

## Files

Added: `src/mofsift/describe/failures.py` (categories and rules), `provenance.py` (what is installed, the
environment, the summary of a table), `reuse.py` (classification of a stored result, policy, `upgrade_stored`);
`tests/test_failures.py` (49 tests), `tests/test_store.py` (51), `tests/test_retry.py` (25),
`tests/test_store_cli.py` (7); `docs/reproducibility.md`, `docs/migration.md`, this page.

Changed, owned by this package: `describe/cache.py` (record format 2, validation, checksum, history),
`describe/stage.py` (the loop of a stored sub-stage, retry, optional columns, the relaxation check),
`describe/isolate.py` (category of a `WorkerError`, classification of how a worker ended, exception hook).

Changed, others: `describe/relax.py` (`ALGORITHM_VERSION`, `CHECK_VERSION`, `installed_models`,
`model_identity`, `record_provenance`, the text of a limit that is exceeded), `describe/geometry.py`
(`ALGORITHM_VERSION`, categories of the Zeo++ binary backend and of the fallback), `describe/xtb.py`
(**one addition**: `ALGORITHM_VERSION = 1`), `describe/relax_worker.py` and `zeo_worker.py` (error-reporting
paths only), `describe/__init__.py` (exports). `describe/xtb_worker.py` is **not touched**: its two error
messages are classified by their wording, and a test holds the wording of tblite 0.8.0.

Shared files, all additive: `config.py` (`ReuseConfig`, `RetryConfig`, two fields of `DescribeConfig`),
`cli.py` (two options of `describe`, one keyword of `_do_describe`, three printed lines), `runner.py`
(`run_describe(retry=)`, report fields, `reuse_lines`, tools from the records, provenance warnings into the
export), `columns.py` (helpers `_failure`, `_stored`; four call sites), `templates.py` (the new keys),
`CHANGELOG.md` (block `<!-- P1-STORE -->`), `docs/README.md` (two rows), `docs/describe.md`, `docs/export.md`,
`docs/troubleshooting.md`, `docs/relax.md`. `plan.py`, `pyproject.toml` and `README.md` are not touched.

## Design decisions

### The record

`work/describe/<sub-stage>/<id>.json`, `record_version` 2 (an example written by tblite is in
`docs/reproducibility.md`):

```
record_version, substage, key, status, values, settings, structure_sha256, seconds, time_limit_seconds,
computed_because, provenance{algorithm_version, backend{name, version}, [model], libraries, mofsift_version,
python, platform, machine, threads, cpus_available, started_utc, finished_utc}, [reason, failure_category],
[artifact_sha256], [stored_extra], [history], record_sha256
```

- **Key** = SHA-256 of sub-stage, settings, SHA-256 of the structure file and algorithm version (decision D7).
  Without the algorithm version the function gives the key of the early records, so those are found; a test
  holds a key taken from a real work folder of 0.1.0.dev0. A record is matched with the algorithm version it
  names itself, so an archived result of an older version is found and an edited version is not.
- **Backend version and model are not in the key.** They are recorded and compared when the record is read.
  Reason: a table must be assembled where the tools are absent.
- **Where the provenance comes from.** The process that starts the worker records the backend from the
  metadata of the installed distribution; the worker runs in the same interpreter. Workers were not changed
  for it (the brief allows only their error paths). A backend may also say what it is (`provenance` in its
  result); a backend supplied by a caller that says nothing is recorded as unknown, not as the installed tool.
- **Model.** For CHGNet: name, version (from `relax_model`), and the SHA-256 of the checkpoint file from which
  the installed package loads that version. The weights in memory are not hashed; that would need a change of
  the worker. Listing and hashing the three checkpoint files takes 0.02 s and does not import PyTorch.
- **Precision** is not a setting of any sub-stage in this version, so none is recorded; a backend can add it
  through `provenance`.
- **`record_sha256`** (not asked for in the brief) makes an edit or a damaged file visible; the audit had
  shown that an edited value was shown as `ok`. It guards against accidents, not against intent.
- **History inside the record**, not in a second file: one place to audit, one atomic write. It is carried
  over on every replacement and salvaged from a record that is damaged but still JSON.

### The three reuse cases, and where they are visible

`compatible`, `archived`, `recomputed` (plus `new`, `retried`, `forced` for calculations) are counted per call
in `SubstageReport.reuse`, in `03_describe.meta.json` and on the command line. In the stored record, a
recomputation is `computed_because: "the stored result was not made by the present method: ..."` with the
replaced result in `history`; an archived result is recognised by its own provenance.

**The table depends on the work folder, the config and the mofsift version only.** Therefore
`describe_<sub-stage>_origin` tells what the record tells (`current`, `archived` = older algorithm version,
`no_provenance`), and `describe_<sub-stage>_backend` the version that computed. How that version compares
with the one installed on the assembling machine is reported per call, not written into the table: otherwise
the same work folder would give different tables on two machines, and the existing test that compares a
direct run with assembled blocks byte for byte would depend on the machine.

### Policy (`describe.reuse`) and defaults

| Key | Default | Reason for the default |
|---|---|---|
| `algorithm_changed` | `keep` (changed at integration, see the end of this page; `recompute` on the branch) | A sub-stage reads an older version only when its stored values are still computed the same way; repeating the calculations is left to the user |
| `backend_changed` | `keep` | **Choice of this package.** A stricter default would recompute every stored result after any update of a tool, and when a table is assembled on a machine with another version. The row and the manifest name the version; a warning is given when a table holds two |
| `model_changed` | `recompute` | Another potential is another method |
| `no_provenance` | `keep` | Required: present work folders keep working, nothing recomputed |
| `backend_missing` | `keep` | Required: tables are assembled without the tools |

The strictest applicable key decides. Early records count as algorithm version 1: once a sub-stage raises its
version, `algorithm_changed` applies to them too.

### Failures

One column per sub-stage (`describe_<sub-stage>_failure_category`), because the reasons already are per
sub-stage and a filter can then name the sub-stage. Rules in `describe/failures.py` and
`docs/describe.md`. Ambiguous cases: a worker killed by SIGKILL while mofsift goes on is labelled
`memory_error` (an inference, stated as such); a damaged record is `unknown`; with a Zeo++ fallback the
category is that of the first attempt; a relaxation that ran out of steps is not a failure (as before).

Retry: `describe.retry.max_attempts` (default 3) counts failed attempts with the same key, the first included,
interruptions excluded. At the limit the retry options leave the failure and report it; `--force` ignores the
limit. Two retries happen without being asked: an interrupted attempt, and a time-limit failure once
`timeout_minutes` is longer than the recorded limit (the audit's "permanent time-limit failure").

### Contract with P1-XTB (as settled)

`ALGORITHM_VERSION` (1 in the three modules), optional `COMPATIBLE_ALGORITHM_VERSIONS`,
`upgrade_stored(values, stored)` (called for an `ok` record of an older compatible version, early records
included), `OPTIONAL_COLUMNS` (table columns that may be empty on an `ok` row; `COLUMNS` stays what a result
must hold; null optionals are stored as null; a record without the optional keys is valid), `stored_extra`
(kept, passed back, never in a table). `describe.VALUE_COLUMNS[name]` holds `COLUMNS` and `OPTIONAL_COLUMNS`.
All of it is tested with stand-in modules.

## Outstanding limitations

1. A table is only as uniform as its records: with `backend_changed: keep` one table can hold two tool
   versions (reported, warned, visible per row).
2. A later chgnet that loads another default model while still shipping the old checkpoint file is seen as a
   backend change, not as a model change (documented). P2-RELAX should make the model version a setting.
3. For a record of an older algorithm version only the types of the values are checked, not which columns it
   should hold: the present code does not know the column set of an older version.
4. Early records have no checksum: an edit of a valid number in them is not detected.
5. The inference SIGKILL = out of memory is not verified (no reading of cgroup events).
6. A hard kill of mofsift itself (SIGKILL, SIGTERM without handler) records no attempt; only Ctrl-C does.
7. `mofsift run` has no retry options; use `mofsift describe`.
8. The values of a replaced result are not kept, only a line about it.
9. Not run: Windows and macOS; the external tier after the last (relaxation-only) change.

## For the integration

- Regenerate the four generated files after the merge.
- After P1-XTB raises `xtb.ALGORITHM_VERSION` to 2, early xTB records are computed again by default where
  tblite is installed and xTB is asked for (the rule of the brief). The backward-compatibility check above
  then holds for pore geometry, and for xTB only on a machine without tblite or with
  `describe.reuse.algorithm_changed: keep`.
- `docs/migration.md` may also be created by another package: this package's part is the section
  `## Stored results, failures and retry`.
- `PROGRESS.md` was not edited.

## Next steps

Put the geometry backend choice (`tool`) and the model version into the settings when P2-RELAX reworks the
relaxation; a command that prints the provenance of one record; retry options for `mofsift run`; a check of the
out-of-memory inference on Linux.

## Integration notes (2026-12-24, on `dev/platform`)

- **Default of `describe.reuse.algorithm_changed` is `keep`, not `recompute`.** When P1-XTB raised
  xTB to algorithm version 2 with version 1 declared readable, the branch default would have
  repeated every stored xTB calculation of an existing work folder at the next `mofsift describe`
  on a machine with tblite, although the stored values are computed exactly as before. With
  `keep` the stored result is shown as archived, the columns version 2 adds are empty with
  `xtb_reliability` = `not_assessed`, and the user repeats the calculation when wanted
  (`--force --only xtb`, or `algorithm_changed: recompute`). A version that a sub-stage does not
  declare readable is computed again whatever the setting, as before.
- `describe.run(modules=...)`: a stand-in module may state its own `COLUMNS` and
  `OPTIONAL_COLUMNS` (`stage.declared_columns`). The tests of the store pin a stand-in method of
  xTB (algorithm version 1, the four required columns), so that they do not move when the real
  sub-stage changes version. Three tests that covered the earlier default now set
  `algorithm_changed: recompute` explicitly; one assertion for the new default was added.
- The stage hook that P1-XTB delivered as a patch file was not needed: the stage already
  carried `OPTIONAL_COLUMNS`, `stored_extra` and `upgrade_stored`. The patch file was removed.
