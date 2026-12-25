# Stored results and reproducibility

Relaxation, pore geometry and xTB are the slow parts of a run. Each of their results is stored
per structure and reused. This page says what a stored record holds, when it is reused, what
happens when the method behind it changes, and how to find out where a number in a table came
from.

## What a stored record contains

One file per structure and sub-stage: `work/describe/<sub-stage>/<id>.json`. This one was
written by an xTB calculation:

```json
{
 "record_version": 2,
 "substage": "xtb",
 "key": "1bf0af48adf4b7941950a057e7fc8b03db19dd65310b5f48ec59038d60faa1ce",
 "status": "ok",
 "values": {"xtb_gap": 2.8584, "xtb_homo": -12.3978, "xtb_lumo": -9.5394, "xtb_unpaired_electrons": 0},
 "settings": {"electronic_temperature": 500.0, "max_iterations": 500, "method": "GFN1-xTB",
              "periodic": true, "spin": "high_spin"},
 "structure_sha256": "ea0702df3509262f9bdeb8924d04e1935812c489c1d31809a27c00743564996c",
 "seconds": 1.7,
 "time_limit_seconds": null,
 "computed_because": "first calculation",
 "provenance": {
  "algorithm_version": 1,
  "backend": {"name": "tblite", "version": "0.8.0"},
  "libraries": {"ase": "3.30.0", "numpy": "2.5.5"},
  "mofsift_version": "0.1.0.dev0",
  "python": "3.12.3",
  "platform": "Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39",
  "machine": "x86_64",
  "threads": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
  "cpus_available": 2,
  "started_utc": "2026-12-24T11:09:25Z",
  "finished_utc": "2026-12-24T11:09:27Z"
 },
 "record_sha256": "dd0231d322cc536bc7c349263dbd255b87825c2d702600f1a55bfae114539fbd"
}
```

| Field | Meaning |
|---|---|
| `values` | The columns of the table. A value that was not computed is absent, never zero |
| `settings` | Everything in the config that changes the numbers of this sub-stage |
| `structure_sha256` | SHA-256 of the structure file that was read (the relaxed one where that was used) |
| `key` | What the result belongs to; see below |
| `seconds`, `time_limit_seconds` | Duration, and the time limit that applied (`null`: none) |
| `computed_because` | Why this calculation was made: a first calculation, a retry, a changed method, `--force` |
| `provenance.algorithm_version` | Version of the method of the sub-stage in mofsift; raised whenever a change of the code changes a stored value |
| `provenance.backend` | Program and version that computed, as installed where the calculation ran. `null` when that is not known |
| `provenance.model` | Relaxation only: the model and the SHA-256 of its file. For the chgnet backend the CHGNet model, its version and the checkpoint file from which the installed chgnet loads it; for the mace backend, and for a calculator that was given a `model_path`, the name of the model file |
| `provenance.relax_backend`, `device`, `precision`, `calculator` | Relaxation only: the backend of `describe.relax.backend` (absent in records of the chgnet backend, which are recognised by their package); the device and the precision where they are settings; for a calculator of the user its import path, its arguments, the class it returned and the checksum of the file that defines it ([relax.md](relax.md#what-is-recorded-and-what-is-compared)) |
| `provenance.libraries` | Versions of the libraries the calculation went through (ASE, NumPy; PyTorch for the relaxation) |
| `mofsift_version`, `python`, `platform`, `machine`, `threads`, `cpus_available` | The environment. `threads` lists the thread variables that were set; `null` means none was set and the libraries chose |
| `started_utc`, `finished_utc` | When |
| `reason`, `failure_category` | Only for a failed calculation |
| `artifact_sha256` | Relaxation only: SHA-256 of the relaxed structure file, `work/describe/relax/<id>.cif` |
| `stored_extra` | Values a sub-stage keeps for its own later use; never written to a table |
| `history` | The earlier attempts for this structure, oldest first; see [below](#the-history-of-a-structure) |
| `record_sha256` | Checksum of all the other fields |

Three things are not in a record, because they are not settings of mofsift in this version: the
numerical precision of a backend (with one exception: `precision` of the mace relaxation backend
is a setting and is recorded), its internal convergence thresholds, and the atomic radii of
Zeo++. They are fixed by the backend version, which is recorded. The weights of the CHGNet model
are identified by the checksum of their file, not by a checksum of the numbers in memory.

A record is validated every time it is read: its structure, the type of every value, that
numbers are finite, that a result with the status `ok` holds every value it must, and that
`record_sha256` still agrees with the content. A record that fails is never shown as a result.
Where the calculation can be made, it is made again; where it cannot, the row is `failed` with
the reason `the stored result cannot be used: ...` and the category `unknown`. The checksum
guards against accidents (a file cut short, an edit by hand), not against intent: whoever edits
a record can also write a new checksum.

## The key

```
key = SHA-256( sub-stage, settings, SHA-256 of the structure file, algorithm version )
```

A stored result is looked at only when its key fits the calculation that is asked for. So:

| What changed | What happens |
|---|---|
| The structure file, by one byte | A new calculation |
| A setting of the sub-stage (`method`, `probe_radius`, `fmax`, ...) | A new calculation, of that sub-stage only |
| A limit (`timeout_minutes`, `max_atoms`), a filter, another section of the config | Nothing: these decide whether a calculation is made, not what it gives |
| The algorithm version of the sub-stage | The policy below decides |
| The backend version, the model, the machine | Not in the key, so that a table can be assembled without the tools. Recorded with the result, compared when it is read, and decided by the policy below |

The key follows the bytes of the structure file, not the geometry: the same atoms written in
another order, or with other line endings, are another file.

## Three ways a stored result is used

When a stored result fits the calculation, mofsift compares what produced it with the present
method:

1. **Reused as it is** (`compatible`). It was made by the present algorithm version, and
   nothing that can be compared differs.
2. **Reused as an archived result** (`archived`). It was made by an older algorithm version that
   the sub-stage can still read, by another backend or backend version than the one installed
   here, with a model the installed package does not hold, or by a version of mofsift that
   recorded no provenance. Its values are shown as they were stored, with their original
   provenance. It is never presented as a result of the present method.
3. **Computed again after a method change** (`recomputed`). The new record says in
   `computed_because` what had changed, and keeps a line about the result it replaced in its
   `history`.

Which of 2 and 3 happens is a setting:

```yaml
describe:
  reuse:
    algorithm_changed: keep        # recompute | keep | reject
    backend_changed: keep          # recompute | keep | reject
    model_changed: recompute       # recompute | keep | reject
    no_provenance: keep            # recompute | keep | reject
    backend_missing: keep          # keep | reject
```

- `keep` uses the stored result as an archived one.
- `recompute` computes it again when this call can: the tool is installed and the sub-stage is
  asked for (`--only`, `--block`). Until then the archived result is shown, marked as such.
- `reject` never shows it. Where it cannot be computed again the row is `skipped`, and the
  reason names the setting.

| Key | The stored result ... | Default | Why |
|---|---|---|---|
| `algorithm_changed` | was made by an older algorithm version that the sub-stage still reads | `keep` | A sub-stage reads an older version only when the values it stored are computed as they are today; what the new version adds is empty in such a row. Repeating hours of calculation is left to the user: `recompute` here, or `--force` |
| `backend_changed` | was made by another backend (pyzeo, the Zeo++ binary) or another version of it than the one installed here | `keep` | A table is often assembled on another machine than the one that computed. The row and the manifest name the version that computed |
| `model_changed` | is a relaxation with a model that the installed chgnet does not hold, or, for the mace and calculator backends, with a model file of another checksum than the one the config names | `recompute` | Another potential is another method |
| `no_provenance` | was stored before mofsift recorded provenance | `keep` | Work folders of earlier versions keep working |
| `backend_missing` | cannot be compared, because the backend is not installed here | `keep` | Tables can be assembled without the tools |

When several keys apply to one result, the strictest one decides (`reject` before `recompute`
before `keep`). A sub-stage declares which older algorithm versions it can still read; a result
of any other version is not shown, whatever the policy, and is computed again where possible.
When an older result is read by a newer version, columns that the old algorithm did not produce
stay empty; the status stays `ok`.

A model is compared through its checkpoint file: the file a stored relaxation names must be in
the installed chgnet package with the same checksum. If a later chgnet loads another model by
default while it still ships the old file, that shows as a new backend version, not as a new
model; set `backend_changed: recompute` if you want every relaxation made with the installed
version, or name the model with `describe.relax.model_version`, which makes it a setting. For the
mace and calculator backends the model is the file the config names, compared by its checksum
wherever that file is; another backend is never compared at all, because the backend is part of
the settings ([relax.md](relax.md#what-is-recorded-and-what-is-compared)).

## Where a value came from

Three columns per stored sub-stage (`relax`, `geometry`, `xtb`) answer for every row:

| Column | Values |
|---|---|
| `describe_<sub-stage>_origin` | `current`: made by the present algorithm version. `archived`: made by an older algorithm version, shown as stored. `no_provenance`: stored by a version of mofsift that did not record what produced it |
| `describe_<sub-stage>_backend` | Program and version that computed the row, for example `tblite 0.8.0`. Empty when it was not recorded |
| `describe_<sub-stage>_failure_category` | The kind of failure when the status is `failed` ([describe.md](describe.md#failures-and-retries)) |

For the whole table, `work/03_describe.meta.json` (and with it the manifest of a bundle, under
`stages`) holds per sub-stage two entries of this form:

```json
"provenance": {
  "records": 5,
  "origin": {"current": 5},
  "backends": {"tblite 0.8.0": 5},
  "algorithm_versions": {"1": 5},
  "mofsift_versions": {"0.1.0.dev0": 5},
  "tools": {"tblite": {"0.8.0": 5}},
  "computed_utc": {"first": "2026-12-24T11:09:27Z", "last": "2026-12-24T11:12:03Z"}
},
"reuse": {"new": 0, "recomputed": 0, "retried": 0, "forced": 0, "compatible": 5, "archived": 0}
```

`provenance` counts the stored records the table was assembled from; `reuse` says what the last
call did. `tools`, in the metadata and in the manifest, lists the versions that computed the
values. They are read from the records, not from the machine that wrote the table. A sub-stage
that is disabled, or that never ran, contributes nothing. Two versions of one tool are written
`0.8.0 / 0.9.0`, and the command warns:

```
WARNING: describe.xtb: the values come from 2 backends or backend versions (tblite 0.8.0: 4 row(s), tblite 0.9.0: 1 row(s)); the column describe_xtb_backend says which row
```

The same kind of warning is given when a table holds archived results or results without
provenance. The warnings are stored in the metadata and copied into the manifest of a bundle.

For one value, open the record: `work/describe/xtb/<id>.json` shows the settings, the structure
checksum, the backend, the environment, the time, and what was there before.

How the backend of a record compares with the one installed on the machine that assembles the
table is a property of that machine, not of the table. It is reported per call, on the command
line and in `reuse` and `reuse_details` of the metadata, for example:

```
describe.xtb: 6 row(s): 3 ok, 3 skipped, 0 failed (computed 0, reused 3)
    3 archived result(s) reused with their original provenance
      3 x archived: made by tblite 0.8.0, installed is tblite 0.9.0
```

## The history of a structure

Every calculation that replaces a stored record adds one line about the record it replaces to
`history`: status, failure category and reason, key, time limit, duration, time, algorithm
version, backend, and why it was replaced. The list is kept when a later attempt succeeds, when
the settings change and when `--force` is used. A record that was never replaced has no
`history`. An entry has this form:

```json
"history": [
  {"status": "failed", "failure_category": "timeout", "reason": "stopped after 1 min (time limit)",
   "key": "1bf0af48...", "time_limit_seconds": 60.0, "seconds": 60.1,
   "finished_utc": "2026-12-24T11:20:41Z", "algorithm_version": 1,
   "backend": {"name": "tblite", "version": "0.8.0"},
   "replaced_because": "the time limit was raised (it was 1 min)"}
]
```

The values of a replaced result are not kept. To keep an old table, export it before you
compute again.

## What is identical between two runs, and what is not

- **The tables** depend on the work folder, the config and the version of mofsift, and on
  nothing else. Assembling `03_describe.csv` twice, or on another machine from a copy of the
  work folder, gives the same bytes; so does one direct run compared with blocks that are
  assembled afterwards. Tables hold no time stamps and no paths of the machine.
- **`*.meta.json` and `manifest.json`** hold time stamps (`finished_utc`, `created_utc`), the
  counts of the last call (`computed`, `from_cache`, `reuse`) and the Python version of the
  process that wrote them. Everything else in them follows from the work folder.
- **Stored records** hold time stamps, durations and the environment. Two calculations of the
  same structure never give the same file; they give the same `values` when the backend is
  deterministic.
- **The values** of pore geometry are reproducible: Zeo++ uses a fixed random sequence. xTB and
  the relaxation can differ in the last digits between machines, thread counts and library
  versions; the values are rounded (4 decimals for the xTB levels), which hides most of it but
  not all.
- **Structures built by PORMAKE** can differ between environments
  ([generate-and-qc.md](generate-and-qc.md#reruns)). Another file is another checksum, and with
  it another key: every descriptor of that structure is computed again.

## Moving a work folder to another machine

Copy the whole `work/` folder, structures included: a result is tied to the checksum of the
structure file it was computed from. Then:

- The other machine **has no tool**: `mofsift describe` assembles the table from the records.
  The table is the same as on the first machine, and `tools` names the versions that computed.
- It **has the same tool versions**: nothing is computed; whatever is missing is computed.
- It **has other tool versions**: by default nothing is computed again, and the call reports the
  results as archived (`made by tblite 0.8.0, installed is tblite 0.9.0`). New calculations use
  the installed version, so a table can then hold two versions; the column
  `describe_<sub-stage>_backend` and the warning say so. With `backend_changed: recompute`
  everything is computed with the installed version instead.
- It **has a newer mofsift** whose algorithm version of a sub-stage is higher: by default the
  results are computed again where the tool is installed and the sub-stage is asked for, and
  shown as `archived` where not.

Generate the structures in one place only, and do not edit the files in `work/describe/`.

## Work folders of earlier versions

Versions of mofsift before the provenance was recorded wrote
`{key, status, values, settings, seconds}` with a key without the algorithm version. Such a
record is still found and used. Its rows have `describe_<sub-stage>_origin` `no_provenance` and
an empty `describe_<sub-stage>_backend`; nothing is computed again unless you set
`describe.reuse.no_provenance: recompute` or use `--force`. Their records are results of
algorithm version 1: when the algorithm version of a sub-stage is raised, `algorithm_changed`
applies to them as to any other result. See [migration.md](migration.md).
