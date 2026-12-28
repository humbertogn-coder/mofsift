# P5-DFT: optional interface to DFT (VASP inputs, magnetic configurations, parsing, acceptance)

Branch `feat/dft`, from `dev/platform` at `f18e8aa`. Covers the tasks P5-PREP, P5-MAG and P5-PARSE of the plan.
Date 2026-12-24. Nothing was pushed, no job was submitted, no POTCAR exists anywhere in the work.

## Status

| Part | Status | Validated against |
|---|---|---|
| A. Preparation of inputs (`mofsift dft prepare`): selection, geometry, INCAR, KPOINTS, POSCAR, `POTCAR.spec`, metadata, dry run, resume | VALIDATED (inputs); TESTED (the rest) | 117 archived stage folders of the reference written again with the preset: INCAR 101 identical, KPOINTS 116, MAGMOM 117, POSCAR 45 of 45; every difference is an iteration-0 input of the study's earlier protocol |
| A. Job script template | TESTED | run locally by bash with a stand-in program for VASP (stages, markers, restart, guards). Not run under Slurm, not run with VASP, on no cluster |
| A. `check-potcar` | TESTED | synthetic title files only (no POTCAR exists here) |
| B. Initial moments, `ferro`, `alternating`, `pairs` | VALIDATED | the MAGMOM lines of all 117 archived INCARs, including the 2 `__afm`, 2 `__afm2` and 21 `static_bs` starts |
| B. Enumeration (inversion, symmetry, order, cap), explicit moments | TESTED | hand-counted cases (2^(n-1); a square of four sites gives 4 patterns under its 8 operations). No DFT |
| B. Comparison of solutions | TESTED; the choice of the label run VALIDATED | 18 of 18 label runs of the three iterations (with the OUTCAR-only quantities from the table); `moments_resemble_start` and `moments_uniform` on synthetic moments only |
| C. Readers of `OSZICAR`, `EIGENVAL`, `CONTCAR` | VALIDATED | 37 archived runs against the study's tables (numbers below) |
| C. Readers of `OUTCAR`, `vasprun.xml` | VALIDATED (2026-12-26) | the raw outputs of the study, 136 files of each kind: [../../dft.md](../../dft.md#validation-against-the-raw-outputs) |
| C. Acceptance rule set `mofal_labels_v1`, labels | VALIDATED (decisions); categories `timeout`, `backend_failure` IMPLEMENTED only | 27 frameworks: 21 agree and 6 undetermined from the files alone, 27 of 27 with the OUTCAR-only quantities from the table |
| C. Fragile flag | TESTED | reproduces the two occupation cases the audit describes (0.0647 / 0.0023 eV and 0.0142 / 0.0059 eV); uniformity of moments not checkable here |
| D. `benchmarks/mof45/dft_validation.py`, result file, tests | TESTED; reference test passes | reference checkout at `3cadf19` |
| E. Documentation | TESTED (links, commands, config snippets, numbers against the result file, tables against the code) | - |

"Validated" means: agrees with the archive of one study (27 frameworks, VASP 6.3.2, one protocol). It is not a
statement about other systems, other VASP versions or the physics.

## Files

- `src/mofsift/dft/`: `config.py` (section `dft`), `presets.py` (`mofal_v2` with sources), `inputs.py` (POSCAR, INCAR,
  KPOINTS, `POTCAR.spec`, POTCAR title check), `magnetism.py`, `jobscript.py`, `templates/vasp_run.slurm`, `prepare.py`,
  `outputs.py` (readers), `rules.py` (acceptance, fragile flag, label), `parse.py`, `results.py` (tables, column
  dictionary), `cli.py` (command group). 4,447 lines with the template.
- `benchmarks/mof45/dft_validation.py`; `docs/data/dft_validation_mof45.json` (21 kB: counts, disagreements, names).
- `examples/slurm/vasp_run.slurm` (a copy of the packaged template; a test keeps them equal).
- `docs/dft.md`, `docs/magnetism.md`; sections in `docs/limitations.md`, `docs/migration.md`, `CHANGELOG.md`.
- Tests: `tests/dft_fixtures.py` (synthetic OSZICAR, EIGENVAL, OUTCAR fragment, `vasprun.xml` fragment, POTCAR
  title file, toy structures; all labelled synthetic) and `tests/test_dft_{inputs,magnetism,outputs,rules,prepare,parse,validation}.py`.

Edits to shared files (all additive): `src/mofsift/config.py` (import and the field `dft`, 2 lines), `src/mofsift/cli.py`
(import and `app.add_typer`, 2 lines), `src/mofsift/templates.py` (a commented `dft:` block, 45 lines),
`pyproject.toml` (extra `dft = []` with a comment), `CONTRIBUTING.md` (the scope sentence), `CHANGELOG.md`
(`### DFT interface`), `docs/README.md` (two rows), `docs/migration.md` (`## DFT interface`), `docs/limitations.md`
(`## DFT interface`, and the first sentence of "Not included"). Generated: `docs/config.md`,
`src/mofsift/schemas/config.schema.json`. Not in the list of shared files but edited: `tests/test_docs.py`, so that the
check of commands shown in the docs follows a command group to its sub-command (it would otherwise reject
`mofsift dft prepare CONFIG --dry-run`); no assertion was removed. **Not edited**: `README.md` (its status table still
says DFT preparation is planned; left to the integration because three packages change that row),
`docs/development/PROGRESS.md`, `src/mofsift/columns.py`, `io/tables.py`, `runner.py`, `plan.py`.

## Commands, config, columns

- `mofsift dft prepare CONFIG [--ids A,B | --ids-file F | --where EXPR] [--table T] [--structure descriptor|generated|relaxed] [--dry-run] [--force] [--json]`
- `mofsift dft parse CONFIG [--json]`, `mofsift dft compare CONFIG [--ids]`, `mofsift dft check-potcar POTCAR [--spec S] [--json]`,
  `mofsift dft preset [NAME] [--json]`.
- Config `dft`: `preset`, `out_dir`, `structure`, `stages`; `incar.{all,relax,static,allow_unknown_tags}`;
  `kpoints.{mode,length}`; `potcar.{datasets,library}`; `magnetism.{initial_moments,configurations,explicit,sibling_stages}`
  and `magnetism.enumerate.{max_configurations,remove_symmetry_equivalent,symmetry_tolerance}`; `job.{template,variables}`;
  `acceptance.{rule_set,max_volume_change,max_angle_change,collapse_reference,stopped_max_force,static_force_limit,max_ligand_moment,solution_energy_margin,occupation_threshold,occupation_decimals,fragile_gap_margin,fragile_gap_shift,moment_uniform_tolerance,moment_min}`.
- `work/dft/results.csv`: 81 columns, keyed by `id` and `run` (identity and status; relaxation; geometry; final
  electronic structure with `dft_gap`, edges per spin, the gap under two other occupation rules; OUTCAR quantities;
  acceptance `dft_accepted`, `dft_category`, `dft_reasons`, `dft_unchecked`; `dft_fragile`, `dft_fragile_reasons`;
  `dft_relative_energy`, `dft_lowest_found`, `dft_gives_label`). `work/dft/labels.csv`: 18 columns, one row per record.
  Units and meanings in `docs/dft.md`, generated from `mofsift.dft.results`.

## The preset, in two lines

`mofal_v2` = `COMMON`, `RELAX`, `STATIC` and the rules of `write_inputs` in `src/mofal/vasp.py` of MOF_3D_Generator at
`3cadf19` (lines 23-42 and 126-140), the datasets of `hpc/make_potcar.sh:10-11` (library `potpaw_PBE.52`) and the
restart rule of `hpc/run_relax_static.slrm:34, 41-44`. No tag has another origin; `mofsift dft preset` prints each
with its source line.

## Validation numbers (reference at `3cadf19`; `docs/data/dft_validation_mof45.json`)

Archive: 70 stage folders with output; 62 OSZICAR (60 readable, the other two hold no finished ionic step), 23
EIGENVAL and 41 CONTCAR all read; 0 OUTCAR, 0 `vasprun.xml`. Table rows: 70, of which 37 have files (27 primary, 10
spin runs).

| Quantity | Compared | Agree |
|---|---|---|
| final energy | 29 | 29 |
| total magnetisation | 29 | 27 |
| gap | 23 | 23 |
| highest occupied, lowest empty state | 18, 18 | 18, 18 |
| direct or indirect | 18 | 17 |
| SCF convergence, static | 29 | 29 |
| ionic steps; SCF convergence of the last relaxation step | 25; 25 | 25; 25 |
| volume change; largest angle change (against the CIF) | 25; 25 | 25; 25 |
| structural check of the final structure | 19 | 19 |

Disagreements (3 values):

1. `cds__Cu-N409__short-Nring1` run `afm`, total magnetisation: 1.9999 (OSZICAR) against 1.9997784 (table, from
   OUTCAR). Likely the two files print the magnetisation at different points of the last electronic step; cannot be
   checked without the OUTCAR.
2. `cds__Cu-N409__long-Nring1` run `fm`, total magnetisation: 1.8047 against 1.6753085. The SCF cycle did not converge
   (300 of 300 steps); both sources say so.
3. `cds__Fe-N355__short-Nring1` run `fm`, direct or indirect: indirect from EIGENVAL, direct in the table. Verified
   cause: the edge is degenerate between k-points within the four decimals of `vasprun.xml`; rounding the EIGENVAL
   energies to four decimals gives the table's answer. The gap agrees.

Decisions (27 frameworks): from the files alone 21 agree, 0 disagree, 6 undetermined (five relaxations stopped by hand
whose last forces are only in OUTCAR; one relaxation SCF accepted through the static forces). With ionic convergence,
forces and ligand moments from the table (79 values): 27 of 27 agree; label run 18 of 18; label gap 15 of 15 (3 labels
take their gap from a `static_bs` run without EIGENVAL). Class of the exclusion: 8 of 9 in both modes; the one
disagreement is `dia__Ni-N649__short-NH2`, classed by hand in the study as an SCF failure in the relaxation, while its
last SCF cycle converged in the files (`interrupted` from the files, `geometry_nonconvergence` with the table's
values; the count "5 of 8 ionic steps at NELM" is reported in the reasons).

Inputs written again: 117 stage folders (three iterations and the pool completion). INCAR 101 of 117 identical; the 16
others are all in iteration 0 and differ by the earlier protocol (`KPAR = 4`; `LMAXMIX` absent; `EDIFFG = -0.03` and
`NELM = 200` in five). KPOINTS 116 of 117 (the first relaxation of MOF-5, `2 2 2` before the Gamma rule existed).
MAGMOM 117 of 117. POSCAR 45 of 45 (element order, counts, cell lengths and angles, fractional coordinates); for 4 of
the 5 CIF starts the lattice vectors are rotated as a whole (ASE against pymatgen as CIF reader).

Not checkable here: the 18 pool-completion frameworks (33 rows; inputs only); everything read from OUTCAR and
`vasprun.xml`; the gaps of the `static_bs` runs; `timeout` and `backend_failure` (no scheduler output, no VASP log).

## Tests executed (2026-12-24, Python 3.12, development environment, machine under load)

| What | Result |
|---|---|
| `tests/test_dft_*.py` (7 files, 125 test functions; 142 with parameters) and `tests/test_docs.py`, `test_config.py`, `test_schema.py`, `test_cli.py`, with `MOFSIFT_REFERENCE_REPO` set | all passed, 0 skipped (the `reference` test included) |
| Core tier `-m "not external and not relax"`, `MOFSIFT_REFERENCE_REPO` unset, one run | 1052 passed, 8 skipped, **1 failed**: `tests/test_failures.py::test_timeout` (one test was added after this run; it passes) |
| That test alone, three times | failed 1, passed 2 |
| `ruff check .`, `ruff format --check .` | clean |
| `git -C MOF_3D_Generator status --short --ignored` | empty |
| `uv build --wheel` | built; the wheel holds `mofsift/dft/templates/vasp_run.slurm` and no file named POTCAR |

The failing test is not part of this package and does not touch its code: a worker process must import mofsift and
report within 1.5 s, which it sometimes misses on this machine while other jobs run (load 3 on 2 cores; the whole tier
took 218 s instead of about 90). The new config section adds about 14 ms to `import mofsift.config` (measured with
`-X importtime`). Baseline on `f18e8aa`: 906 passed, 7 skipped; this branch adds 149 tests (142 in the new files, one of them
marked `reference`; 7 parametrised cases of `test_docs.py` for the two pages and the Slurm example).
External and `relax` tiers were not run (nothing of this package uses those tools).

## Decisions and their reasons

1. **Preset name `mofal_v2`**, after the package of the study and its "protocol v2". The earlier protocol of
   iteration 0 is not a preset; the validation lists where the archive differs.
2. **Layout** `work/dft/runs/<id>/<run>/{relax,static}`; `POTCAR.spec`, `run.slurm` and `mofsift_dft.json` at the run
   level; the user puts `POTCAR` there and the job script links it into the stage folders (no copies).
3. **Markers** `RELAX_DONE`, `STATIC_DONE`, `EXCLUDED` keep the names and meanings of the study, so one parser reads
   both layouts.
4. **Siblings** run one static calculation at the relaxed geometry of the reference run by default (what the study
   did); `sibling_stages: all` is offered.
5. **Occupation rule stated with its rounding**: above 1e-8 after rounding to four decimals. This is what reproduces
   23 of 23 gaps; the literal threshold on EIGENVAL gives 0.0023 eV instead of 0.0647 eV for one label.
6. **Nothing assumed**: a decision that depends on a quantity no file holds is `undetermined`; a metal without an
   initial moment and an element without a dataset stop their structure; a tag unknown to pymatgen is refused.
7. **`pairs` counts periodic images as sites**, unlike `metal_pairs` of the study, which compares the sites of one
   cell only (in a small cell it would call two metals an isolated pair although their images are as close). All 117
   archived MAGMOM lines are still reproduced.
8. **A relaxation that reached neither ionic nor electronic convergence gets both categories.** The first version
   recorded only `geometry_nonconvergence` in that case; with the table's values this hid the SCF failure of
   `nbo__Co-N317__short-F4` that the rule set reports from the files alone. Changed after the first validation run
   and said here because it moved one class comparison from disagree to agree; the decision (no label) is unaffected.
9. **`ISYM = 0`** for `pairs`, `enumerate` and `explicit` (the study's broken-symmetry and control runs), not for
   `alternating` (the study's `--afm` runs did not set it).
10. **No default for site values of the job script** (time, tasks, executables): placeholders `EDIT_<NAME>`. The
    study's wall-time rule (12 h up to 100 atoms) belongs to its clusters and was not adopted.
11. **k-meshes of all stages from the start structure**, as the study's script did.
12. **OUTCAR is read by a line reader of this package** (the same lines the study's scripts search: message of ionic
    convergence, last force block, last moment table, elapsed time, cores); `vasprun.xml` through pymatgen with the
    study's options.
13. **Own tables and column dictionary**; the `dft_` columns are not registered in `io/tables.py` or `columns.py` and
    do not appear in `docs/columns.md` or in a bundle.

## For the owner

1. `labels.csv` (one row per record) is written next to `results.csv`. The brief names `results.csv` only; the label of
   a framework is a per-record fact and did not fit a per-run table without repetition.
2. `fragile_gap_margin` defaults to 0.1 eV and `enumerate.max_configurations` to 4. Both are choices of this package,
   not values of the study.
3. `docs/data/dft_validation_mof45.json` is derived from `runs/` of the reference, a folder its licence file does not
   name (the same question as item 3 of the open decisions in PROGRESS.md). It holds counts, framework names and the
   few disagreeing values, no raw file.
4. The config hash of every config changes with the new section (stage hashes do not).
5. `README.md` still lists DFT preparation as planned.
6. `tests/test_failures.py::test_timeout` is sensitive to machine load (see above); not changed here.

## Limitations

- OUTCAR and `vasprun.xml` readers, the rules that need them (ligand moment, static-force exception, stopped
  relaxations, non-uniform spin state), `timeout` and `backend_failure`: tested on synthetic input only.
- The job script was never run under Slurm or with VASP.
- One preset, one code (VASP), collinear magnetism only; no Hubbard U, no spin-orbit coupling, no hybrid functional
  preset. The magnetic control runs of the study with moments on oxygen or with `NUPDOWN` cannot be expressed.
- The enumeration lists patterns with few flipped sites first; a small cap does not reach the antiferromagnetic
  arrangements of a framework with many metal sites.
- The structural check of the final structure is mofsift's `check_atoms` without bond list, not the study's code
  (19 of 19 agree on the archive).
- `dft prepare` reads `06_select.csv` only through the column `select_selected`; it was tested with a hand-written
  table, because the select stage is another package.
- Energies are compared between runs only when INCAR and KPOINTS agree apart from the start; the POTCAR cannot be
  compared (it is never read beyond its titles, and only by `check-potcar`).

## Next steps

1. With the Zenodo archive (`10.5281/zenodo.25217915`): run the validation on real OUTCAR and `vasprun.xml`, which
   also covers the 18 pool-completion frameworks, the `static_bs` gaps and the moments per atom.
2. Run the job script once on a cluster with VASP and record what had to be changed.
3. Integration: README status row; decide whether `labels.csv` feeds the prediction data sets (P3) and campaigns (P6).
4. Parse scheduler accounting (`sacct`) for wall time and `timeout` where no Slurm output file is kept.

## Integration notes (2026-12-25)

The final audit found that a run whose `EIGENVAL` is missing was accepted with an empty gap. It is now
`undetermined`, and so is a label whose lowest solution has no gap. From the files of the repository alone 19
of 27 decisions now agree and 8 are undetermined (before: 21 and 6); none disagrees. With the archived table
supplying what the files lack, all 27 agree. `dft.job.template` is resolved against the folder of the config.
