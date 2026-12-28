# DFT interface: VASP inputs, parsing, acceptance

An optional part of mofsift, outside the pipeline. For rows you choose it writes the input folders of
VASP calculations, and after you have run them it reads the results into two tables, decides with
a named rule set which runs give an accepted band gap, and compares the magnetic solutions found
for each framework. `mofsift run` never calls it and no pipeline table is changed by it.

**What it does not do, by design.**

- It never writes, copies, stores or prints a `POTCAR`. It writes a `POTCAR.spec` that names one
  dataset per element; you build the file from your own licensed copy of the VASP library.
- It never submits a job and never contacts a cluster. There is no option that does. It writes a
  job script from a template; you submit it by hand.
- It ships no result of a study. The numbers on this page that come from the reference study
  (MOF_3D_Generator) are attributed to it.

**What a result means.** A PBE band gap is a screening descriptor: a low gap does not establish
electrical conductivity, and a converged relaxation does not establish that a framework is stable
or can be made ([limitations.md](limitations.md)). A magnetic solution is the one a calculation
reached from the start it was given; see [magnetism.md](magnetism.md).

**Status.** Writing inputs, and reading `OSZICAR`, `EIGENVAL`, `CONTCAR`, `OUTCAR` and `vasprun.xml`, are
validated against the archived runs of one study ([its repository](#validation-against-the-archived-runs-of-the-reference-study)
and [its raw outputs](#validation-against-the-raw-outputs)): one code version, VASP 6.3.2, and one protocol.
No calculation was run for this page.

## The commands

```bash
mofsift dft prepare mofsift.yaml --dry-run     # list every file that would be written, with its size
mofsift dft prepare mofsift.yaml               # write the run folders under work/dft/runs/
# ... build each POTCAR, set the job script, submit it yourself, wait ...
mofsift dft check-potcar work/dft/runs/ID/fm/POTCAR     # titles and order against POTCAR.spec
mofsift dft parse mofsift.yaml                 # work/dft/results.csv and work/dft/labels.csv
mofsift dft compare mofsift.yaml               # the solutions found for each framework
mofsift dft preset                             # the preset, tag by tag, with its sources
```

Everything is configured in the optional `dft` section of the config ([config.md](config.md));
without it the defaults below apply.

## Which rows, and which geometry

`mofsift dft prepare` takes its rows from one of three places:

| Call | Rows |
|---|---|
| no option | the rows with `select_selected` true in `work/06_select.csv` (the table of the select stage). The command stops with a message when that table or column does not exist |
| `--ids A,B` or `--ids-file FILE` | the rows named (one ID per line in the file; `#` starts a comment), from the last pipeline table in the work folder, or from `--table` |
| `--where EXPRESSION` | the rows for which a [filter expression](export.md) is true, for example `--where "xtb_gap < 1.0 and qc_pass == True"`, from the last pipeline table or from `--table`. A row for which the expression cannot be decided because a value is missing is not taken, and the count is reported |

The geometry a run starts from follows the rule of the describe stage (`dft.structure: descriptor`):
the pre-relaxed structure when `descriptor_structure` of the row says `relaxed` (a relaxation
exists and passed its checks), otherwise the structure as generated. This is the structure
`mofsift export` puts into a bundle. `--structure generated` or `--structure relaxed` (or
`dft.structure`) overrides the rule; with `relaxed`, a row without a relaxed structure is reported
and skipped, never replaced by the generated one. The command prints which structure it used, and
`mofsift_dft.json` records the file with its SHA-256.

## What is written

```
work/dft/runs/<record id>/<run label>/
    mofsift_dft.json   what the folder is (below)
    POTCAR.spec        one dataset name per element, in POSCAR order
    run.slurm          job script from the template; you submit it
    relax/   POSCAR  INCAR  KPOINTS
    static/  INCAR  KPOINTS          (POSCAR: copied from relax/CONTCAR by the job script)
```

- **Run label.** `fm` is the reference run (the first configuration of `dft.magnetism.configurations`).
  Other magnetic configurations get folders of their own (`afm`, `afmbs`, `flip_2`, ...); by default
  they hold a static stage only, which the job script starts from the relaxed geometry of the
  reference run ([magnetism.md](magnetism.md)).
- **Stages.** `relax` (cell and atoms) and then `static` (fixed geometry; gives the gap), as in the
  study. `dft.stages: [static]` writes a static calculation on the start structure, with its own POSCAR.
- **POSCAR.** Atoms are grouped by element in order of electronegativity, atoms of one element in
  their original order (the order pymatgen's input sets use, and that of the study). MAGMOM and
  `POTCAR.spec` follow that order.
- **`mofsift_dft.json`.** Record ID and run label, role (`reference` or `sibling`), mofsift version,
  preset, the source structure and the generated structure with path and SHA-256, the `dft`
  settings, for every stage the tags with the origin of each value and the mesh with its rule, the
  magnetic configuration (rule, moments, magnetic sites), the element order of the POSCAR and its
  SHA-256, the datasets of `POTCAR.spec`, the size and SHA-256 of every file written, and a list
  `to_do` of what is left for you.
- **Determinism.** The same inputs give the same bytes; no file holds a date, a host name or a path
  of your machine.
- **`--dry-run`** prints one line per file that would be written, with its size in bytes, and
  nothing else, and writes nothing.
- **Existing folders.** A run folder that already holds the same inputs is `up to date`. One that
  holds other inputs (the config changed since) is left as it is and reported as `exists`;
  `--force` replaces the input files and touches nothing else in the folder. A folder without
  `mofsift_dft.json` is an interrupted preparation and is completed. The command can therefore be
  repeated at any time.
- A structure that cannot be prepared (an element without a dataset or an initial moment, a
  missing file) is reported with the reason; the others are prepared.

## The preset `mofal_v2`

`dft.preset: mofal_v2` reproduces the inputs of the reference study, "protocol v2" of
MOF_3D_Generator at commit `3cadf19` (PBE with D3(BJ) dispersion, 520 eV, spin-polarised, no
Hubbard U; the study ran VASP 6.3.2). **Every tag of an INCAR written by mofsift comes from the
preset, from you, or is absent and left to the default of VASP; mofsift adds no value of its own,
and recommends none.** `mofsift_dft.json` says for each tag which of the three it is.

| Stage | Tag | Value | Source in the study |
|---|---|---|---|
| all stages | `PREC` | `Accurate` | `src/mofal/vasp.py:29-32` |
| all stages | `ENCUT` | `520` | `src/mofal/vasp.py:29-32` |
| all stages | `LASPH` | `.TRUE.` | `src/mofal/vasp.py:29-32` |
| all stages | `ISPIN` | `2` | `src/mofal/vasp.py:29-32` |
| all stages | `IVDW` | `12` | `src/mofal/vasp.py:29-32` |
| all stages | `LREAL` | `Auto` | `src/mofal/vasp.py:29-32` |
| all stages | `NCORE` | `4` | `src/mofal/vasp.py:29-32` |
| all stages | `LWAVE` | `.FALSE.` | `src/mofal/vasp.py:29-32` |
| all stages | `LMAXMIX` | `4` | `src/mofal/vasp.py:29-32` |
| relax | `EDIFF` | `1E-5` | `src/mofal/vasp.py:33-35` |
| relax | `NELM` | `120` | `src/mofal/vasp.py:33-35` |
| relax | `ALGO` | `Normal` | `src/mofal/vasp.py:33-35` |
| relax | `ISMEAR` | `0` | `src/mofal/vasp.py:33-35` |
| relax | `SIGMA` | `0.01` | `src/mofal/vasp.py:33-35` |
| relax | `IBRION` | `2` | `src/mofal/vasp.py:33-35` |
| relax | `ISIF` | `3` | `src/mofal/vasp.py:33-35` |
| relax | `NSW` | `300` | `src/mofal/vasp.py:33-35` |
| relax | `EDIFFG` | `-0.05` | `src/mofal/vasp.py:33-35` |
| relax | `LCHARG` | `.FALSE.` | `src/mofal/vasp.py:33-35` |
| relax | `LORBIT` | `11` | `src/mofal/vasp.py:33-35` |
| static | `EDIFF` | `1E-6` | `src/mofal/vasp.py:36-38` |
| static | `NELM` | `300` | `src/mofal/vasp.py:36-38` |
| static | `ALGO` | `Normal` | `src/mofal/vasp.py:36-38` |
| static | `ISMEAR` | `0` | `src/mofal/vasp.py:36-38` |
| static | `SIGMA` | `0.01` | `src/mofal/vasp.py:36-38` |
| static | `IBRION` | `-1` | `src/mofal/vasp.py:36-38` |
| static | `NSW` | `0` | `src/mofal/vasp.py:36-38` |
| static | `LCHARG` | `.FALSE.` | `src/mofal/vasp.py:36-38` |
| static | `LORBIT` | `11` | `src/mofal/vasp.py:36-38` |
| static | `NEDOS` | `3001` | `src/mofal/vasp.py:36-38` |

Conditional rules, applied after the fixed tags in this order:

| Rule | What it does | Source in the study |
|---|---|---|
| `isym_broken_symmetry` | ISYM = 0 in a run whose initial moments are not all parallel by construction (configurations pairs, enumerate and explicit). The study set it in its broken-symmetry static runs and in its magnetic control runs; its 'alternating' runs (--afm) did not set it, and neither does mofsift for that configuration. | `src/mofal/vasp.py:126-128; scripts/32_magnetic_controls.py:172` |
| `algo_all` | ALGO = All when the structure holds Fe, Co or Ni. | `src/mofal/vasp.py:27, 129-130` |
| `kpar` | KPAR = 2 when the mesh has two or more k-points (parallelisation; no effect on results). | `src/mofal/vasp.py:134-136` |
| `tetrahedron` | Static stage with four or more k-points and ALGO other than All: ISMEAR = -5 and no SIGMA. | `src/mofal/vasp.py:138-140` |

`NCORE` and `KPAR` only say how the calculation is parallelised; they are part of the preset because
they are in the study's inputs. Set them to `null` to leave them to VASP.

### k-points

Always a Gamma-centred mesh, written as an automatic `KPOINTS` file.

| `dft.kpoints.mode` | Mesh |
|---|---|
| `preset` | `n_i = max(1, round(25 / a_i))` for each lattice vector of length `a_i` in angstrom (`src/mofal/vasp.py:25, 41-42`). In the relaxation, the Gamma point only when every lattice vector is at least 12 angstrom (`src/mofal/vasp.py:26, 132-133`); the static stage keeps the full mesh |
| `gamma` | the Gamma point only, in every stage |
| `density` | `n_i = max(1, round(length / a_i))` with your `dft.kpoints.length` (angstrom), in every stage |

`round` is the rounding of Python: a tie goes to the even integer, so `25 / 10 = 2.5` gives 2. The
meshes of all stages are worked out from the start structure when the folder is written, as the
study did; they are not recomputed for the relaxed cell.

### Your own tags

```yaml
dft:
  incar:
    all: {ENCUT: 600, NCORE: null}     # null removes a tag of the preset: VASP default
    relax: {EDIFFG: -0.02}
    static: {LCHARG: true}
  kpoints: {mode: density, length: 40.0}
```

A tag of yours replaces the value of the preset in place or is appended. A rule of the preset does
not undo your choice: with `ALGO` set by you the rule `algo_all` is not applied, and likewise for
`ISYM`, `KPAR`, `ISMEAR` and `SIGMA`. Refused, with a message that says why:

- `SYSTEM` and `MAGMOM`, which mofsift writes itself (MAGMOM from `dft.magnetism`);
- `IBRION` and `NSW` in `dft.incar.static`, and `NSW: 0` in `dft.incar.relax`, which would change
  what the stage is;
- `ISPIN` other than 2 while an initial moment is not zero;
- a tag that is not in the tag list of pymatgen, because VASP ignores a misspelt tag. List a tag
  that is right but unknown to pymatgen under `dft.incar.allow_unknown_tags`.

## POTCAR: a specification, never the file

`POTCAR.spec` holds one line `element dataset` per element in the order of the POSCAR, the name of
the library the dataset names refer to, and how to use it:

```
# POTCAR.spec: which pseudopotential dataset each element needs. This is not a POTCAR.
# Library the dataset names refer to: potpaw_PBE.52
# element dataset
Cu Cu_pv
C C
O O
```

The datasets of the preset are those of the study (`hpc/make_potcar.sh:7, 10-11`, library
`potpaw_PBE.52`): `Mn_pv`, `Fe_pv`, `Co`, `Ni_pv`, `Cu_pv`, `Zn`, `Mg_pv`, `Zr_sv`, `C`, `H`, `N`, `O`, `F`.
For any other element the study records no choice, and mofsift does not guess one: the structure is
not prepared until you name the dataset.

```yaml
dft:
  potcar:
    datasets: {V: V_sv, S: S}
    library: potpaw_PBE.54
```

**Building the file is yours to do**: concatenate the `POTCAR` files of the named datasets, in that
order, from your licensed copy of the VASP PAW library, into `POTCAR` in the run folder (the job
script links it into the stage folders). Then check it:

```bash
mofsift dft check-potcar work/dft/runs/ID/fm/POTCAR --spec work/dft/runs/ID/fm/POTCAR.spec
```

The command reads the `TITEL` lines of your file and nothing else, compares the dataset names and
their order with the spec, and prints only those names. It stores nothing. Do not put a POTCAR
into a bundle or a repository: `mofsift validate` rejects a bundle that holds one.

## The job script

`run.slurm` is written from a generic Slurm template (`examples/slurm/vasp_run.slurm` is a copy of
it). Nothing in it belongs to a particular cluster: every site-specific value is a placeholder.
Values you give under `dft.job.variables` are filled in; the others are written as `EDIT_<NAME>`
and listed in `to_do`, and the script refuses to run while one is left in a command line.

| Placeholder | Meaning |
|---|---|
| `time`, `nodes`, `ntasks` | the `#SBATCH` request |
| `setup` | the lines that make VASP available (modules, environment); may span several lines |
| `vasp_std`, `vasp_gam` | the standard and the Gamma-point executable (the second is used for a `1 1 1` mesh; it may be the same program) |
| `launcher` | what starts an MPI program, for example `srun` |

```yaml
dft:
  job:
    variables: {time: "12:00:00", nodes: "1", ntasks: "48", launcher: srun, vasp_std: vasp_std, vasp_gam: vasp_gam}
```

An account is never stored: the config refuses a variable `account`, and the script tells you to
give it on the command line (`sbatch --account=YOUR_ACCOUNT run.slurm`). `dft.job.template` names a
template of your own with `{{name}}` placeholders (`record`, `run`, `stages`, `job_name`,
`max_relax_rounds` and `static_geometry` are filled by mofsift).

What the script does, following the driver of the study (`hpc/run_relax_static.slrm`): the relaxation
is restarted from its last `CONTCAR`, up to 6 rounds in a job, until VASP reports "reached required
accuracy" in a restarted round or within three ionic steps; it then writes `relax/RELAX_DONE`. The
static stage starts from that `CONTCAR` and writes `static/STATIC_DONE` when VASP ended by itself. A
job stopped by its time limit can be submitted again and continues. The first `POSCAR` is kept as
`relax/POSCAR.start`. To accept a relaxation you stopped by hand, write a `relax/RELAX_DONE` whose
text starts with `stopped`; to exclude a run, write a file `EXCLUDED` with the reason into the run
folder. Both are reported by the parser as what they are.

## Reading the results

`mofsift dft parse` reads every run folder under `work/dft/runs/` and writes `work/dft/results.csv`
(one row per run) and `work/dft/labels.csv` (one row per record). It can be repeated at any time;
a run without output is a `skipped` row.

| File | What is read |
|---|---|
| `OSZICAR` | `F` and `E0` of every finished ionic step; the number of the last electronic step of the last ionic step, compared with `NELM` of the INCAR next to it (fewer steps = converged, the criterion pymatgen uses); the total magnetisation; the number of ionic steps whose SCF cycle used all `NELM` steps; whether the file ends inside an SCF cycle |
| `EIGENVAL` (last stage) | band edges and gap over all k-points and both spin channels, and per channel; the number of k-points (the irreducible set VASP used), bands and electrons; the number of states with a fractional occupation |
| `CONTCAR` | the final cell and positions of the relaxation; change of the volume and largest change of a cell angle against the first `POSCAR` and against the structure as assembled |
| `OUTCAR`, when present | "reached required accuracy" (ionic convergence); the forces of the last ionic step; the last table of moments per atom; elapsed time and number of cores; whether the file ends with its timing summary |
| `vasprun.xml`, when present | SCF convergence, final energy and gap as pymatgen reads them (`parse_potcar_file=False`), as a cross-check. The gap is taken from it only when there is no `EIGENVAL`, and `dft_gap_source` says so |

A file that is absent, empty or cut short gives missing values and a reason in `dft_reason`
(`static: EIGENVAL is cut short: band 2 of 3 at k-point 2 of 2`). Two quantities have a second source, and
the row says which one was used: the gap (`dft_gap_source`) and, when there is no `OSZICAR` at all, the steps
and energies of `vasprun.xml` (`dft_energy_source`, `dft_relax_steps_source`). An `OSZICAR` that is there and
cannot be read is a problem and is not replaced. Nothing is estimated: without `OUTCAR` the forces, the moments per atom and the
wall time are empty, and the checks that need them are listed in `dft_unchecked`.

**The occupation rule, exactly.** A state is occupied when its occupation, rounded half up to four
decimals, is greater than 1e-8; in other words when it is at least 0.00005. This is the rule of the
study: pymatgen's threshold of 1e-8 applied to the occupations of `vasprun.xml`, which are printed
with four decimals. `EIGENVAL` prints six, so the rounding has to be stated: on the unrounded values
the threshold would count a state holding 3e-6 electron as occupied. The gap is the lowest empty
minus the highest occupied state over all k-points and both spins, and zero when that difference is
negative. Two further gaps are written next to it so that the dependence on the rule can be seen:
`dft_gap_half_occupation` (occupied means above 0.5) and `dft_gap_unrounded` (the threshold on the
printed values). `dft.acceptance.occupation_threshold` and `occupation_decimals` change the rule.

### Columns of `results.csv`

One row per run, keyed by `id` and `run`. These columns belong to this table only; they are not
part of the pipeline tables or of a bundle. An empty cell is a value that was not read.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `id` | string | - | Record ID of the structure (the key of the pipeline tables). |
| `run` | string | - | Run label: fm (reference start), afm, afmbs, flip_..., or a label of the config. |
| `dft_run_dir` | string | - | Folder of the run, relative to the DFT folder. |
| `dft_role` | string | - | reference (the first configuration) or sibling (another start of the same framework). |
| `dft_preset` | string | - | Preset that wrote the inputs, as recorded in the run folder. |
| `dft_stages` | string | - | Stages of the run, joined by + (relax+static). |
| `dft_source_structure` | string | - | Structure the run started from: generated or relaxed. |
| `dft_configuration` | string | - | Kind of the initial moments: ferro, alternating, pairs, enumerate or explicit. |
| `dft_initial_magmom` | string | Bohr magneton | MAGMOM as written (initial moments in POSCAR order). |
| `dft_status` | string | - | ok = every file the run should have was read; skipped = not run yet; failed = a file is missing or cut short. |
| `dft_reason` | string | - | Why dft_status is not ok: one entry per file, separated by ; . |
| `dft_failure_category` | string | - | For a run that is not accepted: the category, in the vocabulary of the describe stage where it applies. |
| `dft_relax_ionic_steps` | Int64 | - | Finished ionic steps in the OSZICAR of the relaxation (its last round). |
| `dft_relax_steps_source` | string | - | File the steps of the relaxation were read from: OSZICAR, or vasprun.xml without one. |
| `dft_relax_energy` | Float64 | eV | E0 of the last ionic step of the relaxation, per cell. |
| `dft_relax_scf_steps` | Int64 | - | Electronic steps of the last ionic step of the relaxation. |
| `dft_relax_nelm` | Int64 | - | NELM of the relaxation (from its INCAR). |
| `dft_relax_steps_at_nelm` | Int64 | - | Ionic steps of the relaxation whose SCF cycle used all NELM steps. |
| `dft_relax_converged_electronic` | boolean | - | The last SCF cycle of the relaxation used fewer than NELM steps. |
| `dft_relax_converged_ionic` | boolean | - | The relaxation reached ionic convergence; empty when no file says. |
| `dft_relax_converged_ionic_source` | string | - | outcar (VASP wrote 'reached required accuracy'), marker (RELAX_DONE of the job script) or nsw (all NSW steps were used). |
| `dft_relax_stopped` | boolean | - | RELAX_DONE starts with 'stopped': the relaxation was ended by hand. |
| `dft_relax_fmax` | Float64 | eV/angstrom | Largest force on an atom in the last ionic step of the relaxation (OUTCAR). |
| `dft_relax_magnetization` | Float64 | Bohr magneton | Total magnetisation at the end of the relaxation (OSZICAR). |
| `dft_volume_initial` | Float64 | angstrom^3 | Cell volume of the first POSCAR of the run. |
| `dft_volume_final` | Float64 | angstrom^3 | Cell volume of the final structure (CONTCAR of the relaxation). |
| `dft_volume_change` | Float64 | percent | Change of the cell volume, final against the first POSCAR. |
| `dft_max_angle_change` | Float64 | degree | Largest change of a cell angle, final against the first POSCAR. |
| `dft_volume_change_generated` | Float64 | percent | Change of the cell volume, final against the structure as assembled. |
| `dft_max_angle_change_generated` | Float64 | degree | Largest change of a cell angle, final against the structure as assembled. |
| `dft_structure_check_passed` | boolean | - | The final structure passes the structural checks of the qc section. |
| `dft_structure_check_reasons` | string | - | Why it does not, separated by ; . |
| `dft_energy_source` | string | - | File the energies and SCF counts of the final stage come from: OSZICAR, or vasprun.xml. |
| `dft_energy` | Float64 | eV | E0 (energy extrapolated to zero smearing) of the final stage, per cell. |
| `dft_free_energy` | Float64 | eV | F (free energy) of the final stage, per cell. |
| `dft_scf_steps` | Int64 | - | Electronic steps of the final stage. |
| `dft_nelm` | Int64 | - | NELM of the final stage (from its INCAR). |
| `dft_converged_electronic` | boolean | - | The SCF cycle of the final stage used fewer than NELM steps. |
| `dft_total_magnetization` | Float64 | Bohr magneton | Total magnetisation of the cell in the final stage (OSZICAR). |
| `dft_n_kpoints` | Int64 | - | k-points in EIGENVAL (the irreducible set VASP used). |
| `dft_n_bands` | Int64 | - | Bands per k-point and spin channel in EIGENVAL. |
| `dft_n_electrons` | Int64 | - | Electrons, as EIGENVAL states. |
| `dft_gap` | Float64 | eV | Band gap: lowest empty minus highest occupied state over all k-points and both spins, zero when negative. Occupation rule in dft_occupation_rule. |
| `dft_vbm` | Float64 | eV | Highest occupied state. |
| `dft_cbm` | Float64 | eV | Lowest empty state. |
| `dft_gap_direct` | boolean | - | Both edges are at the same k-point. |
| `dft_gap_up` | Float64 | eV | Gap within the spin-up channel. |
| `dft_gap_down` | Float64 | eV | Gap within the spin-down channel. |
| `dft_vbm_up` | Float64 | eV | Highest occupied spin-up state. |
| `dft_cbm_up` | Float64 | eV | Lowest empty spin-up state. |
| `dft_vbm_down` | Float64 | eV | Highest occupied spin-down state. |
| `dft_cbm_down` | Float64 | eV | Lowest empty spin-down state. |
| `dft_gap_source` | string | - | File the gap was read from: EIGENVAL, or vasprun.xml when there is no EIGENVAL. |
| `dft_occupation_rule` | string | - | The rule that decided which states are occupied. |
| `dft_gap_half_occupation` | Float64 | eV | The gap with 'occupied' meaning an occupation above 0.5. |
| `dft_gap_unrounded` | Float64 | eV | The gap with the threshold applied to the occupations as printed in EIGENVAL. |
| `dft_n_fractional_states` | Int64 | - | States whose rounded occupation is neither 0 nor 1. |
| `dft_gap_vasprun` | Float64 | eV | The gap as pymatgen reads it from vasprun.xml, when that file is present. |
| `dft_energy_vasprun` | Float64 | eV | final_energy of vasprun.xml (pymatgen), when that file is present. |
| `dft_fmax` | Float64 | eV/angstrom | Largest force on an atom in the final stage (OUTCAR). |
| `dft_abs_magnetization` | Float64 | Bohr magneton | Sum of the absolute moments of all atoms (OUTCAR). |
| `dft_mag_sum_abs_metal` | Float64 | Bohr magneton | Sum of the absolute moments of the metal atoms (OUTCAR). |
| `dft_mag_max_abs_nonmetal` | Float64 | Bohr magneton | Largest absolute moment on a non-metal atom (OUTCAR). |
| `dft_metal_moments` | string | Bohr magneton | Final moments of the metal atoms in POSCAR order (OUTCAR), two decimals. |
| `dft_moments_uniform` | boolean | - | The metal atoms of each element carry moments of one magnitude (within dft.acceptance.moment_uniform_tolerance). |
| `dft_moments_resemble_start` | boolean | - | The final moments keep the sign pattern of the start and no magnetic site lost its moment. |
| `dft_moments_note` | string | - | What differs when one of the two columns before is false. |
| `dft_wall_time` | Float64 | s | Elapsed time of the final stage (OUTCAR). |
| `dft_cores` | Int64 | - | Cores the final stage ran on (OUTCAR). |
| `dft_core_hours` | Float64 | core-hours | dft_wall_time times dft_cores, final stage only. |
| `dft_rule_set` | string | - | Name of the acceptance rule set that was applied. |
| `dft_accepted` | boolean | - | The run passes the rule set; empty when a value the decision needs is not in the files. |
| `dft_category` | string | - | accepted, undetermined, not_run, or the category of the exclusion. |
| `dft_categories` | string | - | Every exclusion category that applies, separated by ; . |
| `dft_reasons` | string | - | The reasons, separated by ; . |
| `dft_unchecked` | string | - | Checks that could not be made because a file is not there, separated by ; . |
| `dft_relax_scf_checked_by_static` | boolean | - | The last SCF cycle of the relaxation did not converge and was accepted through the static forces. |
| `dft_fragile` | boolean | - | A fragile case applies (dft_fragile_reasons); empty when none was found but a check could not be made. |
| `dft_fragile_reasons` | string | - | Fragile cases found, separated by ; . |
| `dft_fragile_unchecked` | string | - | Fragile cases that could not be checked, separated by ; . |
| `dft_relative_energy` | Float64 | eV | Energy above the lowest solution found for this record, per cell. Empty when the SCF did not converge or the settings differ. |
| `dft_lowest_found` | boolean | - | This run is the lowest solution found for the record (not a known ground state). |
| `dft_gives_label` | boolean | - | The label of the record takes its gap from this run. |

### Columns of `labels.csv`

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `id` | string | - | Record ID of the structure. |
| `dft_label_accepted` | boolean | - | The framework has an accepted gap under the rule set; empty when undetermined. |
| `dft_label_gap` | Float64 | eV | The accepted gap. Empty without an accepted label. |
| `dft_label_run` | string | - | The run the gap is taken from. |
| `dft_label_category` | string | - | accepted, undetermined, not_run, or the category of the exclusion. |
| `dft_label_reasons` | string | - | The reasons, separated by ; . |
| `dft_label_spin_solution` | string | - | reference (the reference run is the lowest found, or the only one), sibling (another start is lower by more than the margin), undetermined (the reference run has no converged energy). |
| `dft_label_energy_gain` | Float64 | eV | Energy of the label run minus that of the reference run, per cell. |
| `dft_label_fragile` | boolean | - | A fragile case applies to the run that gives the label or to the relaxation behind it. |
| `dft_label_fragile_reasons` | string | - | Fragile cases, separated by ; . |
| `dft_n_runs` | Int64 | - | Runs of the record in the table. |
| `dft_n_solutions` | Int64 | - | Runs with a converged SCF and a comparable energy. |
| `dft_lowest_found_run` | string | - | The run with the lowest such energy: the lowest solution found. |
| `dft_solution_gap_min` | Float64 | eV | Smallest gap among those solutions. |
| `dft_solution_gap_max` | Float64 | eV | Largest gap among those solutions. |
| `dft_runs_not_converged` | string | - | Runs whose final SCF cycle did not converge, separated by ; . |
| `dft_label_notes` | string | - | Notes on the comparison, separated by ; . |
| `dft_rule_set` | string | - | Name of the acceptance rule set that was applied. |

## Acceptance: rule set `mofal_labels_v1`

The rule set reproduces the rules by which the reference study accepted a gap as a label
(`scripts/08_parse_dft.py` of MOF_3D_Generator at `3cadf19`; the line numbers refer to it). A run is
accepted when none of the exclusions holds. Every exclusion that holds is written to `dft_reasons`
and `dft_categories`; `dft_category` is the first of them in the order of this table.

| Category | The run is excluded when | Threshold (`dft.acceptance`) | Lines |
|---|---|---|---|
| `collapse_or_shear` | the cell volume or a cell angle changed too much against the structure as assembled | `max_volume_change` 20 %, `max_angle_change` 10 degrees; `collapse_reference: poscar` compares with the first POSCAR instead | 140-148 |
| `timeout` | a stage is unfinished and a Slurm output file in the run folder says the job was cancelled at its time limit | | (not in the study's parser) |
| `backend_failure` | a stage is unfinished and its VASP log holds a fatal message (`ZBRENT: fatal`, `VERY BAD NEWS! internal error`, `Error EDDDAV: Call to ZHEGV failed`, `LAPACK: Routine ZPOTRF failed`) | | (not in the study's parser) |
| `electronic_nonconvergence` | the SCF cycle of the static run used all `NELM` steps; or the last SCF cycle of the relaxation did, unless the relaxation is ionically converged and the converged static run on its geometry has no force above the limit | `static_force_limit` 0.05 eV/angstrom | 123, 125-128 |
| `geometry_nonconvergence` | the relaxation did not reach ionic convergence, unless it was stopped by hand and its last largest force is within the limit | `stopped_max_force` 0.25 eV/angstrom | 106, 138 |
| `structure_check_failed` | the final structure fails the structural checks of the `qc` section (the checks of mofsift, which are not the code of the study) | the `qc` settings | 129 |
| `ligand_moment` | a non-metal atom carries a larger magnetic moment | `max_ligand_moment` 0.3 Bohr magneton | 131-135 |
| `interrupted` | a stage is unfinished and its OUTCAR has no timing summary or its OSZICAR ends inside an SCF cycle | | (not in the study's parser) |
| `incomplete` | a stage left no readable output, or the run has no static stage | | 109-111, 136 |
| `excluded_by_user` | the run folder holds a file `EXCLUDED` | | 90 |

`timeout`, `electronic_nonconvergence`, `geometry_nonconvergence`, `backend_failure` and `interrupted`
are the names the describe stage uses for the same kinds of failure
([describe.md](describe.md#failures-and-retries)).

**Nothing is assumed.** When the decision depends on a quantity that no file holds, the run is
`undetermined` and `dft_accepted` is empty, with the missing quantity named: a relaxation stopped by
hand without its `OUTCAR` (the last forces are unknown), a relaxation with neither `OUTCAR` nor
`RELAX_DONE` (ionic convergence is unknown). An exclusion that is known still excludes. Checks that
the study's parser skips when it cannot make them (the moments on non-metal atoms without
`OUTCAR`, the change of the cell without the assembled structure) do not block acceptance here
either, and are listed in `dft_unchecked`.

**Fragile cases** are flagged separately in `dft_fragile` and `dft_fragile_reasons`. The flag never
accepts and never rejects a run; it says that the number deserves a second look:

| Reason | Flagged when |
|---|---|
| fractional occupations | a state has a rounded occupation that is neither 0 nor 1 (partly filled bands at the smearing used) |
| gap close to zero | the gap is below `fragile_gap_margin` (0.1 eV; a choice of mofsift, not a value of the study) |
| gap depends on the occupation rule | `dft_gap_half_occupation` or `dft_gap_unrounded` differs from `dft_gap` by more than `fragile_gap_shift` (1 meV, the criterion of the study's occupation check, `scripts/30_gap_occupation_check.py`) |
| no ionic convergence | the relaxation was accepted although it did not converge (stopped by hand) |
| relaxation SCF accepted through the static forces | the exception of the electronic rule was used |
| spin state not uniform | metal atoms of one element carry moments that differ in magnitude by `moment_uniform_tolerance` (0.5 Bohr magneton) or more; needs `OUTCAR` |

When no reason is found but a check could not be made, `dft_fragile` is empty and
`dft_fragile_unchecked` names the check.

**The label of a framework** (`labels.csv`; lines 174-210 of the study's parser). Whether a framework
has a label is the decision of its reference run. When sibling runs exist, the solution of lowest
energy among the runs with a converged SCF gives the gap, provided its energy is more than
`solution_energy_margin` (1e-3 eV per cell) below that of the reference run; a moment above
`max_ligand_moment` on a non-metal atom in that solution removes the label. When the reference run
has no converged energy the solutions cannot be compared and there is no label
(`dft_label_spin_solution` = `undetermined`). Energies are compared only between runs whose INCAR
differs in nothing but the start and the parallelisation (`SYSTEM`, `MAGMOM`, `ISYM`, `ISTART`,
`ICHARG`, `NUPDOWN`, `LCHARG`, `KPAR`, `NCORE`, `NPAR`) and whose `KPOINTS` agree.

Every threshold above is a key of `dft.acceptance`:

```yaml
dft:
  acceptance:
    max_volume_change: 15.0
    fragile_gap_margin: 0.2
```

## Validation against the archived runs of the reference study

`benchmarks/mof45/dft_validation.py` reads the run folders the reference repository keeps under
`runs/` and compares what `mofsift.dft` reads and decides with the tables the study's own parser
made from the complete outputs (`data/dft/dft_results.csv`, `spin_solutions.csv`). The numbers
below are in `docs/data/dft_validation_mof45.json`, produced at commit `3cadf19` of the reference;
a test (marked `reference`) reproduces the file from a checkout.

```bash
python benchmarks/mof45/dft_validation.py --source /path/to/MOF_3D_Generator --out /tmp/dft_validation
```

**What the archive holds.** 70 stage folders with an output file: 62 `OSZICAR` (60 hold a finished
ionic step; the two that do not are the relaxations the study's parser also could not read), 23
`EIGENVAL` (static runs only; not collected for the broken-symmetry static runs), 41 `CONTCAR`, all
read. No `OUTCAR` and no `vasprun.xml`. The tables have 70 rows; 37 of them (the 27 frameworks of
the three iterations and 10 spin runs) have files in the repository.

**Parsed values, run by run.**

| Quantity | Compared | Agree | Tolerance |
|---|---|---|---|
| Final energy (E0) of the last stage | 29 | 29 | one unit of the eighth significant digit (the print of OSZICAR): 1e-5 eV below 1000 eV, 1e-4 eV above |
| Total magnetisation | 29 | 27 | 1e-4 Bohr magneton |
| Gap | 23 | 23 | 1e-4 eV |
| Highest occupied state | 18 | 18 | 0.5e-4 eV |
| Lowest empty state | 18 | 18 | 0.5e-4 eV |
| Direct or indirect gap | 18 | 17 | exact |
| SCF convergence of the static run | 29 | 29 | exact |
| Ionic steps of the relaxation | 25 | 25 | exact |
| SCF convergence of the last relaxation step | 25 | 25 | exact |
| Volume change against the assembled structure | 25 | 25 | 0.05 percentage points (the table has one decimal) |
| Largest angle change against the assembled structure | 25 | 25 | 0.05 degree |
| Structural check of the final structure | 19 | 19 | exact |

The three disagreements, each with its likely cause:

- **Total magnetisation of `cds__Cu-N409__short-Nring1` (run `afm`)**: 1.9999 from `OSZICAR`, 1.9997784
  in the table (from `OUTCAR`); the difference is 1.2e-4 Bohr magneton. Likely cause: the two files
  print the magnetisation at different points of the last electronic step. The
  [raw outputs](#validation-against-the-raw-outputs) confirm it: the `OUTCAR` says 1.9997784.
- **Total magnetisation of `cds__Cu-N409__long-Nring1` (run `fm`)**: 1.8047 against 1.6753085. The SCF
  cycle of this run did not converge (300 of 300 steps), so the magnetisation was still changing
  between the two prints. Both sources agree that the run is not converged.
- **Direct or indirect gap of `cds__Fe-N355__short-Nring1` (run `fm`)**: indirect from `EIGENVAL`,
  direct in the table. Verified cause: the lowest empty state is degenerate between two k-points
  within the four decimals of `vasprun.xml`; with the eigenvalues of `EIGENVAL` rounded to four
  decimals the answer of the table is found, with its six decimals the edge lies at another
  k-point. The gap itself agrees.

**Decisions, framework by framework** (27 frameworks; 18 with a label and 9 without in the study).

- From the files of the repository alone, 19 of 27 decisions agree and none disagrees; 8 are undetermined:
  five labels come from relaxations stopped by hand, whose last forces are only in `OUTCAR`, and
  one from a relaxation whose last SCF cycle was accepted through the static forces; two take their
  gap from a run without an `EIGENVAL` in the repository, and a label without a gap is not given. For
  the 10 labels that could be decided, the run that gives the gap and the gap agree in all 10.
- With what the files lack taken from the archived table (ionic convergence, largest forces, largest
  moment on a non-metal atom, and the gap of runs without `EIGENVAL`; 85 values), all 27 decisions agree, the run
  that gives the gap agrees for all 18 labels, and the gap for the 15 whose run has an `EIGENVAL`
  (the others are not compared). This tests the rules, not the reading of those quantities.
- The class of the exclusion agrees for 8 of the 9 frameworks without a label. The one that does
  not is `dia__Ni-N649__short-NH2`: the study classed it by hand as an SCF failure in the relaxation
  (its `EXCLUDED` note: NELM reached in 5 of 8 ionic steps, excluded for cost). In the files the last
  SCF cycle converged and the relaxation is unfinished, so the rule set gives `interrupted` from the
  files and `geometry_nonconvergence` with the table's values; mofsift reports the count (5 of 8)
  in the reasons and does not turn it into a rule. `nbo__Co-N317__short-F4`, which the study classed
  as an unstable relaxation, is `electronic_nonconvergence` here because its last SCF cycle used all
  NELM steps; the fatal error named in its note is in a log that the archive does not hold.
- The wall-time exclusion of the study (`cds__Fe-N355__short-NH2`) is `interrupted` from the files and
  `geometry_nonconvergence` with the table's values, both in the same class as the study's
  "relaxation unfinished". That the job ended at its time limit is recorded in the study's compute
  log, not in the run folder; `timeout` needs the scheduler's output file.
- Fragile cases among the 19 reference runs with a gap: 8 are flagged (5 relaxations without ionic
  convergence, 5 gaps below 0.1 eV, 5 gaps that depend on the occupation rule, 4 with fractional
  occupations). The gap of `bcu__Fe-N350__short-NH2` is 0.0647 eV by the rule of the study and
  0.0023 eV on the unrounded occupations; that of `bcu__Fe-N350__short-F4` is 0.0142 eV and 0.0059 eV
  with a threshold of 0.5.

**Inputs written again with the preset**, for all 117 archived stage folders that have an INCAR (the
three iterations and the pool completion), from the archived start structures:

| File | Compared | Identical |
|---|---|---|
| INCAR | 117 | 101 |
| KPOINTS | 117 | 116 |
| MAGMOM | 117 | 117 |
| POSCAR | 45 | 45 |

All differences are in the folders of iteration 0, which keep inputs of the study's earlier
protocol:

| Difference (archive against preset) | Stage folders |
|---|---|
| KPAR: 4 in the archive, 2 from the preset; LMAXMIX: absent in the archive, 4 from the preset | 7 |
| KPAR: 4 in the archive, 2 from the preset | 4 |
| EDIFFG: -0.03 in the archive, -0.05 from the preset; KPAR: 4 in the archive, 2 from the preset; LMAXMIX: absent in the archive, 4 from the preset; NELM: 200 in the archive, 120 from the preset | 4 |
| EDIFFG: -0.03 in the archive, -0.05 from the preset; KPAR: 4 in the archive, absent from the preset; LMAXMIX: absent in the archive, 4 from the preset; NELM: 200 in the archive, 120 from the preset | 1 |

The one `KPOINTS` difference is the first relaxation of `pcu__Zn-N16__short-H` (2 2 2 in the archive,
before the Gamma rule for relaxations existed). `SYSTEM` is not compared: mofsift writes the record
ID and the run label there. MAGMOM is compared by value: 117 of 117, including the alternating
(`__afm`) and broken-symmetry (`__afm2`, `static_bs`) starts. POSCAR: element order, element counts,
cell lengths and angles and fractional coordinates agree for all 45 relaxations. For 4 of the 5
that started from a CIF the lattice vectors are rotated as a whole in Cartesian space, because
mofsift reads a CIF with ASE and the study read it with pymatgen; the crystal is the same.

**What could not be checked from the repository** (the first three are checked with the
[raw outputs](#validation-against-the-raw-outputs)):

- The 18 frameworks of the pool completion (33 table rows): the repository holds their input files
  only. Their inputs are among the 117 compared above; nothing of their results is.
- Everything read from `OUTCAR` and `vasprun.xml`: ionic convergence, forces, moments per atom,
  wall time, and with them the rules on ligand moments and on non-uniform spin states.
- The gaps of the broken-symmetry static runs, and so the gap of the labels taken from them.
- `timeout` and `backend_failure`: the archive keeps no scheduler output and no VASP log.
- The data set is small and selected (27 frameworks, four metals with labels, one code, one
  protocol). Agreement here says that the readers and the rules reproduce this archive; it is not a
  statement about other systems or VASP versions.

## Validation against the raw outputs

The complete VASP outputs of the study are a Zenodo record (10.5281/zenodo.25618593, version 1.1, CC BY 4.0;
10.1 GB unpacked, and 4.7 GB of magnetic controls). `benchmarks/mof45/raw_outputs.py` reads them and writes
`docs/data/raw_outputs_mof45.json`. Unlike the section above, **nothing is supplied from a table**.

```bash
python benchmarks/mof45/raw_outputs.py --raw RAW --controls CONTROLS --source /path/to/MOF_3D_Generator
```

| File | In the record | Read |
|---|---|---|
| `OUTCAR` | 136 | 136 |
| `vasprun.xml` | 136 | 134 |
| `OSZICAR` | 134 | 132 |
| `EIGENVAL` | 82 | 82 |
| `CONTCAR` | 50 | 50 |

The files that were not read belong to two relaxations without one finished ionic step
(`pcu__Mn-N548__short-H`, `bcu__Fe-N350__short-H`); the message says so.

**Files of one run against each other** (103 stages): the energies of `OSZICAR` and `vasprun.xml` differ by 5e-5 eV
at most; the number of ionic steps and the convergence of the last SCF cycle agree in all. The gap of `EIGENVAL`
and that of `vasprun.xml` differ by 3e-5 eV in the median and by 0.15 eV at most, in a run whose SCF cycle did not
converge. The total moment and the sum over the sites differ by 0.05 Bohr magneton in the median, which is expected:
the spheres of the sites do not fill the cell.

**Against the tables of the study** (72 runs of 45 frameworks):

| Quantity | Compared | Agree |
|---|---|---|
| Final energy | 62 | 62 |
| Gap | 62 | 60 |
| Highest occupied, lowest empty state | 37, 37 | 37, 37 |
| Total magnetisation | 62 | 59 |
| Direct or indirect gap | 37 | 31 |
| SCF convergence, static and last relaxation step | 62, 43 | 62, 43 |
| Ionic steps, volume change, angle change | 43 each | 43 each |
| Structural check | 37 | 37 |

- The two gaps are broken-symmetry solutions of `cds__Fe-N355__short-H` and `cds__Fe-N355__long-H` whose SCF cycle did
  not converge; `EIGENVAL` and `vasprun.xml` then hold different states. No label comes from them.
- The three magnetisations are now explained, not supposed: the table holds the value of `OUTCAR`, and `OSZICAR`
  prints another one for the same step.
- The six direct or indirect gaps are edges degenerate between k-points within four decimals.

**Decisions: 45 of 45**, from the files alone. The 36 labels come from the same run and with the same gap; the class
of the exclusion agrees for 8 of 9, the ninth being the one that the study gave by hand (above).

**What this found.** Two labels, `cds__Co-N317__short-H` and `cds__Co-N317__long-F8`, were first *rejected*: their
relaxations hold `OUTCAR` and `vasprun.xml` and no `OSZICAR`, and mofsift asked for `OSZICAR`. The synthetic
files had not shown it, because they always came together. Since then the steps are taken from `vasprun.xml`
when there is no `OSZICAR`. The 45 of 45 is therefore the result after a correction made on these same data.

**Still not checked**: `timeout` and `backend_failure` (no scheduler output in the record); any other VASP version,
functional or protocol.

## Before you submit: a checklist

1. `mofsift dft prepare CONFIG --dry-run`, then without `--dry-run`. Read what was skipped and why.
2. Open one `mofsift_dft.json`: is the source structure the one you mean (`generated` or `relaxed`)?
   Are the stages and the magnetic configuration what you want?
3. Read one `INCAR`. Every tag is the study's or yours; nothing was tuned for your system. The
   preset is a PBE-D3(BJ) protocol without Hubbard U, with high-spin initial moments.
4. Elements outside the preset: you named a dataset and an initial moment. Check both.
5. Build each `POTCAR` from your licensed library and run `mofsift dft check-potcar` on it.
6. Set every `EDIT_` value in `run.slurm` (or `dft.job.variables`), and the memory and partition
   lines your cluster needs. The script has not been run on any cluster by the authors.
7. Estimate the cost before you submit. In the study the jobs of the three iterations (27 frameworks
   and their spin runs) used 24,604 core-hours (`data/dft/compute_log.csv` of the study), and 9 of
   the 27 frameworks ended without a label; failed runs count.
8. Submit by hand. Afterwards: `mofsift dft parse CONFIG`, read `dft_reasons`, `dft_unchecked` and
   `dft_fragile_reasons`, not only `dft_accepted`.
