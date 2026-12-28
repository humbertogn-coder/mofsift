# Pre-relaxation

A structure assembled from building blocks is a geometric construction. The bond lengths where a
node meets a linker are off, and the cell is only roughly the right size. The pre-relaxation moves
the atoms and the cell to the nearest minimum of an interatomic potential: the pretrained CHGNet
model by default, a MACE model or a calculator of your own through the same interface
([backends](#backends-one-interface-three-sources-of-the-calculator)). It does two things for a
screening:

- **It finds frameworks that do not keep their shape.** A structure whose cell shrinks by a
  third, shears, or comes apart is marked (`relax_pass` is false) before any expensive
  calculation is spent on it.
- **It gives the descriptors a better geometry.** Pore geometry and xTB are then computed on the
  relaxed structure instead of the structure as built.

**A relaxation is a screen, not a result.** A structure that relaxes without losing its shape has
not been shown to be stable, with any backend. On the 45 frameworks of the reference study the
CHGNet pre-relaxation passed all five that then collapsed or sheared in DFT
([relaxation-validation.md](relaxation-validation.md)).

It is a sub-stage of [describe](describe.md), run before pore geometry and xTB, and it is **off
by default**: it takes minutes per structure, needs PyTorch with the default backend, and changes
the geometry every later number refers to. A run without it computes the same numbers as before this sub-stage
existed; the `relax_` columns are then empty and `descriptor_structure` says `generated` for
every row.

## What the potential does, and what does not come from it

A machine-learned interatomic potential (CHGNet, MACE) takes a structure and predicts its **energy**, the
**force** on every atom and, when the model gives it, the **stress** on the cell. It moves nothing. An
**optimiser** (FIRE) moves the atoms along the forces and, with `relax_cell: true`, the cell along
the stress, and asks the potential again, until the forces are small. The result is a geometry.

- **No band gap comes from it.** xTB computes its levels on the geometry, and a surrogate model
  predicts a gap from descriptors ([machine-learning.md](machine-learning.md)); each is trained and
  evaluated on its own. A better geometry can improve what they read; it does not make them right.
- **Fixed or variable cell.** With `relax_cell: false` only the atoms move: the volume cannot change, so a
  framework that would shrink is not seen. A variable cell needs the stress. A calculator without
  stress stops with that message, and names what it can do: the relaxation in the fixed cell. The column
  `relax_cell_mode` says which one was run.
- **Three separate questions**, three separate columns:

| Question | Column | Not answered by it |
|---|---|---|
| Did the optimiser finish? | `relax_converged` | whether the framework kept its shape |
| Did the framework keep its shape in this potential? | `relax_pass`, `relax_reasons`, `relax_n_bonds_broken`, `relax_n_bonds_formed` | whether it would in DFT |
| Is the framework stable? | none | no relaxation answers this |

`relax_warnings` puts what stands out of the first two into words. In `mofsift.screen`
([python.md](python.md)) a structure with a warning stays in the table and in the selection, and one that
was deformed is described as given; `exclude_deformed=True` leaves it out. In a config file the default is
the older one, `only_relax_passed: true` (no descriptors for `relax_pass` false), and nothing changes for
a config you already have. Whether relaxing is worth its cost, by task: [relaxation-value.md](relaxation-value.md).

## Install

```bash
pip install -e ".[relax]"        # chgnet, which brings PyTorch (several GB on Linux)
```

It is not part of `all`, because of its size. chgnet and PyTorch publish builds for Linux, macOS
and Windows; we have run the relaxation on Linux only (it is part of the continuous integration there). `mofsift doctor` lists `chgnet` with the
other tools. The `mace` and `calculator` backends need their own packages, which mofsift does not
declare (see [backends](#backends-one-interface-three-sources-of-the-calculator)).

## Turn it on

```yaml
describe:
  relax:
    enabled: true
```

Then run as usual (`mofsift run config.yaml`, or `mofsift describe config.yaml`). `mofsift doctor
config.yaml` shows `describe.relax  run` when chgnet is installed.

| `enabled` | Meaning |
|---|---|
| `false` (default) | Never relax |
| `true` | The relaxation is wanted. If the package of the backend is missing, the run goes on without it and warns; with `on_missing: error` it stops instead |
| `auto` | Relax when the package of the backend is installed, otherwise skip and record why |

All keys, with their defaults:

```yaml
describe:
  only_qc_passed: true        # relax only structures that passed qc
  only_relax_passed: true     # no pore geometry or xTB for structures with relax_pass false
  relax:
    enabled: true
    backend: chgnet           # chgnet | mace | calculator; the keys of each are given below
    model: chgnet             # the potential of the chgnet backend
    fmax: 0.05                # eV/angstrom: stop when the largest force is below this
    max_steps: 1500
    relax_cell: true          # false = atoms only, fixed cell
    max_atoms: 500            # larger structures are not relaxed
    max_volume_change: 20.0   # percent
    max_angle_change: 10.0    # degrees
    use_for_descriptors: true
    timeout_minutes: null     # per structure
    on_missing: skip
```

## What is computed

By default the pretrained CHGNet model (Deng et al., *Nature Machine Intelligence* 5, 1031, 2023),
on the CPU, with the FIRE optimiser of ASE. With `relax_cell: true` the cell is relaxed together
with the atoms. The run stops when the largest force is below `fmax`, or after `max_steps` steps;
with `relax_cell` the stress on the cell counts as a force in that test (see below). These are
the settings of the pre-relaxation step of the study mofsift comes from. Another backend replaces
the potential and nothing else.

The relaxed structure is written to `work/describe/relax/<id>.cif`, with the atoms in the same
order as in the structure as built. The structure as built is not changed.

| Column | Meaning |
|---|---|
| `relax_model` | The potential and its version, for example `CHGNet 0.3.0`; `MACE` and the name of the model file for the mace backend; the class of the calculator for a calculator of yours |
| `relax_backend` | The backend that supplied the calculator, as the stored record tells: `chgnet`, `mace` or `calculator`. Empty when the record does not tell |
| `relax_model_checksum` | SHA-256 of the model file, as recorded with the relaxation; empty when the backend has no model file |
| `relax_converged` | The optimiser reached `fmax` within `max_steps`, for the atoms and, with `relax_cell`, for the cell |
| `relax_n_steps` | Optimiser steps taken |
| `relax_fmax_initial`, `relax_fmax_final` | Largest force on an atom before and after, in eV/angstrom |
| `relax_energy_change` | Energy after minus energy before, in eV per atom (negative) |
| `relax_volume`, `relax_density` | Cell volume and density of the relaxed structure |
| `relax_volume_change` | Change of the cell volume, in percent |
| `relax_max_angle_change` | Largest change of a cell angle, in degrees |
| `relax_pass` | The screen: see below |
| `relax_reasons` | Why `relax_pass` is false |
| `relax_n_metal_coordination_changed` | Reported only, not part of `relax_pass`: [see below](#a-reported-quantity-metal-coordination) |
| `relax_n_bonds_broken`, `relax_n_bonds_formed` | Bonds that are gone and bonds that are new, per cell, with the bond definition of the structural checks. Reported only |
| `relax_cell_mode` | `variable` (atoms and cell) or `fixed` (atoms only) |
| `relax_warnings` | Not converged, deformed, or another bond network, in words. Empty is not a sign of stability |
| `descriptor_structure` | `relaxed` or `generated`: the structure pore geometry and xTB read for this row |

## `relax_pass`: did the framework keep its shape

`relax_pass` is true when all of these hold:

1. the cell volume changed by no more than `max_volume_change` (default 20 %);
2. no cell angle changed by more than `max_angle_change` (default 10 degrees);
3. the relaxed structure still passes the [structural checks of the qc stage](generate-and-qc.md),
   with the thresholds of the `qc` section: no overlapping atoms, a bonded network of an accepted
   [dimensionality](dimensionality.md) without detached fragments, sensible H and C coordination,
   and no new contact between atoms that are not bonded in the building blocks.

Otherwise it is false and `relax_reasons` says why, for example
`volume changed by -31.4 % (limit 20 %)` or `after relaxation: 2 finite component(s) next to the
periodic network (guest molecules or detached fragments)`.

The first two limits follow the rule the study mofsift comes from used to reject relaxations in
which the framework collapsed. Changing a limit does not relax anything again: `relax_pass` is
worked out from the two structure files each time the table is written. The limits are applied
to the exact change of the cell, not to the values of the table, which are rounded to 0.01: a
change of 20.004 % is beyond a limit of 20 %.

`relax_converged` is separate on purpose. A relaxation that ran out of steps says something about
the optimiser, not about the framework. When the cell is relaxed, the stress on the cell counts
as a force too, so `relax_fmax_final`, which is the largest force on an atom, can be below `fmax`
in a run that is not converged: the atoms have settled and the cell is still moving a little. A
filter that wants both reads:

```yaml
filter:
  - "relax_pass == True and relax_converged == True"
```

## A reported quantity: metal coordination

`relax_n_metal_coordination_changed` is the number of metal atoms whose count of bonded
neighbours differs between the structure as built and the relaxed structure. A bond is that of
the structural checks: two atoms closer than `qc.bond_factor` (1.2) times the sum of their
covalent radii. The column is empty for a structure without metal atoms.

**It is not a criterion and it is not validated.** It does not enter `relax_pass`, no default
filter uses it, and mofsift draws no conclusion from it. It is reported because of one
observation: on the reference set a change of metal coordination between the assembled and the
CHGNet structure was found in 4 of the 5 frameworks that failed structurally in DFT and in 2 of
35 accepted ones ([relaxation-validation.md](relaxation-validation.md)). That observation rests on
five failures, the four it found come from three node building blocks, both accepted frameworks
it would have removed have a gap below 0.5 eV, and the count depends on the bond factor: a Cu-O
contact that is 2.30 angstrom before and 2.45 after counts as lost with a factor of 1.2 (limit
2.376) and as kept with 1.3. If you filter on it, you are testing a hypothesis, and the rows it
removes should be looked at.

## Backends: one interface, three sources of the calculator

The relaxation is one procedure: read the structure, attach an
[ASE](https://wiki.fysik.dtu.dk/ase/) calculator, optimise with FIRE, write the relaxed structure,
report the columns above, apply `relax_pass`. A **backend** only supplies the calculator. Every
backend runs in the same worker process per structure, is stored, reused, retried and reported in
the same way, and gets the same checks.

| `backend` | The calculator | Needs | Keys |
|---|---|---|---|
| `chgnet` (default) | a pretrained CHGNet model of the installed chgnet package, on the CPU | `mofsift[relax]` | `model`, `model_version` |
| `mace` | a MACE model through `mace.calculators.MACECalculator` | mace-torch, installed by you | `model_path` (or `model_name` with `allow_model_download`), `device`, `precision` |
| `calculator` | whatever a function of yours returns | the module of that function | `calculator`, `calculator_kwargs`, optionally `model_path` |

A key that the chosen backend does not read is an error of the config, not a setting that is
silently ignored.

Before the first step the worker asks the calculator what it can do. Every structure is computed as a
periodic crystal.

| | chgnet 0.4.2 | mace | calculator |
|---|---|---|---|
| Energy, forces | yes | yes | asked (`implemented_properties`); without forces it stops |
| Stress, for a variable cell | yes | asked | asked; without it only the fixed cell is possible |
| Elements | up to plutonium (Z = 94) | those of the model file | those in the attribute `supported_elements`, when it has one |
| Run here with a real model | yes, on the CPU | **no** | yes, with the EMT and Lennard-Jones calculators of ASE |

An element the model does not know ends the row as `failed` with its name. An element being *accepted* is
not evidence that the model is good for it.

### chgnet

```yaml
describe:
  relax:
    enabled: true
    backend: chgnet
    # model_version: "0.3.0"     # null = the default model of the installed chgnet
```

Without `model_version` the installed chgnet loads its default model, as before this key existed,
and the settings of the stored results are the same as before: a work folder relaxed by an
earlier version is reused as it is. `model_version` names one of the pretrained models that ship
inside the chgnet package (0.4.2 ships `0.3.0`, `0.2.0` and `r2scan`); it is part of the settings,
so naming it is a new calculation. Nothing is downloaded: the models are files of the package.

### mace

```yaml
describe:
  relax:
    enabled: true
    backend: mace
    model_path: models/my-mace.model     # relative to the folder of the config file
    device: cpu                          # cpu | cuda | cuda:1 | mps
    precision: float64                   # float32 | float64
```

The model is a file you provide. Its SHA-256 is recorded with every relaxation and shown in
`relax_model_checksum`.

A named MACE-MP foundation model can be used instead of a file, and mace-torch then fetches it
into its cache, **only** when the config says so:

```yaml
    backend: mace
    model_name: small
    allow_model_download: true
```

Without `allow_model_download: true` a config with `model_name` is rejected, and the backend
itself refuses as well, whether or not a copy already lies in the cache: download the model
yourself and give the file with `model_path`.

**What was and was not run.** The adapter was written against mace-torch 0.3.17 (the calls
`MACECalculator(model_paths=..., device=..., default_dtype=...)` and
`foundations_models.download_mace_mp_checkpoint`) and is tested against a stand-in package with
that call surface. **No MACE model has been loaded or run by mofsift:** on the development
machine mace-torch 0.3.17 (with e3nn 0.4.4) could not be imported with the only PyTorch available
there (2.16.0: `torch.jit` has no `script`). For the same reason mofsift declares no `mace`
extra: which versions of mace-torch and PyTorch work together could not be established here.
Install mace-torch with a PyTorch it supports, and check one relaxation by hand before a run. The
missing test is one command, on a machine with mace-torch and a model file:

```bash
python -c "import mofsift as ms; print(ms.screen(ms.example_cifs('cifs'), workdir='work_mace', relax={'backend': 'mace', 'model_path': 'MODEL.model'}).summary())"
```

A mace-torch that is installed and cannot be imported gives a `failed` row with the category
`missing_dependency` and the error of the import.

### calculator

```yaml
describe:
  relax:
    enabled: true
    backend: calculator
    calculator: "ase.calculators.emt:EMT"        # package.module:function
    calculator_kwargs: {}                        # passed to the function
```

`calculator` names a function that returns an ASE calculator; a calculator class is such a
function. This is how another machine-learned potential, a classical force field or a
semi-empirical method is used:

```python
# my_potentials.py, importable by the Python that runs mofsift
def make(model_path, device="cpu"):
    from some_package import SomeCalculator

    return SomeCalculator(model=model_path, device=device)
```

```yaml
    calculator: "my_potentials:make"
    calculator_kwargs: {device: cpu}
    model_path: models/weights.pt        # passed to the function as model_path; its SHA-256 is recorded
```

Rules:

- **It is code you choose to run.** mofsift imports the module and calls the function with your
  arguments. It does not inspect, restrict or sandbox it. Do not name a function from a source
  you do not trust.
- The module is imported **in the worker process only**, once per structure, never in the process
  that reads the config. `mofsift doctor` and the plan only look whether its top-level package
  can be found. The worker runs in a temporary folder, so the module must be installed or on
  `PYTHONPATH`; the folder of the config file is not added to the path.
- The function must return an object with `get_potential_energy` and `get_forces`. With
  `relax_cell: true` the calculator must also give the stress; one that declares that it does not
  fails before the first step with the advice to set `relax_cell: false`.
- `calculator_kwargs` must be values that JSON can hold. The function name and the arguments are
  part of the settings: changing either is a new calculation.
- `relax_model` is the class of the calculator the function returned
  (`ase.calculators.emt.EMT`).
- A function that cannot be imported, raises, or returns something else gives a `failed` row with
  the reason and a failure category (`missing_dependency` for the import, `backend_failure`
  otherwise). Nothing falls back to another backend.

### What is recorded, and what is compared

Every relaxation stores, in the provenance of its record
([reproducibility.md](reproducibility.md)):

| | chgnet | mace | calculator |
|---|---|---|---|
| `backend` (package, version) | chgnet | mace-torch | the distribution that provides the module of the function; a module that belongs to none is named without a version |
| `relax_backend` | derived from the package | `mace` | `calculator` |
| `model` | name, version, checkpoint file, SHA-256 | file name, SHA-256 (and the name, for a named model) | file name and SHA-256 of `model_path`, when given |
| `device`, `precision` | `cpu`, `float32`; neither is a setting | as configured | not recorded: the function chooses them |
| `optimizer`, `capabilities` | FIRE with the version of ASE; energy, forces, stress | the same, as the calculator says | the same |
| `calculator` | | | `factory`, `kwargs`, the class returned and its package and version, SHA-256 of the file that defines the function |

`describe_relax_backend` shows the package and version, `relax_backend`, `relax_model` and
`relax_model_checksum` the rest, for every row.

What happens to a stored relaxation when something changed:

| What changed | Seen as | Decided by |
|---|---|---|
| `backend`, `model_version`, `model_name`, `calculator`, `calculator_kwargs`, `device`, `precision`, `fmax`, `max_steps`, `relax_cell` | other settings | always a new calculation |
| the model file: other content (another checksum) | a changed model | `describe.reuse.model_changed` (default `recompute`) |
| the model file: another name or folder, same content | nothing | reused |
| the version of chgnet, of mace-torch, or of the package of your function | a changed backend | `describe.reuse.backend_changed` (default `keep`) |
| the source file of your function, in a module without a version | nothing | not detected: the checksum is recorded, not compared. Use `--force` |

The model file is deliberately not part of the settings: a model is identified by its checksum,
which can be compared, and whether a result made with other weights is kept is a setting. A
model that is only named (`model_name`) is part of the settings, and the checksum of the file
that mace-torch fetched for it is recorded with the result.

### Limits of the interface

- One optimiser (FIRE) and one set of stopping rules for every backend.
- The calculator is built once per structure, in a new process: a model that takes long to load
  pays that for every structure.
- GPU use is a setting of the mace backend only, and was not tried. The chgnet backend runs on
  the CPU.
- The checks of `relax_pass` do not know the potential. A potential that is wrong for your
  chemistry gives a wrong structure that can pass them.

## Which structure the descriptors read

For every row, `descriptor_structure` names the structure that pore geometry and xTB read:

| The row | `descriptor_structure` | Pore geometry and xTB |
|---|---|---|
| relaxed, `relax_pass` true | `relaxed` | computed on the relaxed structure |
| relaxed, `relax_pass` false | `generated` | not computed (`did not pass the relaxation checks`); with `only_relax_passed: false`, computed on the structure as built |
| not relaxed: relaxation off, chgnet missing, too many atoms, or the relaxation failed | `generated` | computed on the structure as built |

So one table can hold rows described on relaxed structures and rows described on structures as
built. Their numbers are not comparable: filter on `descriptor_structure == "relaxed"` when that
matters.

With `use_for_descriptors: false` every row is described on the structure as built, and the
relaxation is a screen only: it fills the `relax_` columns and nothing else changes.

**An export carries the structure the descriptors refer to**: `structures/<id>.cif` in a bundle
is the relaxed structure for rows with `descriptor_structure` `relaxed`, and the structure as
built for the others.

## An example

The three zinc frameworks of the [tutorial](tutorial.md) (Zn4O node on the `pcu` net), relaxed
with the default settings. All three converged and have `relax_pass` true.

| `name` | `relax_n_steps` | `relax_volume_change` | `lcd` built / relaxed | `xtb_gap` built / relaxed |
|---|---|---|---|---|
| `pcu__N16__E14` | 209 | -4.79 % | 13.26 / 13.17 | 2.86 / 3.37 |
| `pcu__N16__E34` | 298 | -7.56 % | 19.50 / 18.64 | 2.19 / 2.92 |
| `pcu__N16__bdc_nh2` | 117 | +1.38 % | 11.33 / 11.46 | 2.70 / 2.63 |

In this example the two frameworks built with PORMAKE's own edge blocks start further from the
minimum than the one whose linker was built from SMILES: their largest initial force is 4.1
against 2.0 eV/angstrom, and they move more. Your numbers can differ in the last digits (see
"Reproducibility" below).

The copper frameworks of the tutorial behave the same way: the three that passed qc keep their
shape (volume changes of -6.7 %, -9.5 % and 0.0 %). The largest one, `nbo__N409__E34` with 324
atoms, used all 1500 steps: its atoms had settled (largest force 0.02 eV/angstrom) but its cell
had not, so its `relax_converged` is false while its `relax_pass` is true.

## Cost

Measured on two CPU cores with CHGNet 0.3.0, cell and atoms relaxed:

| Atoms | Seconds per step | Memory |
|---|---|---|
| 53 | 0.2 | not measured |
| 204 | 0.8 | 2.2 GB |
| 324 | 1.4 | 3.1 GB |

A relaxation takes a few hundred steps when it converges easily and `max_steps` when it does not.
Plan for one to a few minutes for a framework of fifty to a hundred atoms and tens of minutes
for one of several hundred. PyTorch uses the cores it is given: set `OMP_NUM_THREADS` to the
number of cores of the job.

## Stored results, blocks and clusters

The relaxation uses the same machinery as the other slow sub-stages
([describe.md](describe.md#results-are-stored-per-structure)): one process per structure, the
result stored in `work/describe/relax/<id>.json` next to the relaxed structure, failures stored
with their reason, `--force` to compute again, `--block` for job arrays.

```bash
mofsift describe config.yaml --only relax                  # relax, and nothing else
mofsift describe config.yaml --only relax --block 3/20     # one block of twenty
mofsift describe config.yaml --block 3/20                  # one block: relax, then describe it
mofsift describe config.yaml                               # afterwards: writes the table
```

A row whose relaxation is still to come is never described on the wrong structure: until its
relaxation has run, pore geometry and xTB skip it with the reason
`the relaxation of this structure has not run yet`.

A stored relaxation is reused while its settings (the backend and its keys, `fmax`, `max_steps`,
`relax_cell`), the structure as built and the relaxed file are unchanged. Its record names the
model with the checksum of its file; a relaxation made with a model that is no longer the one
installed or configured is computed again (`describe.reuse.model_changed`,
[reproducibility.md](reproducibility.md), and the table above).

## What it does not tell you

- **It is a screen, not a proof of stability**, with every backend. A converged optimisation
  says that a minimum of the potential was reached, not that the framework is thermodynamically
  stable or can be made. A framework that passes can still collapse in DFT or in the laboratory
  (five of five did on the reference set, [relaxation-validation.md](relaxation-validation.md)),
  and one that fails can be an error of the potential.
- **CHGNet** was trained on the relaxation trajectories of the Materials Project, which is made
  mostly of inorganic crystals. Frameworks with large pores and organic linkers are at the edge
  of what it has seen.
- **The training data of CHGNet has no dispersion correction**, so the weak attraction between
  linkers is not described.
- **Another backend is another method.** Nothing on this page, and no measurement in this
  documentation, says how a MACE model or a calculator of yours behaves on frameworks. Numbers
  from different backends, or from different models, do not belong in one comparison;
  `relax_backend` and `relax_model` are there to keep them apart.
- **It finds the nearest minimum**, which was the open framework for all five that collapsed in DFT although
  CHGNet has a lower, collapsed one ([relaxation-value.md](relaxation-value.md#the-five-collapses)). There is no search over conformations, no temperature and no
  solvent or guest.
- **The relaxed structure has no symmetry imposed.** A cubic cell can come out slightly
  non-cubic.
- **Numbers after relaxation differ from numbers before.** In the example above the pore
  diameters shift by 0.1 to 0.9 angstrom and the xTB gaps by 0.1 to 0.7 eV. Do not mix the two
  in one comparison.
- **Reproducibility.** The same structure on the same machine and versions gives the same file,
  bit for bit. Another machine, another number of threads or another version of PyTorch can take
  a slightly different path and end a little elsewhere; values then agree closely but not
  exactly. Relax once and reuse the `work/` folder, as for the generated structures.
- **CPU only** for the chgnet backend in this version.

See also [limitations.md](limitations.md).
