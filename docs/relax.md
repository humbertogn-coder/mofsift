# Pre-relaxation (CHGNet)

A structure assembled from building blocks is a geometric construction. The bond lengths where a
node meets a linker are off, and the cell is only roughly the right size. The pre-relaxation moves
the atoms and the cell to the nearest minimum of a machine-learned interatomic potential. It does
two things for a screening:

- **It finds frameworks that do not keep their shape.** A structure whose cell shrinks by a
  third, shears, or comes apart is marked (`relax_pass` is false) before any expensive
  calculation is spent on it.
- **It gives the descriptors a better geometry.** Pore geometry and xTB are then computed on the
  relaxed structure instead of the structure as built.

It is a sub-stage of [describe](describe.md), run before pore geometry and xTB, and it is **off
by default**: it takes minutes per structure, needs PyTorch, and changes the geometry every
later number refers to. A run without it computes the same numbers as before this sub-stage
existed; the `relax_` columns are then empty and `descriptor_structure` says `generated` for
every row.

## Install

```bash
pip install -e ".[relax]"        # chgnet, which brings PyTorch (several GB on Linux)
```

It is not part of `all`, because of its size. chgnet and PyTorch publish builds for Linux, macOS
and Windows; we have run the relaxation on Linux only. `mofsift doctor` lists `chgnet` with the
other tools.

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
| `true` | The relaxation is wanted. If chgnet is missing, the run goes on without it and warns; with `on_missing: error` it stops instead |
| `auto` | Relax when chgnet is installed, otherwise skip and record why |

All keys, with their defaults:

```yaml
describe:
  only_qc_passed: true        # relax only structures that passed qc
  only_relax_passed: true     # no pore geometry or xTB for structures with relax_pass false
  relax:
    enabled: true
    model: chgnet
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

The pretrained CHGNet model (Deng et al., *Nature Machine Intelligence* 5, 1031, 2023), on the
CPU, with the FIRE optimiser of ASE. With `relax_cell: true` the cell is relaxed together with
the atoms. The run stops when the largest force is below `fmax`, or after `max_steps` steps; with
`relax_cell` the stress on the cell counts as a force in that test (see below). These are the settings of the pre-relaxation step of the study mofsift comes from.

The relaxed structure is written to `work/describe/relax/<id>.cif`, with the atoms in the same
order as in the structure as built. The structure as built is not changed.

| Column | Meaning |
|---|---|
| `relax_model` | The potential and its version, for example `CHGNet 0.3.0` |
| `relax_converged` | The optimiser reached `fmax` within `max_steps`, for the atoms and, with `relax_cell`, for the cell |
| `relax_n_steps` | Optimiser steps taken |
| `relax_fmax_initial`, `relax_fmax_final` | Largest force on an atom before and after, in eV/angstrom |
| `relax_energy_change` | Energy after minus energy before, in eV per atom (negative) |
| `relax_volume`, `relax_density` | Cell volume and density of the relaxed structure |
| `relax_volume_change` | Change of the cell volume, in percent |
| `relax_max_angle_change` | Largest change of a cell angle, in degrees |
| `relax_pass` | The screen: see below |
| `relax_reasons` | Why `relax_pass` is false |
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

A stored relaxation is reused while its settings (`model`, `fmax`, `max_steps`, `relax_cell`),
the structure as built and the relaxed file are unchanged. Its record names the CHGNet model
with the checksum of its checkpoint file; a relaxation made with a model that the installed
chgnet no longer holds is computed again (`describe.reuse.model_changed`,
[reproducibility.md](reproducibility.md)).

## What it does not tell you

- **It is a screen, not a proof of stability.** CHGNet was trained on the relaxation
  trajectories of the Materials Project, which is made mostly of inorganic crystals. Frameworks
  with large pores and organic linkers are at the edge of what it has seen. A framework that
  passes can still collapse in DFT or in the laboratory, and one that fails can be an error of
  the potential.
- **The training data has no dispersion correction**, so the weak attraction between linkers
  is not described.
- **It finds the nearest minimum.** There is no search over conformations, no temperature and no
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
- **CPU only** in this version.

See also [limitations.md](limitations.md).
