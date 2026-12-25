# The describe stage

Adds four groups of columns to the table. Each group has its own status columns, so you can
always tell whether a value is missing because it was skipped, because it failed, or because the
tool is not installed.

| Sub-stage | Needs | Status columns |
|---|---|---|
| `describe.composition` | nothing extra | `describe_composition_status`, `..._skip_reason` |
| `describe.relax` | chgnet; off unless the config turns it on | `describe_relax_status`, `..._skip_reason` |
| `describe.geometry` | pyzeo, or the Zeo++ `network` binary | `describe_geometry_status`, `..._skip_reason` |
| `describe.xtb` | tblite | `describe_xtb_status`, `..._skip_reason` |

Pore geometry and xTB are the descriptors mofsift exists for. They are optional only in the sense
that a run without them does not crash: their columns stay empty, the reason is in the table and
in `work/run.log`, and the command prints a warning. See [install.md](install.md).

The pre-relaxation is different: it is off by default, and when it is on it decides which
structure pore geometry and xTB read. It has its own page, [relax.md](relax.md).

```bash
mofsift describe config.yaml                    # everything that can run
mofsift describe config.yaml --only xtb         # compute only this; stored results of the others are kept
mofsift describe config.yaml --block 3/20       # one block of twenty, for a cluster job array
mofsift describe config.yaml --force            # compute again
```

## Which structures are described

- Composition: every row with a formula or a structure.
- Relaxation, geometry and xTB: by default only structures that **passed qc**
  (`describe.only_qc_passed: true`). The others are `skipped` with the reason `did not pass qc`.
  Set the key to `false` to run them anyway.
- Geometry and xTB, when the relaxation is on: not the structures with `relax_pass` false
  (`describe.only_relax_passed: true`). The column `descriptor_structure` says for every row
  whether the relaxed structure or the structure as built was read ([relax.md](relax.md)).
- xTB: structures with more than `describe.xtb.max_atoms` atoms (default 300) are skipped, never
  truncated.

## Results are stored per structure

Every relaxation, geometry and xTB result is written to `work/describe/<sub-stage>/<id>.json` as
soon as it exists, together with the settings that produced it. A later call reuses it when the settings and
the structure file are unchanged. Consequences:

- An interrupted run continues where it stopped.
- A failure is stored too, with its reason, and is not retried until `--force`.
- Changing a setting (probe radius, method, ...) recomputes that sub-stage only.
- The table can be assembled on a machine that does not have the tools: compute on a cluster,
  copy the `work/` folder to a laptop, run `mofsift describe` there. Copy the whole folder,
  structures included: a result is tied to the exact structure file it was computed from.

Each structure is computed in its own process. If Zeo++ or xTB ends that process (Zeo++ does this
on structures it cannot decompose; a large xTB run can run out of memory), the row is `failed`
with the reason and the run goes on.

## On a cluster

```bash
mofsift generate config.yaml && mofsift qc config.yaml        # fast; on the login node or locally
sbatch --array=1-20 examples/slurm/describe_array.slurm       # each task: one block; relax (if on), geometry, xTB
mofsift describe config.yaml                                  # afterwards: writes work/03_describe.csv
```

`--block i/n` computes every n-th structure starting at the i-th and writes only the per-structure
files, never the table, so tasks cannot overwrite each other. See
[`examples/slurm/describe_array.slurm`](../examples/slurm/describe_array.slurm).

## Columns

### Composition

| Column | Meaning |
|---|---|
| `primary_metal` | Most abundant metal (ties: alphabetical); empty without metals |
| `metals` | All metals present, `+` between them |
| `n_metal_atoms`, `metal_fraction` | Count, and fraction of all atoms |
| `n_transition_metal_atoms` | d-block atoms (Sc-Zn, Y-Cd, Hf-Hg) |
| `has_open_shell_3d_metal` | True when the primary metal is Ti-Cu. A flag on the composition, not a computed spin state |
| `c_fraction`, `h_fraction`, `n_fraction`, `o_fraction` | Fraction of all atoms |
| `heteroatom_fraction` | N, O, S, F, Cl, Br, I together |
| `mean_atomic_number`, `std_atomic_number` | Over all atoms |
| `mean_electronegativity`, `std_electronegativity` | Pauling, over all atoms; empty if an element has no Pauling value |

A metal is any element except H, He, B, C, N, O, F, Ne, Si, P, S, Cl, Ar, As, Se, Br, Kr, Te, I, Xe,
At and Rn.

### Pore geometry (Zeo++)

| Column | Meaning |
|---|---|
| `zeo_high_accuracy` | Zeo++ accuracy setting that produced this row: `OCC`, `DEF` or `off` |
| `lcd` | Largest cavity diameter: largest included sphere, in angstrom |
| `pld` | Pore limiting diameter: largest free sphere, in angstrom |
| `lcd_free_path` | Largest included sphere along the free-sphere path, in angstrom |
| `accessible_surface_m2_g`, `accessible_surface_m2_cm3` | Surface accessible to the probe |
| `accessible_volume_fraction`, `accessible_volume_cm3_g` | Volume accessible to the centre of the probe |

Settings: `probe_radius` (default 1.86 A, used for the channel and the probe), `high_accuracy`
(`OCC`, `DEF` or `false`: the setting of Zeo++'s `-ha` option), 2000 Monte Carlo samples per atom
for the surface and 50000 per cell for the volume. Zeo++ reads a P1 copy of the structure written
by ASE, so it sees the same atoms as the other stages. The numbers are reproducible: Zeo++ uses a
fixed random sequence.

`high_accuracy: DEF` is the most thorough setting and can take minutes for a few hundred atoms;
`OCC` is roughly ten times faster. With `OCC` Zeo++ ends on some structures. Such a structure is
tried again with the settings listed in `fallback` (default `[DEF, false]`, in that order), and
`zeo_high_accuracy` records which setting produced the numbers of each row, so rows computed
differently can be told apart or filtered (`zeo_high_accuracy == "OCC"`). If every setting fails
the row is `failed` and the reason names what was tried. `fallback: []` turns the retry off.

### xTB (tblite)

| Column | Meaning |
|---|---|
| `xtb_gap` | Legacy quantity: `xtb_lumo` minus `xtb_homo`, in eV. The HOMO-LUMO gap only in closed-shell rows |
| `xtb_homo`, `xtb_lumo` | Legacy quantities: highest level with an occupation above half the largest occupation, and lowest level without, in eV |
| `xtb_unpaired_electrons` | Number of unpaired electrons imposed on the calculation |
| `xtb_gap_closed_shell` | The HOMO-LUMO gap, in eV; empty unless the row has no unpaired electrons and no partially occupied level |
| `xtb_frontier_separation` | Lowest empty minus highest filled level, in eV; it brackets every partially occupied level |
| `xtb_filled_to_singly_separation`, `xtb_singly_to_empty_separation` | Position of the singly occupied levels between the filled and the empty ones, in eV; not band gaps |
| `xtb_fractional_occupation_flag` | Some level is neither filled, singly occupied nor empty |
| `xtb_occupation_sensitivity` | How far `xtb_gap` moves when its occupation threshold moves by 0.05 electron, in eV |
| `xtb_spin_assumption` | The rule that fixed `xtb_unpaired_electrons`, and the metals it has no entry for |
| `xtb_reliability`, `xtb_reliability_reason` | `ok`, `limited`, `unreliable` or `not_assessed`: how well the frontier of the calculation is defined, and why |

Definitions with formulas, the measurements behind them and a table "which column for which
question" are in [electronic-descriptors.md](electronic-descriptors.md).

What the calculation is: one periodic single point at the Gamma point of the cell as given
(tblite has no k-point sampling), `method` GFN1-xTB or GFN2-xTB, electronic temperature 500 K and
at most 500 SCF iterations by default, spin-restricted with a fixed number of unpaired electrons.

- `spin: high_spin` (default) sets that number by a rule of thumb: 5, 4, 3, 2, 1 per Mn, Fe, Co,
  Ni, Cu atom (the high-spin count of M(II)), zero for every other element, adjusted by one if
  the parity of the electron count requires it. `spin: low_spin` uses 0, or 1 for an odd count.
  Neither is a computed spin state or a magnetic configuration: the method has no spin
  polarisation, and the number only changes how one set of levels is occupied.
  `xtb_spin_assumption` names the transition and f-block metals the rule does not know.
- **In a closed-shell row** (`xtb_reliability` is `ok`), `xtb_gap` is the usual HOMO-LUMO gap and
  `xtb_gap_closed_shell` holds it too. Use `xtb_gap_closed_shell` to compare gaps: it is empty
  wherever the comparison would be wrong.
- **In a row with unpaired electrons**, `xtb_gap` is a spacing between two levels that occupation
  noise of 1e-5 picks, often inside the singly occupied levels. It is not a HOMO-LUMO gap and not
  a band gap, and a value near zero does not mean "almost a metal". `xtb_frontier_separation` is
  defined for such rows; the separation between doubly and singly occupied levels is not a band
  gap either. `mofsift describe` prints a note when the table holds such rows, and a bundle
  carries it in its notices.
- xTB orbital energies are not experimental observables, and a small gap is not conductivity.
- The structure is the one named in `descriptor_structure`: as generated, without relaxation,
  unless the [pre-relaxation](relax.md) is turned on.
- A result stored by an earlier version of mofsift keeps its three legacy values; its new
  columns are empty and `xtb_reliability` is `not_assessed` until it is computed again
  (`--only xtb --force`).

See also [limitations.md](limitations.md).
