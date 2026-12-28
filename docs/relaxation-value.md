# Is it worth relaxing first?

What a relaxation with a machine-learned potential adds on the 45 frameworks of the
[MOF45 benchmark](benchmarks.md), task by task, and whether a potential should be fine-tuned with the DFT
data of the reference study. It extends [relaxation-validation.md](relaxation-validation.md), which used
archived CHGNet structures of 44 frameworks: here all 45 were relaxed again with mofsift, and the geometry,
the pores and xTB were compared with those at the DFT geometry.

## Recommendation by task

| Task | Relax first? | Why, on these data |
|---|---|---|
| Repair the bonds of an assembled structure, start a DFT relaxation | **Yes** | Error of the carbon, oxygen and nitrogen bond lengths 0.063 to 0.006 angstrom, of the metal bonds 0.081 to 0.055; 36 of 36 structures closer to DFT |
| Cell volume, density | **Yes for Zn4O and the paddlewheels, no for the Co4 and Fe4 clusters** | Mean error 6.8 % to 3.5 % over 36 labels, with opposite signs by node: from 6.4 % to 1.8 % for 30 of them, from 9.1 % to 12.4 % for the 6 on the `bcu` net |
| Pore diameters | **Often, for Zn4O and the paddlewheels; no for the Co4 clusters** | LCD error 0.46 to 0.23 angstrom, for every node but Co4. PLD 0.48 to 0.32 in the mean, but not distinguishable from zero between nodes, and larger after than before for Co4 (0.53 to 0.88) |
| xTB gap, closed shell | **Yes** | MAE against the DFT gap 0.47 to 0.18 eV. Eight frameworks of one node |
| xTB gap, unpaired electrons | **It does not help** | No order before or after, nor at the DFT geometry itself; do not filter on it automatically |
| Find the frameworks that collapse in DFT | **No** | 0 of 5 found. CHGNet has a [minimum where DFT has none](#the-five-collapses) |
| Decide that a framework is stable | **Never** | No relaxation answers this |

CHGNet is a preparation of the geometry. It is not a filter for stability, and the pipeline does not use it as one.

## Protocol

Fixed before the results were looked at, except where a line says otherwise.

- **Start**: for every framework the same file, the structure as assembled. FIRE, 0.05 eV/angstrom, at most 1500
  steps, atoms and cell. CHGNet 0.3.0 (chgnet 0.4.2). `relax_pass` with the default limits of mofsift.
- **The DFT geometry is used for the evaluation only.** Its volume and its coordinates are known for the
  36 labels: 18 structures are in the reference repository and 18 in the raw outputs on Zenodo
  (10.5281/zenodo.25618593, CC BY 4.0). All agree with the volumes of the study's table within 0.01 %. A first
  version of this page had the 18 of the repository only; what changed is said where it matters.
- **The unit is the framework.** The 25 further magnetic solutions belong to 23 of the 45 frameworks and are not
  counted as observations.
- **A comparison that favours CHGNet**: 34 of the 36 accepted DFT relaxations started from an archived CHGNet
  structure, so their end is not independent of it. The two that started as assembled agree with the rest
  (volume error 6.1 to 1.0 % and -3.2 to -0.2 %), and two are not enough to settle it.
- Differences are paired by framework. Two 95 % bootstrap intervals are given. *Between frameworks* resamples the 36
  frameworks as if they were independent. *Between nodes* resamples the six nodes, each with all its frameworks: frameworks
  with the same node behave alike, so this is the interval to read for a framework that is not in the set. With six
  nodes it is itself approximate.

Result files: `docs/data/relaxation_value_mof45.json` and, for a second engine,
`relaxation_value_mof45_chgnet_d3.json`. The table with one row per framework
is written by the script and not committed: it holds numbers derived from folders whose licence the
reference repository does not state ([benchmarks.md](benchmarks.md)).

## Geometry

<!-- table:geometry -->
| Against the DFT geometry | Frameworks | As assembled | After CHGNet | Change (95 % between frameworks) | Closer after | 95 % between nodes |
|---|---|---|---|---|---|---|
| Volume error, % | 36 | 6.83 | 3.55 | -3.28 (-4.91 to -1.67) | 24 of 36 | -4.78 to -0.43 |
| Displacement of the atoms (RMS), angstrom | 36 | 0.437 | 0.280 | -0.157 (-0.186 to -0.129) | 36 of 36 | -0.210 to -0.127 |
| Metal bonds, angstrom | 36 | 0.081 | 0.055 | -0.026 (-0.040 to -0.015) | 31 of 36 | -0.051 to -0.010 |
| Bonds of C, N and O, angstrom | 36 | 0.063 | 0.006 | -0.057 (-0.069 to -0.046) | 36 of 36 | -0.064 to -0.052 |
| PLD, angstrom | 36 | 0.48 | 0.32 | -0.16 (-0.26 to -0.05) | 27 of 36 | **-0.31 to 0.04** |
| LCD, angstrom | 36 | 0.46 | 0.23 | -0.22 (-0.34 to -0.12) | 31 of 36 | -0.32 to -0.12 |

Displacements are taken between matching atoms and the nearest periodic image, after removing the common shift of
the whole cell, and measured in the DFT cell.

**The PLD does not improve in general.** Its interval between nodes includes zero. An earlier version of this page gave
only the interval between frameworks and concluded that the change was distinguishable from zero; that was too strong.

**The mean hides two groups.** This split was made after seeing the results, so it is a description and not a test:

<!-- table:nodes -->
| Node | Labels | Volume error as assembled, % | After CHGNet, % |
|---|---|---|---|
| Zn4O, `pcu` | 8 | 5.96 | 0.75 |
| Cu2 paddlewheel, `cds` | 7 | 6.61 | 1.56 |
| Fe2 paddlewheel, `cds` | 7 | 6.87 | 2.08 |
| Co2 paddlewheel, `cds` | 8 | 6.14 | 2.73 |
| Fe4 cluster, `bcu` | 2 | 4.67 | 7.00 |
| Co4 cluster, `bcu` | 4 | 11.32 | 15.12 |

For the cobalt clusters CHGNet expands a cell that DFT contracts.

All 45 relaxations converged and all 45 have `relax_pass` true. They took 4,100 s in total on two CPU cores that had
other work at times: 64 s in the median, 310 s at most. Against the archived CHGNet structures of the study (same
model, optimiser and limits, another implementation) the volume change differs by 0.003 percentage points in the
median and by 3.6 at most (`pcu__Mn-N548__short-H`): for a soft framework the end depends on the path.

## The five collapses

CHGNet kept all five open. The cell was variable, so it could have shrunk. To see what stopped it, the same
potential was also started from the last geometry of the DFT relaxation, and from the assembled structure with every
atom displaced (0.1 angstrom RMS) and the cell strained at random (up to 3 %).

<!-- table:collapses -->
| Framework | DFT | CHGNet from the assembled structure | from a disturbed start | from the DFT end | Energy there, against the open structure (meV/atom) |
|---|---|---|---|---|---|
| `pcu__Mn-N548__short-H` | -51.3 % | -6.8 % | -8.0 % | -50.9 % | -32.6 |
| `pcu__Mn-N548__short-Nring1` | -49.0 % | +1.4 % | -0.3 % | -48.7 % | -31.8 |
| `bcu__Fe-N350__short-H` | -25.3 % | +0.6 % | -0.8 % | -23.8 % | -13.7 |
| `cds__Mn-N288__short-F4` | -20.9 % | +1.5 % | +0.6 % | -20.6 % | -2.7 |
| `cds__Zn-N153__short-H` | -14.8 % | -0.3 % | -0.8 % | -14.7 % | -6.6 |

(volume change against the assembled structure)

**The potential has the collapsed structures, and puts all five lower in energy than the open ones.** It does not get
there: a relaxation goes downhill to the nearest minimum, and in CHGNet the open framework is one. A small
disturbance does not leave it. So "CHGNet passed it" means "there is a minimum near the start", and nothing about a
lower one elsewhere.

**That minimum is an error of the potential, for two of the five at least.** The DFT relaxations of
`cds__Mn-N288__short-F4` and `bcu__Fe-N350__short-H` started from a CHGNet structure and went downhill from there, with an
optimiser that is as local as the one used here. For the first the whole way is in the raw outputs
([below](#forces-and-pressure-against-dft)). An earlier version of this page blamed the search alone; that was wrong.

What this does **not** show:

- A rule that finds collapses. The collapsed geometry came from DFT; before DFT one does not have it. A search that
  compresses or shears the cell on purpose might find it, and would have to be tested on other frameworks than
  these five.
- That a lower minimum means collapse. For the five accepted frameworks used as controls (same net, closest size) the
  minimum near the DFT geometry is also lower than the one found from the assembled structure, by 0.1 to 9.6 meV/atom;
  the largest is a cobalt cluster, `bcu__Co-N35__short-F4`. The two ranges overlap.

As before, a change of metal coordination between the assembled and the relaxed structure flags 4 of the 5 failures and
2 of the 36 accepted frameworks. It was found on these same five and depends on the definition of a bond
([relaxation-validation.md](relaxation-validation.md)); no default uses it, and no threshold was tuned here.

Not in this table: the three frameworks whose DFT ended in an electronic failure and the one that ran out of time. Their
relaxations did not end, so whether they keep their shape is unknown; a false rejection could not be recognised.
CHGNet rejected none of them.

## Does dispersion explain it?

CHGNet learned from calculations without a dispersion correction, and the DFT of the study is PBE-D3(BJ). Adding the
D3(BJ) term to CHGNet needs no training: `benchmarks/mof45/chgnet_d3.py` sums the two calculators and is used as
`relax="chgnet_d3:make"`. Same start, same protocol, all 45 frameworks. This run was added after the results
above were known.

<!-- table:d3 -->
| Against the DFT geometry | Frameworks | As assembled | CHGNet | CHGNet + D3(BJ) |
|---|---|---|---|---|
| Volume error, % | 36 | 6.83 | 3.55 | 2.80 |
| Displacement of the atoms (RMS), angstrom | 36 | 0.437 | 0.280 | 0.269 |
| Metal bonds, angstrom | 36 | 0.081 | 0.055 | 0.051 |
| PLD, angstrom | 36 | 0.48 | 0.32 | 0.30 |
| LCD, angstrom | 36 | 0.46 | 0.23 | 0.21 |

**In part, for the volume; not for the collapses.** The volume error falls by a further 0.75 points (0.13 to 1.60) and is
smaller for 23 of 36 frameworks. Of the cobalt clusters one now contracts as in DFT (-9.5 %, DFT -10.3 %) and the
others remain too large; the mean error of the four goes from 15.1 to 9.8 %. All 45 relaxations converged, all have
`relax_pass` true, and **none of the five collapses was found**: the collapsed structures are again lower in energy
(5 to 63 meV/atom) and again not reached. xTB gaps are no better on this geometry (closed shell 0.19 eV). The dispersion
term costs nothing; the runs took 40 % more time because they took more steps.

It is an untrained baseline and a second engine for `describe.relax`, not a default of mofsift.

## xTB before and after

<!-- table:xtb -->
| Against the DFT gap | Labels | MAE as assembled, eV | MAE after CHGNet, eV | Spearman as assembled | Spearman after |
|---|---|---|---|---|---|
| Closed shell (Zn4O only) | 8 | 0.47 | 0.18 | 0.48 | 0.88 |
| Unpaired electrons, `high_spin` (default) | 28 | 0.59 | 0.64 | -0.11 | -0.08 |
| Unpaired electrons, `low_spin` | 28 | 0.35 | 0.37 | 0.70 | 0.68 |

No label is missing: every structure gave a number in all four calculations.

**The geometry is not what is missing.** At the DFT geometry itself the closed-shell gaps are off by 0.12 eV (Spearman
0.93), so CHGNet recovers most of what a better geometry can give. The open-shell gaps are off by 0.67 eV with `high_spin`
even there (Spearman -0.09). `low_spin` was not computed at the DFT geometry.

**The occupation decides more than the geometry.** With `spin: low_spin` the 28 open-shell frameworks look ordered.
They are ordered *by their metal*: copper above cobalt above iron. Among frameworks of the same node the rank
correlation is 0.13 as assembled and -0.11 after the relaxation, and the mean DFT gap of the *other* frameworks with
the same node does better than either number (MAE 0.16 eV). The error of `low_spin` is also larger than that of a
constant (0.27 eV). It would be a mistake to read the 0.70 as "low spin works": the metals of these frameworks are not in
that state in the DFT solutions, and the number does not choose between two copper frameworks.

mofsift therefore has no automatic gap filter for cells with unpaired electrons, in either setting, and a filter on
`xtb_gap_closed_shell` leaves those rows undecided ([electronic-descriptors.md](electronic-descriptors.md)).

## Has it saved DFT time?

**Not measured.** No framework was computed twice from both starts under the same conditions. Six frameworks of the
study had a first DFT attempt from the assembled structure that was abandoned and started again from CHGNet; four
of them then gave a label. That is what the study reports and is not a comparison: limits and settings changed as
well. "Relaxing first saves DFT steps" is a hypothesis with a plausible mechanism (bonds of 1.1 angstrom and forces up to
31 eV/angstrom are gone). Testing it needs the same frameworks relaxed with VASP from both starts.

## Forces and pressure against DFT

The raw outputs of the study hold every step of 42 relaxations with energy, forces and stress.
`benchmarks/mof45/potential_errors.py` evaluates CHGNet, alone and with D3(BJ), at the 301 distinct geometries among
them (`docs/data/potential_errors_mof45.json`). Averages are over relaxations, not over steps.

<!-- table:potential -->
| Over 42 relaxations | CHGNet | CHGNet + D3(BJ) |
|---|---|---|
| Error of a force component (MAE), eV/angstrom | 0.116 | 0.116 |
| Error of the pressure, mean, kB | +2.48 | +1.23 |
| Error of the pressure at the end of the DFT relaxation, kB | +2.55 | +1.28 |
| Error of energy differences within a relaxation (20 runs), meV/atom | 4.0 | 3.7 |

- **At the geometry where DFT stops, CHGNet wants to expand the cell**, in all 42 relaxations. The error of the volume goes
  with it (Spearman 0.56 over 35 labels) and is not decided by it alone: the iron paddlewheels come out slightly too
  small. D3 removes half of the pressure, and does nothing for the forces.
- **Near a minimum its forces are noise.** Where the mean DFT force component is below 0.05 eV/angstrom, an answer of zero
  everywhere would be wrong by 0.025 and CHGNet is wrong by 0.118. Where it is above 0.3, zero is wrong by 0.41 and
  CHGNet by 0.15, with a correlation of 0.92. It repairs a bad structure and cannot refine a good one, which is what the
  table by task says.
- **A collapse, step by step.** DFT started `cds__Mn-N288__short-F4` from CHGNet's own minimum. After the first trial step of the
  optimiser it lost energy at every geometry while the cell shrank by 22 %: 13.3 meV/atom in total. At the same geometries
  the energy of CHGNet stays *above* the start, by up to 1.4 meV/atom, until the cell has shrunk by 2.6 %, and ends 0.5
  below it (3.2 with D3). The minimum in which CHGNet stays is not one of the DFT surface. The 1.4 is an upper bound of
  the barrier: another way may be lower.

## Fine-tuning a potential with these data: a test, not a product

| | |
|---|---|
| Steps with geometry, energy, forces and stress in the raw outputs | 2,130; with a converged electronic step 2,084 |
| Relaxations; parent structures; families (net, metal, node) | 42; 41; 10 |
| Distinct geometries (atoms or cell moved by more than 0.05 angstrom) | 274 |
| Steps away from the end of their run (force, volume or energy) | 536, of which 389 in two families of `bcu` and one of `cds` |
| Runs along which the moment changed by more than 0.5 Bohr magneton per metal | 2, with 211 steps |
| Method | one for all: PBE-D3(BJ), 520 eV, spin-polarised, no U |

The counts are in `docs/data/raw_outputs_mof45.json`. What the repository alone holds (energies only) is in
`finetuning_inventory_mof45.json`. Earlier rounds of a relaxation were overwritten in most runs, so the way from the
assembled structure is missing for many frameworks, and with it four of the five collapses.

**Recommendation: do not put a fine-tuned potential into mofsift. A small test is now possible and has a question.**

- *For a test*: the errors above are systematic (one sign of the pressure in every run) and not covered by D3. That is
  the kind of error a fit can remove.
- *Against a product*: 274 geometries of 41 frameworks are ten families, and one collapse. Whatever is found holds for
  these nodes. Neighbouring steps are copies, so a random split would report an error that no new framework will show.
- *The rule, before any training*: leave one family out at a time, with all steps and magnetic solutions of a framework on
  one side; remove the D3 energy, forces and stress from the targets and add D3 back afterwards; leave out the two runs
  whose moment changed. The baseline is CHGNet with D3 and no training. Stop if it is not beaten in the volume error on
  the families left out, `bcu` included.
- *What would help more than training*: single points at compressed, sheared and stretched cells, which are new DFT
  calculations and exist for no framework.

Training itself waits for the owner's decision. Nothing in mofsift needs a trained or fine-tuned potential: the
introductory path works without any.

## MACE

Not compared. No MACE model file was available and mace-torch 0.3.17 cannot be imported with the PyTorch of the development
machine ([relax.md](relax.md#mace)). With both in place, one command adds it to the comparison, from the same start files:

```bash
python benchmarks/mof45/relaxation_value.py run --out DIR --engine mace=MODEL.model
python benchmarks/mof45/relaxation_value.py analyse --out DIR --engine mace --write docs/data
```

## Doing it again

```bash
git clone https://github.com/humbertogn-coder/MOF_3D_Generator
pip install -e ".[relax,zeo,xtb]"
python benchmarks/mof45/relaxation_value.py prepare --source MOF_3D_Generator --raw RAW --out DIR
python benchmarks/mof45/relaxation_value.py run --out DIR            # about three hours on two cores
python benchmarks/mof45/relaxation_value.py analyse --out DIR --write docs/data
python benchmarks/mof45/potential_errors.py --raw RAW --write docs/data   # needs chgnet and dftd3
```

`RAW` holds the unpacked archives `iter0`, `iter1`, `iter2`, `pool_completion` and `pool_completion_earlier_rounds` of the
Zenodo record: 600 MB to download, 10.1 GB unpacked. Without `--raw`, `prepare` uses the 18 structures of the repository.
