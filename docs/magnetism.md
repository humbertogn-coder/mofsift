# Magnetic configurations and the solutions they lead to

Part of the optional [DFT interface](dft.md). A spin-polarised calculation starts from initial
magnetic moments and converges to *a* self-consistent solution, which need not be the one of lowest
energy and need not resemble the start. This page says which starts mofsift can write, how the
solutions that were found are compared, and how to word what they show.

## Wording

The code, its messages and this documentation keep to three rules.

1. A **configuration** is a start: a set of initial moments (`MAGMOM`). What a calculation converged
   to is a **solution**. "Ferromagnetic start" and "ferromagnetic solution" are different things:
   in the reference study the ferromagnetic start of several copper frameworks ended without any
   moment.
2. The solutions compared are **the ones that were found from the starts that were run**. The
   lowest of them is the *lowest solution found*. It is not known to be the magnetic ground state:
   a start that was not tried may lead lower, and so may another functional or a Hubbard U.
3. **`high_spin` and `low_spin` of the xTB sub-stage are not magnetic configurations.** They fix
   the number of unpaired electrons of a spin-restricted semi-empirical model
   ([electronic-descriptors.md](electronic-descriptors.md)). They are never compared with the
   solutions of this page, and an xTB gap is never compared between them as if they were ferro-
   and antiferromagnetic states.

## Initial moments

One moment per element, in Bohr magnetons, written as `MAGMOM` in the order of the POSCAR and
run-length encoded (`4*1 72*0`).

| Source | Values |
|---|---|
| preset `mofal_v2` (`src/mofal/vasp.py:23-24` of the study) | Mn 5, Fe 4, Co 3, Ni 2, Cu 1; Zn, Mg, Zr 0. High-spin values for M(II) ions |
| every non-metal | 0, as in the study |
| `dft.magnetism.initial_moments` | your values; they win over the preset |
| a metal that neither names | **no value is assumed**: the structure is not prepared, and the message names the element |

The *magnetic sites* of a structure are the atoms with a non-zero initial moment, counted from 1
in POSCAR order. A structure without magnetic sites (a zinc framework) gets the reference run only;
`ISPIN = 2` stays, as in the study.

```yaml
dft:
  magnetism:
    initial_moments: {V: 3.0, Fe: 5.0}
```

## Configurations

`dft.magnetism.configurations` lists the starts to prepare. The first one is the **reference run**:
it is relaxed, and whether the framework gets a label is decided on it. Every further configuration
is a **sibling run**.

| Name | Run label | Initial moments | In the study |
|---|---|---|---|
| `ferro` | `fm` | every site the moment of its element | the reference run of every framework |
| `alternating` | `afm` | the signs alternate over the magnetic sites in POSCAR order: +, -, +, - | the option `--afm` (`magmom_string(afm=True)`, `src/mofal/vasp.py:45-61`): the two `__afm` runs of iteration 0 |
| `pairs` | `afmbs` | `+m` and `-m` on the two metals of every isolated pair, `m = max(moment of the element, 2)`; the site with the lower index gets `+m`; `ISYM = 0` | the broken-symmetry start (`bs_magmom_string`, `src/mofal/vasp.py:64-105`): the two `__afm2` runs and every `static_bs` run (`__afmbs` in the tables) |
| `enumerate` | `fm`, `flip_2`, `flip_2_3`, ... | the ferromagnetic start, then starts with a subset of the magnetic sites reversed (below); `ISYM = 0` | not used |
| a label of `explicit` | that label | moments you give for the magnetic sites; `ISYM = 0` | the magnetic control runs that set metal moments only, for example `[1, -1, -1, 1]` |

An **isolated pair** is two magnetic sites that are each other's nearest magnetic neighbour, closer
than 4.5 angstrom, with the next magnetic site at least 1.5 times farther. `pairs` is defined only
when every magnetic site is in such a pair (paddlewheel nodes); for trinuclear and tetranuclear
nodes it is not, and the run is not prepared, with a note. Periodic images count as sites, which
the code of the study does not consider; for cells as large as its frameworks the result is the
same, and all 117 archived `MAGMOM` lines are reproduced ([dft.md](dft.md#validation-against-the-archived-runs-of-the-reference-study)).

Two starts with the same initial moments, or with moments that differ only by a reversal of every
spin, are prepared once, and the note says which label was kept.

**Runs of the study that no rule here expresses.** Its magnetic control runs
(`scripts/32_magnetic_controls.py`) were chosen framework by framework. Those that set metal moments
can be written as `explicit` configurations. Two kinds cannot: the starts that add 0.1 Bohr magneton
on the four oxygen atoms bound to each copper atom (`afm_ud_du_m1_O`), and the two-step runs that
first fix the total moment with `NUPDOWN` and then release it (`hs_nup24`, `hs_nup16`). mofsift has
no option for either.

```yaml
dft:
  magnetism:
    configurations: [ferro, pairs, ud_du]
    explicit:
      ud_du: [1, -1, -1, 1]      # one moment per magnetic site, in POSCAR order
    sibling_stages: static
```

### What a sibling run computes

- `sibling_stages: static` (default; what the study did): one static calculation at the relaxed
  geometry of the reference run. The job script copies `../fm/relax/CONTCAR` and refuses to start
  while that relaxation is not marked as done. All solutions are then compared at one geometry and
  with the same settings.
- `sibling_stages: all`: the sibling runs the same stages as the reference run, from the same start
  structure. The solutions are then relaxed separately, and a difference in energy contains a
  difference in geometry.

### Enumeration

With `enumerate`, the collinear sign patterns of the `n` magnetic sites are listed within a budget.

- A pattern is the set of sites whose sign is reversed.
- Two patterns that differ by a **global inversion** of all spins are one pattern (without
  spin-orbit coupling they have the same energy). The representative is the smaller set; with
  `n/2` sites reversed, the set that does not hold the first site. This leaves `2^(n-1)` patterns.
- With `remove_symmetry_equivalent: true`, patterns that a symmetry operation of the structure maps
  onto each other are one pattern as well. The operations are those spglib finds on the whole
  structure (through pymatgen) with `symmetry_tolerance` (0.01 angstrom by default); a site and its
  image are matched within the same tolerance. The first pattern in the order below is kept.
- **Order**: by the number of reversed sites, then by the reversed sites in lexicographic order.
  The first pattern is the ferromagnetic one. The order does not depend on anything but the
  number of sites and the symmetry.
- **Cap**: `max_configurations` (default 4, at most 64) is a hard limit, the ferromagnetic pattern
  included. When it cuts the list the command says so and names how many patterns exist:
  `the cap of 3 configuration(s) cut the list for 4 magnetic sites: 8 exist that differ by more than a global spin inversion; the 3 with the fewest flipped sites were kept`.

For four sites on the corners of a square the eight patterns reduce to four by symmetry:
ferromagnetic, one corner reversed, two neighbouring corners reversed, two opposite corners
reversed. A cap does not make the list representative: the patterns with few reversed sites come
first, and the antiferromagnetic arrangements of a framework with many metal sites lie beyond a
small cap. Use `pairs` or `explicit` for an arrangement you have a reason for.

```yaml
dft:
  magnetism:
    configurations: [ferro, enumerate]
    enumerate: {max_configurations: 6, remove_symmetry_equivalent: true, symmetry_tolerance: 0.01}
```

## Lower solutions found after the labels

The study repeated five frameworks from further starts, each on two clusters with the same input (its magnetic
controls; `data/dft/magnetic_controls.csv` and the Zenodo record). For three of them a solution lower than the one
behind the published label was found:

| Framework | Gap of the label, eV | Gap of the lower solution, eV | Energy below the label, eV per cell |
|---|---|---|---|
| `cds__Cu-N409__short-F4` | 0.339 | 0.886 | 0.223 |
| `cds__Cu-N409__long-Nring2` | 0.462 | 0.788 | 0.086 |
| `cds__Co-N317__long-Nring1` | 0.026 | 0.696 | 0.227; the geometry was relaxed in the other solution, and forces of 1.27 eV/angstrom are left |

Two consequences for anybody who computes such frameworks:

- **The same input can end in different solutions.** In 6 of 12 pairs of runs the two clusters gave the same solution, in
  the others not. One converged run is not a check of the magnetic state.
- **The state can weigh more than the linker.** With these three gaps in place of the labels, the standard deviation
  of the gap over the eight cobalt paddlewheels falls from 0.24 to 0.05 eV and over the seven copper ones from 0.23 to 0.08.
  A model fitted to the labels would learn part of this as an effect of the linker. This was seen after the fact and on
  frameworks chosen because their labels looked odd, so it is a reason to control more of them and not a result about
  linkers (`open_shell_if_the_lower_solutions_were_the_labels` in `docs/data/relaxation_value_mof45.json`).

The [benchmark](benchmarks.md) keeps the labels as published.

## Comparing the solutions

`mofsift dft parse` fills, for every run, the columns below, and `mofsift dft compare mofsift.yaml`
prints them framework by framework.

| Column | Meaning |
|---|---|
| `dft_relative_energy` | energy above the lowest solution found for the record, in eV per cell. Empty for a run whose SCF cycle did not converge or whose settings differ from the reference run |
| `dft_lowest_found` | this run is the lowest solution found |
| `dft_total_magnetization` | total magnetisation of the cell, in Bohr magnetons (`OSZICAR`) |
| `dft_abs_magnetization`, `dft_mag_sum_abs_metal` | sum of the absolute moments of all atoms, and of the metal atoms (`OUTCAR`) |
| `dft_gap` | the gap of this solution, in eV |
| `dft_metal_moments` | the final moments of the metal atoms, in POSCAR order (`OUTCAR`) |
| `dft_moments_resemble_start` | every magnetic site of the start still carries at least `moment_min` (0.15 Bohr magneton) and the signs agree with the start or with the start reversed as a whole (`OUTCAR`) |
| `dft_moments_uniform` | the metal atoms of each element carry moments whose magnitudes differ by less than `moment_uniform_tolerance` (0.5 Bohr magneton) |

The three columns that need the moments per atom are empty without an `OUTCAR`: the total
magnetisation alone cannot tell an antiferromagnetic solution from one without moments.

Energies are compared only between runs whose INCAR differs in nothing but the start and the
parallelisation and whose k-points agree ([dft.md](dft.md#acceptance-rule-set-mofal_labels_v1));
otherwise the relative energy is left empty and `dft_label_notes` says why. Which solution gives the
gap of the framework is a rule of the acceptance rule set: the lowest converged solution, when it
lies more than 1e-3 eV per cell below the reference run.

**How to read the table.** Two starts that end at the same energy, gap and moments found the same
solution. A start whose final moments do not resemble it (`dft_moments_resemble_start` false) did
not test the arrangement it was meant to test. A framework with one run has one solution found,
and nothing is known about others. A gap that changes by several tenths of an eV between solutions
that are close in energy is a property of the framework to report, not a number to choose from.

## What the spin runs of the reference study showed

These are results of the reference study, read from its archived tables
(`data/dft/dft_results.csv`, `pool_completion_results.csv`, the two spin-solution tables and
`results/checks/spin_state_moments.csv` of MOF_3D_Generator at `3cadf19`, CC BY 4.0). mofsift ran
none of these calculations.

- The study has 25 spin runs next to its 45 frameworks: 2 `__afm`, 2 `__afm2` and 21 `__afmbs`. In 22
  the SCF cycle converged, in 3 it did not. They are other starts of frameworks that are already
  counted; they are not independent observations.
- Of the 36 accepted labels, 14 belong to frameworks with no second start, 9 take their gap from the
  ferromagnetic start and 13 from a broken-symmetry start (11 `afmbs`, 2 `afm2`).
- For those 13 (seven copper and six cobalt paddlewheel frameworks) the broken-symmetry solution lies
  0.016 to 0.455 eV per cell below the solution reached from the ferromagnetic start, and its gap
  is larger by 0.07 to 0.74 eV (mean 0.54 eV). The start decided the label.
- One framework (`cds__Cu-N409__long-Nring1`) has no label because the SCF cycle of its ferromagnetic
  start did not converge, so the two solutions could not be compared.
- The study's own check of the moments per atom classes the 28 labels of open-shell frameworks as 11
  ferromagnetic, 7 without moments, 5 antiferromagnetic and 5 "mixed": the metal units of the cell
  are in unlike states. The study states that the gaps of those five are probably not those of a
  uniform state, and prepared further starts for them; no result of these control runs is archived.
- A start need not survive: the table lists ferromagnetic starts of copper frameworks that ended
  with a total moment near zero, and the study records that a high-spin solution of the cobalt
  paddlewheels was not obtained.

What this supports: within one protocol (PBE-D3(BJ) without U) and for these paddlewheel frameworks,
the gap of a framework depends on the start by more than the differences a screening tries to
resolve. It does not say which solution is the ground state of any of them.
