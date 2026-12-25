# Electronic descriptors from xTB

What the `xtb_*` columns are, how they are defined, how far each can be trusted, and the
measurements behind those statements. The short version is in [describe.md](describe.md#xtb-tblite);
the limits that apply to every electronic number are in [limitations.md](limitations.md).

Four rules hold for every column on this page:

- **xTB orbital energies are not experimental observables.** They are levels of a semi-empirical
  model, at the Gamma point of the cell as given.
- **The separation between doubly and singly occupied levels is not a band gap.**
- **A small gap is not electrical conductivity.**
- **`high_spin` and `low_spin` are not magnetic configurations.** They fix the number of unpaired
  electrons of one spin-restricted calculation. Comparing them is not a comparison of ferro- and
  antiferromagnetic arrangements.

## The calculation

One periodic single point with tblite (GFN1-xTB by default), Gamma point only, Fermi smearing at
`electronic_temperature` (500 K by default), with a fixed number of unpaired electrons U. The
result is one set of levels with energies e_i and occupations n_i between 0 and 2.

The GFN Hamiltonians used here have **no spin polarisation**. U enters only through the
occupations: with N electrons, (N + U)/2 of them are distributed with one Fermi level and
(N - U)/2 with another, over the same levels. Measured on O2 (tblite 0.8.0): with U = 0 and U = 2
the level energies agree to 2e-14 hartree and the occupations are identical; the two total energies
differ by 0.004390 hartree, which is the electronic entropy of the smearing, 4 ln(2) kT, and
nothing else.

## Which column for which question

| Question | Column | Condition |
|---|---|---|
| Which closed-shell frameworks have the smaller HOMO-LUMO gap? | `xtb_gap_closed_shell` | none: the column is empty for every row where the question has no answer |
| Is a row's `xtb_gap` a HOMO-LUMO gap at all? | `xtb_reliability`, `xtb_reliability_reason` | `ok` means yes |
| I want the smallest gaps, including cells whose frontier levels are thermally populated | `xtb_gap` | `xtb_unpaired_electrons == 0 and xtb_occupation_sensitivity == 0`; rows with `xtb_fractional_occupation_flag` depend on the electronic temperature |
| A number that can be compared between open-shell rows | `xtb_frontier_separation` | same `xtb_spin_assumption`, `xtb_reliability` not `unreliable`; it is not a band gap |
| Where do the singly occupied levels lie? | `xtb_filled_to_singly_separation`, `xtb_singly_to_empty_separation` | filled only when every partially occupied level holds one electron |
| How was the number of unpaired electrons chosen? | `xtb_spin_assumption`, `xtb_unpaired_electrons` | |
| Reproducing a table or a bundle written by an earlier version, or the reference study | `xtb_gap`, `xtb_homo`, `xtb_lumo` | they are unchanged, bit for bit |
| Is this framework a conductor? | none | no column of mofsift answers this |

## The legacy columns: `xtb_gap`, `xtb_homo`, `xtb_lumo`

These keep the definition of every earlier version and of the reference study
(`mofal.xtb.gap`), so that existing work folders, bundles and published tables reproduce:

```
t        = 0.5 * max_i n_i
xtb_homo = max { e_i : n_i >  t }
xtb_lumo = min { e_i : n_i <= t }
xtb_gap  = xtb_lumo - xtb_homo          (each of the three rounded to 0.0001 eV on its own)
```

**When this is the ordinary HOMO-LUMO gap:** when no unpaired electrons are imposed and no level
is partially occupied. Then `xtb_reliability` is `ok` and `xtb_gap_closed_shell` holds the same
gap.

**When it is not:** with unpaired electrons the largest occupation is 2, so t is exactly 1, the
occupation of a singly occupied level. Those levels carry 1 plus or minus the tail of the
smearing, and that tail decides, level by level, whether a level counts as filled. Which
separation `xtb_gap` then reports differs from system to system (measured, 500 K unless noted;
D, S and E are the filled, singly occupied and empty levels):

| System | U | D to S | width of S | S to E | `xtb_gap` | which is |
|---|---|---|---|---|---|---|
| CH3 in a box | 1 | 4.3355 | | 6.4121 | 4.3355 | D to S (occupation exactly 1) |
| O2, isolated, U = 2 | 2 | 5.3078 | 0 | 16.9926 | 5.3078 | D to S |
| O2, isolated, U = 2, 3000 K | 2 | 5.3078 | 0 | 16.9926 | 16.9926 | S to E (occupation 1.0000258) |
| Cu2(HCOO)4 in a box | 2 | 0.9027 | 0.3911 | 2.6970 | 2.6970 | S to E |
| Cu4 framework (`cds`, 68 atoms) | 4 | 0.5200 | 0.5772 | 1.0487 | 0.2543 | two levels inside S |
| Cu12 framework (`nbo`, tutorial, 204 atoms) | 12 | 0.6371 | 0.5071 | 0.9956 | 0.0253 | two levels inside S |

All values in eV. The two regression vectors of the test suite show the mechanism with numbers
that can be checked by hand. Levels at -0.2, -0.19, -0.1 and 0.0 hartree (-5.4423, -5.1702, -2.7211,
0.0 eV):

| Occupations | `xtb_gap` | `xtb_frontier_separation` | D to S | S to E |
|---|---|---|---|---|
| A: 2, 1, 1, 0 | 0.2721 | 5.4423 | 0.2721 | 2.7211 |
| B: 2, 1.00001, 0.99999, 0 | 2.4490 | 5.4423 | 0.2721 | 2.7211 |

A change of 1e-5 in two occupations moves the legacy gap by 2.18 eV and none of the other
columns.

`xtb_gap` is rounded on its own, so it can differ from `xtb_lumo - xtb_homo` by 0.0001 eV (in
about a quarter of all rows). This is kept. Every new column is computed from level energies
already rounded to 0.0001 eV and is exactly the difference of its edges.

## Occupation classes

Every other column rests on a classification of the levels with one tolerance, tau = 0.05
electron (`mofsift.describe.xtb.OCCUPATION_TOLERANCE`):

| Class | Condition |
|---|---|
| filled (D) | n >= 2 - tau |
| singly occupied | 1 - tau <= n <= 1 + tau |
| empty (E) | n <= tau |
| fractional | none of the three |

S, the partially occupied levels, are the singly occupied and the fractional ones together.
Level energies are rounded to 0.0001 eV and occupations to 1e-6 before they are classified.

**Why 0.05.** With Fermi smearing, a level x kT away from the Fermi level of its spin channel
deviates from an integer occupation by 1/(1 + exp(x)). A tolerance of 0.05 accepts levels at
least 2.9 kT away, 0.13 eV at 500 K; two manifolds separated by 0.25 eV or more (0.32 eV for a
closed-shell gap, where both spins contribute) are therefore classified as integer at the
default temperature. The tolerance is five orders of magnitude above the numerical noise of the
occupations (1e-7, below) and below the occupations of levels that really share electrons in the
cases studied (0.06 and more). It is a convention: the table shows what depends on it.

| System (500 K) | `xtb_gap` | tau = 1e-4 | 1e-3 | 0.01 | 0.02 | **0.05** | 0.1 | 0.2 |
|---|---|---|---|---|---|---|---|---|
| Zn4O framework, closed shell | 2.8622 | 2.862 ok | 2.862 ok | 2.862 ok | 2.862 ok | **2.862 ok** | 2.862 ok | 2.862 ok |
| Mg3 framework, closed shell, small gap | 0.3478 | 1.483 lim 0/2 | 1.483 lim 0/2 | 1.483 lim 0/2 | 1.483 lim 0/2 | **0.348 ok** | 0.348 ok | 0.348 ok |
| Cu4 framework, `high_spin` | 0.2543 | 2.377 unr 3/5 | 2.234 unr 3/2 | 2.146 lim 4/0 | 2.146 lim 4/0 | **2.146 lim 4/0** | 2.146 lim 4/0 | 2.146 lim 4/0 |
| Cu12 framework, `high_spin` | 0.0253 | 2.227 unr 9/6 | 2.140 lim 12/0 | 2.140 lim 12/0 | 2.140 lim 12/0 | **2.140 lim 12/0** | 2.140 lim 12/0 | 2.140 lim 12/0 |
| Mn3 framework, `high_spin` | 0.3031 | 2.677 unr 5/13 | 2.370 unr 6/11 | 2.172 unr 8/8 | 2.172 unr 10/6 | **2.172 unr 11/5** | 2.172 unr 13/3 | 2.172 unr 15/1 |
| Fe3 framework, `high_spin` | 0.0555 | 2.509 unr 4/15 | 2.098 unr 6/11 | 2.098 unr 7/10 | 2.098 unr 7/10 | **2.098 unr 7/10** | 1.824 unr 7/9 | 1.824 unr 8/8 |
| Co3 framework, `high_spin` | 0.2518 | 2.567 unr 5/11 | 2.506 unr 6/9 | 2.358 unr 7/6 | 2.358 unr 7/6 | **2.290 unr 7/4** | 2.290 unr 7/4 | 2.225 unr 7/3 |
| Cu4 framework, `low_spin` | 0.2350 | 2.021 lim 0/4 | 2.021 lim 0/4 | 2.021 lim 0/4 | 2.021 lim 0/4 | **1.259 lim 0/3** | 0.321 lim 0/2 | 0.235 ok |

Each cell: `xtb_frontier_separation` in eV, `xtb_reliability` (ok, limited, unreliable) and the
numbers of singly occupied / fractional levels. Reading it: the Zn4O row and the copper
`high_spin` rows do not depend on the tolerance between 0.01 and 0.2. The Mg3 row, a closed
shell whose frontier levels hold 1.965 and 0.035 electrons at 500 K, is a closed shell from 0.05
on and counts as thermally populated below. The manganese row keeps its separation while its
count of fractional levels falls; the iron, cobalt and copper `low_spin` rows, all with
fractional occupations, do depend on the tolerance, and are marked accordingly.
The frontier separation never grows with the tolerance (a property test checks this).

## The new columns

All in eV unless noted. A column whose condition is not met is empty; it is never zero.

| Column | Definition | Empty when |
|---|---|---|
| `xtb_frontier_separation` | min e(E) - max e(D): from the highest filled to the lowest empty level. Every partially occupied level lies in between | there is no filled or no empty level, or the levels are not occupied in order of energy |
| `xtb_gap_closed_shell` | `xtb_lumo - xtb_homo`; equal to `xtb_frontier_separation` | U is not 0, or some level is partially occupied |
| `xtb_filled_to_singly_separation` | min e(S) - max e(D) | S is empty or holds a fractional level |
| `xtb_singly_to_empty_separation` | min e(E) - max e(S) | S is empty or holds a fractional level |
| `xtb_fractional_occupation_flag` (true/false) | some level is fractional | never (for a result of this version) |
| `xtb_occupation_sensitivity` | max(\|G(t - tau) - G(t)\|, \|G(t + tau) - G(t)\|), where G(t) is the legacy gap with threshold t: how far `xtb_gap` moves when its threshold moves by tau. Zero when no occupation lies within tau of t | the legacy gap does not exist at a shifted threshold |
| `xtb_spin_assumption` (text) | `high_spin` or `low_spin`; after `high_spin`, `; no rule for Cr+Zr` names the metals the rule does not know | never |
| `xtb_reliability` (text) | `ok`, `limited`, `unreliable` or `not_assessed`, see below | never |
| `xtb_reliability_reason` (text) | what the category rests on, separated by `;` | never |

Identities that hold exactly, and are tested: in a closed-shell row `xtb_gap_closed_shell ==
xtb_frontier_separation == round(xtb_lumo - xtb_homo, 4)`; with singly occupied levels only,
`xtb_frontier_separation` is the sum of the two separations and the width of S.

What the separations around the singly occupied levels are: differences of orbital energies of a
spin-restricted model without exchange splitting. In a real open-shell system the occupied and
the empty spin component of such a level are split by several eV. Neither separation is a band
gap, an optical gap or an excitation energy.

### `xtb_reliability`

It says how well the frontier of **this calculation** is defined. It says nothing about agreement
with DFT or experiment: an `ok` row is still a semi-empirical proxy.

| Value | Condition | What can be used |
|---|---|---|
| `ok` | U = 0 and every level filled or empty | `xtb_gap_closed_shell` (= `xtb_gap` within 0.0001 eV) |
| `limited` | U > 0, exactly U singly occupied levels, no fractional level; or U = 0 with fractional levels of which none is within tau of half filling | first case: the separations, between rows with the same spin assumption; `xtb_gap` is not a gap. Second case: `xtb_gap` separates the levels on either side of the Fermi level and moves with the electronic temperature |
| `unreliable` | fractional levels with U > 0; levels with one electron that contradict U; levels not occupied in order of energy | `xtb_frontier_separation` as a bracket only |
| `not_assessed` | stored by an earlier version without the level occupations, or the levels are not one spin-restricted set | the legacy columns, with the caveats above |

## The spin assumption

| `spin` | U | Meaning |
|---|---|---|
| `high_spin` (default) | 5, 4, 3, 2, 1 per Mn, Fe, Co, Ni, Cu atom (high-spin M(II)), **0 for every other element**, summed over the cell; lowered by one (raised to 1 from 0) when the parity of the electron count requires it | all centres counted in parallel; no oxidation state is determined |
| `low_spin` | 0, or 1 for an odd number of electrons | |

- The rule knows five metals. Other transition metals (groups 3 to 11) and f-block metals are
  counted with zero unpaired electrons and are **named** in `xtb_spin_assumption` and in
  `xtb_reliability_reason`. For Zr(IV) or Cr2 paddlewheels zero is right; for Cr(III), V(IV) or
  Gd(III) it is not. Main-group elements and Zn, Cd, Hg are not named: zero is expected.
- The cell is neutral; no charge is passed to tblite.
- **Neither setting is a magnetic state.** The model has no exchange stabilisation, and the
  `high_spin` constraint raised the energy in every case measured (table below). The energy
  difference between the two settings must not be read as a spin-state energy, and the two
  frontiers are not those of a ferro- and an antiferromagnetic arrangement.

| Structure | U (`high_spin`) | E(`high_spin`) - E(`low_spin`), hartree | `xtb_gap` high / low | `xtb_frontier_separation` high / low | `xtb_reliability` high / low |
|---|---|---|---|---|---|
| Cu2(HCOO)4 in a box | 2 | +0.0140 | 2.6970 / 0.3696 | 3.9908 / 0.3696 | limited / ok |
| Cu4 framework | 4 | +0.0218 | 0.2543 / 0.2350 | 2.1459 / 1.2592 | limited / limited |
| Cu12 framework (tutorial) | 12 | +0.0691 | 0.0253 / 0.2418 | 2.1398 / 0.3379 | limited / limited |
| Mn3 framework | 15 | +0.1568 | 0.3031 / 0.0372 | 2.1723 / 0.4053 | unreliable / unreliable |
| Fe3 framework | 12 | +0.1144 | 0.0555 / 0.2118 | 2.0978 / 0.4671 | unreliable / limited |
| Co3 framework | 9 | +0.0883 | 0.2518 / 0.0572 | 2.2904 / 0.6913 | unreliable / unreliable |

## Sensitivity study

Measured on 2026-12-24 with tblite 0.8.0, GFN1-xTB, periodic, 500 K unless stated. Frameworks:
as-assembled structures of the reference catalogue (`pcu__Zn-N16__short-H`,
`pcu__Mg-N406__short-H`, `cds__Cu-N409__short-F4`, `pcu__Mn-N548__short-H`,
`pcu__Fe-N334__short-H`, `pcu__Co-N491__short-H`; 51 to 68 atoms) and the copper framework of
the [tutorial](tutorial.md) (`nbo__N409__E14`, 204 atoms). Molecules: in a cubic box of 12 or
14 angstrom. Nickel frameworks of the catalogue (256 atoms and more) were not computed; nickel
is represented by the paddlewheel molecule.

**Numerical noise.** The same input twice gives identical levels and occupations. Moving every
atom of the Cu4 framework by at most 1e-6 angstrom changes the levels by up to 1.9e-4 eV and the
occupations by up to 1.3e-7; moving them by at most 1e-3 angstrom, by up to 0.051 eV and 9.5e-5.
The singly occupied levels differ from occupation 1 by 1.5e-6 to 2.7e-3 in the Cu4 framework,
by less than 5e-7 to 6.8e-4 in the Cu12 framework, and by 2e-10 to 5.8e-5 in the Cu4 framework
at 300 K.
The legacy threshold sits exactly on these values; the class limits (0.05, 0.95, 1.05, 1.95)
are far from them.

**Open-shell transition metals at the default settings.**

| Structure | U | `xtb_gap` | `xtb_frontier_separation` | singly / fractional levels | `xtb_reliability` |
|---|---|---|---|---|---|
| Zn4O framework | 0 | 2.8622 | 2.8622 | 0 / 0 | ok |
| Mg3 framework | 0 | 0.3478 | 0.3478 | 0 / 0 | ok |
| Cu4 framework | 4 | 0.2543 | 2.1459 | 4 / 0 | limited |
| Cu12 framework | 12 | 0.0253 | 2.1398 | 12 / 0 | limited |
| Mn3 framework | 15 | 0.3031 | 2.1723 | 11 / 5 | unreliable |
| Fe3 framework | 12 | 0.0555 | 2.0978 | 7 / 10 | unreliable |
| Co3 framework | 9 | 0.2518 | 2.2904 | 7 / 4 | unreliable |
| Zn2(HCOO)4 | 0 | 4.8403 | 4.8403 | 0 / 0 | ok |
| Cr2(HCOO)4 (no rule for Cr) | 0 | 0.4747 | 0.4747 | 0 / 0 | ok, Cr named |
| Mn2(HCOO)4 | 10 | 2.0315 | 5.9724 | 10 / 0 | limited |
| Fe2(HCOO)4 | 8 | 1.5417 | 5.4678 | 6 / 3 | unreliable |
| Co2(HCOO)4 | 6 | 1.5439 | 4.9602 | 6 / 0 | limited |
| Ni2(HCOO)4 | 4 | 0.5221 | 4.9132 | 2 / 4 | unreliable |
| Cu2(HCOO)4 | 2 | 2.6970 | 3.9908 | 2 / 0 | limited |

Copper(II), one hole per metal, gives a clean set of singly occupied levels. In the manganese,
iron and cobalt frameworks the levels that would be doubly occupied and those that would be
singly occupied lie within 0.3 eV of each other, the smearing spreads electrons over them, and no
assignment of whole electrons exists; the legacy gap of these rows (0.06 to 0.30 eV) is a spacing
inside that manifold. Only `xtb_frontier_separation` is defined for them, as a bracket.

**Nearly degenerate levels.** A rectangle of four H atoms with sides 1.2 and 1.2 + d angstrom
has two frontier levels that are degenerate at d = 0 and split as d grows:

| d (angstrom) | Occupations (U = 0) | `xtb_gap` (U = 0) | `xtb_reliability` (U = 0) | `xtb_gap` (U = 2) |
|---|---|---|---|---|
| 0 | 1, 1 | 0.0000 | unreliable | 6.3227 |
| 0.001 | 1.078, 0.922 | 0.0135 | limited | 6.3118 |
| 0.01 | 1.652, 0.348 | 0.1341 | limited | 6.2144 |
| 0.02 | 1.912, 0.088 | 0.2657 | limited | 6.1085 |
| 0.05 | 1.9989, 0.0011 | 0.6458 | ok | 5.8045 |
| 0.1 | 2, 0 | 1.2347 | ok | 5.3396 |
| 0.2 | 2, 0 | 2.2683 | ok | 4.5404 |

With U = 0 the legacy gap follows the splitting once the two levels are no longer exactly half
filled, and the row turns from `unreliable` to `limited` to `ok`. With U = 2 the two levels hold
one electron each, with occupation exactly 1, and the legacy gap is the doubly-to-singly occupied
separation (6.3 to 4.5 eV) throughout: the same structure reports 0.0 or 6.3 eV depending on the
spin setting, and neither is a band gap. `xtb_frontier_separation` is 12.52 eV whenever the two
levels are partially occupied (every U = 2 row, and U = 0 up to d = 0.02) and equals the gap in
the `ok` rows. O2 without imposed unpaired electrons (occupations 1, 1) and NO (one electron
shared by two levels, 0.5 and 0.5) are the molecular cases; both are `unreliable`.

**Electronic temperature.**

| Structure | 100 K | 300 K | 500 K | 1000 K | 1500 K | 3000 K |
|---|---|---|---|---|---|---|
| Zn4O framework, `xtb_gap` | | 2.8622 ok | 2.8622 ok | | 2.8623 ok | 2.8698 ok |
| Mg3 framework, `xtb_gap` | 0.3342 ok | 0.3354 ok | 0.3478 ok | 0.3978 limited | 0.4438 limited | |
| Cu4 framework, `xtb_gap` | | 0.2663 | 0.2543 | | 0.0677 | |
| Cu4 framework, `xtb_frontier_separation` | | 2.1437 limited | 2.1459 limited | | 2.2120 unreliable | |
| Fe3 framework, `xtb_gap` | | 0.2510 | 0.0555 | | 0.0634 | |
| Fe3 framework, `xtb_frontier_separation` | | 1.8276 unreliable | 2.0978 unreliable | | 2.4780 unreliable | |

A closed-shell gap of 2.9 eV does not notice the temperature below 1500 K. A closed-shell gap of
0.35 eV grows by 0.11 eV between 100 and 1500 K, and at 1000 K its frontier levels hold 1.81 and
0.18 electrons: the row becomes `limited`. At 500 K a closed-shell gap below about 0.32 eV has
frontier occupations outside the tolerance, so `xtb_gap_closed_shell` is empty for such rows by
construction; lower `electronic_temperature` to resolve them (0.19 eV at 300 K). The legacy gap of
the open-shell rows changes by a factor of about four with the temperature and means a different
pair of levels each time.

**Other checks.** A molecule in a 12 angstrom box and the isolated molecule agree: water 9.2610
and 9.2586 eV, benzene 4.7695 eV in both, CH3 4.3355 eV in both. GFN2-xTB behaves in the same way
(water in a box 14.1774 eV, `ok`; O2 with U = 2 has `xtb_gap` 5.0671 eV, the doubly-to-singly
occupied separation).

## Stored results

Each stored xTB result keeps, next to its values, the levels around the frontier (`stored_extra`:
energies in eV to 4 decimals and occupations to 6, from four levels below the first level that is
not full to four above the last that is not empty, at most 256 levels). The class columns can be
derived from them again without a calculation, also with another tolerance:

```python
import json

from mofsift.describe import xtb

record = json.load(open("work/describe/xtb/ms-76e2e784339a5138.json"))
values, levels = record["values"], record["stored_extra"]
print(xtb.recompute_from_stored(values, levels)["xtb_frontier_separation"])
strict = xtb.frontier_descriptors(
    levels["energies_ev"],
    levels["occupations"],
    unpaired=values["xtb_unpaired_electrons"],
    legacy_homo=values["xtb_homo"],
    legacy_lumo=values["xtb_lumo"],
    max_occupation=levels["max_occupation"],
    tolerance=0.01,
)
```

A result stored by an earlier version holds the three legacy values and the number of unpaired
electrons only. It is reused as it is: the legacy columns keep their values, `xtb_spin_assumption`
is filled from the stored settings, `xtb_reliability` is `not_assessed`, and the columns that need
the occupations stay empty. `mofsift describe CONFIG --only xtb --force` computes them.

## Limits

- **Gamma point only**, of the cell as given. For small cells this is a coarse sampling of the
  Brillouin zone, and the separations of a cell and of its supercell differ.
- **Spin-restricted, no spin polarisation.** No exchange splitting, no magnetic order, no
  difference between spin channels. Open-shell rows are levels of a model that cannot describe
  what makes them open-shell.
- **The number of unpaired electrons is assumed**, by a rule that knows five metals and one
  oxidation state.
- **Geometry.** The levels are those of the structure named in `descriptor_structure`, as built
  unless the [pre-relaxation](relax.md) is on. In the example of [relax.md](relax.md) the xTB gaps
  shift by 0.1 to 0.7 eV between the structure as built and the relaxed one. Atomic displacements
  of 1e-3 angstrom moved the levels by 0.05 eV here.
- **Tolerance and temperature.** The classes depend on a tolerance of 0.05 electron and on the
  electronic temperature of the calculation; rows for which this matters carry
  `xtb_fractional_occupation_flag`.
- **Not validated here.** This page establishes what the columns are and when they are defined.
  How well any of them follows a DFT gap is a separate question; for open-shell
  transition-metal frameworks it is unanswered ([limitations.md](limitations.md)).
