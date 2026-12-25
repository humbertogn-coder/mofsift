# Chemistry checks (optional)

The structural checks of [qc](generate-and-qc.md) ask whether atoms overlap and whether the
network is connected. The chemistry checks ask whether the structure makes chemical sense as a
coordination framework: can it be neutral, are the metals coordinated in a usual way, is every
carboxylate bonded to a metal, are there as many carboxylates as the linkers imply.

They are **off by default**, need nothing beyond the core installation (ASE, pymatgen, RDKit),
and are **heuristics on a bond graph**. They grade a structure; they do not prove anything about
it. Read [What these checks do not establish](#what-these-checks-do-not-establish) before using
a category as a filter.

## Turn them on

```yaml
qc:
  chemistry:
    enabled: true
```

Then run qc as usual (`mofsift qc config.yaml`, or `mofsift run config.yaml`). The table
`work/02_qc.csv` gets the `chem_` columns after the columns of the structural checks. With
`enabled: false` nothing is computed, no column is added, and the table is the one of a version
without this module.

Every key, with its default:

```yaml
qc:
  bond_factor: 1.20             # defines the bonds of the structural and of the chemistry checks
  chemistry:
    enabled: true               # default false
    oxidation_states: {}        # per metal element, e.g. {Cu: 2, Zn: 2}; used instead of any estimate
    formal_charges: {}          # per non-metal element, for atoms bonded to no other non-metal, e.g. {O: -1}
    max_csm: 10.0               # coordination geometry: largest accepted continuous symmetry measure
    short_bond_ratio: 0.8       # metal-ligand bonds below this fraction of the covalent radii are reported
    near_contact_factor: 1.4    # contacts between bond_factor and this are counted as near contacts
    affects_qc_pass: {}         # checks that count for qc_pass, e.g. {charge_balance: fail}
```

## The five categories

Every check answers with one category and one short reason (columns `chem_<check>` and
`chem_<check>_reason`).

| Category | Meaning |
|---|---|
| `pass` | The evidence was sufficient and nothing unusual was found |
| `warning` | The evidence was sufficient and something is unusual by a stated criterion, or a problem was found that rests on an estimate |
| `fail` | The structure contradicts something that is declared or certain: an oxidation state or a charge you gave, the building blocks named in the table, or elementary valence |
| `indeterminate` | The check applies, but the information to decide is missing |
| `not_applicable` | The check has no object in this structure (no metal, no carboxylate, no building-block information) |

Three rules hold for all checks:

- **Unusual is not wrong.** Every threshold gives `warning`. `fail` is kept for contradictions
  and is defined per check below.
- **An estimate never fails anything.** A finding that rests on an estimated oxidation state is
  at most a `warning`.
- **`indeterminate` and `not_applicable` never count against a structure**, whatever you
  configure.

`chem_overall` is the most severe category among the checks, in the order `fail`, `warning`,
`indeterminate`, `pass`, `not_applicable`; `chem_overall_reason` names the checks that have it.
So `pass` means that every check that applies passed, and `indeterminate` that no check found a
problem but at least one could not decide.

`qc_chemistry_status` says whether the checks ran for a row (`ok`, `skipped` when qc could not
read the structure, `failed` when the checks raised an error, with the reason in
`qc_chemistry_skip_reason`). A row is never dropped, and a value that was not computed is empty.

## What a bond is, and what follows from it

Two atoms are bonded when their distance is below `qc.bond_factor` (1.2) times the sum of their
covalent radii. The radii are those of ASE (`ase.data.covalent_radii`; Cordero et al., *Dalton
Trans.* 2008, 2832), and the neighbour list is built with the same call as in the structural
checks, so both see the same bonds. Nothing else decides what a bond is: no bond orders, no
electron counts.

- **Coordination number** = the number of *donor atoms* of a metal atom: its bonded non-metal
  atoms, without (1) a hydrogen that is bonded to a non-metal atom and (2) an atom other than
  oxygen that is bonded to a closer oxygen of the same metal. Rule 1 leaves out the hydrogens
  of a coordinated water, rule 2 the carbon of a chelating carboxylate or the nitrogen of a
  nitrate; both fall inside the cutoff of large cations (La-C 3.40 A, K-H 2.81 A). Metal-metal
  contacts never count.
- **A contact longer than the cutoff is not a bond.** For Cu-O the cutoff is 2.38 A, so the
  long axial bonds of a Jahn-Teller distorted Cu(II) centre may or may not count. Possible
  donor atoms between the cutoff and `near_contact_factor` times the sum of the radii are
  therefore counted (`chem_n_near_contacts`) and reported as a warning: the coordination number
  depends on them.
- **A contact shorter than the cutoff is a bond, wanted or not.** A structure that is not
  relaxed can hold a ring carbon 1.5 A from a carboxylate oxygen of the neighbouring node. The
  structural checks accept such a contact (it is above `qc.nonbonded_factor`), and here it is a
  bond: the carboxylate reads as over-bound, the atoms of the linker no longer have the
  neighbours the SMILES implies, and the ligand charge is not counted. That is what happened in
  19 of the 131 frameworks of the [plausibility run](#how-the-checks-behave-on-real-frameworks).
  These warnings describe the geometry as built, not the chemistry of the framework.
- The radii are single values per element (for Mn, Fe and Co the low-spin ones). A ratio of a
  distance to their sum is a coarse scale, not a bond order: a vanadyl V=O bond (about 1.6 A,
  0.73 of the radii) is reported as short.

## Oxidation states

`chem_metal_oxidation_states` holds the oxidation state the checks use for each metal element
and `chem_oxidation_state_source` where it comes from, in this order of precedence:

| Source | Meaning |
|---|---|
| `user` | The value of `qc.chemistry.oxidation_states`. Always used when given |
| `charge_counting` | The state that makes the cell neutral, given the formal charges of the recognised ligand groups. **An estimate**: it assumes a neutral framework and a complete, correctly protonated structure |
| `bond_valence` | The most probable state by pymatgen's bond-valence analysis of the geometry. **An estimate**, used only when the other two give nothing |

An oxidation state is a formalism, and the geometry of a hypothetical structure is not an
observation. Neither estimate is established chemistry, and neither says what the electronic
structure of a calculation would be.

**Charge counting.** Every metal-ligand bond is assigned to the ligand and each ligand is taken
in its closed-shell form. The groups whose charge follows from the number of neighbours of
their atoms are recognised: carboxylate, formate, carbonate, carbamate (-1 or -2), carboxylic
acid, ester, amide and carbonyl (0), alkoxide, oxide (-2), hydroxide (-1), water, ether and
hydroxyl (0), halide (-1), nitrate, nitrite, sulfate, sulfonate, phosphate, phosphonate,
cyanide, cyanate, thiocyanate, azide, a simple azolate ring (-1), pyridine-type and amine-type
nitrogen (0), ammonium (+1). Anything else makes the ligand charge unknown (`chem_ligand_charge`
is empty and the charge balance is `indeterminate`). Not decided, on purpose: an oxygen on an
sp2 carbon that is bound to a metal (phenoxide, enolate or carbonyl; catecholate and
semiquinone ligands are the classic ambiguous case), a terminal sulfur (thiolate or thione), a
two-coordinate nitrogen outside a six-membered ring or a simple azole ring (imine, azo,
deprotonated amide, the nitrogens of a porphyrin), and a carbon bonded to a metal.

`formal_charges` replaces the built-in charge of an atom that is bonded to no other non-metal
atom (O -2, S -2, Se -2, N -3, halogens and H -1). Use it when such an atom stands for
something else, for example `{O: -1}` when the bridging oxygens of a node are hydroxide groups
whose hydrogen is not in the file. The reason of the check then says that the charge was
user-specified.

**Bond valence.** `chem_bond_valence_sums` is pymatgen's bond-valence sum of each metal atom
(`calculate_bv_sum` with the element parameters of O'Keeffe and Brese, *J. Am. Chem. Soc.* 113,
3226, 1991, over all atoms within 4 A, as pymatgen's `BVAnalyzer` does). Its value is specific
to that formula: the ICSD mean for Zn(II) is 1.72, not 2. `chem_bond_valence_states` is the
most probable state given that sum, from the mean, spread and frequency of the sums of each
species in the ICSD as stored in pymatgen. It is the per-site step of `BVAnalyzer`; the
charge-neutrality search of `BVAnalyzer` is not used, because it needs a state for every atom
of the cell, the organic ones included. The probability is relative to the states pymatgen has
statistics for, so it is 1 for an element with one such state (Zn, Mg) and says little where
two states have similar sums (Cu(I) and Cu(II): 0.55 for the copper paddlewheels of the run
below).

## The checks

"Frequent" oxidation states are pymatgen's `Element.icsd_oxidation_states` (at least 10
instances in the ICSD and at least 1 % of the entries of the element), or
`Element.common_oxidation_states` where that list is empty; "known" ones are
`Element.oxidation_states`.

| Check | `pass` | `warning` | `fail` | `indeterminate` | `not_applicable` |
|---|---|---|---|---|---|
| `charge_balance` | Neutral with the states you gave, or neutral with frequent states found by charge counting | Neutral only with an infrequent state, with a non-integer mean state (mixed valence, or charges that do not balance), or with no combination; or not neutral with your states while a carboxylate is over-bound | Not neutral with an oxidation state from you for every metal element | The ligand charge is not known | No metal atom |
| `oxidation_states` | Every state in use is frequent, and the bond-valence sums are within two standard deviations of the ICSD mean of the species | A state is known but not frequent; an estimated state is outside the known range; a bond-valence sum is further than two standard deviations | A state from you is outside the range of states known for the element | An element has no state from any source | No metal atom |
| `coordination_number` | Every coordination number lies in the range for which pymatgen's Shannon table has a radius, for the element in its state (any state when that one has no entry) | A number outside that range | A metal atom without any donor atom | The element has no Shannon entry | No metal atom |
| `coordination_geometry` | The donor atoms of every metal are within `max_csm` of a reference polyhedron of pymatgen ChemEnv | An environment is further from every reference polyhedron | never | No reference for that number of donors (0, or more than 13), or ChemEnv could not evaluate it | No metal atom |
| `node_linker` | Every donor atom belongs to a recognised donor group | A donor that is unusual in a framework: carbon, hydride, a halogen of an organic group, an atom of an unrecognised group; or a contact as under `fail` but longer than the sum of the radii | A metal bonded, within the sum of the covalent radii, to an atom whose valence is full (C, N, P, Si or B with four bonded non-metal atoms): it has no electron pair to give | No metal atom has a donor atom | No metal atom |
| `functional_groups` | Every atom of the organic part other than O and H has the neighbours `linker_smiles` implies | The numbers of atoms per kind of environment differ | never | The SMILES cannot be read, has `[*]`, names several linkers, or the number of linkers per cell does not follow from the formula | No `linker_smiles` |
| `carboxylates` | Every carboxylate is bonded to a metal or protonated | A group is dangling or over-bound | never | never | No carboxylate group |
| `carboxylate_count` | As many carboxylates as the linker and the formula imply | never | Groups are missing, duplicated or extra | As for `functional_groups` | No `linker_smiles`; a linker with `[*]`; neither the linker nor the structure has such a group |
| `protonation` | Hydrogen atoms present and none of the cases to the right | A carboxylic acid group, a hydride, an ammonium nitrogen, a hydronium ion, a hydroxide that is not bonded to a metal | A hydrogen with more than one bonded non-metal atom; an atom that carries hydrogen and exceeds its valence (C or N more than four, O more than three bonded non-metal atoms) | No hydrogen in the structure, unless `expected_formula` has none either | never |
| `metal_ligand_distances` | Every metal-ligand bond is at least `short_bond_ratio` of the sum of the covalent radii and there is no near contact | A shorter bond; or near contacts | never (the hard limits are those of qc, `min_distance_heavy`) | No metal atom has a donor atom | No metal atom |
| `composition` | `qc_composition_ok` is true | never | `qc_composition_ok` is false | `expected_formula` without `qc_composition_ok` | No `expected_formula` |

Notes on single checks:

- **Carboxylate groups.** A carboxylate carbon has two oxygen neighbours and one carbon
  neighbour. A group is *bound* when an oxygen is bonded to a metal; *protonated* when an oxygen
  carries a hydrogen (a carboxylic acid; this is judged by `protonation`); *dangling* when it is
  neither; *over-bound* when an oxygen is bonded to more than two metal atoms, to a metal and a
  hydrogen at once, or to a second non-metal atom other than hydrogen (an ester, an anhydride,
  or a contact inside the bond cutoff), when both oxygens carry a hydrogen, or when the carbon
  has a fourth bonded non-metal atom. The numbers are in `chem_n_carboxylates` and the four
  columns `chem_n_carboxylates_bound`, `_protonated`, `_dangling`, `_overbound`.
- **Expected number of carboxylates.** `linker_smiles` holds the linker as a neutral molecule
  with its acid groups. The number of linkers per cell is the atom count of every element of
  the linker other than O and H in `expected_formula` (in the formula of the structure when
  that is missing) divided by its count in the linker; all elements must give the same whole
  number. This works for one linker without explicit connection points, and it treats all
  carbon as carbon of the linker: a capping formate or a solvent molecule makes the two checks
  that use it `indeterminate`, not wrong. `chem_n_carboxylates_expected` is empty when the
  number is not known.
- **Coordination geometry.** Only the continuous symmetry measure of ChemEnv is used, with its
  default settings, on the donor atoms defined above. `chem_coordination_geometries` names the
  closest reference polyhedron under ChemEnv's name and `chem_csm_max` the largest measure in
  the cell (0 = perfect, 100 = no resemblance).
- **Composition** repeats what the structural checks found (`qc_composition_ok`) so that the
  chemistry columns can be read on their own. Nothing is recomputed.

### Where the thresholds come from

| Threshold | Value | Origin |
|---|---|---|
| Bond | 1.2 x sum of covalent radii | `qc.bond_factor`, as in the structural checks; radii of ASE (Cordero et al. 2008) |
| `max_csm` | 10 | `SimplestChemenvStrategy.DEFAULT_CONTINUOUS_SYMMETRY_MEASURE_CUTOFF` of the installed pymatgen (a test compares the two) |
| `near_contact_factor` | 1.4 | `SimplestChemenvStrategy.DEFAULT_DISTANCE_CUTOFF` of pymatgen, which counts as neighbours the atoms up to 1.4 times the nearest-neighbour distance. Here the scale is the sum of the covalent radii instead. A convention to make the dependence on the bond factor visible, not a literature value for bond lengths |
| `short_bond_ratio` | 0.8 | The default of `qc.nonbonded_factor`. For scale: a C-C triple bond (1.20 A) is 0.79 of twice the covalent radius of carbon (0.76 A) |
| Coordination numbers | range per element and state | `Element.data["Shannon radii"]` of pymatgen (Shannon, *Acta Cryst.* A32, 751, 1976): the coordination numbers for which an ionic radius is tabulated |
| Bond-valence sums | two standard deviations | Mean and spread of the sums per species in `pymatgen.analysis.bond_valence.ICSD_BV_DATA`; two standard deviations is the usual 95 % convention |

`chem_method` records the version of the checks and of pymatgen, ASE and RDKit, because the
tables above change with them.

## Make chosen checks count for `qc_pass`

By default the chemistry checks never change `qc_pass`: a new, heuristic module must not
silently reject structures that passed before. To make checks count:

```yaml
qc:
  chemistry:
    enabled: true
    oxidation_states: {Zn: 2}
    affects_qc_pass:
      charge_balance: fail      # qc_pass is false when the check is fail
      carboxylates: warning     # qc_pass is false when it is warning or fail
```

A row that is rejected this way gets one more entry in `qc_reasons`, for example
`chemistry: charge_balance is fail (not neutral with the user-specified Zn +1: metals +1,
ligands -2, net -1)`. Only `fail` and `warning` can be chosen. A filter on a category works
without this key and leaves `qc_pass` alone:

```yaml
filter:
  - "qc_pass == True"
  - "chem_overall in ['pass', 'indeterminate']"
  - "chem_cn_min >= 4"
```

A filter on a `chem_` column needs `qc.chemistry.enabled: true`; without it the column does not
exist and the filter step stops with `the table has no column 'chem_overall'`.

## An example

The framework `pcu__Zn-N16__short-H` of the reference catalogue (MOF-5 as PORMAKE builds it:
`pcu`, node N16, edge E14; 53 atoms), with `oxidation_states: {Zn: 2}`:

| Column | Value |
|---|---|
| `chem_overall` | `pass` |
| `chem_charge_balance_reason` | neutral with the user-specified Zn +2: metals +8, ligands -8 |
| `chem_metal_oxidation_states`, `chem_oxidation_state_source` | `Zn:2`, `Zn:user` |
| `chem_bond_valence_sums`, `chem_bond_valence_states` | `Zn:1.78(1.78-1.78)`, `Zn:2(1.00)` |
| `chem_coordination_numbers`, `chem_coordination_geometries` | `Zn:4x4`, `Zn:Tetrahedron x4` |
| `chem_donor_groups` | `carboxylate O x12;oxo x4` |
| `chem_n_carboxylates`, `chem_n_carboxylates_expected` | 6, 6 (three terephthalates) |
| `chem_ml_ratio_min`, `chem_ml_ratio_max` | 1.022, 1.033 (Zn-O 1.92 and 1.94 A) |

The ligand charge is six carboxylates and one oxide: -6 - 2 = -8, against four Zn(II).

From Python, on any ASE structure:

```python
from ase.io import read

from mofsift.chemistry import ChemistryConfig, check_structure

result = check_structure(read("framework.cif"), ChemistryConfig(oxidation_states={"Zn": 2}))
print(result.overall.category, result.overall.reason)
for name, check in result.checks.items():
    print(name, check.category, check.reason)
```

## How the checks behave on real frameworks

The checks were run once over the 131 frameworks of the catalogue of the reference study
(MOF_3D_Generator, `data/catalogue/cifs`: sixteen carboxylate nodes of Mn, Fe, Co, Ni, Cu, Zn
and Mg on five nets with eight linkers; hypothetical structures as assembled, not relaxed),
with the declared oxidation state +2 of every metal, `linker_smiles` as the generate stage
derives it, and the catalogue's formula as `expected_formula`
(`scripts/check_chemistry_catalogue.py`). This is a check of plausibility, **not a validation
against experiment**: there is no experimental structure in the set.

| Check | pass | warning | fail | indeterminate |
|---|---|---|---|---|
| overall | 86 | 45 | 0 | 0 |
| `charge_balance` | 112 | 1 | 0 | 18 |
| `oxidation_states` | 128 | 3 | 0 | 0 |
| `coordination_number` | 111 | 20 | 0 | 0 |
| `coordination_geometry` | 130 | 1 | 0 | 0 |
| `node_linker` | 114 | 17 | 0 | 0 |
| `functional_groups` | 112 | 19 | 0 | 0 |
| `carboxylates` | 113 | 18 | 0 | 0 |
| `carboxylate_count` | 131 | 0 | 0 | 0 |
| `protonation` | 131 | 0 | 0 | 0 |
| `metal_ligand_distances` | 111 | 20 | 0 | 0 |
| `composition` | 131 | 0 | 0 | 0 |

- Every framework whose ligand charge could be counted (112) is neutral with the declared
  M(II), and without the declared states charge counting finds +2 for all 112.
- The 19 frameworks with a `functional_groups` warning hold a contact inside the bond cutoff
  between a node and a ring of the neighbouring linker (C-O 1.4 to 1.7 A, also F-O and F-F), as
  described [above](#what-a-bond-is-and-what-follows-from-it). They account for all 18
  indeterminate charge balances, the one `charge_balance` warning, the 18 `carboxylates` and
  the 17 `node_linker` warnings. The warnings are right about the geometry as built; whether a
  relaxation removes the contacts was not tested.
- The 20 `coordination_number` warnings are three-coordinate metals in four node families
  (N491, N382, N649, N256): the blocks as PORMAKE holds them. In 11 of them
  `metal_ligand_distances` reports a further oxygen just outside the bond cutoff (for example
  Co-O 2.52 A): one finding seen by two checks. Eight of the other nine near-contact warnings
  are the manganese paddlewheels (N288, Mn-O 2.79 A).
- The three `oxidation_states` warnings are the three-coordinate zinc atoms of N382, whose
  bond-valence sum is just beyond two standard deviations; the one `coordination_geometry`
  warning is a magnesium atom with a fluorine contact (measure 10.07).
- The bond-valence estimate agrees with the declared +2 for 123 frameworks and gives Fe(III)
  for 8 iron frameworks. It is a weak estimate for these metals.

## Cost

The 131 frameworks (48 to 432 atoms) took about 0.4 s each on one core, reading and structural
checks included. The first structure of a run adds about three seconds, the import of ChemEnv.
Each structure file is read a second time, which is the price of keeping the module out of the
structural checks. With `enabled: false` the checks are not even imported.

## What these checks do not establish

- **Not synthesisability, not stability.** A framework that passes every check is charge
  balanced on paper and coordinated in a usual way. Whether it can be made, or keeps its shape,
  is a different question.
- **Not the oxidation state.** `charge_counting` and `bond_valence` are estimates. A value from
  you is taken as given and only compared with tables. None of them says which state a DFT
  calculation would find, or which spin state.
- **Not charge balance in general.** The count assumes a neutral framework with every ion in
  the file. A framework that is charged by design, a structure whose hydrogen atoms were not
  modelled, and a ligand the table of groups does not hold cannot be judged; the first two can
  give a false `warning` or, with oxidation states from you, a false `fail`. Leave
  `charge_balance` out of `affects_qc_pass` for such sets, or use `formal_charges`.
- **Not bond orders.** Groups are recognised from the number of neighbours. Redox-active
  ligands (catecholates, semiquinones, dithiolenes) and mixed valence are reported as
  `indeterminate` or `warning`; they are exactly the frameworks of interest for conduction, so
  do not read those categories as "bad".
- **Not independent of the bond definition.** Every count depends on `qc.bond_factor` and on
  one covalent radius per element. Structures that are not relaxed show contacts that read as
  bonds; the relaxed structure of [describe.relax](relax.md) is not checked again by this
  module.
- **Not a validation of the tables.** "Frequent" and "tabulated" refer to the ICSD and to
  Shannon's table as stored in pymatgen. They describe inorganic crystals, not MOFs, and they
  change with the pymatgen version (`chem_method`).
- **Not complete.** One oxidation state per element and cell (no site-resolved mixed valence),
  one linker per row for the comparisons with `linker_smiles`, no per-node or per-linker
  charges, no check of the relaxed structure.
