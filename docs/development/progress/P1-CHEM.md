# P1-CHEM: optional chemistry checks (brief 5.2)

Branch `feat/chem` (from `dev/platform` at `17a5e3b`), working tree `/home/claude/work/wt/chem`. 2026-12-24.

## Status

**IMPLEMENTED.** Code, tests and documentation exist; on the branch its own tests and the whole core tier pass
(TESTED is reserved for after integration). **Not VALIDATED**: the run over the reference catalogue (below) is a
plausibility check on hypothetical, unrelaxed structures. Nothing was compared with experimental structures or with
an independent assignment of oxidation states.

## What was built

A new package `src/mofsift/chemistry/` with eleven checks on the bond graph of the qc stage. Each returns `pass`,
`warning`, `fail`, `indeterminate` or `not_applicable` with a reason. Off by default (`qc.chemistry.enabled: false`);
no new dependency (ASE, pymatgen, RDKit are core); when off, the checks are not imported and no column is added.

| Check | Rule in one line |
|---|---|
| `charge_balance` | metal states + formal charges of recognised ligand groups = 0; `fail` only with user states for every metal and no over-bound carboxylate; estimate-based imbalance is `warning`; unrecognised group = `indeterminate` |
| `oxidation_states` | state in use frequent in the ICSD (pymatgen) and bond-valence sum within 2 sigma of the ICSD mean = `pass`; infrequent or outlier = `warning`; user state outside the known range = `fail`; no source = `indeterminate` |
| `coordination_number` | within the range of coordination numbers in pymatgen's Shannon table = `pass`; outside = `warning`; metal without donor = `fail`; no entry = `indeterminate` |
| `coordination_geometry` | smallest ChemEnv continuous symmetry measure <= `max_csm` (10) = `pass`; above = `warning`; no reference polyhedron = `indeterminate`; no `fail` |
| `node_linker` | every donor in a recognised donor group = `pass`; C, hydride, organic halogen, unrecognised = `warning`; bond within the covalent radii to a valence-saturated atom = `fail` |
| `functional_groups` | atom environments of the organic part equal n x the linker SMILES = `pass`; differ = `warning`; n not derivable = `indeterminate`; no SMILES = `not_applicable`; no `fail` |
| `carboxylates` | all groups bound or protonated = `pass`; dangling or over-bound = `warning`; none = `not_applicable` |
| `carboxylate_count` | found = linkers x acid groups = `pass`; missing or extra = `fail`; n not derivable = `indeterminate`; no SMILES = `not_applicable` |
| `protonation` | no acid, hydride, ammonium, hydronium, free hydroxide = `pass`; any = `warning`; valence exceeded on an X-H atom = `fail`; no H at all = `indeterminate` |
| `metal_ligand_distances` | all bonds >= 0.8 x covalent radii and no near contact (1.2 to 1.4 x) = `pass`; else `warning`; no `fail` |
| `composition` | repeats `qc_composition_ok`: true = `pass`, false = `fail`, absent = `not_applicable` |

`chem_overall` = most severe category in the order fail, warning, indeterminate, pass, not_applicable.

## Files

New: `src/mofsift/chemistry/` (`__init__`, `categories`, `config`, `columns`, `environment`, `groups`, `oxidation`,
`geometry`, `linkers`, `checks`, `stage`; 2,574 lines), `tests/test_chemistry.py` (37 tests),
`tests/test_chemistry_stage.py` (15 tests), `tests/chem_fixtures.py`, `scripts/check_chemistry_catalogue.py`,
`docs/chemistry.md`, `docs/migration.md` (section `## Chemistry checks`), this page.

Changed (shared files, all additive):

| File | Change |
|---|---|
| `src/mofsift/qc/stage.py` | one place at the end of `run`: when `cfg.qc.chemistry.enabled`, `add_columns(checked, cfg, workdir)` |
| `src/mofsift/config.py` | one import, one field `chemistry: ChemistryConfig` in `QCConfig` |
| `src/mofsift/columns.py` | one import and one block that copies the column entries of the package (group `qc.chemistry`) |
| `src/mofsift/docgen.py` | one line: title of the group `qc.chemistry` (needed, otherwise `docgen` raises) |
| `tests/test_columns.py` | one line: the group name in the hand-kept set |
| `src/mofsift/templates.py` | four comment lines under `qc:` |
| `CHANGELOG.md` | block `<!-- P1-CHEM -->` under `[Unreleased]` |
| `docs/README.md` | two rows: `chemistry.md`, `migration.md` (the index test requires every page) |
| `docs/limitations.md` | new section "Chemistry checks" |
| generated | `docs/config.md`, `docs/columns.md`, `schemas/config.schema.json`, `schemas/candidate.schema.json` |

Not touched: `qc/checks.py`, `runner.py`, `cli.py`, `plan.py`, `pyproject.toml`, `README.md`.

Columns (48): `chem_overall`, `chem_overall_reason`; `chem_<check>` and `chem_<check>_reason` for the eleven
checks; `chem_metal_oxidation_states`, `chem_oxidation_state_source`, `chem_bond_valence_sums`,
`chem_bond_valence_states`, `chem_ligand_charge`, `chem_net_charge`, `chem_coordination_numbers`, `chem_cn_min`,
`chem_cn_max`, `chem_coordination_geometries`, `chem_csm_max`, `chem_donor_groups`, `chem_n_carboxylates`,
`chem_n_carboxylates_bound`, `_protonated`, `_dangling`, `_overbound`, `_expected`, `chem_ml_ratio_min`,
`chem_ml_ratio_max`, `chem_n_near_contacts`, `chem_method`; `qc_chemistry_status`, `qc_chemistry_skip_reason`.

Config keys (`qc.chemistry`): `enabled`, `oxidation_states`, `formal_charges`, `max_csm`, `short_bond_ratio`,
`near_contact_factor`, `affects_qc_pass`.

## Tests executed (Linux, Python 3.12, `PYTHONUNBUFFERED` unset, this working tree)

| Command | Result |
|---|---|
| `pytest -q -m "not external and not relax"` | **557 passed**, 21 deselected, 34 s (baseline 499; +52 chemistry tests, +6 documentation tests for the two new pages) |
| `pytest -q -m "external and not relax"` | **16 passed, 2 failed**, 257 s: the two baseline failures (`test_mof5_descriptors`, `test_a_zeopp_crash_costs_one_row_not_the_run`), no new one |
| `ruff check .` and `ruff format --check .` | clean (128 files) |
| `pytest -m relax` | not run (chgnet is not installed here) |
| Python 3.11 and 3.13, pandas 2 | not run |

What the tests cover: every check in every category it can give, on hand-built structures with expectations worked
out from the fixtures (ligand charges, the ratio 2.0/1.88, coordination numbers, a bond-valence sum computed by
hand from the O'Keeffe-Brese parameters, agreement of the state probabilities with pymatgen's `BVAnalyzer`);
independence of the atom order; inert when disabled (identical table, and in a fresh process neither the checks
nor ChemEnv are imported); the columns of the structural checks unchanged when enabled; rows never dropped and a
status for every row (unreadable file, structure that disappeared, check that raises); `indeterminate` and
`not_applicable` never change `qc_pass` for any check at either level; user states override estimates; reasons in
`qc_reasons`; round trip through the table file; config validation.

## Scientific decisions

1. **Bonds** are those of qc (ASE `natural_cutoffs` x `qc.bond_factor`, Cordero radii), built with the same call.
   The coordination number counts donor atoms: bonded non-metal atoms without a hydrogen that is bonded to a
   non-metal, and without a non-oxygen atom bonded to a closer oxygen of the same metal. Reason: with a factor of
   1.2 the carbon of a chelating carboxylate is inside the cutoff (seen in the catalogue: Mg-C 2.46 A in N406).
2. **`fail` = contradiction with something declared or certain**; an estimate never gives `fail`. Consequence:
   charge balance can fail only with user-specified states, and not when a carboxylate is over-bound.
3. **Oxidation states**: user > charge counting > bond valence. Bond valence uses pymatgen's sums and its ICSD
   statistics (per-site step of `BVAnalyzer`), not rounding of the sum, because pymatgen's sum is not calibrated to
   the oxidation state (ICSD mean 1.72 for Zn(II), 0.94 for Cu(II)). The full `BVAnalyzer` is not used: it needs a
   state for every atom, the organic ones included.
4. **Ligand charges** come from a short table of groups recognisable without bond orders. Ambiguous groups
   (phenoxide or carbonyl on a metal, terminal sulfur, two-coordinate nitrogen outside simple rings, carbon on a
   metal) make the charge unknown instead of guessed.
5. **Thresholds** are tied to named values: `max_csm` 10 and `near_contact_factor` 1.4 are defaults of pymatgen
   ChemEnv (a test compares them with the installed library), `short_bond_ratio` 0.8 is the default of
   `qc.nonbonded_factor`, coordination numbers come from pymatgen's Shannon table, "frequent" states from
   `Element.icsd_oxidation_states`. The 1.4 is used on a different scale than in ChemEnv (sum of covalent radii
   instead of nearest-neighbour distance); the documentation says so.
6. **Contacts inside the bond cutoff** in unrelaxed structures are bonds for this module. They are reported as
   what they look like (over-bound carboxylate, unexpected neighbours), the ligand charge is then not counted,
   and a carboxylate carbon with a fourth contact still counts as a carboxylate.

## Run over the reference catalogue

`python scripts/check_chemistry_catalogue.py /home/claude/work/MOF_3D_Generator <out>`; reference at `3cadf19`,
read-only, nothing written into it. `data/catalogue/catalogue.csv` has 168 rows, **131 of them have a CIF** (those
that passed the study's qc); the brief's "168 frameworks" are 131 structures. All 131 pass the structural checks of
mofsift and all got `qc_chemistry_status` ok. Two runs of 131 structures took 109 s in total on one core.

With the declared states (+2 for Mn, Fe, Co, Ni, Cu, Zn, Mg), `linker_smiles` as the generate stage derives it for
the eight edges, and the catalogue formula as `expected_formula`:

| Check | pass | warning | fail | indeterminate | not_applicable |
|---|---|---|---|---|---|
| overall | 86 | 45 | 0 | 0 | 0 |
| charge_balance | 112 | 1 | 0 | 18 | 0 |
| oxidation_states | 128 | 3 | 0 | 0 | 0 |
| coordination_number | 111 | 20 | 0 | 0 | 0 |
| coordination_geometry | 130 | 1 | 0 | 0 | 0 |
| node_linker | 114 | 17 | 0 | 0 | 0 |
| functional_groups | 112 | 19 | 0 | 0 | 0 |
| carboxylates | 113 | 18 | 0 | 0 | 0 |
| carboxylate_count | 131 | 0 | 0 | 0 | 0 |
| protonation | 131 | 0 | 0 | 0 | 0 |
| metal_ligand_distances | 111 | 20 | 0 | 0 | 0 |
| composition | 131 | 0 | 0 | 0 | 0 |

Without the declared states the distribution is the same. The states then come from charge counting for 112
frameworks (all +2, as declared) and from bond valence for the other 19 (18 without a ligand charge and one with a
non-integer mean state): 17 x +2 and 2 x Fe +3. The bond-valence estimate alone gives +2 for 123 of 131 and Fe +3 for 8.

Inspected by hand:

- `pcu__Zn-N16__short-H` (MOF-5, 53 atoms): ligand charge -8 = six carboxylates and one oxide; Zn 4x4, tetrahedron,
  measure 0.13; donors `carboxylate O x12;oxo x4`; Zn-O 1.92 and 1.94 A (ratios 1.022, 1.033); 6 carboxylates found
  and 6 implied by three terephthalates; overall `pass`.
- `nbo__Cu-N409__short-H` (204 atoms): Cu 4x12, square plane (measure 0.32), Cu-Cu 2.66 A not counted, ligand
  charge -24 against twelve Cu(II), 24 carboxylates as implied; `pass`. Bond-valence estimate `Cu:2(0.55)`: no
  discrimination between Cu(I) and Cu(II).
- `pcu__Fe-N334__short-H`: carboxylate oxygen O19 is 1.511 A from a ring carbon of the linker (C34) and bonded to Fe:
  over-bound carboxylate, unexpected environment `C(C,C,H,O)`, charge `indeterminate`. A real contact of the
  as-built geometry, below the bond cutoff (1.70 A) and above qc's non-bonded limit (1.14 A).
- `pcu__Mn-N548__short-Nring1`: two carboxylate carbons with a fourth contact; counted as over-bound carboxylates.
- `pcu__Co-N491__short-H`: `Co:3x2,6x1`; the two three-coordinate Co have a further oxygen at 2.516 A (1.31 x the
  radii), reported as a near contact.
- `pcu__Zn-N382__short-H`: the only `charge_balance` warning: metals +6, ligands -5, with one over-bound
  carboxylate whose extra contact is on an oxygen that is not bonded to a metal (read as an ester).

Calibration, as seen on this set:

- **Before two corrections the module produced false `fail`s here**: 14 charge-balance failures and 4 "missing
  carboxylate" failures, all caused by contacts inside the bond cutoff. They led to decisions 2 and 6. After them
  no check fails on the catalogue. The same data were used to find and to confirm the corrections, so the zero is
  not an independent result.
- `metal_ligand_distances` warns for 20 of 131 (15 %), all for near contacts. Eleven coincide with a low
  coordination number and are informative; eight are the manganese paddlewheels (Mn-O 2.79 A, 1.36 x the radii),
  where the contact is probably not a bond. The informative Co-O contacts are at 1.31 x the radii and the Mn-O ones
  at 1.36, so only a factor of about 1.35 would separate them. Not changed: it would be tuned on this set.
- `oxidation_states` is weak as a test: the ICSD spreads are wide (1.15 for Fe(II)), so the 2-sigma criterion
  fired three times, at 2.0 sigma, for three-coordinate zinc. The bond-valence estimate contradicts the declared
  state for 8 of 27 iron frameworks and the check does not notice.
- `coordination_number` warns for all frameworks of four node blocks with three-coordinate metals. Whether that is
  wanted depends on whether solvent-free nodes should be flagged; it is what the Shannon range says.
- No case of `fail` occurred, so the `fail` rules are exercised by the synthetic fixtures only.

## Deviations from the brief, and points for the owner

1. **`chem_overall` instead of `chem_status`.** Every column ending in `_status` is restricted to ok, skipped, failed
   by the candidate schema, `merge` and the Studio (audit, 2.1). The run status is `qc_chemistry_status` /
   `qc_chemistry_skip_reason`, group `qc.chemistry`, the pattern of `describe_xtb_status` next to `xtb_gap`.
2. **Eleven checks, not ten**: carboxylates are split into `carboxylates` (bound, protonated, dangling, over-bound)
   and `carboxylate_count` (number against the building blocks, `not_applicable` without table information).
3. **No per-node or per-linker charges.** The table and the build record carry neither the number of blocks per
   cell nor which atoms belong to which block. Per element only: `oxidation_states` (metals) and `formal_charges`
   (monatomic non-metal ligands).
4. `affects_qc_pass` takes a level per check (`fail` or `warning`) instead of a plain list.
5. Shared files beyond those named in the brief: `docgen.py` and `tests/test_columns.py` (one line each, required
   for a new column group), `docs/limitations.md`, `docs/README.md`.
6. Owner: is `warning` for three-coordinate metals and for near contacts wanted by default (45 of 131 catalogue
   frameworks get an overall `warning`)? Should `near_contact_factor` be lower than 1.4?

## Outstanding limitations

- One oxidation state per element and cell; mixed valence is only reported as a non-integer mean.
- Redox-active ligands (catecholate, semiquinone, dithiolene), imines, porphyrins and fused azolates are not
  recognised: charge balance is `indeterminate` for them.
- The relaxed structure of `describe.relax` is not checked; `relax_pass` does not include the chemistry checks.
- The comparisons with `linker_smiles` work for one linker per row without `[*]`.
- Each structure file is read twice (once by qc, once here). qc and the checks run on one core.
- `mofsift qc` prints no summary of the chemistry categories and the stage metadata does not hold their counts
  (`runner.py` and `cli.py` were left alone); `mofsift.chemistry.category_counts` exists for it.
- `mofsift doctor` accepts a filter on a `chem_` column when the checks are disabled; the filter step then stops.
- Not run: Python 3.11 and 3.13, pandas 2, Windows, the `relax` tier.

## Next steps

1. Integration: regenerate the generated files after the merge with P1-STRUCT (both edit `qc/stage.py`, `config.py`
   and `columns.py`); add the category counts to the qc metadata and one line to the output of `mofsift qc`.
2. Run the checks on the CHGNet-relaxed structures of the reference (`data/prerelaxed`) to see whether the 19
   contact warnings disappear; that would be the first test of decision 6.
3. Compare with independent data: experimental MOFs with assigned oxidation states (QMOF, CoRE MOF) for the
   charge counting and the recognised groups. Only then can the status become VALIDATED.
4. Carry block counts and an atom-to-block map through generate, to allow charges per node and per linker.
5. Decide `near_contact_factor` and the default treatment of three-coordinate metals with the owner.
