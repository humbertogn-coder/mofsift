# P1-STRUCT: periodic dimensionality, structure identity, duplicates

Branch `feat/struct` (from `dev/platform` at `17a5e3b`). Written 2026-12-24.

## Status

**IMPLEMENTED** and **TESTED on its own branch** (core tier green, external tier without new
failures; numbers below). Not yet integrated into `dev/platform`.

**VALIDATED**, and against what:

- the periodic rank, against two established implementations of the same definition on the same
  bonds: pymatgen (`pymatgen.analysis.dimensionality.get_structure_components`) and ASE
  (`ase.geometry.dimensionality.rank_determination.RDA`), on 12 hand-built structures and on
  random bond graphs (see "Comparison");
- on the 131 assembled frameworks of the reference catalogue (see "Catalogue check");
- the duplicate search uses pymatgen's `StructureMatcher` for every comparison beyond equal
  hashes; its kinds were tested on constructed copies (reordered, shifted, sheared cell,
  supercells, noise inside and outside the tolerance).

Not validated: experimental structures (interpenetrated MOFs, two-dimensional MOFs, CIFs with
solvent); no such files are in either repository.

## What was built

### A. Periodic dimensionality (`src/mofsift/qc/dimensionality.py`)

- Bonds as in the other checks (covalent radii x `qc.bond_factor`, with cell offsets). Per
  connected component: breadth-first search, closure vectors `c = t_i + S - t_j`, Hermite normal
  form with Python integers, rank 0 to 3. The index of the translation lattice in its saturation
  gives the number of networks a component stands for, so two nets in a primitive cell count as
  two.
- Columns (qc stage): `qc_dimensionality`, `qc_periodic_rank`, `qc_n_periodic_networks`,
  `qc_n_finite_components`, `qc_interpenetration_candidate`, `qc_dimensionality_pass`,
  `qc_dimensionality_reason`.
- Config `qc.dimensionality`: `enabled` (true), `accepted_dimensions` (`[2, 3]`),
  `allow_interpenetration` (true), `guest_policy` (`fail` | `report` | `ignore`; `fail`).
- `qc_pass` includes the result; `describe/relax.py` calls the same `check_atoms`, so the check of
  a relaxed structure follows the same rules (test `test_the_relaxation_check_uses_the_same_rules`).
- Valence rule: carbon between a non-metal and a metal, and hydrogen with a metal beyond the sum
  of the covalent radii, no longer fail. No "missing hydrogens" failure was added.

### B. Identity (`src/mofsift/qc/identity.py`, `src/mofsift/io/structures.py`)

- `id` is documented as the design identifier (column dictionary, `docs/dimensionality.md`,
  `docs/generate-and-qc.md`); no duplicate column.
- `geometry_hash`: always written. Cell lengths, angles and fractional coordinates rounded to
  2^-20, sorted sites, SHA-256, prefix `g1-`.
- `qc.duplicates` (`enabled` false; `ltol` 0.05, `stol` 0.10, `angle_tol` 2.0, `max_atoms` 500,
  `max_group_size` 100): `structure_id`, `duplicate_of`, `duplicate_kind` (`exact`, `same_cell`,
  `other_cell`, `supercell`), `composition_group`, `conformation_group`, `duplicate_note`.
- `qc_structure_notes` and notes of the generate stage for a CIF with several data blocks or
  partial occupancy (`read_structure_with_notes`; `read_structure` returns the same structure as
  before).

## Files

Added: `src/mofsift/qc/dimensionality.py`, `src/mofsift/qc/identity.py`,
`tests/periodic_structures.py`, `tests/test_dimensionality.py` (69 tests),
`tests/test_identity.py` (26 tests), `docs/dimensionality.md`, `docs/migration.md`, this page.

Changed: `src/mofsift/qc/checks.py`, `src/mofsift/io/structures.py`, `src/mofsift/io/__init__.py`,
`src/mofsift/generate/stage.py` (reader notes for `source: cifs`), `examples/existing_cifs.yaml`,
`docs/generate-and-qc.md`, `docs/limitations.md`, `docs/relax.md`, `docs/tutorial.md` (one reason
text), and the tests listed below.

Shared files, each edit additive and in one place:

| File | Edit |
|---|---|
| `src/mofsift/config.py` | new models `DimensionalityConfig`, `DuplicatesConfig` before `QCConfig`; in `QCConfig`: `require_single_framework` becomes `bool \| None` with default `None`, description of `check_valence`, two new fields at the end, method `fragment_rule()` |
| `src/mofsift/qc/stage.py` | 15 entries in `COLUMNS` (two blocks), 7 lines in `_result_row`, helper `_design`, reader with notes, `geometry_hash` per row, one block after the loop for the comparison |
| `src/mofsift/columns.py` | `ID_DESCRIPTION`; descriptions of `qc_n_bad_h`, `qc_n_bad_c`; 15 new entries in the qc block |
| `src/mofsift/runner.py` | `run_qc` only: pymatgen version in the tools when `qc.duplicates.enabled`; `details.dimensionality` (counts per label) and `details.duplicate_rows` in `02_qc.meta.json` |
| `src/mofsift/templates.py` | line `require_single_framework: true` removed; blocks `dimensionality` and `duplicates` added to the `qc` section |
| `CHANGELOG.md` | one block between `<!-- P1-STRUCT -->` and `<!-- /P1-STRUCT -->` under `[Unreleased]` |
| `docs/README.md` | two table rows (dimensionality.md, migration.md) |
| generated | `docs/config.md`, `docs/columns.md`, `src/mofsift/schemas/config.schema.json`, `candidate.schema.json` (regenerated; `manifest.schema.json` unchanged) |

Not touched: `cli.py`, `plan.py`, `pyproject.toml`, `README.md`, `docs/development/PROGRESS.md`.

## Existing tests and fixtures that were changed

The stand-in structure of the suite, a methane molecule in a box (`tests/conftest.py`), is 0D and
no longer passes with the default config. It was kept, because the assertions of the other
checks rest on its numbers. Instead `conftest.py` got the constant

```python
MOLECULE_QC = {"require_single_framework": True, "dimensionality": {"accepted_dimensions": [0]}}
```

and the tests that judge the molecule set it in their `qc` section. The dimensionality analysis
stays on in all of them; dimension 0 is accepted, and the rule on fragments that was the default
when they were written is stated. **No assertion was removed or changed.**

| File | Change |
|---|---|
| `tests/conftest.py` | constant `MOLECULE_QC` added |
| `tests/test_qc_checks.py` | imports replaced by two module-level wrappers, `QCConfig(**keys)` and `check_atoms(atoms, cfg=None, ...)`, that put `MOLECULE_QC` under the keys a test gives; the test bodies are unchanged |
| `tests/test_qc_stage.py` | `_cfg` and two inline configs: `"qc": {**MOLECULE_QC, ...}` |
| `tests/test_describe_stage.py` | fixture `project`: `MOLECULE_QC` added to its `qc` section |
| `tests/test_relax.py` | fixture `project`, fixture `cli_project` (keeps its own `require_single_framework: False`) and `QCConfig(**MOLECULE_QC)` in `test_assess_names_every_reason` |
| `tests/test_run_cli.py` | fixture `project`: `"qc": MOLECULE_QC` in the config file |

Tests that needed no change although they run qc with defaults: `tests/test_generate.py` (rock
salt, 3D), `tests/test_pormake_external.py`, `tests/test_describe_external.py`,
`tests/test_tutorial_external.py` (real frameworks).

## Tests executed

All with `PYTHONUNBUFFERED` unset, Python 3.12.3, on the branch.

| Command | Result |
|---|---|
| `pytest -q -m "not external and not relax"` | **600 passed**, 21 deselected (baseline 499; 95 new tests of this package, and 6 cases that the documentation tests run for the two new pages) |
| `pytest -q -m "external and not relax"` | **16 passed, 2 failed**: `test_mof5_descriptors` and `test_a_zeopp_crash_costs_one_row_not_the_run`, the two failures of the baseline; no new failure |
| `ruff check .` and `ruff format --check .` | clean |
| `tests/test_docs.py` alone, after the last change of a page | 75 passed |

The relax tier (`-m relax`, needs chgnet) was not run: chgnet is not installed here.

## Comparison with ASE and pymatgen

- 12 structures (`tests/periodic_structures.py`): the ranks of the components equal pymatgen's,
  and the histogram of ranks equals ASE's, for all 12.
- Random bond graphs (1 to 5 atoms, up to 7 bonds, offsets up to 2 cells). In the test: 150
  graphs, every rank from 0 to 3 occurs, ranks equal to pymatgen's in all, set of ranks equal to
  ASE's in all. In a one-off run of 3,000 graphs: 0 differences from pymatgen in the 600 that were
  compared with it, 0 differences from ASE in the set of ranks in 3,000, and 1,658 differences from
  ASE in the **number** of components.
- The count differs because ASE's algorithm starts from the atoms bonded inside the cell and
  merges components through the boundary with a pruned search; on graphs without bonds inside the
  cell it leaves atoms of one network apart. One such graph is in the test
  `test_where_the_established_implementations_differ_by_design`, with a search of the infinite
  graph that confirms one network where ASE reports two. This does not occur on the 12 structures.
- By design mofsift differs in one more point: a component of a primitive cell that stands for two
  nets is counted as two networks (ASE and pymatgen: one component of rank 3).

## Catalogue check

`/home/claude/work/MOF_3D_Generator/data/catalogue/cifs/` holds **131** CIF files, not 168:
`catalogue.csv` has 168 rows, of which 131 are marked `passed`, and the folder holds exactly
those 131. The files were read in place; nothing was written into the reference repository and
nothing was copied into mofsift.

| Quantity | Result |
|---|---|
| Atoms per structure | 48 to 432, median 108 |
| `qc_dimensionality` | `3D`: 131 (0D, 1D, 2D: none) |
| `qc_n_periodic_networks` / `qc_n_finite_components` | 1 / 0 for all 131 |
| `qc_interpenetration_candidate` | false for all 131 |
| `passed`, code of `dev/platform` (default config, no bond list) | 131 of 131 |
| `passed`, this branch (default config) | 131 of 131: **no verdict changes** |
| Rows whose `n_bad_h`, `n_bad_c` or `n_components` changed | 0 |
| Time per structure, one core | CIF read 107 ms; all checks 13.9 ms; of which the dimensionality analysis 0.54 ms |
| With `qc.duplicates.enabled` | 131 different hashes, 131 structure groups, no duplicate; 106 rows in 35 composition groups (one metal and linker on two to five nets); no `duplicate_note`; `mofsift qc` took 33 s |

Also run once: the tutorial config (9 candidates, PORMAKE): 6 pass and 2 fail as before; the
reason of `dia__N409__E14` changes from `24 connected components; node misfit ...` to `0D: 24
finite component(s) and no periodic network; accepted: 2D, 3D; node misfit 0.527 A above 0.3 A`
(the page was updated).

## Scientific decisions

1. **Rank from closure vectors, exact.** Integer row operations (Hermite normal form), no
   floating point: the result cannot depend on a tolerance.
2. **Networks are counted with their multiplicity** (index of the translation lattice in its
   saturation), so that primitive and conventional cells agree. For rank 3 the number is a
   property of the crystal; chains, sheets and finite components are counted per cell.
3. **Interpenetration flag**: true when two separate networks have translation lattices whose sum
   has rank 3. This is what can be claimed from the bond graph alone: frameworks through each
   other, a chain or sheet through a framework, inclined sheets, a chain through a sheet. Parallel
   sheets are **not** flagged (stacked or interwoven cannot be told apart without geometry, and a
   rule that used the multiplicity would give different answers in primitive and conventional
   cells). Documented as a limit.
4. **`accepted_dimensions` applies to every periodic network**, not only to the highest one: a
   chain next to a framework fails unless 1 is accepted (a detached chain in an assembled structure
   is an assembly error, like a detached fragment).
5. **`guest_policy` applies only next to a periodic network.** With 0 accepted, several molecules
   are a molecular crystal.
6. **`require_single_framework`**: `true` = the earlier count rule, in place of `guest_policy` and
   `allow_interpenetration` (it is stricter than both); `false` = no count fails, overriding both;
   `null` = the new keys decide. With `dimensionality.enabled: false`, `null` means `true`, so one
   key restores the earlier verdicts exactly. Precedence was chosen over a config error for a
   contradictory pair, because a dumped config holds every default and must read back.
7. **Hydrogen near a metal**: the metal counts as a neighbour only below the plain sum of the
   covalent radii (factor 1.0), a fixed rule, not a config key. Chosen over "metals never count"
   because a hydrogen 1.5 A from Zn in an assembled structure should still fail.
8. **Not computed stays empty**: with `dimensionality.enabled: false` the seven columns are
   empty; with `duplicates.enabled: false` the six group columns are empty.
9. **Hash on a binary grid (2^-20)**: a decimal grid puts every coordinate that ends in 5 on a
   rounding boundary, where the 1e-16 noise of a lattice translation would decide (tested with 1 to
   8 decimals).
10. **Groups are named by the smallest record ID and built in ID order**, not by the first row in
    table order: the columns of a row then do not depend on the order of the table (tested).
11. **Tolerances tighter than pymatgen's defaults** (0.05 / 0.10 / 2 degrees against 0.2 / 0.3 /
    5), `scale=False`: conformations of one framework should not be called duplicates.
12. **Conformation against polymorph is not decided by the comparison.** `composition_group`
    holds both. `conformation_group` is set only where it can be supported: same `topology` and
    `nodes` and equal coordination sequences to 6 bonds. Atom-level coordination sequences of 6
    bonds do not see the net of a MOF (a linker is longer), so they are used only together with
    the design columns.
13. **Partial occupancy and several data blocks are reported, not failed** (`qc_structure_notes`):
    the conservative choice, no verdict changes.

## Default changes (all in `docs/migration.md`, section "Structural checks")

- `qc_pass`: 0D and 1D structures now fail; several sheets and interpenetrated frameworks now
  pass; reasons for detached fragments have new texts. `qc.dimensionality.enabled: false` gives the
  earlier verdicts.
- `qc.require_single_framework`: default `null` instead of `true`.
- Valence: two classes of rows that failed now pass.
- Reader: `the file contains no atoms` instead of `StopIteration` for a CIF without atoms.

## For the owner or the integrator

- Default of `accepted_dimensions` (`[2, 3]` or `[3]`): open question 1 of
  `SCIENTIFIC_ASSUMPTIONS.md`, implemented as D4 says.
- The brief speaks of 168 catalogue files; 131 exist.
- Columns beyond those named in the brief: `composition_group`, `conformation_group`,
  `duplicate_note`, `qc_structure_notes`.
- `mofsift init` no longer writes `require_single_framework`; `examples/existing_cifs.yaml` uses
  `guest_policy` instead.
- `docs/development/audit/mofsift.md` named in the brief does not exist; the audit is
  `docs/development/_audit_mofsift.md`.

## Limitations

- Everything follows from bonds by covalent radii: a missed long bond lowers a dimension or
  splits a network; large metals bond too far.
- Parallel interpenetration of sheets is not flagged; catenation and its degree are not examined.
- The geometry hash is exact identity only; a difference in the sixth decimal gives another hash.
- Matching is pairwise within a composition and not transitive near the tolerance; the greedy
  grouping by ID order is deterministic but one of several possible partitions there.
- `conformation_group` needs `topology` and `nodes`; it is empty for structures from files.
- A comparison cannot be interrupted: `max_atoms` and `max_group_size` bound the cost, there is no
  time limit per pair.
- The command line prints no summary of the dimensionality or of the duplicates (the counts are
  in `02_qc.meta.json`); `doctor` does not point out a `require_single_framework` that overrides
  the new keys.
- qc still reads every CIF once per call, and the comparison reads the structures it compares a
  second time (107 ms each on the catalogue).

## Next steps

1. Integrate into `dev/platform`; regenerate the generated files after the merge.
2. Check on experimental CIFs: an interpenetrated MOF, a two-dimensional MOF, a structure with
   solvent, a disordered structure.
3. A summary line for dimensionality and duplicates in the command-line output and in `run.log`.
4. A Studio label for the new columns of the qc group (the Studio shows them as they are).
5. Decide whether a row with `qc_structure_notes` should fail qc by a config key.
