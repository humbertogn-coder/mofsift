# Initial audit (2026-12-24)

Audit made before the extension of mofsift into a discovery platform. Two repositories were read in full:

- **mofsift** at `ccd3f77` (branch `main`, version 0.1.0.dev0): detailed report in [audit/mofsift.md](audit/mofsift.md).
- **MOF_3D_Generator**, the scientific reference, at `main` `3cadf19` and at the tags `v1.0` (`532093b`) and `v1.1`
  (`5c27865`), read-only: detailed report in [audit/reference.md](audit/reference.md).

Baseline measured before any change (Linux, Python 3.12, `PYTHONUNBUFFERED` unset): core tier 499 passed;
`ruff check` and `ruff format --check` clean; external tier (PORMAKE, pyzeo, tblite) 16 passed and **2 failed**
with current package versions (see point 5). CHGNet tests were not run in the audit.

This page gives the findings that decide the work. Every statement is backed by an experiment or a line reference in
the two detailed reports.

## 1. What exists

Six table stages (`generate`, `qc`, `describe`, `score`, `filter`, `export`) plus `validate`, `merge`, `doctor`,
`init`. `describe` has four sub-stages (composition, relax with CHGNet, pore geometry with Zeo++, xTB with tblite), each
computed per structure in its own process and stored per structure. Bundles carry a column dictionary and checksums
and are read by MOF Discovery Studio. 8.3 k lines of source, 520 tests, generated reference pages and JSON Schemas.

## 2. What is missing, against the brief

No periodic dimensionality, no chemistry checks, no structural identity or duplicate detection, no failure
categories or retry by category, no provenance in stored results, no prediction, selection, DFT or campaign code. The
`ml` extra and `score.strain` are reserved and empty. `validate` rejects `*.pkl`, `*.joblib` and `POTCAR*` in bundles
and CONTRIBUTING puts trained models and DFT automation out of scope; both statements have to be revised
deliberately when phases 3 and 5 land.

## 3. Findings that change results (must be fixed in phase 1)

1. **xTB frontier levels of open-shell cells are set by numerical noise.** `frontier_levels` takes
   `occupations > 0.5 * occupations.max()` as filled. With unpaired electrons the largest occupation is 2, the
   threshold is exactly 1.0, and the singly occupied levels carry 1 ± 1e-5: on the copper framework of the tutorial
   8 of 12 such levels are counted as filled and 4 as empty, and `xtb_gap` (0.025 eV) is the spacing between two of
   them. Doubly to singly occupied is 0.637 eV, singly occupied to empty 0.996 eV, doubly occupied to empty 2.140 eV.
   The same rule is in `mofal.xtb.gap()` of the reference. For cells without unpaired electrons the value is the
   usual HOMO-LUMO gap. tblite's `uhf` only moves occupations: the Hamiltonian has no spin polarisation, so "high
   spin" and "low spin" are occupation constraints, not magnetic states.
2. **QC cannot tell a framework from a molecule.** Benzene in a box, a polymer chain and graphene pass; graphite, two
   interpenetrated nets and a framework with one guest molecule fail with the same reason ("2 connected components").
3. **A stored result outlives the code that made it.** The key holds the sub-stage, the settings and the SHA-256 of
   the structure file; not the code, tool, model or schema version. A changed algorithm is not recomputed; a stored
   file that lacks a column is `ok` with an empty cell; a time-limit failure is permanent unless `--force` is used.
4. **The manifest reports the tools of the assembling machine**, not of the machine that computed the values.
5. **Two external tests fail with current package versions** (`test_mof5_descriptors`, a bound on a cavity diameter
   that depends on how PORMAKE turns a phenyl ring; `test_a_zeopp_crash_costs_one_row_not_the_run`, which expects a
   Zeo++ setting that no longer fails). The package cannot be built with the declared minimum `hatchling`.

## 4. What the reference holds that can be reused

- Verified counts: **45 primary frameworks, 36 accepted DFT labels, 9 without a label, 25 additional spin runs**,
  from `data/dft/dft_results.csv` (27 / 18 / 9 / 10) and `data/dft/pool_completion_results.csv` (18 / 18 / 0 / 15)
  together. The 9 without a label: 5 collapse or shear, 3 SCF or stability, 1 wall time. For 13 of the 36 labels the
  accepted gap is that of a spin sibling run, so the 25 rows are not independent observations.
- Feature set C (64 descriptors, fixed order), the ExtraTrees surrogate (5 members of 300 trees,
  `max_features="sqrt"`, `min_samples_leaf=2`, seeds 42, 123, 456, 789, 2024), the applicability rule (five
  descriptors against the 5-95 % quantiles of QMOF), the acquisition score
  `mu - 1.0*sigma_tree - 0.3/max(1, N_topology) + 0.5*I_ood` (lower is better) and the batch rules. The three
  historical batches reproduce exactly from the archived rankings and rule files.
- CHGNet pre-relaxation logs and relaxed structures for 44 of the 45 primary frameworks, compute logs, xTB tables.
- Raw VASP outputs in the repository: OSZICAR (62), EIGENVAL (23), CONTCAR (41), POSCAR (112). No OUTCAR, no
  `vasprun.xml`; those are in the Zenodo archive (`10.5281/zenodo.25217915`), which is not reachable from the
  development machine.
- Licences: code MIT; `data/catalogue`, `data/al`, `data/dft`, `results` CC BY 4.0; `data/prerelaxed`, `data/xtb`,
  `data/pormake_audit` and `runs/` are not named in the licence file. No table of the 64 descriptors and no trained
  model is archived.

## 5. Cautions recorded by the study itself

- The prospective test is a null result: 3 low-gap frameworks in the selected batch against 3.08 expected at random.
- DFT labels are fragile near zero gap (the occupation rule acts on four-decimal occupations) and in the spin state
  (several labels come from non-uniform spin states; the choice of spin start changes the gap by up to 0.65 eV).
- The CHGNet pre-relaxation did not anticipate the DFT collapses: the five frameworks that collapsed in DFT changed
  volume by at most 3.3 % under CHGNet.

These are constraints on what mofsift may claim; see [SCIENTIFIC_ASSUMPTIONS.md](SCIENTIFIC_ASSUMPTIONS.md).

## 6. Other weaknesses (full lists in the detailed reports)

Duplicated helpers; `high_spin` has a rule for Mn, Fe, Co, Ni, Cu only and gives 0 for every other metal; CIFs with
several data blocks or partial occupancy are flattened silently; the valence rule fails cyanide carbon and passes a
framework without hydrogen; limits are compared after rounding; `max_atoms` is ignored when `n_atoms` is absent; one
framework can get several record IDs (four for MOF-5); PORMAKE's CIF header depends on the NumPy version, and with it
the file hash; qc and generate run on one core and parse each CIF more than once; no macOS job, no scheduled CI run.
