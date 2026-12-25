# Audit of the reference repository `MOF_3D_Generator` (for reuse by `mofsift`)

Audit date 2026-12-24. Repository `/home/claude/work/MOF_3D_Generator` (GitHub `humbertogn-coder/MOF_3D_Generator`),
read-only; working tree clean before and after. `main` = `3cadf19`; `v1.0` = `532093b`; `v1.1` = `5c27865`. Paths are
relative to that repository; `file:N` is a line number at `main`. Numbers were read from files or computed with
`/home/claude/work/mofsift/.venv/bin/python` (pandas 3.1.2, scikit-learn 1.10.0, pymatgen 2026.10.24, tblite 0.8.0).
Unverified statements are marked **inferred**. Not available here: `qmof.csv`, the Zenodo archive, VASP, CHGNet;
predictions and the parsing of `vasprun.xml`/`OUTCAR` were therefore not re-run.

## 0. Main points

1. The counts of the brief hold (45 / 36 / 9 / 25) but need both DFT tables; `dft_results.csv` alone gives 27 / 18 / 9 / 10.
2. `src/mofal/labels.py` formats figure labels (`chem()`); it is not a DFT module. Acceptance of labels is in
   `scripts/08_parse_dft.py`, parsing in `vasp.parse_run`.
3. `xtb.gap()` is not a frontier gap for open-shell cells (P1); the DFT gap depends on the 4-decimal occupations of
   `vasprun.xml` (P2); the prospective test is a null result recorded by the authors (section 12).
4. No table of the 64 descriptors and no trained model is archived.

## 1. Inventory

Tree at `main`: 1,547 tracked files, about 30 MB.

| Path | Files | Content |
|---|---|---|
| `src/mofal/` | 10 | `acquisition.py`, `catalogue.py`, `features.py`, `labels.py`, `pdos.py`, `qc.py`, `surrogate.py`, `vasp.py`, `xtb.py`, `__init__.py` |
| `scripts/`, `tests/`, `docs/`, `hpc/` | 33, 2, 3, 7 | `00_...` to `32_...`; `test_core.py` (6 tests), `test_archive.py` (15); results map and two plans; SLURM driver |
| `data/catalogue/` | 136 | `catalogue.csv` (168 rows), `passed.csv` (131), `zeopp.csv` (131), `zeopp.log`, `compressed_bonds_report.csv`, `cifs/` (131) |
| `data/al/`, `data/dft/` | 23, 6 | section 5; `dft_results.csv`, `spin_solutions.csv`, `compute_log.csv` and three `pool_completion_*` files |
| `data/prerelaxed/` | 73 | 71 `<name>.vasp`, `prerelax_log.csv`, `chgnet_vs_dft_volume_iter0.csv` |
| `data/xtb/`, `data/pormake_audit/`, `data/external/` | 3, 2, 1 | QMOF xTB sample (2,000) and earlier cluster screen (1,997); `nodes.csv` (648), `edges.csv` (219); README only |
| `results/` | 210 | `band_edges` 20, `benchmark` 7, `checks` 10, `figures` 62, `final` 6, `pool_completion` 6, `qmof_pbe_vs_hse06` 2, `retro_al` 4, `revision` 29, `surrogate` 11, `surrogate_final` 9, `tables` 36, `xtb` 3, `xtb_candidates` 4, one csv |
| `runs/` | 1,029 | `iter0` 262, `iter0_restart` 74, `iter0_static` 21, `iter0_faster` 25, `iter1` 149, `iter1_finish` 5, `iter2` 152, `pool_completion` 218, `magnetic_controls` 105, `budget_control` 18 |

All paths named in the brief exist at `main`; at `v1.0` all but `scripts/30_gap_occupation_check.py` (added in `v1.1`).
Versions (`git diff --name-status`):
- **`src/`, `data/dft/`, `data/catalogue/`, `data/prerelaxed/`, `data/xtb/` are identical in `v1.0`, `v1.1` and `main`.**
- `v1.0` -> `v1.1` (1,400 -> 1,406 files): added `scripts/30`, `results/checks/gap_occupation_convention.csv`,
  `table_S22..S25`; modified README (headline "3.7 times" -> "2.9 times"), docs, result tables, `scripts/18, 21, 24, 29`.
- `v1.1` -> `main` (3 commits; 141 added, 30 modified): added `scripts/31`, `scripts/32`, `docs/MAGNETIC_CONTROLS_PLAN.md`,
  `runs/magnetic_controls/`, `runs/budget_control/`, `data/al/iter{1,2,3}/training_labels.csv`, files in `results/checks/`,
  `results/pool_completion/`, `results/revision/`, `table_S26..S30`; modified `scripts/05` (option `--labels`),
  `scripts/14, 18, 20, 23, 24`, `data/al/iter0/selection_rules.json`, `CITATION.cff`, README.

Work in progress at `main`, not final results:
- `runs/magnetic_controls/` (inputs of 19 static runs on 7 frameworks), `runs/budget_control/`, `scripts/32`,
  `docs/MAGNETIC_CONTROLS_PLAN.md`: `data/dft/magnetic_controls.csv` and `results/magnetic_controls/`, which the script
  would write, do not exist; README:164-173 says "no result yet".
- `CITATION.cff` declares `version: "1.2"`; there is no tag `v1.2`. README:22-24 ("27 frameworks computed, 18 labels
  accepted") describes the three iterations only.

## 2. Dataset counts

```python
d = pd.read_csv("data/dft/dft_results.csv")  # 37 rows x 39 columns
p = pd.read_csv("data/dft/pool_completion_results.csv")  # 33 rows x 38 columns
sib = lambda t: t.name.str.split("__").str[-1].str.startswith("afm")  # rule of scripts/08:87
(~sib(d)).sum(), (~sib(p)).sum()  # 27, 18 -> 45 primary
(d.label_ok & ~sib(d)).sum(), (p.label_ok & ~sib(p)).sum()  # 18, 18 -> 36 accepted
(~d.label_ok & ~sib(d)).sum(), (~p.label_ok & ~sib(p)).sum()  #  9,  0 ->  9 without a label
sib(d).sum(), sib(p).sum()  # 10, 15 -> 25 spin-sensitivity rows
set(d.name) & set(p.name)  # empty; 45 unique primary names
```

| | `dft_results.csv` | `pool_completion_results.csv` | Total |
|---|---|---|---|
| primary frameworks | 27 (iteration 0: 11; 1: 8; 2: 8) | 18 (`iteration` = 3) | 45 |
| accepted (`label_ok`) | 18 (6 + 6 + 6) | 18 | 36 |
| primary, not accepted | 9 (5 + 2 + 2) | 0 | 9 |
| spin-sensitivity rows | 10 (`__afm` 2, `__afm2` 2, `__afmbs` 6) | 15 (`__afmbs`) | 25 |

Encoding:
- **Primary**: no column; a catalogue name without the suffix `__afm`, `__afm2`, `__afmbs`. Equivalent on both files
  (verified): `topology.notna()`, because metadata are copied only for catalogue names (`scripts/08:167-169`).
- **Accepted**: `label_ok == True`. **Not accepted**: primary with `label_ok == False`; `label_reasons` joins the reasons
  with `;`, after a hand-written `excluded: ...` note when the run folder has an `EXCLUDED` file (7 of the 9).
- **Spin-sensitivity**: suffix rows, always `label_ok == False`, `label_reasons` = "spin-state sensitivity run (not a
  training label)". `__afm`/`__afm2` are separate run folders (iteration 0, two Cu2 frameworks); `__afmbs` is the
  `static_bs/` sub-run of the parent (`scripts/08:150-165`). 22 converged, 3 did not. They are not independent data: for 13
  of the 36 labels the parent gap **is** a sibling gap (`spin_solution`: `afm2-start` 2, `afmbs-start` 11, `fm-start` 9,
  empty 14).
- **Iterations**: `iteration` 0, 1, 2 are the three batches; their primary names equal `data/al/iter<k>/selected_batch.csv`
  (verified). `iteration` = 3 marks the pool completion, which is not an active-learning iteration; its 18 names are the 26
  rows of `data/al/iter2/acquisition_ranking.csv` minus the 8 selected (verified). `data/al/iter3/` is the final model.

The 9 primary frameworks without a label (categories of `results/final/table_excluded.csv`):

| Framework | It. | Category | Recorded reason |
|---|---|---|---|
| `pcu__Mn-N548__short-H` | 0 | collapse | volume -51 %, angle 24 deg (table values NaN: `relax unreadable`) |
| `pcu__Mn-N548__short-Nring1` | 0 | collapse | -49.0 %, 22.6 deg |
| `cds__Zn-N153__short-H` | 0 | shear | -14.8 %, 24.8 deg |
| `bcu__Fe-N350__short-H` | 1 | collapse | -25 % after 600 ionic steps (table values NaN) |
| `cds__Mn-N288__short-F4` | 1 | collapse | -20.9 %, 8.7 deg, still decreasing |
| `dia__Ni-N649__short-NH2` | 0 | SCF failure in relaxation | NELM reached in 5 of 8 ionic steps; "excluded for cost" |
| `nbo__Co-N317__short-F4` | 0 | unstable relaxation | ZBRENT error, moment 34 -> 12 muB; "excluded for cost" |
| `cds__Cu-N409__long-Nring1` | 2 | static SCF not converged | FM-start static; `spin_solution = undetermined` |
| `cds__Fe-N355__short-NH2` | 2 | wall time | one 12 h period, 235 steps, Fmax 0.233 eV/A; no static run |

Structural 5, SCF or stability 3, wall time 1. Accepted labels: Co 12 (0.026-0.760 eV), Cu 7 (0.339-0.904), Fe 9
(0.014-0.374), Zn 8 (2.514-3.518); cds 22, pcu 8, bcu 6; 15 below 0.5 eV, 28 below 1 eV.

Columns (both tables; `relax_scf_checked_by_static` only in `dft_results.csv`):
- `relax_converged_ionic` (bool: "reached required accuracy" in the last relaxation `OUTCAR`, `vasp.py:159-161`),
  `relax_converged_electronic`, `static_converged_electronic`, `relax_ionic_steps`, `relax_stopped` (bool: `RELAX_DONE`
  starts with "stopped"); `relax_fmax_final`, `static_fmax` (eV/A; the latter always of the FM-start static).
- `gap_eV`, `vbm_eV`, `cbm_eV`, `energy_eV` (eV; per cell), `is_direct`, of the run that gives the label; `total_magnetization`,
  `mag_sum_abs_metal`, `mag_sum_abs_ligand`, `mag_max_abs_ligand` (muB); `mag_n_ligand_above_threshold`, `mag_radical_flag`.
- `final_qc_passed`, `final_qc_reasons`; `vol_change_pct` (%), `max_angle_change_deg` (deg), against the **as-assembled
  CIF**; `topology`, `metal`, `node_id`, `node_family`, `linker_label`, `substituent`, `n_rings` (from `passed.csv`).
- `spin_solution`, `spin_solutions_dE_eV` (E(best) - E(FM start), eV), `gap_fm_start_eV`, `spin_solutions_gap_range_eV`,
  `spin_solutions_unconverged`. Spin tables (18 and 30 rows): `name, start, energy_eV, gap_eV, mag_sum_abs_metal,
  total_magnetization, scf_converged`.

Identifier: `<topology>__<metal>-<node_id>__<length>-<substituent>[__afm|__afm2|__afmbs]` (`catalogue.py:91`); verified on
the 168 catalogue names (`name == topology + "__" + metal + "-" + node_id + "__" + linker_label`). `node_id` is the PORMAKE
node; `linker_label` maps to the PORMAKE edge through `catalogue.EDGES` (section 10). `pcu__Zn-N16__short-H` is MOF-5.

## 3. Feature set C (`src/mofal/features.py`)

`FEATURE_SET_C = BASIC_GEOMETRY + COMPOSITION + ELEMENT_FRACTIONS` (`:54-72`): 8 + 22 + 34 = 64, in this order.

1-8: `n_atoms, density, PLD_A, LCD_A, vol_A3, LCD_minus_PLD, LCD_over_PLD, vol_per_atom`
9-30: `n_metals_total, metal_frac, n_transition_metals, transition_metal_frac, n_open_shell_3d, open_shell_3d_frac,
has_transition_metal, has_open_shell, has_main_group_metal, C_per_atom, N_per_atom, O_per_atom, H_per_atom, N_O_ratio,
C_metal_ratio, O_metal_ratio, hetero_atoms, hetero_frac, mean_Z, std_Z, mean_eneg, std_eneg`
31-64: `frac_<El>` for `H, C, N, O, F, S, Cl, Br, I, P, B, Li, Na, K, Mg, Ca, Ba, Al, Si, Ti, V, Cr, Mn, Fe, Co, Ni, Cu,
Zn, Zr, Cd, Ag, Sn, Pb, Hg` (`COMMON_ELEMENTS`, `:39-42`)

Definitions (`:102-136`); `comp` = element counts of the cell, `n = max(n_atoms, 1)`:

| Feature | Definition | Unit |
|---|---|---|
| `n_atoms` | atoms per cell (QMOF `info.natoms`; candidates `passed.csv`) | count |
| `density` | QMOF `info.density`; candidates `density_zeo` (mass / cell volume) | g cm^-3 |
| `PLD_A`, `LCD_A` | QMOF `info.pld`, `info.lcd`; candidates Zeo++ Df, Di | A |
| `vol_A3` | QMOF `info.volume`; candidates ASE cell volume | A^3 |
| `LCD_minus_PLD`, `LCD_over_PLD`, `vol_per_atom` | `LCD - PLD`; `LCD / (PLD + 1e-6)`; `vol / n_atoms` | A; -; A^3 |
| `n_metals_total`, `n_transition_metals`, `n_open_shell_3d` | counts over `METALS` (49 symbols), `TRANSITION_METALS` (29), Ti-Cu | per cell |
| `metal_frac`, `transition_metal_frac`, `open_shell_3d_frac` | those counts / n | - |
| `has_transition_metal` | 1 if `n_transition_metals > 0` | 0/1 |
| `has_open_shell`, `has_main_group_metal` | 1 if the **primary metal** (most abundant metal; first in formula order on a tie) is in Ti-Cu / in `MAIN_GROUP_METALS` | 0/1 |
| `C_per_atom`, `N_per_atom`, `O_per_atom`, `H_per_atom` | count / n | - |
| `N_O_ratio`, `C_metal_ratio`, `O_metal_ratio` | `N/(O+1)`; `C/(n_metals+1)`; `O/(n_metals+1)` | - |
| `hetero_atoms`, `hetero_frac` | count of N, O, S, F, Cl, Br, I; / n | count; - |
| `mean_Z`, `std_Z`, `mean_eneg`, `std_eneg` | count-weighted mean and population std of Z and Pauling electronegativity over the elements present in two 28-element tables (`:43-52`) | -; Pauling |
| `frac_<El>` | count / n | - |

Facts a re-implementation must copy to match numerically:
- Elements outside the 28-element tables are left out of numerator and denominator (`_wmean`, `:89-92`). Missing among
  `COMMON_ELEMENTS`: Li, Na, Mg, Al, Si, Sn; among `METALS`: 32 symbols. For the 7 Mg candidates `mean_Z` excludes Mg.
- `C_per_atom == frac_C`, and the same for N, O, H (`:120-121, 128`): 60 distinct columns.
- `parse_formula` (`:75-81`) is the regex `([A-Z][a-z]?)(\d*)` after removing spaces: no parentheses, no fractional counts.
  QMOF formulas are full-cell formulas: in `data/xtb/qmof_validation_subset.csv` the atom sum of `formula` equals
  `n_atoms` in all 2,000 rows (computed); for the whole of QMOF this is **inferred**.

Missing values. `featurize_qmof` (`:139-170`) drops rows without gap or `natoms`, keeps gap >= 0, then drops rows with a NaN
in the 64 features or the target; `n_qmof = 20372` in every `model_info.json` (the size of the file, `data/external/README.md`),
so no row was dropped. Candidates with a missing descriptor are skipped with a warning (`scripts/05:52-55`); none was. The
median imputer of the pipeline therefore imputed nothing. Recomputed here from the archive: 131 x 64 without NaN.

Geometry settings of the candidates (`scripts/03_zeopp.py`): `pyzeo` 0.2.0, `AtomNetwork.read_from_CIF(cif)` with default
radii (docstring: CCDC), `high_accuracy_atomnet(atmnet, "OCC")` (`:23, :28`), `calculate_free_sphere_parameters` (`:30`)
-> Di (LCD), Df (PLD); stated as equivalent to `network -ha OCC -res`. No probe radius. Input: the as-assembled PORMAKE CIF,
not a relaxed structure. The settings behind QMOF's `info.pld`/`info.lcd` are not documented in the repository, and the two
sources differ: in `results/validation_known_mofs.csv` (QMOF entries of the same reduced formula) PLD built / QMOF is
9.94 / 6.35 A for MOF-5, 14.54 / 11.39 for IRMOF-10, 9.01 / 6.32 for IRMOF-3; density 0.550 / 0.779, 0.291 / 0.320,
0.642 / 0.708 g cm^-3.

Archived tables for a numerical check:
- **No file holds the 64 columns**, for candidates or for QMOF.
- Candidates: the inputs are `data/catalogue/passed.csv` (`name, formula, n_atoms, density`) and `data/catalogue/zeopp.csv`
  (`LCD_A, PLD_A, LCD_along_path_A, vol_A3, density_zeo, n_atoms_zeo`). Reference values must be made by running
  `featurize_candidates`.
- QMOF: `qmof.csv` is not in the repository. Inputs of a subset: `data/xtb/qmof_validation_subset.csv` (2,000 rows:
  `formula, n_atoms, bandgap_pbe_eV, density_g_cm3, PLD_A, LCD_A`) and `data/xtb/original_cluster_xtb_results.csv` (1,997
  rows, with `qmof_volume_A3`): enough for the 64 features of 1,997 QMOF entries, again without reference outputs.

## 4. Surrogate (`src/mofal/surrogate.py`, `scripts/05_train_predict.py`)

| Setting | Value | Source |
|---|---|---|
| Model | `Pipeline([SimpleImputer("median"), ExtraTreesRegressor])`, features unscaled | `surrogate.py:51-52` |
| Members | 5; `random_state` 42, 123, 456, 789, 2024 | `surrogate.py:15` |
| Trees | `n_estimators=300, max_features="sqrt", min_samples_leaf=2`; other parameters default (no bootstrap) | `surrogate.py:16` |
| Target | `gap_PBE`, eV (QMOF `outputs.pbe.bandgap`) | `features.py:151` |
| Training rows | all 20,372 QMOF rows + accepted DFT labels with `iteration < k` (optionally only those of `--labels`); no weights | `scripts/05:57-67` |
| DFT rows | descriptors of the **as-assembled** candidate with the gap of the relaxed structure | `scripts/05:64-65` |
| `mu` | mean of the 5 member means | `surrogate.py:40` |
| `sigma_tree` | population std over all 1,500 tree predictions (trees and seeds together); used by the acquisition | `surrogate.py:42` |
| `sigma_seed` | population std of the 5 member means; reported only | `surrogate.py:41` |
| scikit-learn | 1.9.1 | `model_info.json` |

DFT labels per model (`model_info.json`, `training_labels.csv`): iteration 0: 0; 1: 6; 2: 11 (one label of iteration 1 was
pending); 3: 18. Mean `sigma_tree` 0.552, 0.544, 0.539, 0.516 eV; mean `sigma_seed` 0.024-0.027 eV.

**Out-of-distribution rule** (`surrogate.py:17-18, 59-71`; `scripts/05:72`): for `density, PLD_A, n_atoms, metal_frac,
C_per_atom` the range is the 5 % and 95 % quantile (pandas, linear interpolation) of the QMOF rows only. `is_ood` is true
if any of the five lies outside `[lo, hi]` (bounds inclusive, NaN ignored); `ood_reasons` lists the violated bounds with
2 decimals. Bounds recoverable from the archive: `density < 0.58`, `PLD_A > 9.88`, `n_atoms > 250.00`,
`C_per_atom > 0.51`; the other six are not archived. 89 of 131 candidates are flagged, 88 of them by density.

Archived predictions:
- `data/al/iter{0,1,2,3}/predictions.csv`: 131 rows x 21 columns (`name`, catalogue metadata, `formula, n_atoms, density,
  PLD_A, LCD_A, mu, sigma_seed, sigma_tree, is_ood, ood_reasons, iteration`).
  `data/al/pool_completion/predictions_before_dft.csv`: 18 rows (`mu_iter2, sigma_tree_iter2, mu_iter3, qmof_metal_median,
  xtb_prerelaxed, chemistry_rule`).
- `results/surrogate/` (iteration 0) and `results/surrogate_final/` (final model; command not documented, **inferred**
  `scripts/10 --iteration 3 --out`): paired trends of `mu`.
- `results/surrogate/qmof_holdout_predictions.csv` (4,075 rows) and `results/benchmark/`: **another model**, one
  `ExtraTreesRegressor(n_estimators=500, min_samples_leaf=1, random_state=42)` (`scripts/11:67`, `scripts/00:64`).
  Recomputed from the file: MAE 0.394 eV, R2 0.751.
- `results/revision/qmof_oof_predictions.csv` (20,372 rows): out-of-fold `mu` and `sigma_tree` of one member with the
  production parameters. Trained models are not archived (README:94-95).

## 5. Acquisition and selection

**Score** (`acquisition.py:17-25`): `score = mu - kappa * sigma - alpha / max(1, N_topo) + beta * I_ood`, with
`kappa = 1.0`, `alpha = 0.3`, `beta = 0.5`, `sigma = sigma_tree`. **Lower is better.** `I_ood` is `is_ood` as 0/1, so an
OOD candidate is penalised by +0.5 eV. `N_topo` is the number of accepted labels in the topology of the candidate, passed
in as a dictionary and constant while a batch is selected. Because of `max(1, .)`, 0 and 1 label give the same bonus
(-0.3); in iteration 0 the term is constant.

**`select_batch`** (`acquisition.py:28-61`):
1. `df.sort_values("acquisition_score")`: ascending, default (non-stable) sort, no secondary key. The archived rankings
   have no tied scores.
2. Forced names are taken first, in the given order, and count toward the caps; they are not tested against the caps, and
   a forced name absent from the pool is skipped silently.
3. Walking the ranking, a candidate is skipped when its topology has `max_per_topology` picks, its metal `max_per_metal`,
   or (if a `substituent` column exists) its substituent `max_per_substituent`. Code defaults: 2, 2, 3.
4. Stops at `n`; returns fewer without warning if the caps exhaust the pool. `selection_rank` is the picking order.

**`scripts/06_select_batch.py`** reads `predictions.csv` of the iteration. With `--dft` it removes every name of the DFT
table (any status) and sets `N_topo = value_counts(topology)` over the `label_ok` rows (`:57-59`). Eligibility:
`--exclude_family`, `--exclude_combo family:topology:metal`, `--max_atoms` (`:62-68`). It writes `selection_rules.json`,
`acquisition_ranking.csv` (eligible pool sorted by score) and `selected_batch.csv`. **It uses the DFT table as it is now,
without a filter on `iteration`, and overwrites the archived files**: the README commands for iterations 1 and 2 would give
another pool today (README:201-205 states the first half).

**Archived per iteration** (`data/al/`): `iter0`, `iter1`, `iter2` hold `predictions.csv` (131), `acquisition_ranking.csv`
(131 / 42 / 26 rows; adds `acquisition_score`), `selected_batch.csv` (11 / 8 / 8; adds `selection_rank`),
`selection_rules.json` (batch size, caps, `kappa, alpha, beta, sigma`, forced names, eligibility rules, `n_eligible`,
`n_topo_labels`), `model_info.json`, and `training_labels.csv` for 1 and 2. `iter3`: predictions, model info, training labels
(18); no batch. `pool_completion`: `selected_batch.csv` (18; not a ranked selection), rules, `predictions_before_dft.csv`.

| It. | n | Caps net / metal / subst. | Forced | Eligibility | `N_topo` | Eligible |
|---|---|---|---|---|---|---|
| 0 | 11 | 3 (stored) / 2 / 3 | `pcu__Zn-N16__short-H`, `cds__Zn-N153__short-H` | none | {} | 131 |
| 1 | 8 | 4 / 2 / 4 | `cds__Mn-N288__short-F4` | no `M3(CO2)6`; no paddlewheel:cds:Zn; <= 160 atoms | bcu 3, cds 2, pcu 1 | 42 of 120 |
| 2 | 8 | 4 / 2 / 4 | none | as 1, and no paddlewheel:cds:Mn, no `M4(CO2)8`:bcu:Fe | bcu 4, cds 4, pcu 3 | 26 of 112 |

**Reproducing the three batches.** Verified here with an independent re-implementation and with
`scripts/23_verify_archive.py` (exit 0): scores recomputed from the columns of `acquisition_ranking.csv` and the `N_topo` of
the rules differ by at most 0.0; the greedy selection on the archived ranking reproduces the three batches name by name,
in order. An end-to-end reproduction needs `qmof.csv`, scikit-learn 1.9.1, `passed.csv`, `zeopp.csv`,
`scripts/05 --labels data/al/iter<k>/training_labels.csv`, and a selection that takes the already-computed set and `N_topo`
from the rules instead of the present DFT table; it could not be tested here. Known deviations:
- The caps differ from the code defaults (2/2/3) in all three batches (README:126-127).
- Iteration 0: the cap per net was not recorded; 3, 4, 5 or no cap reproduce the batch, 2 does not
  (`tests/test_archive.py:28-42`). Its `selection_rules.json` was written on 2026-12-13 and revised on 2026-12-23.
- Three frameworks were placed by hand (two in iteration 0, one in iteration 1); in iteration 0 they fill the Zn cap.
- Eligibility rules were added after iteration 0, from its failures. Iteration 2 was trained with 11 labels although 12 of
  iterations 0-1 were finally accepted.

**`scripts/15_retrospective_al.py`**: replay on QMOF, no DFT. Training: QMOF rows inside the five OOD ranges. Candidates:
OOD rows with exactly one metal of {Mn, Fe, Co, Ni, Cu, Zn, Mg} and otherwise C, H, N, O, F. 20 repeats, pools of 150,
batches 11, 8, 8, then 8 up to 59 labels; one ExtraTrees member. Strategies: random, greedy (`mu`), LCB (`mu - sigma`),
"paper" (`mu - sigma - 0.3 * novelty`; `select_batch` at the **default caps 2/2, no substituent cap**, filled by score when
the caps run out; no OOD term), the same without retraining, uncertainty. Hits (PBE gap < 0.5 eV) after 27 labels
(`results/retro_al/retro_al_headline.csv`, `results/revision/retro_hits_ci.csv`, `retro_paired_differences.csv`): paper
13.35 (sd 2.8), no retraining 13.30, greedy 15.40, LCB 15.15, random 3.65, uncertainty 1.10; exact expectation of random
4.653 (ratio 2.87). Paired: greedy - paper = +2.05 (95 % CI 1.15 to 3.00); paper - no retraining = +0.05 (-0.40 to 0.55).

**`scripts/26_retro_selections.py`**: the same replay with each selected structure recorded
(`results/revision/retro_selected.csv`); `retro_rerun_check.txt`: 840 rows compared, 840 identical.

**`scripts/29_pool_completion.py`**: selected batch of iteration 2 against its completed pool of 26
(`results/pool_completion/pool_summary.json`; hypergeometric values recomputed here).

| Outcome | In pool | In batch | Expected at random | P(random >= batch) |
|---|---|---|---|---|
| gap < 0.5 eV | 10 | 3 | 3.08 | 0.688 |
| gap < 1 eV | 19 | 4 | 5.85 | 0.986 |
| accepted label | 24 | 6 | 7.38 | 1.000 |
| gap < 0.5 eV, budget fixed beforehand | 9 | 3 | 2.77 | 0.587 |

Other selections of 8 from the pool: greedy 4 hits, LCB 5, score without caps 5. Spearman(score, gap) 0.73 over the 24
labels. Cost: 3,741 core-h for the batch (FASTER), 13,400 for the other 18 (Grace).

## 6. xTB (`src/mofal/xtb.py`)

- **Settings** (`:36-47`): tblite `Calculator("GFN1-xTB", numbers, positions_bohr, uhf=..., lattice=...,
  periodic=[True]*3)`; neutral; electronic temperature 500 K; `max-iter` 500; default accuracy; Gamma point only; one set of
  orbitals with a fixed number of unpaired electrons. Archived values: tblite 0.4 (`requirements.txt`).
- **`unpaired`** (`:20-24`): `u` = sum over atoms of {Mn 5, Fe 4, Co 3, Ni 2, Cu 1}; if `sum(Z) - u` is odd, `u + 1` when
  `u == 0`, else `u - 1`. Ti, V, Cr and 4d/5d metals count 0. Supercells scale `u` (up to 256 in the archive).
- **`gap`** (`:27-33`): `thr = 0.5 * occ.max()`; HOMO = highest energy with `occ > thr`, LUMO = lowest with `occ <= thr`;
  returns `(gap, homo, lumo)` in eV. With one orbital set `occ.max() = 2`, so `thr = 1.0` (see P1).
- **`frontier_populations`** (`:56-98`): same calculation with `save-integrals`; reads energies, occupations, overlap matrix
  S (Gamma-point periodic AO overlap) and coefficients C. Orientation (`:85-90`): `sum(C[:, i] * (S @ C[:, i]))` for the
  HOMO must be 1 within 1e-3; otherwise `C.T` is tried; otherwise `RuntimeError`. Populations: Mulliken gross population
  per AO, `C * (S @ C)`, summed without occupation weights over occupied orbitals with `e >= HOMO - window` and over empty
  orbitals with `e <= LUMO + window` (`window = 0.25` eV), summed per atom, normalised to 1 for each edge.
- **AO table** `N_AO` (`:52-53`): H 2; B, C, N, O, F 4; Zn 4; Mn, Fe, Co, Ni, Cu 9. Twelve elements; any other raises
  `KeyError`; a count mismatch raises `ValueError`; AOs are assumed ordered by atom. The function is applied only to the
  closed-shell Zn4O labels (`scripts/17:98-104`).
- **Scripts.** `13`: periodic and finite-cluster gaps of the QMOF sample. `14`: merge with PBE, HSE06 and the earlier cluster
  screen; statistics by group. `16`: gaps of the candidates at three geometries, and for a supercell matching the static
  k-mesh when <= 700 atoms. `17`: DFT band-edge character of the 18 labels (raw outputs needed) and xTB frontier populations.

| File | Rows | Structures and geometry |
|---|---|---|
| `results/xtb_candidates/xtb_candidates.csv` | 110 | `pormake` (as-assembled) 18; `chgnet` 56; `dft` 18; `dft_kmesh` 18 rows (10 ok, 2 `same_as_gamma`, 6 `skipped`) |
| `results/xtb_candidates/xtb_vs_dft_vs_surrogate.csv` | 18 | labels of iterations 0-2: DFT gap, prospective `mu`, xTB at each geometry |
| `results/xtb_candidates/catalogue_xtb_vs_surrogate.csv` | 57 | CHGNet geometry against `mu` |
| `data/al/pool_completion/predictions_before_dft.csv` | 18 | `xtb_prerelaxed`: CHGNet geometry, pool frameworks |
| `results/xtb/xtb_gfn1_gaps.csv` | 2,019 | QMOF sample: periodic 2,000 (1,998 ok, 2 solver errors), molecular 19 |
| `results/xtb/xtb_merged.csv`, `xtb_summary.csv` | 2,000; 16 | merged gaps (cluster 1,828, HSE06 856); statistics |
| `results/band_edges/xtb_vs_dft_band_edges.csv` | 5 | Zn4O labels: xTB against DFT edge populations |

As-assembled and DFT-geometry xTB exist only for the 18 labels of iterations 0-2; none at the DFT geometry of the pool labels.

## 7. DFT

**`src/mofal/vasp.py`**
- Common (`:29-32`): `PREC=Accurate, ENCUT=520, LASPH=.TRUE., ISPIN=2, IVDW=12, LREAL=Auto, NCORE=4, LWAVE=.FALSE.,
  LMAXMIX=4`. Relax (`:33-35`): `EDIFF=1E-5, NELM=120, ALGO=Normal, ISMEAR=0, SIGMA=0.01, IBRION=2, ISIF=3, NSW=300,
  EDIFFG=-0.05, LCHARG=.FALSE., LORBIT=11`. Static (`:36-38`): `EDIFF=1E-6, NELM=300, ALGO=Normal, ISMEAR=0, SIGMA=0.01,
  IBRION=-1, NSW=0, LORBIT=11, NEDOS=3001`.
- Overrides (`write_inputs`, `:108-146`): `ALGO=All` if Fe, Co or Ni is present; `KPAR=2` with >= 2 k-points; static with
  >= 4 k-points and `ALGO != All`: `ISMEAR=-5`, no `SIGMA`; `static_bs`: broken-symmetry `MAGMOM`, `ISYM=0`.
  **No Hubbard U** (`git grep -il LDAU`: nothing).
- k-mesh (`:41-42`): Gamma-centred, `n_i = max(1, int(round(25.0 / a_i)))` with Python `round` (half to even: a = 10.0 A
  gives 2). Relaxations use 1x1x1 when every lattice vector is >= 12 A (`:132-133`); the static run keeps the full mesh.
- MAGMOM (`:45-61`): Mn 5, Fe 4, Co 3, Ni 2, Cu 1, others 0, run-length encoded in POSCAR order (`"4*3 64*0"`). Broken
  symmetry (`:84-105`): `+m / -m` on the two metals of each isolated M2 unit, `m = max(high-spin moment, 2)`; a unit is a
  pair of mutual nearest metal neighbours closer than 4.5 A whose next metal is at least 1.5 times farther (`:64-81`);
  not defined for M3 and M4 nodes.
- `POTCAR.spec` (`:146`): one element per line in POSCAR order. POTCARs are not distributed; `hpc/make_potcar.sh` maps
  Mn_pv, Fe_pv, Co, Ni_pv, Cu_pv, Zn, Mg_pv, Zr_sv, C, H, N, O, F of `potpaw_PBE.52`.
- Archived inputs (`scripts/23`, re-run): 59 relaxation INCARs; `EDIFFG` -0.05 (46) and -0.03 (13); `NELM` 120 (46) and 200
  (13); `ALGO` All (30), Normal (29). Settings of every label: `results/tables/dft_settings_per_label.csv`.

**`scripts/07_prepare_vasp.py` and the driver.** Start geometry: `<prerelaxed>/<name>.vasp` if present, else the CIF
(`:50-51`). Writes `relax/`, `static/`, `static_bs/` (paddlewheels), `run.slrm`, `walltime` (12 h up to 100 atoms, else
24 h; `:31-34`). `hpc/run_relax_static.slrm`: up to 6 rounds per job, each from the last CONTCAR; converged when "reached
required accuracy" appears in a round >= 2 or within 3 ionic steps; then `static`, then `static_bs` on the same geometry.
VASP 6.3.2; Grace 48 cores, FASTER 64.

**Parsing and acceptance** (`vasp.parse_run`, `scripts/08_parse_dft.py`)
- Files read: `vasprun.xml` and `OUTCAR` of `relax/`, `static/`, `static_bs/`; `CONTCAR` when more than one ionic step;
  `relax/RELAX_DONE`; `<name>/EXCLUDED`; the catalogue CIF.
- Gap: `Vasprun.eigenvalue_band_properties` (`vasp.py:166`), over both spins and all k-points; "occupied" means an
  occupation above pymatgen's 1e-8.
- A label is accepted when no reason is recorded (`scripts/08:149`). Reasons: sibling run; `EXCLUDED` file; relaxation
  unreadable or not converged (ionic: the `OUTCAR` message, or hand-stopped with final Fmax <= 0.25 eV/A, `:106`;
  electronic: converged, or the converged static gives Fmax <= 0.05 eV/A, `:125-128`); static unreadable or SCF not
  converged; final structure fails `check_atoms`; a non-metal moment above 0.3 muB; `|dV| > 20 %` or angle change
  `> 10 deg` against the as-assembled CIF (`:140-148`).
- Spin solutions (`:174-210`): energies of the FM-start static and of the siblings at the same geometry. FM-start static
  not converged: `undetermined`, no label. Otherwise the lowest converged solution gives the label if it is more than
  1e-3 eV below the FM start; gap, edges, energy and moments are copied from it.
- Smearing differs between labels: tetrahedron for Cu and Zn4O statics with >= 4 k-points; Gaussian 0.01 eV otherwise. The
  parser does not check the "gap stable within 0.05 eV over the last 50 steps" rule of hand-stopped relaxations (README:135).

**`scripts/30_gap_occupation_check.py`** (needs Zenodo): gap of the 36 label runs with occupation thresholds 1e-8 and
0.5, from `vasprun.xml` -> `results/checks/gap_occupation_convention.csv`. All 36 labels reproduced; 7 have fractionally
occupied states; none crosses 0.5 or 1 eV. Gap at 1e-8 / at 0.5 (eV): `bcu__Fe-N350__short-F4` 0.0142 / 0.0059;
`cds__Fe-N355__short-F4` 0.0457 / 0.0326; `cds__Fe-N355__short-Nring1` 0.0351 / 0.0484; `cds__Co-N317__long-Nring1`
0.0260 / 0.0258; `cds__Fe-N355__long-H` 0.0884 / 0.0335; `cds__Fe-N355__long-Nring2` 0.0499 / 0.0377;
`cds__Fe-N355__short-H` 0.1650 / 0.0173.

**`scripts/31_review_checks.py`**: (1) metal moments of the 54 static runs of open-shell frameworks, classed NM (all below
0.15 muB), FM, AFM or "mixed" (M2 units unlike, or moments differing by 0.5 muB or more; `:90-125`) ->
`results/checks/spin_state_moments.csv`: 5 of 28 open-shell labels are mixed; (2) band edges of the 18 pool labels;
(3) batches allowed by the caps: 2,022 of 1,562,275, with 3, 4 or 5 hits (352, 1,079, 591), the selected one has 3;
(4) `pool_sensitivity.csv`; (5) model against the QMOF median of the metal (results in section 12).

**Raw VASP files in the repository** (tracked; all under `runs/`, none under `data/`, `results/`, `tests/`):

| File | Count | Where |
|---|---|---|
| `OUTCAR`, `vasprun.xml`, `DOSCAR`, `PROCAR`, `WAVECAR`, `CHGCAR`, `XDATCAR`, `POTCAR` | 0 | git-ignored |
| `OSZICAR` | 62 | relax 33 (iter0 17, iter1 8, iter2 8); static 23; static_bs 6 |
| `EIGENVAL` | 23 | static only: iter0 10, iter1 6, iter2 7 |
| `CONTCAR` | 41 | relax: iter0 21, iter1 8, iter2 8, restart folders 4; plus 2 `CONTCAR_round1_*` in `pool_completion` |
| `POSCAR` | 112 | iter0 29, iter1 17, iter2 18, pool_completion 18, magnetic_controls 19, restart folders 10, budget_control 1 |
| `INCAR`, `KPOINTS`, `POTCAR.spec` | 169 (+2 `INCAR.step1`), 169, 171 | every run folder |

- The relaxed geometry (`relax/CONTCAR`, equal to `static/POSCAR` where a static exists) is present for the 27 frameworks
  of iterations 0-2. For the 18 pool frameworks the repository holds inputs only.
- Zenodo only (README:213-218; DOI `10.5281/zenodo.25217915`; 9.8 GB; four archives): every `OUTCAR`, `vasprun.xml`,
  `DOSCAR`, and all outputs of the pool completion. The `EIGENVAL` of `static_bs/` was not collected.
- Check made here on the 23 `EIGENVAL` files (occupation > 1e-8): 22 give the tabulated gap of their run within 1e-4 eV;
  one does not (P2). The label run has its `EIGENVAL` in the repository for 15 of the 18 labels of iterations 0-2.

## 8. CHGNet pre-relaxation

**Settings** (`scripts/09_prerelax_chgnet.py`): `chgnet==0.4.2`, `CHGNet.load()` (model 0.3.0 according to the docstring),
`StructOptimizer(optimizer_class="FIRE", use_device="cpu")`, `relax(fmax=0.05, steps=1500, relax_cell=True)` (`:52-53,
:68-69, :79`); start = `data/catalogue/cifs/<name>.cif`.

**Archive** (`data/prerelaxed/`): 71 `<name>.vasp` with the relaxed geometry (cds 32, pcu 24, bcu 7, nbo 5, dia 3);
`prerelax_log.csv`, 71 rows: `name, n_atoms, source, fmax_initial, fmax_final` (eV/A), `steps, converged, vol_initial,
vol_final` (A^3), `vol_change_pct, compressed_bonds_initial, compressed_bonds_final, seconds` (all 71 `converged`;
`fmax_initial` 2.5-31.2 eV/A; `vol_change_pct` -12.4 to +9.3); `chgnet_vs_dft_volume_iter0.csv` (5 rows). Not archived:
trajectories, energies, angle changes. The initial geometry is the archived CIF named in `source`, so angle and cell-length
changes can be computed (done here; largest angle change 5.7 deg).

**Start geometry of each DFT relaxation** (volume of `runs/*/<name>/relax/POSCAR` compared with the CIF and the `.vasp`
file, tolerance 1e-4):
- As-assembled CIF, 5 frameworks, all of iteration 0: `pcu__Zn-N16__short-H` and `cds__Cu-N409__short-Nring1` (accepted; the
  latter is the only primary without a CHGNet structure), `cds__Zn-N153__short-H`, `pcu__Mn-N548__short-H`,
  `pcu__Mn-N548__short-Nring1` (the three collapses of iteration 0).
- CHGNet geometry, 40 frameworks: 6 of iteration 0 (first attempt from the CIF kept in `attempt1/`: the three M4 bcu,
  `cds__Cu-N409__short-NH2`, `dia__Ni-N649__short-NH2`, `nbo__Co-N317__short-F4`), the 8 of iteration 1, the 8 of
  iteration 2, the 18 of the pool completion.
- By start: CIF 5 (2 accepted, 3 structural failures); CHGNet 40 (34 accepted, 2 structural failures).

**Can one ask "does CHGNet anticipate the DFT structural failures" from the archive?** Yes, without running CHGNet: 44 of
the 45 primaries have a CHGNet log row and structure, and the DFT outcome with volume and angle change is in the DFT
tables (for the two rows with NaN: `label_reasons` and `runs/*/relax/CONTCAR`). Computed here (n = 44):

| Failure | DFT dV %, angle deg | CHGNet dV %, angle deg |
|---|---|---|
| `pcu__Mn-N548__short-H` | -51, 24.1 | -3.23, 1.81 |
| `pcu__Mn-N548__short-Nring1` | -49.0, 22.6 | +1.90, 4.19 |
| `cds__Zn-N153__short-H` | -14.8, 24.8 | -0.27, 0.10 |
| `bcu__Fe-N350__short-H` | -25, 5.4 | +0.62, 0.32 |
| `cds__Mn-N288__short-F4` | -20.9, 8.7 | +1.50, 0.15 |

- No failure shows a CHGNet volume change above 3.3 %. ROC-AUC of `|dV_CHGNet|` for structural failure 0.18 (the failures
  change less than the others, whose median is 4.3 %); of the CHGNet angle change 0.72, carried by the two `M3(CO2)6`
  frameworks. With 5 positives these values are descriptive only.
- Over the 35 accepted labels with a CHGNet structure: correlation of CHGNet and DFT volume change 0.75; DFT minus CHGNet
  -2.6 points on average; five of the six M4 bcu labels differ by -10 to -18 points.
- Limits: 3 of the 5 failures were DFT-started from the as-assembled geometry (start and failure confounded); pool DFT
  geometries and all DFT trajectories are only in Zenodo; one CHGNet model and one optimiser setting.

## 9. Compute cost

Both files: `iteration, job_id, structure, cluster, cores, start, wall_h, core_h, state, stages`; one row per SLURM job;
`core_h = cores * wall_h` within 0.64.

| File | Rows | Structures | Sum `core_h` | Sum `wall_h` | Clusters | States |
|---|---|---|---|---|---|---|
| `compute_log.csv` | 45 | 31 names (27 primaries, 4 `__afm*`) | 24,604 | 466.8 | Grace 23 (48 cores), FASTER 22 (64) | COMPLETED 26, TIMEOUT 19 |
| `pool_completion_compute_log.csv` | 33 | 18 | 13,400.1 | 279.2 | Grace 33 | COMPLETED 18, TIMEOUT 10, CANCELLED 5 |

`start` is cluster local time to the minute. `stages` (for example `relax+relax+static+static_bs`) is filled in the first
file and empty in the second, where four cancelled jobs have `cores = 0`. Per iteration 16,081 / 4,782 / 3,741 core-h.
`results/checks/cost_summary.csv`: 11,894 core-h (48.3 %) for the 9 frameworks without a label; 1,366.9 core-h per label.
No timing per stage or per ionic step is archived.

## 10. QC and catalogue

**`src/mofal/qc.py` and `scripts/02_generate_catalogue.py`**

| Check | Threshold | Source |
|---|---|---|
| any pair | < 0.70 A | `qc.py:34` |
| heavy-heavy or H-H pair | < 1.00 A (a heavy-H pair is only subject to 0.70 A) | `qc.py:35, 97-99` |
| bonds | ASE `natural_cutoffs(mult=1.20)` | `qc.py:37, 102` |
| connectivity | one connected component of the bond graph; no atom without a bond | `qc.py:104-106` |
| valence | every H has exactly 1 neighbour; every C has 2-4 non-metal neighbours | `qc.py:107-110` |
| non-bonded contact | pairs within 2.0 A, not in the PORMAKE bond list, closer than 0.80 x sum of covalent radii | `qc.py:112-123` |
| composition | atom counts equal `n_nodes * node + n_edges * edge` | `qc.py:125-127`, `02:68-72` |
| node RMSD; density; cell length; size | <= 0.30 A; 0.20-3.0 g cm^-3; >= 5 A; <= 600 atoms | `02:33-36` |

Result (`catalogue.csv`): 168 enumerated and built, 131 passed. Among the 37 rejected: density 18, heavy/H-H pair 16,
components 8, H valence 5, C valence 5, non-bonded contact 3, pair < 0.70 A 1 (`results/tables/table_S03_qc.csv`).

What a general library needs beyond this:
- One metal list. There are three: `qc.METALS` (42 symbols; lanthanides but not Mo, Ru, Rh, Pd, Pt, Au, Hg, W...),
  `features.METALS` (49), `pdos.METALS` (7). In `qc` a 4d/5d metal counts as a non-metal neighbour of C, and its moment
  would raise the radical flag.
- A test of periodic dimensionality (a connected 2D or 0D structure passes), and checks that work without PORMAKE objects
  (the last two of the table need them; "charge", item 7 of the docstring, is not implemented). `min_distance` is `inf`
  when no pair is closer than 1.2 A (24 passed rows).
- Compressed bonds are reported, not rejected (`qc.py:178-198`; limits C-C 1.30, C-O 1.18, C-N 1.25, C-H 0.98, N-H 0.95,
  C-F 1.28, O-H 0.90 A): 81 of 131 passed frameworks have one, 48 a C-C one, shortest bond 0.858 A.

**Catalogue encoding** (`src/mofal/catalogue.py`). `NODE_FAMILIES` (`:20-65`): family -> topologies and `(node_id, metal,
oxidation state, description)`.

| Family | Net | Nodes | Passed |
|---|---|---|---|
| `M3(CO2)6` | pcu | N548 Mn, N334 Fe, N491 Co, N382 Zn, N406 Mg | 27 |
| `Zn4O(CO2)6` | pcu | N16 Zn | 8 |
| `M2(CO2)4-paddlewheel` | nbo, cds | N288 Mn, N355 Fe, N317 Co, N409 Cu, N153 Zn | 26, 40 |
| `M2(CO2)4-tetrahedral` | dia | N398 Co, N649 Ni, N256 Zn | 15 |
| `M4(CO2)8` | bcu | N350 Fe, N35 Co | 15 |

- Oxidation state: the integer 2 for every node (`metal_ox_state`), a declared value checked against the anionic charge of
  the node (`data/pormake_audit/nodes.csv`: `implied_ox = 2.0` for the 16 nodes). `d_electrons` from `D_ELECTRONS_2PLUS`
  (`:81`). `open_shell` = metal in Ti-Cu (`:80`), a composition flag (91 open-shell, 40 closed-shell passed).
- Nodes are bare carboxylate clusters (for example `C4Cu2O8`): no axial ligand, solvent or counter-ion.
- `EDGES` (`:69-78`): `short-H` E14 (BDC), `short-NH2` E72, `short-F4` E228, `short-Nring1` E166, `long-H` E34 (BPDC),
  `long-F8` E145, `long-Nring1` E107, `long-Nring2` E35; with `linker_family`, `n_rings`, `substituent`. Edges are
  carboxylate-free spacers; the carboxylate C and O belong to the node. One node type and one edge type per framework.

## 11. Licences and citation

- **Code**: MIT, "Copyright (c) 2026 C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena" (`LICENSE`).
- **Data**: `LICENSE`, last paragraph: "Data files produced in this work (data/catalogue, data/al, data/dft, results) are
  released under ... CC-BY-4.0. QMOF data are subject to their original licence." README:241: "Code: MIT. Data produced in
  this work: CC-BY-4.0." Not named in the `LICENSE` list: `data/prerelaxed/`, `data/xtb/`, `data/pormake_audit/`, `runs/`;
  that README's sentence covers them is an **inference**, to be confirmed by the authors before redistribution.
- **`CITATION.cff`**: "If you use this code or data, please cite the article and this repository."; title, three authors,
  `license: MIT`, `version: "1.2"`. No DOI, no `preferred-citation`; the article is named in README:3-5 as a manuscript.
- **DOIs in the repository**: `10.5281/zenodo.25217915` (raw VASP outputs; README:216) and QMOF
  `10.6084/m9.figshare.13147324` (README:234); none for the repository itself. The Zenodo licence could not be read here.
- **Third-party content**: QMOF-derived fields (identifier, formula, PBE and HSE06 gaps, density, PLD, LCD, source DOI) in
  `data/xtb/*.csv`, `results/xtb/xtb_merged.csv`, `results/surrogate/qmof_holdout_predictions.csv`,
  `results/revision/routing_qmof_per_structure.csv`; PORMAKE identifiers and compositions in `data/pormake_audit/` and the
  catalogue. Their licences are not stated in the repository.

On the text of these files a third-party library may reuse and redistribute code of `src/` and `scripts/` under MIT,
keeping the copyright and permission notice, and may redistribute files of `data/catalogue`, `data/al`, `data/dft` and
`results` under CC-BY-4.0 with attribution (authors, title, source, licence, changes made). It must cite the article and
the repository as `CITATION.cff` asks, naming the tag or commit (the data tables are the same in `v1.0`, `v1.1`, `main`),
the Zenodo DOI when raw outputs are used, and Rosen et al. (Matter 2021; npj Comput. Mater. 2022) when anything derived
from QMOF is used (`data/external/README.md`). It may not redistribute POTCAR files (none are in the repository), and
should not redistribute the QMOF-derived tables without checking the original licence.

## 12. Cautions recorded by the authors

- **Prospective null result** (README:149-163, `docs/POOL_COMPLETION_PLAN.md`, `pool_summary.json`): 3 gaps below 0.5 eV in
  the selected batch against 3.08 expected at random (P = 0.69); below 1 eV, 4 against 5.85 (P = 0.99). Other ways of
  counting give P from 0.17 to 0.69; "in none of them does the batch beat random selection". Within the caps the batch is
  among the 17 % of allowed batches with the fewest hits. The comparison is not symmetric: the selected Fe2 NH2-BDC had one
  12 h period and no label, six pool frameworks had a second; different clusters; budget of 12,000 core-h exceeded (13,400).
- **Retrospective headline** (README:140-148): 13.35 hits against 4.65 expected (2.9 times), in a replay without failed
  runs or cost; 13.30 with the model kept fixed, so the enrichment is not a gain from retraining. Greedy and LCB find more.
- **Failures**: 9 of 27 frameworks gave no label and used 48.3 % of the core-hours (`cost_summary.csv`); "5 of 19" collapsed
  or sheared in iterations 0-1, "0 of 26" in the pool of iteration 2 (`results/checks/review_numbers.json`).
- **Spin states** (README:134): 5 of the 28 open-shell labels come from a state not uniform over the cell
  (`cds__Cu-N409__short-F4` 0.339 eV, `cds__Cu-N409__long-Nring2` 0.462, `cds__Co-N317__long-Nring1` 0.026,
  `cds__Fe-N355__short-H` 0.165, `bcu__Co-N35__short-F4` 0.533); "their gaps are probably not those of the uniform state".
  A high-spin Co2 state was not obtained; M4 bcu from the high-spin start only. Over the 13 labels taken from a
  broken-symmetry start, the label gap exceeds the FM-start gap by 0.07 to 0.74 eV, mean 0.54 eV (computed here).
- **Model accuracy** (`results/checks/error_summary.csv`, `results/revision/baseline_*.csv`): open-shell labels MAE
  0.233 eV (n = 13; bias +0.094; largest 0.566); Zn4O MAE 0.958 eV (n = 5; bias -0.958). The QMOF median of the metal gives
  0.302 eV on the open-shell labels and 0.400 against 0.434 eV on all 18. By metal: Co 0.058, Cu 0.227, Fe 0.457 eV. On the
  18 pool labels: model 0.370, metal median 0.377 eV; Spearman of the model within Fe, Co, Cu 0.04.
- **Uncertainty and generalisation** (`results/revision/`): 50 % of the 18 labels within 1 sigma, 83 % within 2 sigma (Zn4O
  0 % and 40 %); hold-out MAE 0.303 eV when the reduced formula is also in training (598 entries), 0.410 eV otherwise;
  leaving one metal out, MAE 0.39-0.54 eV and Spearman -0.03 to 0.26 for Mn, Fe, Co, Ni, Cu.
- **xTB**: the QMOF sample is stratified (40 % below 0.5 eV against 8 % of QMOF; `data/README.md`). Periodic against PBE
  (`xtb_summary.csv`): closed-shell MAE 0.40 eV, Spearman 0.90; open-shell 3d MAE 0.73 eV, Spearman 0.29. On the labels:
  Zn4O MAE 0.136 (DFT geometry), 0.225 (CHGNet), 0.427 eV (as assembled); open-shell 0.52-0.61 eV.
- **Occupations and PBE**: six Fe gaps change by 0.01 to 0.15 eV with an occupation threshold of 0.5 (README:136). For
  open-shell 3d QMOF entries the median HSE06 - PBE difference is 2.22 eV (`results/qmof_pbe_vs_hse06/by_shell.csv`).

## 13. Problems found in this audit

**P1. `xtb.gap()` on open-shell cells returns a spacing inside the singly occupied levels.** `thr = 0.5 * occ.max() = 1.0`
(`xtb.py:30`; also `xtb.py:82`, `scripts/13:56`). With a fixed `uhf` the singly occupied orbitals have occupations
1 +- 1e-6 (Fermi smearing), so the threshold divides them by rounding noise. Recomputed here on archived structures
(tblite 0.8.0):

| Structure | `uhf` | Singly occupied orbitals counted occupied / empty | `gap()` (eV) | Lowest empty - highest singly occupied (eV) |
|---|---|---|---|---|
| `cds__Cu-N409__short-F4`, CIF | 4 | 3 / 1 | 0.254 | 1.049 |
| same, CHGNet geometry | 4 | 2 / 2 | 0.029 | 0.679 |
| `cds__Fe-N355__short-F4`, CIF | 16 | 14 / 2 | 0.484 | 1.347 |
| `cds__Co-N317__short-F4`, CIF | 12 | 8 / 4 | 1.175 | 0.876 |
| `pcu__Zn-N16__short-H`, CIF | 0 | - | 2.862 | 2.862 |

The archived as-assembled gaps of the Fe, Co and Cu rows are 0.484, 1.174 and 0.239 eV: the archive holds the same
quantity. The same rule produced every archived value with `uhf > 0`, so none of them should be read as a defined frontier
gap (three cases verified; the rest follows from the code). Values with `uhf = 0` are not affected. The imposed high-spin
count also disagrees with DFT for the Co2 paddlewheels (non-magnetic labels; `uhf = 12` in xTB).

**P2. The DFT gap depends on the print precision of the occupations.** The 1e-8 rule is applied to `vasprun.xml`, which has
4 decimals, so the effective threshold is 5e-5. For the accepted label `bcu__Fe-N350__short-NH2` (0.0647 eV, no fractional
state in `gap_occupation_convention.csv`), the `EIGENVAL` of the same run (6 decimals, in the repository) has occupations
0.999995 and 1e-6 to 3e-6 at the edges: the literal 1e-8 rule gives 0.0023 eV; rounding to 4 decimals gives 0.0647 eV
again. `scripts/30` reads `vasprun.xml` and cannot show this. The 7 labels listed in section 7 have partly filled bands at
a Gaussian smearing of 0.01 eV (in `bcu__Fe-N350__short-F4`, states holding 0.69 and 0.37 electrons): their gaps of
0.01-0.17 eV separate partly filled from empty states.

**P3. Some labels are not at a relaxed geometry of the labelled state.** Eight accepted labels have `static_fmax` of
0.26-0.61 eV/A with `relax_fmax_final` of 0.03-0.11 (five Co2, three Cu2). For two of them the label is the FM-start static
itself (`cds__Co-N317__long-Nring1` 0.52, `cds__Co-N317__short-Nring1` 0.61 eV/A). For labels taken from a sibling run the
force at the labelled state is not recorded.

**P4. Acceptance exceptions are frequent.** 7 of 36 labels come from relaxations without ionic convergence (hand-stopped,
final Fmax 0.061-0.224 eV/A: iteration 0: 4; 1: 1; pool: 2); 2 pool labels were closed on one converged round; 1 label has
an unconverged last relaxation SCF accepted through the static force. Accepted volume changes reach -14.5 % and +10.9 %
against a limit of 20 % that was 10 % during iteration 0.

**P5. The published benchmark is not the production model.** Hold-out MAE 0.394 eV and R2 0.751 belong to one ExtraTrees
with 500 trees and `min_samples_leaf=1`; the surrogate is 5 x 300 trees with `min_samples_leaf=2`. Closest evaluation of the
production settings: one member out of fold (`results/revision/grouped_cv.csv`: MAE 0.416 random, 0.426 grouped).

**P6. Fragile feature definitions.** Four duplicated columns; Z and electronegativity statistics that skip elements absent
from a 28-element table; `+1` in three ratios; regex formula parser; two flags that depend on the primary metal only;
per-cell counts (`n_atoms`, `n_metals_total`, `hetero_atoms`, `vol_A3`) that depend on the choice of cell.

**P7. Training and prediction descriptors describe different kinds of structures.** QMOF rows are DFT-relaxed structures;
candidates are as-assembled, with PLD 2.7-3.6 A larger and density 9-29 % lower than QMOF entries of the same reduced
formula (section 3), and 88 of 131 below the 5 % density quantile of QMOF. MOF-5 is in QMOF (mean PBE gap 3.52 eV) and is
predicted at 2.37 eV. DFT labels enter training with as-assembled descriptors of structures whose volume then changed by
-14.5 to +10.9 %, as 6 to 18 unweighted rows among 20,372.

**P8. Selection code** (section 5): `N_topo` constant within a batch; same bonus for 0 and 1 label; non-stable sort without
tie-break; forced candidates bypass the caps and vanish silently when ineligible; silent under-filling; `scripts/06` uses
the present DFT table and overwrites the archive.

**P9. The replay does not test the prospective rule**: caps 2/2 without substituent cap, one member, no OOD term, no
eligibility rule, no forced candidate (`scripts/15:99-117`), against 3 or more / 2 / 3 and 4 / 2 / 4 prospectively.

**P10. Documentation against code and data.**
- `hpc/README.md`: collapse limit "10 %" and "12 h up to 160 atoms"; code: 20 % (`scripts/08:76`) and 100 atoms
  (`scripts/07:34`; the archived `walltime` files follow the code).
- `catalogue.py:4` cites `scripts/00_audit_pormake_bbs.py` (the file is `01_...`); `xtb.py:1` says "shared by scripts 13 and
  16", but script 13 has its own copies; `CITATION.cff` says version 1.2 without a tag, `mofal.__version__` 0.1.0.
- README:41 and `docs/RESULTS_MAP.md`: QMOF is not copied into the repository; QMOF-derived fields are (section 11).
  README:209-211 (OSZICAR and EIGENVAL of the runs are in the repository) does not hold for the pool completion.
- Two primary rows of `dft_results.csv` have NaN geometry changes whose values exist only as free text.

**P11. Reproducibility gaps.** No trained model, no descriptor table, six of ten OOD bounds not archived; QMOF version
identified only by its row count and DOI; cross-version identity of ExtraTrees untested (**inferred** risk); tblite version
changes closed-shell gaps by 0.01-0.03 eV (here 2.862 against 2.871 eV archived for MOF-5 as assembled); pool-label
structures and every `OUTCAR`/`vasprun.xml` are only in Zenodo; `scripts/23 --raw`, `30`, `31 --raw` were not run here.

**P12. Scope of the evidence.** 36 labels: 4 metals, 3 nets, 3 node families, 8 linkers, M(II) bare nodes, PBE-D3(BJ)
without U, two or three initial moments per framework; the labelled set is not a random sample of the catalogue.

## Appendix: checks run

Scratch scripts in `/tmp/claude-0/s/314411397848/scratchpad/audit/` (`q2*.py` counts, `q3.py` features, `q5*.py` selection,
`q6*.py` xTB, `q7*.py` EIGENVAL gaps, `q8*.py` CHGNet, `q9.py` cost, `q10.py` catalogue). `scripts/23_verify_archive.py` was
run with `python -B` (it only prints). `git status --short --ignored` in the reference repository is empty after the audit.
