# P2-BENCH: reference benchmark MOF45 and validation of the pre-relaxation

Branch `feat/bench` (from `dev/platform` at `17a5e3b`). Date 2026-12-24. Nothing pushed. The reference repository
`/home/claude/work/MOF_3D_Generator` was only read (`git status --short` empty before and after; `HEAD` still `3cadf19`).

## Status

| Part | Status | Against what |
|---|---|---|
| A. Import, manifest, schema, committed manifest and table | TESTED on the branch; VALIDATED | A new import of tag v1.1 of the real checkout gives the committed `manifest.json` and `frameworks.csv` byte for byte; the counts equal those the audit derived independently |
| B. CHGNet validation, result file, `docs/relaxation-validation.md` | TESTED on the branch; VALIDATED | The archived CHGNet structures and logs of the study; the analysis of the real checkout reproduces the committed result file byte for byte |
| C. Electronic benchmark (statistics, preparation, documentation) | TESTED on synthetic data; **not run on the benchmark** | Unit tests with values worked out by hand; the chain prepare, generate, qc, describe, compare was exercised on four structures only |

"After integration" is still to come: the core tier was run on this branch, not on `dev/platform` with the other packages.

## Files added

- `benchmarks/mof45/import_mof45.py`, `manifest.schema.json`, `manifest.json` (generated, committed), `frameworks.csv`
  (generated, committed), `README.md`, `.gitignore`
- `benchmarks/mof45/chgnet_validation.py`, `mof45_stats.py`, `xtb_benchmark.py`, `prepare_xtb_benchmark.py`
- `docs/benchmarks.md`, `docs/relaxation-validation.md`, `docs/data/relaxation_validation_mof45.json` (generated, committed)
- `tests/bench_helpers.py` (synthetic reference tree, clearly labelled), `tests/test_bench_import.py` (40 tests, 5 of
  them `reference`), `tests/test_bench_chgnet.py` (18, 1 `reference`), `tests/test_bench_xtb.py` (15, 1 `reference`)

Shared files touched: `pyproject.toml` (marker `reference`; `benchmarks` in the sdist list), `docs/README.md` (two
rows in "Judge the numbers"), `CHANGELOG.md` (block `<!-- P2-BENCH -->` under `[Unreleased]`). Nothing under
`src/mofsift/` was changed.

## Tests executed (Linux, Python 3.12, `PYTHONUNBUFFERED` unset)

| Command | Result |
|---|---|
| `pytest -q -m "not external and not relax"` | 571 passed, 7 skipped (the `reference` tests), 21 deselected; baseline before the change 499 passed. The 72 new passes are 66 benchmark tests and 6 documentation tests of the two new pages |
| the same with `MOFSIFT_REFERENCE_REPO=/home/claude/work/MOF_3D_Generator` and `-m reference` | 7 passed, 592 deselected |
| `ruff check .` and `ruff format --check .` | clean (123 files) |
| `git -C /home/claude/work/MOF_3D_Generator status --short` | empty |

Not run: Python 3.11 and 3.13, the external tier, `python -m build`.

## Verified counts (computed by the import from the source files, tag v1.1)

- 45 primary frameworks; 36 accepted labels; 9 without a label; 25 spin-sensitivity runs, belonging to 23 frameworks.
- Split: iteration 0, 1, 2 and pool completion: 11 / 8 / 8 / 18 frameworks; 6 / 6 / 6 / 18 labels; 4 / 3 / 3 / 15 spin runs.
- 13 labels are the gap of a spin-sensitivity run (`afm2-start` 2, `afmbs-start` 11); 9 labels have a second solution and
  keep the first; 14 have one run only.
- Failure classes: structural 5, electronic 3, wall time 1, other 0.
- DFT started from the as-assembled structure 5, from the CHGNet structure 40 (the input file has the SHA-256 of the
  archived one); 6 frameworks have an earlier attempt from the as-assembled structure.
- 44 CHGNet structures; 27 final DFT geometries in the repository (none for the 18 pool frameworks).
- Cost: 38,004.1 core-hours in all; 11,894.0 on the nine without a label (structural 5,760.0; electronic 5,366.0;
  wall time 768.0).
- v1.0, v1.1 and `main` (`3cadf19`) give the same 45 records. The manifests differ only in the commit and in the checksum
  of `results/final/table_excluded.csv` (v1.0 prints fewer digits) and of `CITATION.cff` (`main`: version and date).

## Main numbers of the CHGNet analysis (n = 44 with an archive: 5 positives, 35 negatives, 3 + 1 separate)

- `relax_pass` (the rule of mofsift) is true for all 44. TP 0, FP 0, FN 5, TN 35; recall 0/5 = 0.00 (95 % interval 0.00 to
  0.52); retention 44/44; core-hours avoided 0 of 5,760.0. The same for the 20 % and 10 degree limits, the 5 degree limit,
  the repeated structural checks and the convergence flag. The 10 % volume limit flags three accepted frameworks and no
  failure.
- The failures changed volume by at most 3.23 % under CHGNet, the accepted frameworks by up to 12.44 %; ROC-AUC of the
  absolute volume change 0.15.
- `metal_coordination_changed` (bond factor 1.20): TP 4, FP 2, FN 1, TN 33; recall 4/5 = 0.80 (0.28 to 0.99); false-rejection
  rate 2/35 = 0.06 (0.01 to 0.19); retention 37/44; would have avoided 4,224.0 core-hours and removed two accepted labels,
  both below 0.5 eV. `bond_graph_changed`: TP 4, FP 4. With bond factors 1.10 to 1.30 the first flags 2 to 4 of the 5
  failures and 2 to 13 of the 35 accepted frameworks.
- By DFT start: of the 2 failures started from the CHGNet structure, `relax_pass` flags 0 and the bond criteria 1.
- Conclusion written in the page: on this data set the pre-relaxation, used as mofsift uses it, did not anticipate the
  collapses; the coordination criterion is an observation that depends on the definition of a bond and on three node
  blocks, not a validated screen. This refines constraint C4, which stays true.

## Decisions and reasons

- **Default commit v1.1 (`5c27865`)**: the released state the study cites. The files are read from the git objects
  (`git archive`, `GIT_OPTIONAL_LOCKS=0`), so the checkout may be at any commit and is never written; converted line
  endings cannot change a checksum. `--worktree` exists for a folder without git history and verifies the files against
  the commit by blob hash.
- **Licence boundary** (decision D9, open question 2): committed are the script, the schema, and a manifest and a table
  derived from the CC BY 4.0 tables, with attribution and the list of changes; structure files are referenced by path and
  SHA-256; numbers computed from `runs/` and `data/prerelaxed/` go to `geometry_changes.json` and `chgnet_criteria.csv`,
  which are generated and git-ignored.
- **Two items do come from the unnamed folders and are committed** (the brief asks for both; the owner should confirm):
  the category "DFT started from the as-assembled or the CHGNet structure" in the manifest, and in the result file of
  the validation the aggregate counts plus the CHGNet volume and angle change of the five failures.
- **Failure class** is the outcome category of `results/final/table_excluded.csv`, accepted only when a second record of
  the source agrees (reasons of the DFT table; for the wall-time class, jobs that all ended in `TIMEOUT`). An unknown
  category becomes `other`. Two electronic failures also say "excluded for cost"; the manifest keeps that as a flag.
- **Positives and negatives**: structural failure against accepted label; electronic failures and the wall-time
  exclusion are neither and get their own columns.
- **`relax_pass` is restated** in the validation script on top of `mofsift.qc.check_atoms` with the thresholds written
  out, so that the script does not depend on modules other engineers are changing; a test compares it with
  `mofsift.describe.relax.assess` and skips with a message if that function changes its signature.
- **Bond criteria**: the bond definition of the structural checks (factor 1.20), fixed before looking; the dependence on
  the factor is reported, not optimised.
- **Electronic benchmark**: no statistic across geometries or across shell classes (by the number of unpaired electrons
  of the calculation) unless `--pool-shells` is given; minimum rows 5 (errors) and 8 (rank statistics).
- **Manifest numbers are rounded** (gaps 6 decimals, energies 8) to remove float artefacts of the source tables.

## Outstanding limitations

- The electronic benchmark has not been run. Its default columns are the legacy `xtb_gap`, `xtb_unpaired_electrons` and
  `describe_xtb_status`; the new xTB columns of P1-XTB have to be named on the command line.
- A change of `check_atoms` by another package (dimensionality, valence rule) can change `qc_recheck_failed` and
  `relax_pass` on the archived structures. The `reference` test then fails: regenerate the result file and the page
  (`chgnet_validation.py --out docs/data --markdown`) and say so in the changelog.
- The rule of mofsift was evaluated on structures relaxed by the script of the study, not by `describe.relax`; no
  relaxation was run.
- The Zenodo archive was not reachable: pool-completion DFT geometries are absent and the DOI in the manifest is the one
  the README of the reference states, unverified.
- `docs/relax.md` and `docs/limitations.md` do not link to the validation page yet (not edited, to avoid conflicts).
- The article of the study has no journal reference in the repository; the citation names it as a manuscript.

## Next steps

1. Run the electronic benchmark (about 89 xTB calculations, the largest cell 304 atoms):
   `python benchmarks/mof45/prepare_xtb_benchmark.py --source <checkout> --out mof45_xtb --geometry as_assembled
   prerelaxed_chgnet`; in each of the two folders `mofsift generate mofsift.yaml`, `mofsift qc mofsift.yaml`,
   `mofsift describe mofsift.yaml`; then `python benchmarks/mof45/xtb_benchmark.py --table .../03_describe.csv
   --mapping .../id_map.csv` (both pairs) `--columns xtb_gap <new columns> --out xtb_benchmark.json`. Commit the result
   file and a page, with a test that ties them, as for the relaxation.
2. Owner: confirm the licence boundary and the final name of the benchmark.
3. After P2-RELAX: relax the 45 as-assembled structures with `describe.relax` itself (needs chgnet and about an hour of
   CPU) and repeat the validation on mofsift's own output.
4. Link the validation page from `docs/relax.md` and `docs/limitations.md` at integration.
