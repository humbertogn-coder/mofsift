# P4-SEL and P4-COST: candidate selection, the study's rule as a preset, replay, retrospective comparison

Branch `feat/select` (from `dev/platform` at `f18e8aa`), working tree `/home/claude/work/wt/select`. Date 2026-12-24.
Nothing pushed. The reference repository `/home/claude/work/MOF_3D_Generator` was only read through `git archive`
(`git status --short --ignored` empty before and after; `HEAD` still `3cadf19`).

## Status

| Part | Status | Against what |
|---|---|---|
| A. Stage `select`: strategies, constraints, reasons, cost, config, command, export | TESTED on the branch | Unit tests with values worked out by hand; the walk against a transcription of `select_batch` of the reference on 300 random pools; command-line runs on four structures. Not: the output of the real `predict` stage (it does not exist on this branch) |
| A. Preset `mofal_acquisition` | VALIDATED | The archived rankings and batches of the three iterations of the study (part B) |
| B. Replay of the three historical batches | VALIDATED | `acquisition_ranking.csv`, `selected_batch.csv`, `selection_rules.json`, `predictions.csv` of `data/al/iter0..2`, tag v1.1 and `main`: pool, order and batch identical in all three iterations |
| C. Retrospective comparison on the completed pool | VALIDATED (numbers); the science is a null result | The numbers the study reports for the same pool (`results/pool_completion/pool_summary.json`, read by eye, not by the script): 3 against 3.08, P 0.688; 2,022 allowed batches with 352 / 1,079 / 591; greedy 4, LCB 5, score without caps 5. All re-derived |
| P4-COST. Cost column, budget, batch total | TESTED on the branch | Unit tests. No cost model was fitted or validated: mofsift ships no coefficients |

"After integration" is still to come: everything was run on this branch only.

## Files

Added:
- `src/mofsift/select/`: `__init__.py`, `config.py` (section `select`), `strategies.py` (the numerical functions),
  `batch.py` (the walk under caps, forced rows and budget), `cost.py`, `columns.py`, `stage.py`
- `benchmarks/mof45/replay_selection.py`, `benchmarks/mof45/selection_retrospective.py`
- `docs/candidate-selection.md`, `docs/data/selection_replay_mof45.json`, `docs/data/selection_retrospective_mof45.json`
  (both generated, committed, compared byte for byte by a `reference` test)
- `tests/select_helpers.py` (transcription of the reference selection as an oracle; a synthetic archive, clearly
  labelled), `tests/test_select_strategies.py` (12), `test_select_batch.py` (11), `test_select_stage.py` (26),
  `test_select_cli.py` (9), `test_select_replay.py` (9, 2 of them `reference`), `test_select_retrospective.py` (12, 1
  `reference`)

Shared files touched (all additive):

| File | Edit |
|---|---|
| `src/mofsift/config.py` | import of `SelectConfig`; field `select` on `Config` (2 lines) |
| `src/mofsift/io/tables.py` | `"select": "06_select.csv"` in `STAGE_FILES` |
| `src/mofsift/columns.py` | import of the select column table; its entries appended to `COLUMN_INFO` (7 lines) |
| `src/mofsift/docgen.py` | title of the column group `select` (1 line) |
| `src/mofsift/plan.py` | a `select` plan, listed only when enabled; `_filter_plan` no longer accepts `select_` columns (they are written after the filters) |
| `src/mofsift/runner.py` | `table_stages(cfg)`, `InvalidSelectionError`, `selection_lines`, `run_select`; `read_stage_metas`, `chain_warnings` and `run_export` use `table_stages`; `run_export` reads `06_select.csv` when the stage is enabled |
| `src/mofsift/cli.py` | `_do_select`, command `select`; `run` calls it when enabled; module docstring |
| `src/mofsift/templates.py` | a commented `select` block in the template of `mofsift init` |
| `CHANGELOG.md` | subsection `### Selection` under `[Unreleased]` |
| `docs/README.md`, `docs/migration.md` | one row in "The stages"; section `## Selection` |
| `docs/export.md`, `benchmarks/mof45/README.md` | five lines pointing to the new stage; two rows in the file table |
| `tests/test_columns.py` | `"select"` added to the set of column groups |
| generated | `docs/config.md`, `docs/columns.md`, `src/mofsift/schemas/config.schema.json`, `candidate.schema.json` |

Not touched: `pyproject.toml`, `README.md`, `docs/development/PROGRESS.md`, `describe/`, `qc/`, `chemistry/`.

## What was built

- **Strategies** (direction): `greedy` (given), `random` (min), `lcb` (min), `ucb` (max), `maxmin` (max), `pareto`
  (min), `weighted_sum` (min), `per_cost` (max), `mofal_acquisition` (min).
- **Constraints**: `batch_size`, `caps` (any number of columns), `forced` (first, counted, not tested),
  `forced_not_eligible`, `eligible` (filter language), `require_filter_pass`, `cost.budget`, `tie_break`.
- **Columns**: `select_selected`, `select_eligible`, `select_score`, `select_rank`, `select_batch_position`,
  `select_strategy`, `select_batch`, `select_reason`, `select_cost`, `select_cost_unit`, `select_status`,
  `select_skip_reason`.
- **Config keys** (`select.`): `enabled`, `strategy`, `batch_size`, `batch`, `column`, `direction`, `mean_column`,
  `spread_column`, `ood_column`, `kappa`, `seed`, `objectives[].{column, direction, weight}`, `normalisation`,
  `features`, `standardisation`, `acquisition.{alpha, beta, group_column, labels_per_group}`, `caps`, `forced`,
  `forced_not_eligible`, `eligible`, `require_filter_pass`, `tie_break`,
  `cost.{source, column, unit, coefficient, exponent, size_column, budget}`.
- **Command** `mofsift select CONFIG`: exit 0 done (a short batch is a warning); 1 when `05_filter.csv` is missing; 2
  when the section names a column or a row the table does not have, or a condition cannot be evaluated.

## Tests executed (Linux, Python 3.12, `PYTHONUNBUFFERED` unset)

| Command | Result |
|---|---|
| `pytest -q -m "not external and not relax"` | 985 passed, 10 skipped (the `reference` tests), 27 deselected, 104 s on the last of two runs. Baseline on `f18e8aa`: 906 passed, 7 skipped. The 79 new passes: 76 selection tests and 3 documentation tests of the new page |
| the same with `MOFSIFT_REFERENCE_REPO=/home/claude/work/MOF_3D_Generator` and `-m reference` | 10 passed (7 of P2-BENCH, 3 new), 57 s |
| `ruff check .`, `ruff format --check .` | clean |
| `/home/claude/work/tools/regen.sh` | no difference after the last change of a model or a column |
| `git -C /home/claude/work/MOF_3D_Generator status --short --ignored` | empty |

Not run: Python 3.11 and 3.13, the external tier, the `relax` tier, `python -m build`.

Measured, not tested: 20,000 rows on the development machine (2 shared cores, under load): `lcb` and `random` 0.15 s,
`weighted_sum` 0.24 s, `maxmin` with a batch of 50: 3.4 s, `pareto` with two objectives: 14.5 s.

## B. Replay: result

`python benchmarks/mof45/replay_selection.py --source <checkout>` (tag v1.1; the same at `main`):

| Iteration | Batch | Forced | Caps | Eligible | Pool | Order | Batch | Largest score difference (ranking / predictions) | Tied scores |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 11 | 2 | 3 / 2 / 3 | 131 of 131 | identical | identical | identical | 0 / 4.4e-16 | 0 |
| 1 | 8 | 1 | 4 / 2 / 4 | 42 of 120 | identical | identical | identical | 0 / 8.9e-16 | 0 |
| 2 | 8 | 0 | 4 / 2 / 4 | 26 of 112 | identical | identical | identical | 0 / 1.1e-16 | 0 |

- Compared: the set of eligible rows with the rows of `acquisition_ranking.csv`; the order by score with the order
  of that file; the batch with `selected_batch.csv` row for row (its `selection_rank` is 1..n in that order); the
  scores with `acquisition_score`, as doubles read digit for digit.
- From the columns of the archived ranking every score is bit-identical. From `predictions.csv` 100 / 34 / 23 scores
  are identical and the rest differ in the last digit, because `mu` and `sigma_tree` of that file differ from the
  ranking's columns by up to 4.4e-16 eV: the predictions file is not, to the bit, the table the ranking was computed
  from. Smallest difference between two scores of a ranking: 1.7e-6, 1.9e-4, 3.7e-3 eV.
- **Ties**: none in any of the three archived rankings. The unstable sort of the study never decided an order.
- Iteration 0: a cap per net of 3, 4, 5 or none gives the batch; 2 (the default of the code) does not.
- At `main` the label counts per net of `training_labels.csv` equal `n_topo_labels` for iterations 1 and 2.
- All 11, 8 and 8 rows of the batches are in the present DFT table, which is why the study's script, run today
  with `--dft`, would exclude them from the pool.
- Inputs: predictions and rules of the iteration, the batches of earlier iterations, `n_topo_labels`. No DFT result
  enters a selection.

## C. Retrospective comparison: numbers

Pool of iteration 2: 26 frameworks, 24 labels, 2 without (1 electronic, 1 wall time); 10 gaps below 0.5 eV, 19 below
1 eV; 17,141.1 core-hours, 1,526.0 on the two without a label. 9 of the 24 labels come from a spin sibling run.

| Rule, under the caps 4 / 2 / 4 | Rows | < 0.5 eV | < 1 eV | Labels | Without a label | Core-hours |
|---|---|---|---|---|---|---|
| `acquisition` (= the batch of the study) | 8 | 3 | 4 | 6 | 2 | 3,741 |
| `greedy_mean` | 8 | 3 | 5 | 7 | 1 | 4,114 |
| `lcb` | 6 | 3 | 4 | 6 | 0 | 3,735 |
| random batch within the caps (exact, 2,022 batches) | 8 | 4.12 | 5.30 | 7.30 | 0.70 | 3,877 (sd 429) |
| any 8 of the 26 (exact, 1,562,275 batches) | 8 | 3.08 | 5.85 | 7.38 | 0.62 | 5,274 (sd 1,062) |

- The study's number re-derived: 3 in the batch against 8 x 10 / 26 = 3.0769 expected; P(random >= 3) = 0.6879.
- Within the caps every allowed batch has 3, 4 or 5 frameworks below 0.5 eV (352, 1,079, 591 batches); the three
  rules all sit at the minimum. Both `bcu` Co frameworks are in every allowed batch, and every allowed batch has two
  frameworks of each of the four metals.
- `lcb` under the caps ends with 6 rows: the walk does not go back.
- Strategy `random` as the stage runs it (random order, walked): Monte Carlo, 20,000 draws, seed 20261224: 9.74 % of
  walks reach 8 rows (standard error 0.21 %); 6.727 rows (0.004); 2.441 below 0.5 eV (0.008).
- Without caps (never run by the study): `acquisition` 5, `greedy_mean` 4, `lcb` 5 below 0.5 eV; P(random >= 5) =
  0.108, P(random >= 4) = 0.352. `lcb`: 8 of 8 below 1 eV, P = 0.048, the smallest of twelve probabilities.
- **Conclusion: on this pool no selection rule is shown to do better than random selection.** The page says so and
  states the limits (one pool; predictions from a model trained with labels the same rule selected; the pool shaped by
  eligibility rules; outcomes and costs observed under two protocols; 9 labels from sibling runs; one label within
  0.1 eV of the threshold).

## Decisions and reasons

- **`select_status`**: `ok` for a row that was ranked or forced, `skipped` (with the reason) for a row that is not
  eligible or lacks a value. `select_selected` is false, not empty, for every row outside the batch once the stage ran.
- **Disabled stage called by name** (`mofsift select` with `enabled: false`): writes `06_select.csv` with every row
  `skipped` and empty select values, exit 0, as `filter` does without filters. `run` does not call it and `export`
  keeps reading `05_filter.csv`.
- **Enabled stage and export**: `export` reads `06_select.csv` and fails with a message when it is missing.
  `schema_version` stays 1.0.0: additive columns, which a reader of 1.x ignores (rule of `docs/releasing.md`).
- **The plan lists `select` only when enabled**: an existing test asserts the exact list of stages of the example
  config. For the same reason a filter cannot name a `select_` column (it would also be wrong: the filters run first).
- **A forced row that is not eligible is an error by default.** The code of the study leaves it out without a
  message; `forced_not_eligible: skip` does that and says so. A forced row needs a value in every capped column and,
  with a budget, a cost; otherwise the stage stops.
- **Budget**: a row that does not fit is passed over and the walk goes on (not: stop at the first that does not fit).
- **A missing value in a capped column** makes a row unrankable, like a missing score: a cap cannot be tested on it.
- **Ties** are exact equality of doubles; order = score, `tie_break` columns ascending, record ID.
- **`random`**: `numpy.random.default_rng(seed)` over the sorted record IDs, so the order of the file does not matter.
- **`maxmin`**: starts from the row closest to the centre (or from the forced rows); `select_score` is the distance at
  the moment of the pick; the rank is the batch order followed by the other rows by distance.
- **`pareto`**: the score is the number of the front; within a front the tie-break decides (no crowding distance).
- **`per_cost`** refuses a negative benefit.
- **No defaults that look measured**: no cost coefficients, no `batch_size`, no caps. `kappa` 1.0, `alpha` 0.3 and
  `beta` 0.5 are the constants of the study and are described as such.
- **`labels_per_group` is typed into the config.** mofsift has no label table yet (phase 5), and the study's script
  took these counts from the DFT table of the moment, which is what made its batches irreproducible later.
- **Preset against the code of the study**: same score to the bit, same walk; different where the code is silent: a
  row with a missing value is never ranked (the code would sort it last and could pick it), the order is total, a
  short batch is a warning.
- **Replay and comparison read tag v1.1**, like the benchmark manifest. The label cross-check needs `main`.
- **Three meanings of "random"** are reported separately; exact enumeration up to 5,000,000 batches (`--max-batches`),
  otherwise only the closed form and the Monte Carlo.
- **`tests/test_columns.py`**: the new group was added to the set the test enumerates; no assertion was removed.

## For the owner

1. Column names beyond the brief: `select_eligible`, `select_batch_position`, `select_cost`, `select_cost_unit`. The
   DFT package needs only `select_selected`.
2. The two result files in `docs/data/` hold framework names and numbers derived from `data/al` and from the
   manifest (CC BY 4.0), like the files of P2-BENCH whose licence boundary is still to be confirmed.
3. The walk is greedy and can end short under tight caps (`lcb` on the study's pool: 6 of 8). A fill step or a search
   for a full batch would be a change of method; it was not added.
4. `docs/export.md` and `benchmarks/mof45/README.md` got a few lines although they are not on the list of shared files.
5. The preset is named `mofal_acquisition` (after the package of the study), parallel to the feature preset `mofal_c`.

## Limitations

- Not run against the `predict` stage: the default column names follow the contract; the tests build their tables.
- One batch per run. Running the stage again replaces `06_select.csv`; the history of batches belongs to the
  campaign phase. Label counts for the preset are not updated from results.
- No batch-level optimisation, no model of correlations between candidates, no probability of failure in the cost.
- `pareto` is quadratic in the number of ranked rows.
- The variant of the study with the budget fixed beforehand (9 in the pool, 2.77 expected) was not re-derived: the
  script does not read the list of frameworks that would not have finished within the budget.
- The retrospective comparison is one pool with one outcome; see the limits in the page.

## Next steps

1. At integration: regenerate the generated files after the merge; check `run` with `predict` and `select` both
   enabled (`04a_predict.csv` before `filter` is the prediction engineer's wiring); confirm that `mofsift dft`
   reads `select_selected` from `06_select.csv`.
2. Mention `mofsift select` in the root `README.md` and in `docs/running.md` (not edited here).
3. Phase 6: batches as campaign snapshots, label counts taken from a label table of a stated date.
4. If the owner wants full batches under tight caps: a documented fill rule, tested against the 2,022 allowed
   batches of the study's pool.
