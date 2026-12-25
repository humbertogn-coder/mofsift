# Candidate selection

`mofsift select` chooses a batch of candidates, for example the frameworks to send to DFT next. It
is a stage of its own, after `filter`, and it is off unless the config turns it on.

**Selection is not filtering.** The filters say which rows satisfy your conditions
(`filter_pass`). The selection chooses a batch of a given size among those rows, under a
*strategy* (how rows are ranked) and *constraints* (caps per group, forced rows, a cost budget).
No row is removed: the choice, the rank and the reason are columns, and every row has a reason.

A selection rule is a way of spending a budget, not a prediction. Whether a rule finds more of
what you look for than random choice is an empirical question; on the one data set where it could
be checked, it did not ([below](#retrospective-comparison-on-the-completed-pool)).

## In short

```yaml
select:
  enabled: true
  strategy: lcb                 # mean - kappa * spread, lowest first
  mean_column: xtb_gap_closed_shell
  spread_column: my_spread      # any numeric column of the table
  batch_size: 8
  caps: {topology: 4, primary_metal: 2}
  eligible: ["n_atoms <= 160"]
```

```bash
mofsift select mofsift.yaml     # reads work/05_filter.csv, writes work/06_select.csv
mofsift run mofsift.yaml        # runs it after filter when select.enabled is true
```

The command reports what it did. For a table of four structures, one of which did not pass the
filters, with `strategy: greedy`, `batch_size: 2` and a cost:

```
select: 4 row(s): 2 of 2 selected for batch-1
    strategy greedy (maximise); 3 eligible, 3 ranked, 0 forced
    passed over: 0 by a cap, 0 by the budget; 1 left when the batch was full
    not considered: 1 not eligible, 0 with a missing value
    cost of the batch: 25 core_h; from 0.5 * n_atoms ** 2 (coefficients of the config)
  table: work/06_select.csv
```

The stage takes the names of the columns it uses from the config. It works on any numeric column:
a descriptor, a score, or the columns a prediction stage writes (`prediction`,
`prediction_uncertainty`, `prediction_sigma_tree`, `prediction_ood`, which are the defaults). A
column that is named and absent stops the stage with exit code 2 and a message that names it.

With `select.enabled: true`, `mofsift export` reads `06_select.csv`: the bundle holds the same rows
as before (those that pass the filters) with the select columns added. The bundle format is
unchanged (`schema_version` 1.0.0); the new columns are described in its column dictionary, and the
manifest lists what the stage reported under `stages`. A later step that prepares calculations
reads the boolean column `select_selected`.

## What happens to a row

1. **Eligibility.** A row with `filter_pass` false is not eligible (set
   `select.require_filter_pass: false` to change that). Nor is a row for which a condition of
   `select.eligible` is false or cannot be decided. The conditions are written in the
   [language of the filters](export.md).
2. **Values.** An eligible row that lacks a value the strategy needs, a value in a capped column,
   or (with a budget) a cost, is not ranked. **A missing value is never read as zero**: a row
   without a prediction is not the best row of a minimisation.
3. **Order.** The remaining rows are sorted by the score in the direction of the strategy, then by
   the columns of `select.tie_break` (ascending, missing last), then by the record ID. Two scores
   are tied only when they are the same floating-point number. The order is total, so the same
   table and config give the same batch, whatever the order of the rows in the file.
4. **Batch.** The forced rows are taken first. Then the rows are visited from the best to the
   worst; a row is passed over when a cap or the budget does not allow it, and the walk goes on. It
   stops when the batch is full.

The walk does not go back. Under tight caps it can end with fewer rows than asked for, although a
full batch that satisfies the caps exists (an example is [below](#the-rules-under-the-caps)). A
short batch is never filled silently: the command prints a warning and `select_reason` says which
cap stopped each row.

## Strategies

| `strategy` | Score | Best row | Columns it needs |
|---|---|---|---|
| `greedy` | the column | `direction`: `minimise` or `maximise` | `column` |
| `random` | a uniform number in [0, 1) | smallest | none |
| `lcb` | `mean - kappa * spread` | smallest | `mean_column`, `spread_column` |
| `ucb` | `mean + kappa * spread` | largest | `mean_column`, `spread_column` |
| `maxmin` | distance to the nearest row already chosen | largest | `features` |
| `pareto` | number of the non-dominated front | smallest | `objectives` (two or more) |
| `weighted_sum` | weighted mean of the scaled objectives | smallest | `objectives` |
| `per_cost` | `column / cost` | largest | `column`, and a [cost](#cost) |
| `mofal_acquisition` | `mean - kappa * spread - alpha / max(1, N_group) + beta * I_ood` | smallest | `mean_column`, `spread_column`, `ood_column`, `acquisition.group_column` |

Each strategy is one function of `mofsift.select.strategies` with the formula in its docstring.

- **`random`** draws the numbers with `numpy.random.default_rng(seed)` for the record IDs in sorted
  order, so the batch depends on the seed and on the set of eligible rows, not on the order of the
  file. `select.seed` overrides the `seed` at the top of the config.
- **`lcb`, `ucb`**: `kappa` defaults to 1. With `kappa: 0`, `lcb` is `greedy` on the mean, except
  that a row without a spread is still not ranked. The spread of an ensemble is not a calibrated
  uncertainty, so the bound is not a confidence limit in the statistical sense.
- **`maxmin`** (farthest-point selection) is the one strategy whose order depends on what was
  already chosen. Each feature is first scaled over the ranked rows (`standardisation`: `zscore`
  with the population standard deviation, `range`, or `none`); a constant feature contributes
  nothing. The first row is the one closest to the mean of the scaled features, unless forced rows
  are present, which then are the first reference. Every next row is the allowed row with the
  largest Euclidean distance to its nearest chosen row. `select_score` is that distance at the
  moment a row was taken (empty for the first row, which had nothing to be distant from) and, for
  the rows outside the batch, the distance to the nearest row of the batch.
- **`pareto`**: row a dominates row b when a is at least as good in every objective and better in
  one. Front 1 holds the rows that no row dominates, front 2 the rows only front 1 dominates, and
  so on. No scaling is needed. Within a front the order is the tie-break; name a column in
  `tie_break` to choose within fronts by something other than the record ID. The work grows with
  the square of the number of ranked rows.
- **`weighted_sum`**: each objective is turned so that smaller is better and scaled over the ranked
  rows (`normalisation`: `range` maps the best value to 0 and the worst to 1; `zscore`; `none`).
  The score is `sum(w * z) / sum(w)`. It depends on which rows are in the table: it ranks within
  one selection and is not a property of a row.
- **`per_cost`** needs a benefit that is better when larger and never negative (a probability, an
  expected improvement). A negative value stops the stage: its ratio would rank the more expensive
  of two equally bad rows first. Rows without a positive cost are not ranked.

```yaml
select:
  enabled: true
  strategy: weighted_sum
  batch_size: 10
  objectives:
    - {column: xtb_gap_closed_shell, direction: minimise, weight: 2}
    - {column: linker_sa, direction: minimise, weight: 1}
  normalisation: range
```

## Constraints

| Key | Meaning |
|---|---|
| `batch_size` | Rows to choose. Required when the stage is enabled |
| `caps` | Largest number of rows of the batch per value of a column, for any number of columns: `{topology: 4, primary_metal: 2}`. A row without a value in a capped column is not ranked |
| `forced` | Record IDs taken first, in the order given. They count toward the batch size, the caps and the budget, and they are **not tested** against the caps or the budget (as in the reference study). A forced row needs no score |
| `forced_not_eligible` | A forced row that is not eligible stops the stage (`error`, the default) or is left out with a reason (`skip`) |
| `eligible` | Conditions in the filter language; all must be true |
| `require_filter_pass` | `true` (default): rows that did not pass the filters are not eligible |
| `cost.budget` | Largest summed cost of the batch. A row that does not fit is passed over and the walk goes on to cheaper rows |
| `tie_break` | Columns compared when scores are equal; the record ID is always the last key |

## Columns and reasons

`06_select.csv` holds every row of `05_filter.csv` and these columns ([reference](columns.md)):

| Column | Content |
|---|---|
| `select_selected` | The row is in the batch. `false` for every other row; empty only when the stage is disabled |
| `select_eligible` | The row could have been chosen |
| `select_score`, `select_rank` | The score of the strategy and the position among the ranked rows (1 = best) |
| `select_batch_position` | The order in which the batch was taken: forced rows first |
| `select_strategy`, `select_batch` | The strategy, and the label of the batch (`select.batch`) for its rows |
| `select_reason` | Why, for every row (table below) |
| `select_cost`, `select_cost_unit` | The cost of the row and its unit, when a cost is configured |
| `select_status`, `select_skip_reason` | `ok` for a row that was ranked or forced; `skipped`, with the reason, for a row that was not eligible or lacks a value |

| `select_reason` | Meaning |
|---|---|
| `selected: rank 3 of 26` | Taken by its rank |
| `selected: forced (rank 12 of 26)` | Named in `forced`; the rank is given when the row has a score |
| `not selected: cap reached (metal = Fe: 2 of 2); rank 5 of 26` | Every cap that was full is named |
| `not selected: budget (cost 50 core_h, 30 of 100 core_h left); rank 2 of 5` | The cost did not fit |
| `not selected: the batch was full (8 of 8); rank 14 of 26` | The walk never reached the row |
| `not eligible: did not pass the filters; n_atoms <= 160 is false` | Every condition that failed |
| `not eligible: n_atoms <= 160 [missing: n_atoms]` | A condition that could not be decided |
| `not ranked: missing value in prediction_uncertainty` | A value the strategy needs is missing |
| `not selected: forced, but not eligible (...)` | With `forced_not_eligible: skip` |

`06_select.meta.json` records the settings, the counts, the rows of the batch, how many rows share
a score with another row, the use of each cap and the cost of the batch.

## Cost

```yaml
select:
  enabled: true
  batch_size: 8
  cost:
    source: power_law        # none | column | power_law
    coefficient: 0.002       # in the unit below; fitted to your own compute logs
    exponent: 2.5
    size_column: n_atoms
    unit: core_h
    budget: 12000
```

- `source: column` reads the cost from a column of the table. `source: power_law` computes
  `coefficient * size_column ** exponent`. **mofsift ships no coefficients**: how the cost of a
  calculation grows with the size of the cell depends on the code, the settings and the machine.
  The numbers in the example above are placeholders, not a measurement. Fit your own to compute
  logs of the same kind of calculation, with the failed and timed-out jobs included: in the
  reference study 9 of 45 frameworks gave no label and used 31 % of the core-hours.
- A row without a value in the source has no cost (an empty cell, never zero). Without a budget it
  can still be chosen; the batch total then leaves it out and the command says how many rows that
  concerns. With a budget, or with `per_cost`, such a row is not ranked.
- The cost of the batch is the sum over its rows, reported with its unit on the command line and
  in `06_select.meta.json`.

## The acquisition rule of the reference study

`strategy: mofal_acquisition` is the rule the study behind mofsift used to choose its three DFT
batches, kept as a compatibility preset so that those batches can be replayed. It is not
recommended over the other strategies; see the comparison below.

```
score = mu - kappa * sigma_tree - alpha / max(1, N_topology) + beta * I_ood      (lower is better)
```

with `kappa` 1.0, `alpha` 0.3 eV, `beta` 0.5 eV. `mu` is the predicted gap, `sigma_tree` the
standard deviation over all trees of the ensemble, `N_topology` the number of accepted DFT labels
already held for the net of the row, and `I_ood` 1 for a row outside the applicability domain.

```yaml
select:
  enabled: true
  strategy: mofal_acquisition
  batch_size: 8
  kappa: 1.0
  acquisition:
    alpha: 0.3
    beta: 0.5
    group_column: topology
    labels_per_group: {bcu: 4, cds: 4, pcu: 3}   # the counts of iteration 2 of the study
  caps: {topology: 4, primary_metal: 2}
```

Source: `src/mofal/acquisition.py` and `scripts/06_select_batch.py` of
[MOF_3D_Generator](https://github.com/humbertogn-coder/MOF_3D_Generator) (identical at the tags
v1.0, v1.1 and at `main` `3cadf19`). What the code does, with its lines, including what the formula
alone does not say:

| What | Where | In mofsift |
|---|---|---|
| The constants 1.0, 0.3, 0.5; default caps 2 per net, 2 per metal, 3 per substituent | `acquisition.py:17-18` | `kappa`, `acquisition.alpha`, `acquisition.beta`; caps have no default. The study used 3 / 2 / 3 and 4 / 2 / 4, not the defaults of its code |
| The score; `sigma` is `sigma_tree` unless `--sigma seed` is given | `acquisition.py:21-25`, `06:40, 76` | `spread_column`, default `prediction_sigma_tree` for this strategy. The operations are done in the same order, so the result is the same floating-point number |
| `max(1, N)`: a net with one label gets the same bonus as a net with none; a net that is not in the dictionary counts zero | `acquisition.py:23` | The same; `acquisition.labels_per_group` |
| `N_topology` is computed once from the label table and does not change while a batch is chosen | `06:54-59`, `acquisition.py:21` | The same: the counts are part of the config |
| Only accepted labels count toward `N_topology`, while every framework of the DFT table, accepted or not, leaves the pool | `06:57-60` | Counts in the config; the pool through `eligible` |
| Eligibility: excluded node families, excluded family:net:metal combinations, a largest cell (applied only when given and not zero) | `06:62-68` | Conditions in `eligible` |
| Sort by score, ascending, with pandas' default sort, which is not stable, and no second key | `acquisition.py:35` | A total order: score, `tie_break`, record ID |
| A row whose score is not a number is sorted last and can still be picked | `acquisition.py:35, 45-58` (behaviour of `sort_values`) | Never ranked; the reason names the missing column |
| Forced names first, in the order given; they count toward the caps and are not tested; a forced name that is not in the pool is left out without a message | `acquisition.py:36-44` | The same order and counting; a forced row that is not eligible is an error, or is left out with a reason (`forced_not_eligible: skip`) |
| A row is passed over when its net or its metal is at its cap, or its substituent when the table has that column | `acquisition.py:34, 50-53` | `caps`, for any columns |
| The walk stops at `n` and returns fewer rows without a message when the caps leave no more | `acquisition.py:46-47, 59` | A short batch is a warning |
| `selection_rank` is the order of picking (forced rows first), not the rank by score | `acquisition.py:60` | `select_batch_position`; the rank by score is `select_rank` |
| The script writes the settings, the ranking and the batch into `data/al/iter<k>/`, replacing what is there | `06:75-81` | The stage writes only its own table in the work folder |

## Replay of the three historical batches

`benchmarks/mof45/replay_selection.py` chooses the three batches of the study again with the
select stage, from the files archived in `data/al/iter0`, `iter1` and `iter2` of the reference
repository.

Running the study's own script again today would not give these batches. With `--dft` it removes
every framework of the *present* DFT table from the pool, and the batch itself is in that table
now (all 11, 8 and 8 rows; counted by the replay); it counts the labels of the present table; and
it overwrites the archived files. The replay therefore uses only what was known when each batch
was chosen, and writes nothing into the reference repository.

**Inputs of the replay of iteration k**: `predictions.csv` and `selection_rules.json` of that
iteration; the batches of the earlier iterations (the frameworks already sent to DFT); the label
counts per net recorded in the rules (`n_topo_labels`). No DFT result enters a selection.

**Two replays**, both with `mofsift.select.select_table` and the strategy `mofal_acquisition`:

- *from the ranking*: the archived `acquisition_ranking.csv` is the table (the eligible pool of
  that time); the score is computed again from its columns;
- *from the predictions*: the archived `predictions.csv` (all 131 candidates) is the table, and the
  pool is formed by eligibility conditions in the filter language: not already computed, and the
  rules of the iteration (for iteration 2: `node_family not in ['M3(CO2)6']`, three conditions of
  the form `not (node_family == ... and topology == ... and metal == ...)`, `n_atoms <= 160`).

**What "reproduced" means.** For both replays: (1) the set of eligible rows equals the rows of the
archived ranking; (2) the order of the rows by score equals the order of the archived ranking; (3)
the batch equals `selected_batch.csv` row for row, in the same order, which is the column
`selection_rank`. The scores are compared with the archived `acquisition_score` as floating-point
numbers read digit for digit from the files, and the largest difference is reported.

<!-- table:replay -->
| Iteration | Batch | Forced | Caps net / metal / substituent | Eligible | Pool | Order | Batch | Largest score difference, ranking / predictions | Tied scores |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 11 | 2 | 3 / 2 / 3 | 131 of 131 | identical | identical | identical | 0 / 4.44e-16 | 0 |
| 1 | 8 | 1 | 4 / 2 / 4 | 42 of 120 | identical | identical | identical | 0 / 8.88e-16 | 0 |
| 2 | 8 | 0 | 4 / 2 / 4 | 26 of 112 | identical | identical | identical | 0 / 1.11e-16 | 0 |

All three batches are reproduced exactly: iteration 0 (11 rows, 2 of them forced), iteration 1 (8
rows, 1 forced) and iteration 2 (8 rows, none forced). Details
([result file](data/selection_replay_mof45.json), tag v1.1 of the reference repository):

- **Scores.** Computed from the columns of the archived ranking, every score equals the archived
  one bit for bit (131, 42 and 26 rows). Computed from `predictions.csv`, 100 of 131, 34 of 42 and
  23 of 26 are identical and the others differ by at most 4.4e-16, 8.9e-16 and 1.1e-16 eV: `mu` and
  `sigma_tree` of the predictions file differ from the columns of the ranking file in the last
  digit (at most 4.4e-16 eV), so the predictions file is not, to the bit, the table the ranking was
  computed from. The smallest difference between two scores of one ranking is 1.7e-6 eV, so this
  cannot change an order.
- **Ties.** The study's sort was not stable and had no tie-break. No two rows of any of the three
  archived rankings have the same score (smallest differences 1.7e-6, 1.9e-4 and 3.7e-3 eV), so
  the order was never decided by the sort algorithm, and the tie-break of mofsift never acts.
- **The cap per net of iteration 0** was not recorded when the batch was chosen (its rules file was
  reconstructed later and stores 3). With 2 per metal and 3 per substituent, a cap of 3, 4 or 5
  per net, or none, gives the batch; 2, the default of the code, does not.
- **Label counts.** At `main` (`3cadf19`) the reference repository also archives the labels each
  model was trained with. Their counts per net equal `n_topo_labels` for iterations 1 and 2
  (bcu 3, cds 2, pcu 1; bcu 4, cds 4, pcu 3). Iteration 2 was chosen with 11 labels, although 12 of
  iterations 0 and 1 were accepted in the end: one was pending. Counts taken from the present DFT
  table would therefore differ from those the batch was chosen with.

This is a statement about the selection step: given the archived predictions, the rule and the
recorded settings give the archived batches. It is not a reproduction of the predictions, which
would need the training data, the model code and the library versions of the study.

```bash
python benchmarks/mof45/replay_selection.py --source MOF_3D_Generator --out replay
MOFSIFT_REFERENCE_REPO=$PWD/MOF_3D_Generator python -m pytest -m reference tests/test_select_replay.py
```

## Retrospective comparison on the completed pool

In its third iteration the study chose 8 of 26 eligible frameworks, and later computed the other
18 as well. For this one pool the outcome of every DFT calculation and its cost are known, so one
can ask what other rules would have selected from the same predictions under the same caps (at
most 4 per net, 2 per metal, 4 per substituent). `benchmarks/mof45/selection_retrospective.py`
does that with the select stage, the archived predictions of iteration 2 and the outcomes of the
[MOF45 benchmark](benchmarks.md) ([result file](data/selection_retrospective_mof45.json)).

**The pool.** 26 frameworks: 24 with an accepted gap and 2 without a label (one static calculation
that did not converge, one relaxation that did not finish in its wall time). 10 gaps are below
0.5 eV (6 of 7 Fe frameworks, 3 of 9 Co, 1 of 5 Cu, 0 of 5 Zn) and 19 below 1 eV. All jobs
together used 17,141 core-hours, 1,526 of them on the two frameworks without a label; failed and
timed-out jobs are counted in every number below.

**Random selection has three meanings here**, and they give different numbers:

- *any 8 of the 26* (1,562,275 batches; hypergeometric): the reference the study used;
- *a batch drawn uniformly from the batches that satisfy the caps*: 2,022 batches, 0.13 % of all,
  enumerated exactly. Four metals with a cap of 2 each leave exactly two frameworks per metal in a
  batch of 8, and the cap per net forces both `bcu` cobalt frameworks into every allowed batch.
  Every allowed batch therefore holds two Zn frameworks, whose gaps are near 3 eV;
- *the strategy `random`*: a random order walked under the caps, which is what the stage does.
  Because the walk does not go back, it usually ends short on this pool.

### The rules under the caps

<!-- table:strategies -->
| Rule | Rows | Gap < 0.5 eV | Gap < 1 eV | Labels | Without a label | Core-hours | Core-hours per label |
|---|---|---|---|---|---|---|---|
| `acquisition` | 8 | 3 | 4 | 6 | 2 | 3,741 | 624 |
| `greedy_mean` | 8 | 3 | 5 | 7 | 1 | 4,114 | 588 |
| `lcb` | 6 | 3 | 4 | 6 | 0 | 3,735 | 622 |
| random batch within the caps (mean of 2,022 batches) | 8 | 4.12 | 5.30 | 7.30 | 0.70 | 3,877 | |
| any 8 of the 26 (expectation) | 8 | 3.08 | 5.85 | 7.38 | 0.62 | 5,274 | |

<!-- table:within_caps -->
| Batches within the caps with this many frameworks below 0.5 eV | 3 | 4 | 5 |
|---|---|---|---|
| Number of batches | 352 | 1,079 | 591 |
| Share | 0.174 | 0.534 | 0.292 |

- **The prospective test of the study, derived again**: its batch (`acquisition`, reproduced here
  row for row) holds 3 frameworks below 0.5 eV, against 8 x 10 / 26 = 3.08 expected for any 8 of
  the 26; 68.8 % of all batches hold at least 3. Below 1 eV: 4 against 5.85 expected (98.6 % of all
  batches hold at least 4). Accepted labels: 6 against 7.38. These are the numbers the study
  reports. It is a null result.
- **Against batches that satisfy the same caps** the result is weaker still. Every one of the 2,022
  allowed batches holds at least 3 frameworks below 0.5 eV; the mean is 4.12, and 82.6 % hold
  more than 3. The batch of the study is among the 17.4 % of allowed batches with the fewest.
- **Greedy on the mean and the lower confidence bound do no better**: 3 each. `greedy_mean` obtains
  one more label and one more gap below 1 eV than `acquisition`, for 373 more core-hours.
- **`lcb` ends with 6 rows, not 8.** Its four best allowed rows are `cds` frameworks of Fe and Co;
  after them the `cds` cap is full, which excludes every Cu framework, and the Co cap is full,
  which excludes the two `bcu` frameworks. Only two Zn frameworks can follow. A full batch within
  the caps exists (2,022 of them), but the walk does not go back.
- **Frameworks without a label**: `acquisition` drew both of the pool, `greedy_mean` one, `lcb`
  none; a random allowed batch holds 0.70 on average.
- **Core-hours**: 3,741 for the batch of the study, 4,114 for `greedy_mean`; a random allowed batch
  costs 3,877 on average (standard deviation 429). None of the three is cheaper per label than
  another by more than 6 %.

The strategy `random` of the stage on this pool (Monte Carlo, 20,000 draws, seed 20261224):

<!-- table:walk -->
| Quantity | Mean | Standard error |
|---|---|---|
| Batches that reach 8 rows (share) | 0.0974 | 0.0021 |
| Rows in the batch | 6.727 | 0.004 |
| Gap < 0.5 eV | 2.441 | 0.008 |
| Gap < 1 eV | 4.268 | 0.005 |
| Labels | 6.268 | 0.005 |
| Core-hours | 3,760 | 4 |

Only about one walk in ten reaches 8 rows. Its mean number of low-gap frameworks is therefore
lower than that of a random allowed batch, for the trivial reason that it holds fewer rows. Under
caps as tight as these, compare rules on batches of the same size.

### The same rules without caps

What the rules would have chosen had no cap been in force; the study never ran these batches.

<!-- table:without_caps -->
| Rule | Rows | Gap < 0.5 eV | Gap < 1 eV | Labels | Without a label | Core-hours | Core-hours per label |
|---|---|---|---|---|---|---|---|
| `acquisition` | 8 | 5 | 7 | 7 | 1 | 6,647 | 950 |
| `greedy_mean` | 8 | 4 | 7 | 7 | 1 | 7,345 | 1,049 |
| `lcb` | 8 | 5 | 8 | 8 | 0 | 7,327 | 916 |

Without caps `acquisition` and `lcb` reach 5 frameworks below 0.5 eV and `greedy_mean` 4, against
3.08 expected. At random, 10.8 % of all batches hold 5 or more and 35.2 % hold 4 or more. `lcb`
would have taken 8 frameworks below 1 eV out of 8; 4.8 % of all batches do. That is the smallest of
the twelve probabilities this section computes (three rules, two thresholds, with and without
caps), on one pool: with twelve comparisons, one value near 0.05 is what chance alone produces.
These batches cost 6,647 to 7,345 core-hours, against 5,274 for an average batch: the rules prefer
the Fe and Co frameworks, which were the expensive ones.

**Conclusion.** On this pool no selection rule is shown to do better than random selection. Under
the caps that were in force, all three rules found 3 low-gap frameworks, fewer than an average
batch that satisfies the same caps (4.12) and as many as an average batch without caps (3.08).
Without caps the best rules would have found 5, which 1 random batch in 9 also does.

### Limits of this comparison

- **One pool, one outcome.** 26 frameworks, 4 metals, 3 nets. Every probability above describes
  the choice of a batch from this pool; none describes another pool, model or chemistry.
- **The predictions are not independent of the selection.** The model of iteration 2 was trained
  with 11 DFT labels that two earlier rounds of the `acquisition` rule had selected. The comparison
  cannot say what `greedy_mean` or `lcb` would have found had they chosen those rounds too.
- **The pool is what the eligibility rules of the study left**, and those rules were written after
  the failures of the first two rounds. No framework of the pool collapsed.
- **Outcomes and costs depend on how a framework was computed.** Every framework of the batch of
  the study had one job, on one cluster (64 cores; 468 core-hours per framework on average); the
  one that reached its 12-hour limit has no label. The other 18 ran later on another cluster (48
  cores; 745 core-hours on average), and six of them had two to four jobs. "Without a label" and
  "core-hours" are therefore not properties of a framework alone, and a what-if batch mixes the two
  protocols.
- **Labels.** 9 of the 24 labels of the pool are the gap of a spin sibling run (13 of the 36 of the
  whole benchmark), so they depend on which magnetic starts were tried. One label (0.462 eV) lies
  within 0.1 eV of the 0.5 eV threshold. Gaps near zero depend on the occupation rule: six Fe gaps
  of the benchmark change by 0.01 to 0.15 eV with another threshold. None of this moves a count by
  more than one, but one is the size of the differences between the rules.
- **Not derived again here**: the variant of the study in which the budget is fixed beforehand (9
  low-gap frameworks in the pool, 2.77 expected); it needs the list of frameworks that would not
  have finished within that budget, which this script does not read.

```bash
python benchmarks/mof45/selection_retrospective.py --source MOF_3D_Generator --out retrospective
```

## What a retrospective enrichment does and does not establish

A retrospective comparison takes labels that already exist and asks how many of the good ones a
rule would have picked. When the answer is "more than random", that is called enrichment.

It establishes that, **on those candidates and with those predictions**, the score orders the
labels better than chance. It does not establish that using the rule saves calculations:

- The labels exist because some rule selected them. If the same rule produced the training labels,
  the model and the rule are being tested on a set they shaped.
- A replay on labelled data has no failed calculations and no cost. In the reference study 9 of 45
  frameworks gave no label and used 31 % of the core-hours; a rule that prefers the candidates
  that fail looks good in a replay and bad in a campaign.
- The constraints of a real campaign (caps, eligibility rules, forced rows) are usually absent
  from the replay. Above, the same rule found 5 low-gap frameworks without caps and 3 with them.
- A replay is run after the outcome is known, and the rule, the threshold and the comparison can
  be chosen afterwards. Only a comparison fixed before the calculations is a test.

The reference study shows the difference. Its replay on a database of computed structures found
2.9 times as many low-gap entries as random selection; its prospective test, on the pool above,
found 3 where 3.08 are expected at random. mofsift reports the second number wherever it reports
the first, and makes no claim that a selection strategy reduces the number of calculations needed.

## Limitations

- The strategies rank by columns; they are only as good as those columns. A prediction far from
  its training data, or an xTB gap of an open-shell cell, is ranked like any other number.
- The caps are a heuristic for diversity. They can decide the content of a batch more than the
  score does (above, they fix which Co frameworks and how many Zn frameworks are chosen).
- The walk is greedy: it does not search for the best batch under the constraints and can end
  short. There is no batch-level optimisation and no model of the correlation between candidates.
- `pareto` takes time proportional to the square of the number of ranked rows (about 10 s for
  20,000 rows and two objectives on the development machine); `maxmin` to the number of rows times
  the square of the batch size (about 3 s for 20,000 rows and a batch of 50).
- The cost model is a power law of one column with coefficients you provide, or a column. There is
  no model of the probability that a calculation fails.
- The stage chooses one batch. Label counts for `mofal_acquisition` are typed into the config;
  nothing updates them from results.
