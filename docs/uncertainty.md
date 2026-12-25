# Spreads, intervals and applicability

Next to a prediction mofsift writes up to four kinds of information. They answer different
questions, and none of them is the probability that the prediction is right.

| Column | What it is | What it is not |
|---|---|---|
| `prediction_sigma_tree` | How much the trees of the ensemble disagree on this row | An error bar, until its coverage has been measured on data the model has not seen |
| `prediction_sigma_seed` | How much the prediction depends on the random seed | The uncertainty of the prediction: it is much smaller than the errors |
| `prediction_lower`, `prediction_upper` | An interval with a stated coverage **for rows drawn like the calibration rows** | A statement about one row, a subgroup, or rows of another kind |
| `prediction_ood` | Whether the row looks unusual for the training set in a simple, stated sense | A verdict that the prediction is wrong, or that a row without the flag is predicted well |

How to train a model and get these columns is on [machine-learning.md](machine-learning.md).

## The two spreads

An ensemble is a list of members; each member is a forest, and the members differ by their seed
only. With `t[m][j]` the prediction of tree `j` of member `m` for one row:

- `prediction` is the mean over the members of the member means (the member mean is the mean
  over its trees);
- `prediction_sigma_tree` is the population standard deviation of **all** tree predictions of
  all members pooled (1,500 values for the preset `mofal_extra_trees`). It mixes the variation
  between trees with the variation between seeds and is dominated by the former;
- `prediction_sigma_seed` is the population standard deviation of the member means (5 values
  for the preset).

These are the definitions of the reference study (`src/mofal/surrogate.py`, lines 26 to 43).
The two answer different questions and are kept apart: if the trees were independent,
`sigma_seed` would be about `sigma_tree` divided by the square root of the number of trees per
member, an order of magnitude smaller. A number that merged them would hide which of the two
moved. A spread that cannot be computed is empty, not zero: `sigma_seed` of a single member,
both spreads of a baseline model.

`prediction_uncertainty` is the spread a decision rule may use, with its kind in
`prediction_uncertainty_kind` (`tree_spread`: it is `sigma_tree`). It exists so that a selection
rule can name one column; it adds no information.

**Neither spread is a calibrated uncertainty.** A spread says how much the pieces of a model
disagree. Whether the true value lies within one or two spreads of the prediction is an empirical
question about a particular kind of row, and it has to be measured on labelled rows of that
kind (`mofsift evaluate` reports it; an example with real data is [below](#what-the-archived-predictions-of-the-reference-study-show)).
A tree ensemble that has seen nothing like a row can be unanimous and wrong.

## Conformal intervals

**Method** (split conformal prediction). Part of the labelled rows, the calibration set, is kept
apart from training. For each of its `n` rows the absolute residual `|label - prediction|` of
the model that never saw the row is computed. The interval of a new row is
`prediction -/+ q`, where `q` is the `k`-th smallest residual with `k = ceil((n + 1) * level)`.

`split_normalised` divides each residual by `max(sigma_tree, floor)` and multiplies `q` by the
same quantity for the new row, so the interval is wider where the trees disagree. The floor is
fixed before calibration (one thousandth of the standard deviation of the training targets), so
that a row on which all trees agree does not get an interval of zero width. The guarantee below
is the same for both methods; the normalised one is useful only if the spread carries
information about the error, which has to be checked.

**The calibration set can be too small.** If `k` is larger than `n`, the quantile does not
exist. `n` must be at least `level / (1 - level)`: 9 rows for 0.90, 19 for 0.95, 99 for 0.99.
mofsift then gives no interval and says why:
`no interval: the calibration set (28 rows) is too small for level 0.99: the finite-sample quantile needs at least 99 rows`.

**What is guaranteed.** If the calibration rows and the new row are *exchangeable* (drawn in the
same way, so that any order of them is as likely as any other), the interval contains the true
value with probability at least `level`. The probability is over calibration sets and new rows
together. It is not a statement about a single row, and it need not hold within a subgroup: an
interval that covers 90 % of all rows can cover 99 % of one metal and 60 % of another.

**When the guarantee does not apply.** Whenever the new rows are not drawn like the calibration
rows. In the use this package is made for, that is the normal case:

- a model calibrated on a database of synthesised, DFT-relaxed frameworks and applied to
  hypothetical, as-assembled ones;
- a model calibrated on some metals, nets or linkers and applied to others;
- a model calibrated on rows that were available and applied to rows that were chosen because
  the model liked them.

Nothing in the calibration can reveal this. Only labels of the new kind of row can, and that is
what `mofsift evaluate` measures: the fraction of labels inside their interval, with the number
of rows and an exact binomial (Clopper-Pearson) interval. The synthetic example of
[machine-learning.md](machine-learning.md#worked-example-on-synthetic-data) shows the size of
the effect when a group is left out: 265 of 360 labels covered at a nominal level of 0.9.

`prediction_interval_level` is therefore called the *nominal* level. Read
`prediction_lower` and `prediction_upper` together with `prediction_ood`, and trust a coverage
only where it was measured.

## Applicability

A flag with a reason. It never removes a row and never changes a prediction; what to do with it
is decided by a filter or a selection rule.

**`mofal_range`**, the rule of the reference study (`src/mofal/surrogate.py`, lines 17, 18 and
59 to 71): for each of `density`, `PLD_A`, `n_atoms`, `metal_frac` and `C_per_atom` the range is
the 5 % and the 95 % quantile of the training rows (linear interpolation). A row is out of
domain when **any** of the five lies outside its range; a value equal to a bound is inside. The
reason lists the violated bounds with two decimals, in the study's format:
`mofal_range: density<0.58;PLD_A>9.88`. The bounds are stored in the model card.

By construction up to 10 % of the training rows fall outside each of the five ranges, so the flag
means "unusual for the training set in one of five descriptors" and nothing more. In the
reference study 89 of the 131 candidates were flagged, 88 of them by a density below the 5 %
quantile of the training database: the as-assembled candidates were less dense than the relaxed
database structures.

**`zscore_distance`**, a generic check on all features: the root mean square of the standardised
deviations from the training mean, compared with the 99 % quantile of the same distance over the
training rows. A feature that is constant in the training set has no scale; a row that differs
in it is flagged for that reason. The reason names the three features with the largest
deviation. The distance treats the training set as one cloud and knows nothing about the model:
a coarse check, useful for elements or sizes the training set never had.

If a feature of the rule is missing for a row (possible with `on_missing_feature: impute`) and no
other feature puts the row outside, the flag is empty and the reason says that it was not
assessed. The study's code counted a missing descriptor as inside.

## The reliability column

`prediction_reliability` puts status, applicability and interval into one category. The first
row of the table that applies gives the category; `prediction_reliability_reason` says why.

| Category | Condition |
|---|---|
| `not_predicted` | `predict_status` is not `ok` |
| `imputed_inputs` | predicted from at least one imputed feature |
| `out_of_domain` | predicted; `prediction_ood` is true |
| `domain_not_assessed` | predicted; no applicability rule was applied, or it had no answer |
| `in_domain_no_interval` | predicted, not flagged, no interval (no calibration, or too small for the level) |
| `in_domain_with_interval` | predicted, not flagged, with an interval |

The categories say what is known about a row. They are not a scale of accuracy, and
`in_domain_with_interval` does not mean that the prediction is right: on the data of the
[next section](#what-the-archived-predictions-of-the-reference-study-show) the errors of
flagged and unflagged labels could not be told apart.

## What none of them is

- Not a probability that a framework has a low gap, is stable or can be made.
- Not transferable: a coverage or an error measured on one kind of row says nothing about
  another kind.
- Not a substitute for a label. The only way to learn how a model does on hypothetical
  frameworks is to compute some of them, including ones the model did not favour.

## What the archived predictions of the reference study show

The reference study (MOF_3D_Generator) archived the predictions of its four surrogate models for
all 131 candidates, with both spreads and the applicability flag, and the DFT labels each model
had been trained with. Against the 36 accepted DFT gaps of the
[MOF45 benchmark](benchmarks.md) this allows a retrospective evaluation without training
anything. It is the only evaluation on real data in this documentation.

```bash
python benchmarks/mof45/surrogate_evaluation.py --source /path/to/MOF_3D_Generator --out results/
```

The result file is `docs/data/surrogate_evaluation_mof45.json` (derived from `data/al` and
`data/dft` of the reference at commit `3cadf19`, CC BY 4.0; cite the study as
[benchmarks.md](benchmarks.md#licence-and-citation) says). Intervals are 95 % percentile
bootstrap intervals over labels, exact binomial for proportions; no statistic is computed from
fewer than 10 labels. Errors are predicted minus label, in eV.

**Read this first.**

- The labels are 36: Co 12, Fe 9, Zn 8, Cu 7; 3 nets, 8 linkers; PBE-D3(BJ) gaps
  without a Hubbard U of frameworks with bare M(II) carboxylate nodes.
- The labelled frameworks were **chosen**: by the acquisition rule, by hand, or by the pool
  completion of the last batch. They are not a random sample of the 131 candidates, and every
  number below is conditional on that choice.
- 13 of the 36 gaps are those of a spin sibling run (another start of the
  magnetic moments). 7 labels lie below 0.1 eV, where the gap depends on the
  occupation convention of the parser.
- "Not in training" refers to the DFT labels of the study. Model 0 was trained on the QMOF
  database alone, which holds relaxed structures of synthesised MOFs, some of them the same
  frameworks as the candidates.
- The comparisons share labels and are not independent of each other.

### Error of each model on labels it was not trained with

<!-- table:errors -->
| Model | DFT labels in training | Labels evaluated | MAE (eV) | Signed error (eV) | Spearman |
|---|---|---|---|---|---|
| iteration 0 | 0 | 36 | 0.417 (0.312 to 0.532) | -0.100 (-0.281 to 0.064) | 0.58 (0.26 to 0.80) |
| iteration 1 | 6 | 30 | 0.396 (0.282 to 0.525) | -0.096 (-0.288 to 0.087) | 0.67 (0.34 to 0.87) |
| iteration 2 | 11 | 25 | 0.382 (0.266 to 0.499) | -0.080 (-0.269 to 0.114) | 0.57 (0.17 to 0.84) |
| iteration 3 | 18 | 18 | 0.369 (0.248 to 0.501) | -0.001 (-0.208 to 0.209) | 0.45 (-0.11 to 0.82) |

"Gap below a threshold" as a yes/no question, on the same labels:

<!-- table:low_gap -->
| Model | Threshold (eV) | Labels | Below (label) | Below (prediction) | Recall | Precision |
|---|---|---|---|---|---|---|
| iteration 0 | 0.5 | 36 | 15 | 9 | 4 of 15 (0.08 to 0.55) | 4 of 9 (0.14 to 0.79) |
| iteration 0 | 1 | 36 | 28 | 28 | 28 of 28 (0.88 to 1.00) | 28 of 28 (0.88 to 1.00) |
| iteration 1 | 0.5 | 30 | 13 | 6 | 4 of 13 (0.09 to 0.61) | 4 of 6 (0.22 to 0.96) |
| iteration 1 | 1 | 30 | 23 | 23 | 23 of 23 (0.85 to 1.00) | 23 of 23 (0.85 to 1.00) |
| iteration 2 | 0.5 | 25 | 10 | 6 | 3 of 10 (0.07 to 0.65) | 3 of 6 (0.12 to 0.88) |
| iteration 2 | 1 | 25 | 20 | 20 | 20 of 20 (0.83 to 1.00) | 20 of 20 (0.83 to 1.00) |
| iteration 3 | 0.5 | 18 | 7 | 4 | 1 of 7 (0.00 to 0.58) | 1 of 4 (0.01 to 0.81) |
| iteration 3 | 1 | 18 | 15 | 15 | 15 of 15 (0.78 to 1.00) | 15 of 15 (0.78 to 1.00) |

All eight zinc labels lie above 2.5 eV and the other 28 labels below 1 eV, so the threshold of
1 eV separates the zinc frameworks from the rest; every model does that. At 0.5 eV, inside the
open-shell frameworks, model 0 finds 4 of the 15 labels below the threshold.

### Frozen model against retrained models, on the same rows

Model 0 never saw a DFT label. Each later model was retrained with the labels known at its
time. The rows "seen by neither" are the fair comparison; on "all labels" the retrained model
has been trained on some of the labels it is tested on, and its smaller error there is not a
prediction error.

<!-- table:retraining -->
| Retrained model | Rows | Labels | Of these in its training | MAE frozen (eV) | MAE retrained (eV) | Mean difference of absolute errors (eV) | Interval for the three comparisons together |
|---|---|---|---|---|---|---|---|
| iteration 1 | seen by neither | 30 | 0 | 0.413 (0.298 to 0.539) | 0.396 (0.282 to 0.525) | -0.017 (-0.031 to -0.004) | -0.033 to -0.002 |
| iteration 1 | all labels | 36 | 6 | 0.417 (0.312 to 0.532) | 0.366 (0.261 to 0.481) | -0.051 (-0.090 to -0.019) | - |
| iteration 2 | seen by neither | 25 | 0 | 0.393 (0.272 to 0.515) | 0.382 (0.266 to 0.499) | -0.011 (-0.033 to +0.012) | -0.039 to +0.016 |
| iteration 2 | all labels | 36 | 11 | 0.417 (0.312 to 0.532) | 0.330 (0.238 to 0.429) | -0.086 (-0.145 to -0.037) | - |
| iteration 3 | seen by neither | 18 | 0 | 0.386 (0.262 to 0.520) | 0.369 (0.248 to 0.501) | -0.017 (-0.038 to +0.002) | -0.044 to +0.005 |
| iteration 3 | all labels | 36 | 18 | 0.417 (0.312 to 0.532) | 0.288 (0.211 to 0.374) | -0.129 (-0.198 to -0.071) | - |

Retraining: on labels neither model had seen, the mean absolute error of the 3 retrained model(s) differs from that of the frozen model by -0.017 to -0.011 eV, at most 4 % of the error of the frozen model. The retrained model is closer to the label on 18 of 30, 16 of 25, 12 of 18 labels. For 1 of them the interval that allows for the 3 comparisons excludes zero in favour of the retrained model.

In words: on labels neither model had seen, retraining moved the mean absolute error by one to
two hundredths of an eV, against an error of about 0.4 eV whose own interval is more than ten
times wider than that shift. For the model of iteration 1 the shift is distinguishable from zero; for the two
later models it is not. Nothing here shows a practically relevant gain from retraining, and
nothing here is a test of active learning as a strategy: the study's own prospective test of its
selection rule was a null result, recorded by the study itself (3 low-gap frameworks in the
selected batch against 3.08 expected at random).

### Baselines on the same rows

The mean of the training database, the obvious trivial predictor, cannot be computed without the
QMOF table. What the archive gives is used instead: the mean of the DFT labels known when a model
was trained (overall and per metal; none exists for model 0), the mean of the evaluated labels
themselves (not available beforehand; no constant does better in squared error), and, for the 18
frameworks of the pool completion, the QMOF median gap of the metal, which the study archived.

<!-- table:baselines -->
| Model | Baseline | Labels | MAE model (eV) | MAE baseline (eV) | Mean difference of absolute errors, model minus baseline (eV) |
|---|---|---|---|---|---|
| iteration 0 | mean of the evaluated labels | 36 | 0.417 (0.312 to 0.532) | 0.892 (0.684 to 1.109) | -0.475 (-0.615 to -0.348) |
| iteration 1 | mean of the evaluated labels | 30 | 0.396 (0.282 to 0.525) | 0.898 (0.677 to 1.135) | -0.502 (-0.644 to -0.365) |
| iteration 1 | mean of labels known then | 30 | 0.396 (0.282 to 0.525) | 0.852 (0.609 to 1.113) | -0.456 (-0.621 to -0.300) |
| iteration 1 | metal mean of labels known then | 30 | 0.396 (0.282 to 0.525) | 0.261 (0.186 to 0.350) | +0.135 (+0.037 to +0.238) |
| iteration 2 | mean of the evaluated labels | 25 | 0.382 (0.266 to 0.499) | 0.836 (0.580 to 1.106) | -0.453 (-0.630 to -0.288) |
| iteration 2 | mean of labels known then | 25 | 0.382 (0.266 to 0.499) | 0.873 (0.633 to 1.125) | -0.490 (-0.650 to -0.340) |
| iteration 2 | metal mean of labels known then | 25 | 0.382 (0.266 to 0.499) | 0.191 (0.152 to 0.229) | +0.192 (+0.062 to +0.327) |
| iteration 3 | mean of the evaluated labels | 18 | 0.369 (0.248 to 0.501) | 0.727 (0.428 to 1.075) | -0.359 (-0.615 to -0.146) |
| iteration 3 | mean of labels known then | 18 | 0.369 (0.248 to 0.501) | 0.857 (0.609 to 1.138) | -0.488 (-0.675 to -0.330) |
| iteration 3 | metal mean of labels known then | 18 | 0.369 (0.248 to 0.501) | 0.198 (0.153 to 0.245) | +0.171 (+0.030 to +0.327) |
| iteration 2 | QMOF median of the metal (archived; pool completion) | 18 | 0.370 (0.252 to 0.502) | 0.377 (0.265 to 0.496) | -0.007 (-0.062 to +0.052) |

Every model beats a constant by a wide margin, which follows from telling zinc from the other
metals. The **per-metal mean of the DFT labels known at the time has a smaller error than each
retrained surrogate** on the same labels (differences of +0.14 to +0.19 eV, intervals excluding
zero), and on the pool-completion labels the surrogate and the QMOF median of the metal cannot be
told apart. On these labels, knowing the metal and a handful of DFT gaps of that metal predicted
the remaining gaps better than the surrogate did. The per-metal mean uses labels of the same
method and the same kind of structure, which the surrogate, trained on a database of other
structures, does not have; with four metals this is a statement about this label set.

### Spreads against absolute errors

<!-- table:spread -->
| Model | Spread | Labels | Mean spread (eV) | Spearman with absolute error | Within 1 spread | Within 2 spreads |
|---|---|---|---|---|---|---|
| iteration 0 | sigma_tree | 36 | 0.471 | 0.31 (-0.03 to 0.61) | 21 of 36 (0.41 to 0.74) | 33 of 36 (0.78 to 0.98) |
| iteration 0 | sigma_seed | 36 | 0.021 | 0.40 (0.05 to 0.66) | 1 of 36 (0.00 to 0.15) | 4 of 36 (0.03 to 0.26) |
| iteration 1 | sigma_tree | 30 | 0.481 | 0.32 (-0.07 to 0.62) | 21 of 30 (0.51 to 0.85) | 28 of 30 (0.78 to 0.99) |
| iteration 1 | sigma_seed | 30 | 0.023 | 0.33 (-0.08 to 0.66) | 2 of 30 (0.01 to 0.22) | 4 of 30 (0.04 to 0.31) |
| iteration 2 | sigma_tree | 25 | 0.495 | 0.28 (-0.11 to 0.60) | 19 of 25 (0.55 to 0.91) | 24 of 25 (0.80 to 1.00) |
| iteration 2 | sigma_seed | 25 | 0.026 | 0.16 (-0.30 to 0.54) | 2 of 25 (0.01 to 0.26) | 4 of 25 (0.05 to 0.36) |
| iteration 3 | sigma_tree | 18 | 0.506 | 0.17 (-0.31 to 0.59) | 11 of 18 (0.36 to 0.83) | 18 of 18 (0.81 to 1.00) |
| iteration 3 | sigma_seed | 18 | 0.034 | -0.09 (-0.58 to 0.44) | 2 of 18 (0.01 to 0.35) | 4 of 18 (0.06 to 0.48) |

Spread, model of iteration 0: rank correlation of sigma_tree with the absolute error +0.31 (95 % interval -0.03 to +0.61; n = 36): no relation shown. 21 of 36 labels lie within one sigma_tree of the prediction and 33 of 36 within two. An observation on selected frameworks, not a calibration.

`sigma_seed` lies near 0.02 eV while the errors are near 0.4 eV: it measures the stability of the
ensemble mean, not the error.

### Applicability flag

<!-- table:applicability -->
| Model | Flag | Labels | MAE (eV) | Signed error (eV) |
|---|---|---|---|---|
| iteration 0 | inside the ranges | 17 | 0.336 (0.220 to 0.453) | -0.069 (-0.261 to 0.127) |
| iteration 0 | out of domain | 19 | 0.489 (0.313 to 0.675) | -0.128 (-0.411 to 0.141) |
| iteration 1 | inside the ranges | 12 | 0.321 (0.190 to 0.462) | -0.122 (-0.347 to 0.090) |
| iteration 1 | out of domain | 18 | 0.446 (0.278 to 0.640) | -0.079 (-0.366 to 0.180) |
| iteration 2 | inside the ranges | 8 | not computed | not computed |
| iteration 2 | out of domain | 17 | 0.405 (0.252 to 0.561) | -0.019 (-0.274 to 0.218) |
| iteration 3 | inside the ranges | 3 | not computed | not computed |
| iteration 3 | out of domain | 15 | 0.368 (0.233 to 0.514) | 0.074 (-0.166 to 0.302) |

Applicability flag, model of iteration 0: mean absolute error of the flagged labels minus that of the others +0.153 eV (95 % interval -0.064 to +0.378; n = 19 and 17): no difference shown.

The flag is the same in all four models (its ranges come from the training database alone), and
19 of the 36 labelled frameworks carry it.

### Subsets, for the model of iteration 0

<!-- table:subsets -->
| Subset (model of iteration 0) | Labels | MAE (eV) | Signed error (eV) |
|---|---|---|---|
| label from the primary run | 23 | 0.552 (0.402 to 0.702) | -0.127 (-0.407 to 0.125) |
| label from a spin sibling run | 13 | 0.177 (0.112 to 0.244) | -0.053 (-0.164 to 0.064) |
| gap below 0.1 eV | 7 | not computed | not computed |
| gap at least 0.1 eV | 29 | 0.386 (0.257 to 0.524) | -0.256 (-0.425 to -0.090) |
| metal Co | 12 | 0.149 (0.068 to 0.250) | -0.039 (-0.148 to 0.087) |
| metal Cu | 7 | not computed | not computed |
| metal Fe | 9 | not computed | not computed |
| metal Zn | 8 | not computed | not computed |

The subsets are confounded with the metal: the eight zinc labels are all primary-run labels and
carry the largest errors (the model predicts 1.59 to 2.45 eV for gaps of 2.51 to 3.52 eV), while
all seven copper labels and six of the twelve cobalt labels come from sibling runs. The
difference between the first two rows is not evidence about spin runs. Groups below ten labels
are not computed.

### What follows for a user

- A surrogate of this kind, trained on a database of relaxed, synthesised frameworks and applied
  to as-assembled hypothetical ones, had an error of about 0.4 eV on the frameworks of this study
  and found 4 of the 15 labels below 0.5 eV.
- Compare any surrogate with the simplest predictor that uses the same labels. Here the mean per
  metal was better.
- Do not read `sigma_tree` as an error bar, and do not read the absence of the applicability
  flag as safety; on this label set neither claim could be supported.
- These are 36 selected labels of four metals. They show what happened in one study. They do not
  establish how this model, or any other, performs elsewhere.
