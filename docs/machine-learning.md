# Prediction with a surrogate model

mofsift can train a regression model on a labelled table, store it with a model card, and add
its predictions to a screening table. This page covers the feature sets, the model presets, the
three commands (`train`, `predict`, `evaluate`), the optional `predict` stage and a worked
example on synthetic data. What the numbers next to a prediction mean, and what they do not, is
on [uncertainty.md](uncertainty.md).

Everything here needs scikit-learn, which is an optional dependency:

```bash
pip install "mofsift[ml]"
```

Without it `import mofsift` and every other command work as before, and the three commands say
how to install it.

Three things hold throughout:

- **A prediction is a model output**, not a calculation or a measurement. A low predicted gap
  is a reason to compute a structure, not a result about it.
- **mofsift ships no trained model and no training data.** You train on a table you have the
  right to use. Nothing is downloaded by any command.
- **A model file runs code when it is loaded.** See [Model folders](#model-folders).

## Feature sets

A feature set is a named, versioned list of descriptors with a fixed order, the inputs it needs
and a unit for every feature. A model card records the set and its version, and a model is only
applied to features of the same set and version.

One set is built in.

### `mofal_c`: the 64 descriptors of the reference study

The descriptors of the surrogate of the reference study ("feature set C" of `src/mofal/features.py`
in MOF_3D_Generator), reproduced so that the numbers agree bit for bit with the study's code on
the 131 frameworks of its catalogue (test `tests/test_predict_features.py`, marker `reference`).
It is a **compatibility preset**: its definitions are kept as they are, quirks included, so that
a model trained with it is comparable with the study.

| Features | Count | Definition |
|---|---|---|
| `n_atoms`, `density`, `PLD_A`, `LCD_A`, `vol_A3` | 5 | the inputs (atoms per cell; g/cm3; angstrom; angstrom; angstrom3) |
| `LCD_minus_PLD`, `LCD_over_PLD`, `vol_per_atom` | 3 | `LCD - PLD`; `LCD / (PLD + 1e-6)`; `volume / n_atoms` |
| `n_metals_total`, `n_transition_metals`, `n_open_shell_3d`, `hetero_atoms` | 4 | atoms per cell that are metals (a list of 49), transition metals (29), Ti to Cu, or N, O, S, F, Cl, Br, I |
| `metal_frac`, `transition_metal_frac`, `open_shell_3d_frac`, `hetero_frac` | 4 | those counts divided by `n_atoms` |
| `has_transition_metal`, `has_open_shell`, `has_main_group_metal` | 3 | 0 or 1; the last two look at the primary metal only |
| `C_per_atom`, `N_per_atom`, `O_per_atom`, `H_per_atom` | 4 | element count divided by `n_atoms` |
| `N_O_ratio`, `C_metal_ratio`, `O_metal_ratio` | 3 | `N / (O + 1)`; `C / (metals + 1)`; `O / (metals + 1)` |
| `mean_Z`, `std_Z`, `mean_eneg`, `std_eneg` | 4 | count-weighted mean and population standard deviation of the atomic number and of the Pauling electronegativity |
| `frac_H`, `frac_C`, ... `frac_Hg` | 34 | element count divided by `n_atoms`, for 34 elements |

What a user of the preset must know (each point is tested):

- `mean_Z`, `std_Z`, `mean_eneg` and `std_eneg` run over a table of 28 elements. Any other
  element is left out of the numerator **and** of the denominator: for a magnesium framework the
  mean atomic number is that of its C, H and O atoms. Missing from the table, among the 34
  elements with a fraction column: Li, Na, Mg, Al, Si, Sn.
- `C_per_atom`, `N_per_atom`, `O_per_atom` and `H_per_atom` equal `frac_C`, `frac_N`, `frac_O`
  and `frac_H`: the set has 60 distinct columns.
- Fractions are divided by the `n_atoms` input, not by the atom sum of the formula.
- The primary metal is the most abundant metal; on a tie, the first in the order of the formula.
- The formula is read with a pattern for plain element counts (`C24H12O13Zn4`). Brackets,
  charges and fractional counts are not understood.
- The per-cell counts (`n_atoms`, `n_metals_total`, `vol_A3`, `hetero_atoms`) depend on the
  choice of unit cell. Compare only structures described in the same kind of cell.

For descriptors with cleaner definitions use the columns of `describe.composition`
([describe.md](describe.md)); they are not a feature set of this version.

### Where the inputs come from

The set needs six inputs. An *input map* names the column of a table that holds each of them.

| Input | Unit | `mofsift` (default) | `mofal` | `qmof` |
|---|---|---|---|---|
| `n_atoms` | atoms per cell | `n_atoms` (generate) | `n_atoms` | `info.natoms` |
| `formula` | - | `formula` (generate) | `formula` | `info.formula` |
| `density` | g/cm3 | `density` (qc); `relax_density` for a relaxed row | `density` | `info.density` |
| `volume` | angstrom3 | `volume` (qc); `relax_volume` for a relaxed row | `vol_A3` | `info.volume` |
| `pld` | angstrom | `pld` (describe.geometry) | `PLD_A` | `info.pld` |
| `lcd` | angstrom | `lcd` (describe.geometry) | `LCD_A` | `info.lcd` |

- `mofsift` reads the working tables. When `descriptor_structure` of a row is `relaxed`, the pore
  diameters were computed on the relaxed structure, so density and volume are taken from the
  relaxed structure as well (`relax_density`, `relax_volume`); the column
  `prediction_input_structure` says which structure a prediction describes. If the relaxed
  density is missing the input is missing: the density as built is not used in its place.
- `mofal` reads the candidate tables of the reference study (`passed.csv` joined with
  `zeopp.csv`), `qmof` the table of the QMOF database.
- The study took the density of its candidates from Zeo++ (mass over cell volume). The `density`
  column of mofsift has the same definition with ASE's atomic masses.

**A missing input.** Nothing is imputed when features are computed. A feature whose input is
missing is missing; the row is then not predicted, and its `predict_skip_reason` names the
input, for example `missing input pld (column pld)`. A structure for which Zeo++ did not run has
no prediction. `predict.on_missing_feature` can change this ([the stage](#the-predict-stage)).

### Adding a feature set

```python
from mofsift.predict.features import FeatureInput, FeatureSet, register_feature_set

register_feature_set(
    FeatureSet(
        name="my_set",
        version="1",
        feature_names=("density", "pore_ratio"),
        units={"density": "g/cm3", "pore_ratio": None},
        inputs=(
            FeatureInput("density", "g/cm3", "Mass of the cell divided by its volume."),
            FeatureInput("pld", "angstrom", "Pore limiting diameter."),
            FeatureInput("lcd", "angstrom", "Largest cavity diameter."),
        ),
        compute_row=lambda row: {
            "density": row["density"],
            "pore_ratio": None if row["pld"] is None or row["lcd"] is None else row["pld"] / row["lcd"],
        },
    )
)
```

`compute_row` gets the inputs of one row (`None` for a missing one) and returns the features
(`None` for one that cannot be computed). Change the version whenever a definition changes.

## Model presets

| Preset | What it is |
|---|---|
| `mofal_extra_trees` | The surrogate of the reference study: 5 members, each a median imputer followed by `ExtraTreesRegressor(n_estimators=300, max_features="sqrt", min_samples_leaf=2)`, with the seeds 42, 123, 456, 789, 2024; every other parameter at its scikit-learn default, features unscaled |
| `ridge` | Baseline: median imputer, standardisation, ridge regression |
| `mean` | Baseline: the mean of the training targets for every row |

The hyperparameters of `mofal_extra_trees` were read from `src/mofal/surrogate.py` of the
reference at commit `3cadf19`: seeds in line 15 (`SEEDS`), tree settings in line 16
(`ET_PARAMS`), the pipeline in lines 51 and 52, the prediction and its spreads in lines 26 to
43. A test trains the study's own `train_ensemble` and this preset on the same rows and compares
mean and spreads exactly (`tests/test_predict_models.py`, marker `reference`; the rows are a
stand-in with a synthetic label, because the training table of the study is not available).

The prediction of an ensemble is the mean of the member means. It comes with two spreads,
`sigma_tree` and `sigma_seed`, which are explained on [uncertainty.md](uncertainty.md). A
baseline has no spread, and its spread columns stay empty.

An ensemble of another size is described in the training spec:

```yaml
model:
  kind: extra_trees
  n_members: 3          # forests; they differ by their seed only
  n_estimators: 100     # trees per forest
  max_features: sqrt    # sqrt | log2 | a fraction | null (all features)
  min_samples_leaf: 2
  seeds: [1, 2, 3]      # default: seed, seed + 1, ...
```

## Training

```bash
mofsift train train_spec.yaml
mofsift train --table labelled.csv --target gap_pbe --unit eV --model mofal_extra_trees --out models/gap
```

The training spec is a YAML file; unknown keys are errors, and options of the command line
override it. Paths are relative to the spec file.

| Key | Default | Meaning |
|---|---|---|
| `table` | required | Labelled table, CSV or parquet |
| `id_column` | `id` | Column that identifies the rows |
| `target.column`, `target.unit` | required | The label and its unit. A label without a unit is refused |
| `feature_set` | `mofal_c` | Registered feature set |
| `input_map` | `mofsift` | `mofsift`, `mofal`, `qmof`, or a mapping `{input: column}` |
| `model` | `mofal_extra_trees` | A preset, or the settings of an ensemble (above) |
| `name` | the preset | Name of the model; it appears in `prediction_model` |
| `group_columns` | none | Columns recorded as groups (metal, linker, topology); used by `evaluate --split` |
| `structure_columns` | automatic | Columns that say that rows hold the same structure. Default: `structure_id`, `geometry_hash` and `composition_group` of the qc stage, as far as the table has them |
| `calibration.fraction` | 0 | Part of the labelled rows set apart for conformal intervals |
| `calibration.method` | `split_absolute` | `split_absolute` or `split_normalised` ([uncertainty.md](uncertainty.md)) |
| `calibration.group_columns` | none | Groups that stay on one side of the calibration split |
| `applicability` | `[mofal_range]` | Rules fitted on the training rows: `mofal_range`, `zscore_distance` |
| `seed` | 0 | Seed of the calibration split and of members without a seed of their own |
| `output` | required | Folder of the model |
| `n_jobs` | 1 | Processes used to fit the trees |

What training does with the rows:

- **Only rows with a label and every feature are used.** A missing label is never read as zero.
  A structure without a label is *unlabelled*: it is counted in the model card and is not a
  negative example of anything.
- Rows with a label but a missing feature are counted and left out, as the reference study did.
- With `calibration.fraction > 0`, that part of the usable rows is set apart **before** the fit;
  rows of one structure stay on one side. The model is fitted on the rest and stays that model:
  the calibration rows are not added back, so the stored calibration belongs to the model that
  is shipped. The price is fewer training rows. With 0 the model uses every usable row and has
  no interval.
- The applicability rules are fitted on the training rows.

The same table, spec and library versions give the same estimator file, byte for byte.

## Model folders

`mofsift train` writes two files:

| File | Content |
|---|---|
| `model.joblib` | The fitted scikit-learn estimators |
| `model_card.json` | What the model is (schema version 1.0.0; unknown keys are errors; the JSON Schema is returned by `mofsift.predict.registry.card_json_schema()`) |

The model card holds: name; feature set, its version and the feature names in order; target and
unit; the training data (file name, SHA-256 of the file and of the content the model saw, numbers
of rows: total, labelled, unlabelled, with a missing feature, used for training, for calibration
and for the applicability rule; group and structure columns; mean, median, spread and range of
the training targets); hyperparameters and seeds; versions of Python, numpy, scipy, pandas,
scikit-learn and joblib; the mofsift version; training metrics; the calibration scores; the
fitted applicability rules; the time; and the SHA-256 and size of the estimator file.

Two of the training metrics need a word. `in_sample` are errors on the training rows themselves:
a forest without bootstrap nearly reproduces its training targets, so they show that the fit
worked and nothing else. `calibration_holdout` are errors on the calibration rows, which the
model did not see.

> **A joblib file is a pickle file: loading it runs code.** Whoever wrote the file decides what
> happens on the machine that loads it. Load a model only from a source you trust, as you would
> run a program only from a source you trust. The checksum in the card shows that the estimator
> file is the one the card describes; a card and a file forged together pass the check.

What mofsift does about it:

- The card is read and validated first (plain JSON; no code runs), then the checksum of the
  estimator file is compared, then the library versions. Only then is the file loaded. A file
  whose checksum differs is not loaded.
- **Models are never put into bundles.** `mofsift validate` rejects `*.joblib`, `*.pkl` and
  `*.pickle` in a bundle, as before. The manifest names the model instead: the entry of the
  `predict` stage holds its name, the SHA-256 of the estimator file and of the card, the
  checksum of the training data and the library versions.
- **Another scikit-learn version is a refusal by default.** scikit-learn does not support
  loading estimators across versions, and a tree ensemble read by another version can predict
  differently without any error. `predict.on_version_mismatch: warn` (option
  `--allow-version-mismatch`) loads the model and reports the difference in the output and in
  the `.meta.json` of the stage. Other Python or numpy versions are reported as notes.

## The predict stage

An optional stage between `score` and `filter`, off by default.

```yaml
predict:
  enabled: true
  model: models/gap            # folder written by 'mofsift train'
  on_missing_feature: skip     # skip | fail | impute
  interval_level: 0.9          # null = no interval
  applicability: auto          # auto | none | mofal_range | zscore_distance
  on_version_mismatch: error   # error | warn
```

```bash
mofsift predict config.yaml      # reads work/04_score.csv, writes work/04a_predict.csv
mofsift run config.yaml          # runs the stage in its place when it is enabled
```

- With the stage on, `filter` reads `04a_predict.csv`, so filters can use the prediction
  columns, and `mofsift run` carries the stage out between `score` and `filter`. With the stage
  off nothing changes: no table is written, `filter` reads `04_score.csv`, and `mofsift doctor`
  does not list the stage.
- A filter that names a prediction column while the stage is off is reported by
  `mofsift doctor` and stops `mofsift run` before the long stages.
- The stage only adds columns. A row is `ok` when it was predicted and `skipped` when a feature
  is missing (`failed` with `on_missing_feature: fail`).
- A model that cannot be loaded stops the stage with a message; no table is written.
- `mofsift export` warns when the model folder was changed after the predictions were made.

`on_missing_feature`:

| Value | A row that lacks a feature |
|---|---|
| `skip` (default) | is not predicted; `predict_status` is `skipped` and the reason names the input |
| `fail` | the same with status `failed`, for runs in which every row should be complete |
| `impute` | is predicted with the training median in place of each missing feature. `prediction_imputed_features` lists them and `prediction_reliability` is `imputed_inputs`. A row without any feature is still not predicted |

### Columns

Units are those of the model's target and stand in `prediction_unit`. The full list with
descriptions is in [columns.md](columns.md).

| Column | Meaning |
|---|---|
| `prediction`, `prediction_unit`, `prediction_target` | The predicted value, its unit and the name of the quantity |
| `prediction_model`, `prediction_feature_set` | Model name with the first 12 characters of its checksum; feature set and version |
| `prediction_sigma_tree`, `prediction_sigma_seed` | The two spreads of an ensemble, never merged |
| `prediction_uncertainty`, `prediction_uncertainty_kind` | The spread a decision rule may use (`sigma_tree`, kind `tree_spread`) |
| `prediction_lower`, `prediction_upper`, `prediction_interval_level`, `prediction_interval_method` | The split conformal interval, its nominal level and how it was made |
| `prediction_ood`, `prediction_ood_reason` | The applicability flag and the descriptors behind it |
| `prediction_reliability`, `prediction_reliability_reason` | A category from status, applicability and interval |
| `prediction_input_structure`, `prediction_imputed_features` | Which structure the inputs describe; which features were imputed |
| `predict_status`, `predict_skip_reason` | Whether the row was predicted, and why not |

```yaml
filter:
  - "prediction < 1.0"
  - "prediction_ood == False"
```

A row that was not predicted has no `prediction`, so the first filter is undecided for it and it
does not pass; `filter_rejected_by` says `prediction < 1.0 [missing: prediction]`.

### Predicting any table

```bash
mofsift predict --table candidates.csv --model models/gap --out predicted.csv
```

The direct form applies a model to any CSV or parquet table and writes the table with the
prediction columns added. `--input-map` (`mofsift`, `mofal`, `qmof`) says where the inputs are,
`--id-column` which column identifies the rows.

## Evaluation

```bash
mofsift evaluate --table test.csv --target gap_pbe --unit eV --model models/gap --out report.json
mofsift evaluate --table labelled.csv --target gap_pbe --unit eV --preset mofal_extra_trees --split logo:metal --group-column metal --out cv.json
mofsift evaluate --table labelled.csv --target gap_pbe --unit eV --predictions archived.csv --prediction-column mu --out old.json
```

Exactly one of three sources of predictions:

| Option | What is evaluated |
|---|---|
| `--model DIR` | A stored model on the labelled rows of the table. The baseline is the mean of the training targets, from the model card |
| `--preset NAME` | A model preset trained and tested on a split of the table (`--split`); the predictions of all test sides are pooled. Baselines are trained on the same training rows |
| `--predictions FILE` | Predictions that already exist, joined to the labels by row ID. Needs no scikit-learn |

Splits for `--preset`:

| `--split` | Test sides |
|---|---|
| `random` | `--folds` random folds |
| `group:COLUMN` | `--folds` folds of whole groups: no group is on both sides |
| `logo:COLUMN` | each group once (leave one group out), for example `logo:metal`, `logo:topology`, `logo:linker` |

In every split, rows known to hold the same structure never sit on both sides. That is known from
`structure_id`, `geometry_hash` and `composition_group`; a table without these columns is searched for
rows with identical features only, and the output says so. In a leave-one-group-out
split a training row that shares a structure with a test row is dropped from training and counted.
Splits are deterministic given `--seed`.

The report (`--out`, JSON; a text summary is written next to it and printed) holds:

- MAE, RMSE, signed error (predicted minus label), R2, Spearman and Pearson, each with a 95 %
  bootstrap interval;
- the same for the baselines on the same rows, and the mean difference of the absolute errors
  with its interval. When the interval contains zero the summary says "no difference shown";
- the same per group (`--group-column`);
- "below the threshold" as a yes/no question for each `--threshold`: counts, recall, precision
  and specificity with exact binomial intervals;
- the relation between spread and absolute error, the coverage of the intervals, and the errors
  inside and outside the applicability domain ([uncertainty.md](uncertainty.md)).

Every block carries its number of rows. **No statistic is computed from fewer than `--min-rows`
rows (default 10)**: the block then holds the number of rows and the refusal. A statistic that
is not defined (a correlation with a constant, a precision when nothing is flagged) has no value.

A report describes the rows evaluated and no others, and its last line says so. Evaluating a
model on the table it was trained on is detected and called in-sample. Whether single rows of
another table were part of the training data is not checked: keep your test rows apart.

## Worked example on synthetic data

> **Everything in this example is synthetic.** The script below invents compositions, densities
> and pore diameters at random and computes a "gap" from a made-up formula (3.0 for zinc, 0.8
> for the other metals, plus half the density, plus noise). No number in this section is a
> result about any material. The example shows what the commands do and print.

```bash
python examples/prediction/make_synthetic_table.py .     # synthetic_labelled.csv, synthetic_candidates.csv
cp examples/prediction/train_spec.yaml .
mofsift train train_spec.yaml
```

```
train: model synthetic_demo@9f2aee2c89b7 (extra_trees, mofal_c@1) for gap_synthetic in eV
  table: 400 row(s): 360 labelled, 40 not, 0 with a missing feature
  used: 288 for training, 72 for calibration
  note: 40 row(s) without a label were not used (unlabelled, not negatives)
  calibration: split_absolute on 72 row(s) kept apart from training
  error on the calibration rows (n = 72): MAE 0.2252 [0.1872, 0.2657] eV
  applicability: mofal_range, zscore_distance
```

The outputs of this section were made with scikit-learn 1.10.0. The counts do not depend on the
library version; the checksum after the `@` and the last digits of the errors can.

```bash
mofsift predict --table synthetic_candidates.csv --model model_synthetic_demo --out predicted.csv
```

```
predict: 60 row(s): 60 predicted, 0 not
    applicability (mofal_range): 47 of 60 predicted row(s) flagged out of domain; a flag, not a rejection
    reliability: 47 out_of_domain, 13 in_domain_with_interval
```

Half of the synthetic candidates were made denser than any training row, and the range rule
flags them (and others: by construction it flags up to 10 % of the training rows per
descriptor). The candidates carry the synthetic label, so the predictions can be checked:

```bash
mofsift evaluate --table synthetic_candidates.csv --target gap_synthetic --unit eV --model model_synthetic_demo --threshold 2.0 --out evaluation.json
```

```
Overall      n = 60: MAE 0.3138 [0.2572, 0.3762] eV; RMSE 0.3899 [0.3146, 0.4641] eV; signed error -0.2186 [-0.3013, -0.1418] eV; R2 0.8661 [0.8181, 0.9008]; Spearman 0.8452 [0.7259, 0.9072]; Pearson 0.9604 [0.9403, 0.9766]
Interval coverage at nominal level 0.9: 50 of 60 (0.8333 [0.7148, 0.9171])
Inside the applicability domain   n = 13: MAE 0.2075 [0.1583, 0.2575] eV; RMSE 0.2265 [0.1749, 0.2716] eV; signed error -0.0032 [-0.1182, 0.1255] eV; R2 0.9382 [0.7752, 0.9623]; Spearman 0.7198 [0.1794, 0.9609]; Pearson 0.9689 [0.9067, 0.9899]
Outside the applicability domain  n = 47: MAE 0.3432 [0.2757, 0.4173] eV; RMSE 0.4241 [0.3402, 0.5072] eV; signed error -0.2782 [-0.3734, -0.1896] eV; R2 0.8475 [0.7949, 0.8853]; Spearman 0.8234 [0.6746, 0.9068]; Pearson 0.9649 [0.9434, 0.9815]
```

On these candidates the intervals cover 50 of 60 labels where 90 % was the nominal level: the
candidates are not drawn like the calibration rows, and the guarantee of the interval does not
apply to them. The same effect, on purpose:

```bash
mofsift evaluate --table synthetic_labelled.csv --target gap_synthetic --unit eV --preset ridge --split random --calibration-fraction 0.2 --group-column metal --out cv_random.json
mofsift evaluate --table synthetic_labelled.csv --target gap_synthetic --unit eV --preset ridge --split logo:metal --calibration-fraction 0.2 --group-column metal --out cv_metal.json
```

| Split | MAE (eV), n = 360 | Interval coverage at nominal 0.9 |
|---|---|---|
| `random` | 0.1601 [0.1473, 0.1732] | 335 of 360 (0.9306 [0.8992, 0.9546]) |
| `logo:metal` | 0.5792 [0.4986, 0.663] | 265 of 360 (0.7361 [0.6874, 0.7809]) |

When each metal is predicted by a model that never saw it, the error grows (for the synthetic
zinc rows, whose labels sit 2.2 eV higher by construction, to 2.09 eV) and the intervals no
longer cover. A random split would not have shown it. This is a property of the made-up data;
what it illustrates is why a split has to match the use of the model.

## On the QMOF table

The only evaluation of a model trained by mofsift on real data (2026-12-25; QMOF, 20,372 PBE gaps;
aggregates in `docs/data/evaluation_qmof.json`). Rows with the same reduced composition are on one side
of every split; 20 % of the training rows are set apart to calibrate the interval.

| Split (5 folds) | MAE (eV) | Mean of the training rows (eV) | Spearman | Gaps below 0.5 eV recognised | Coverage of the 90 % interval |
|---|---|---|---|---|---|
| random | 0.433 [0.428, 0.439] | 0.938 | 0.84 | 153 of 1,674 (9 %) | 90.5 % |
| whole metals held out (`group:primary_metal`) | 0.553 [0.546, 0.560] | 0.966 | 0.74 | 16 of 1,674 (1 %) | **82.1 %** |

Read it as follows:

- For a metal the model has never seen the error is larger by a quarter. Hypothetical frameworks can be
  further away still.
- **It misses low gaps.** An average over trees does not reach the ends of the range. To look for low gaps,
  rank by the prediction; do not cut at it.
- **The interval keeps its promise only for rows like the calibration rows.** With whole metals held out the
  90 % interval contained 82 % of the labels.
- With the random split `sigma_tree` contained the error in 65 % of the rows and twice `sigma_tree` in 93 %;
  `sigma_seed` in 4 %.
- The ridge baseline is useless across metals (error 5.5 eV): a linear model extrapolates the element
  fractions. It is left out of the table for that reason.

```bash
mofsift evaluate --table qmof_table.csv --target gap_pbe --unit eV --preset mofal_extra_trees \
    --split random --folds 5 --calibration-fraction 0.2 --interval-level 0.9 --threshold 0.5 \
    --group-column primary_metal --seed 42 --out evaluation.json
```

`qmof_table.csv` holds the QMOF columns under the names of mofsift, plus `primary_metal` and
`composition_group` (the reduced formula).

## Limits

- The preset reproduces the study's surrogate exactly ([benchmarks.md](benchmarks.md)); its errors are
  reproduced with it. On held-out QMOF rows it found 9 % of the gaps below 0.5 eV
  ([below](#on-the-qmof-table)).
- `mofal_c` describes a structure by composition and three geometric numbers. Two frameworks
  with the same formula, density and pore diameters get the same prediction whatever their
  connectivity, spin state or defects.
- Descriptors of as-assembled structures differ from those of relaxed ones: for the three known
  frameworks that the reference study compared with database entries of the same formula, the
  pore limiting diameter as assembled was 2.7 to 3.6 angstrom larger and the density 9 to 29 %
  lower. A model trained on relaxed structures and applied to as-assembled ones works outside its
  training distribution; the applicability flag says so for most such rows and cannot correct it.
- See [uncertainty.md](uncertainty.md) for what spreads, intervals and flags do not tell, and
  for what the archived predictions of the reference study showed against its DFT labels.
