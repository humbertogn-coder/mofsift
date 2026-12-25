# Campaigns

A discovery campaign repeats four steps: choose a few candidates, compute them elsewhere, bring the
outcomes back, choose again. `mofsift campaign` keeps the record: what was known in each round, what
was chosen and why, what came back, what it cost, and which model was used.

It **starts no calculation**. Between `prepare` and `ingest` a person submits the jobs.

## A round

```bash
mofsift run examples/campaign.yaml                  # up to filter; the select section must be on
mofsift campaign init examples/campaign.yaml camp --hit "value < 2.5" --max-rounds 5
mofsift campaign select camp                        # freezes the pool and chooses the batch
mofsift campaign prepare camp                       # VASP input folders; submits nothing
#   you: build the POTCAR files, check the job scripts, submit, wait
mofsift dft parse examples/campaign.yaml            # reads the finished runs
mofsift campaign ingest camp                        # accepted and failed outcomes
mofsift campaign report camp
mofsift campaign select camp                        # round 2, without the records of round 1
```

`examples/campaign.yaml` builds five IRMOF-type frameworks. The first five commands were run with it
(two input folders written); the DFT step was not.

Any other source of outcomes works through a file:

```bash
mofsift campaign ingest camp --labels outcomes.csv
```

```
id,outcome,value,unit,category,reason,cost,cost_unit
ms-4619da8fd8e82202,accepted,2.31,eV,,,410,core-hours
ms-34881bf4ce1e0d94,excluded,,,timeout,stopped at 24 h,1150,core-hours
```

Write the **failures too, with their cost**: they were paid for. An empty cost means *not known*
and is reported as such, not as zero. Units must be those of the campaign; nothing is converted.
From the DFT tables no cost is taken, because the elapsed time there covers the final stage of a
run only.

## Commands

| Command | What it does |
|---|---|
| `init CONFIG DIR` | Creates the folder: target and unit, cost unit, what a hit is, stopping rules |
| `status DIR` | Rounds, open records, stopping rules, and whether a recorded file changed (exit code 1) |
| `select DIR` | Next batch from `work/05_filter.csv` with the `select` section of the config |
| `prepare DIR` | `mofsift dft prepare` for the chosen records without an outcome |
| `ingest DIR` | Adds outcomes. To replace one, `--revise "reason"`; the earlier file stays |
| `update DIR --spec FILE` | Trains a further model with the accepted labels; needs scikit-learn |
| `report DIR` | Outcomes and cost per round; each retrained model against the first |
| `replay DIR` | Chooses every batch again from its snapshot and compares the tables byte for byte |
| `stop DIR --reason TEXT` | Ends the campaign by decision |

## The folder

```
campaign.json          target, units, hit, stopping rules
journal.jsonl          one line per step, with the checksums of the files it wrote
journal.head.json      number and hash of the last line
rounds/001/            config.yaml, pool.csv, selection.csv (every row, with its reason), snapshot.json
labels/0001.csv        all outcomes after the first ingest; a later ingest writes 0002.csv
models/001/            model, training table, predictions for the whole pool
```

A round is never changed afterwards, whatever happens to the config or the work folder. Each journal
line holds the hash of the line before, and `journal.head.json` that of the last one, so an edited or
missing file or line is found by `status` (exit code 1), and the other commands then refuse to go on.
This finds accidents and edits by hand. It is not a signature: somebody who rewrites the whole folder
consistently is not detected.

## Choosing

`select` uses the strategies, caps, eligibility and budget of
[candidate-selection.md](candidate-selection.md). In a campaign:

- a record chosen in an earlier round is not offered again, also when its calculation failed;
- with the strategy `mofal_acquisition` the label counts per topology come from the accepted labels
  of the campaign. `select.acquisition.labels_per_group` must then be absent from the config;
- a round with open records blocks the next one, unless you say `--allow-open`;
- a filter table made before the config was changed is refused: run the stages again first;
- with `strategy: random` every round has its own seed, derived from `select.seed` (or `seed`).

## Stopping rules

`--max-rounds`, `--max-calculations` (failures included), `--max-labels` (accepted ones),
`--max-cost` (known costs, failures included; a warning says when outcomes have no known cost, as
those read from the DFT tables), `--target-hits` with `--hit`, and `campaign stop`.
When one holds, `select` refuses. `--ignore-stop "reason"` goes on and records the reason.

There is **no automatic rule "the model no longer improves"**. With the batch sizes of a DFT campaign
the change of the error between two rounds is smaller than its own uncertainty: in the reference study
retraining moved the error by 0.01 to 0.02 eV at an error of about 0.4 eV
([uncertainty.md](uncertainty.md)). `campaign report` prints that change with its interval; the
decision is yours.

## Retraining

```bash
mofsift campaign update camp --spec train_spec.yaml
```

The spec is that of `mofsift train` ([machine-learning.md](machine-learning.md)) without `output`.
Its `table`, if given, is the base training set; the accepted labels of the campaign are added under
the target column. Models are numbered and kept. To use a new one, set `predict.model` in the config
and run `mofsift predict` and `mofsift filter` before the next `campaign select`.

The first model is the *frozen* one. The report compares each later model with it on the accepted labels
whose **structure** neither was trained or calibrated with (the same framework under another record ID
counts as seen), and gives no number for fewer than 10. Without the frozen model there is nothing to
say about whether the new labels helped.

**This comparison is biased when a model chose the labels.** A record chosen because the retrained model
predicted a low value tends to be one where that model erred low. In a simulation with two equally good
models and the 20 lowest of 200 chosen by one of them, that one looked worse by 0.05 eV on average, and
26 % of the 95 % intervals excluded zero. To compare models, choose part of each batch with
`strategy: random` and compare on that part.

## What a campaign does not show

- **Not that the strategy beats random selection.** The outcomes of the records that were not chosen
  are unknown. To test it, choose part of each batch with `strategy: random`, or complete a whole
  pool, as the reference study did; its test was a null result.
- **Not an error estimate for the pool.** The labelled records were chosen, not sampled.
- A label is what the acceptance rules accepted, from the magnetic solutions that were found
  ([magnetism.md](magnetism.md)). A gap is not a conductivity, and a converged relaxation is not
  stability.
