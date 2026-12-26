# Advanced example: one campaign, from described candidates to a second round

Everything a campaign needs, with the modules of mofsift and without a cluster. **The candidates, the
training labels and the outcomes are SYNTHETIC**: they show that the steps fit together and say
nothing about real frameworks. Start with the [tutorial](../../docs/tutorial.md); nothing here is
needed for a first screening.

```bash
pip install "mofsift[zeo,ml]"                                  # Linux, macOS or WSL
python examples/advanced_campaign/run_campaign.py demo         # about three minutes on two cores
python examples/advanced_campaign/compare_strategies.py        # under a minute
```

`run_campaign.py` prints every `mofsift` command before it runs it. In order:

| Step | Command | What to look at |
|---|---|---|
| 1 | (writes the files) | 24 candidates: the three example structures of the package with eight metals; a training table; both SYNTHETIC |
| 2 | `mofsift train` | the model card: data checksum, training rows by geometry, errors on rows set apart |
| 3 | `mofsift run` | descriptors, predictions with an interval, the flag `prediction_ood`, a bundle for MOF Discovery Studio |
| 4 | `mofsift campaign init`, `select` | the pool is frozen, four candidates are chosen, two per metal at most, every other row says why not |
| 5 | `mofsift campaign prepare` | VASP inputs with two magnetic configurations for open-shell metals. No POTCAR, nothing submitted |
| 6 | (you, elsewhere) | here an archive with SYNTHETIC outcomes stands in, failures and their cost included |
| 7 | `mofsift campaign ingest`, `update` | the labels of round 1, a second model |
| 8 | `mofsift campaign select` | round 2, without the candidates of round 1 |
| 9 | `mofsift campaign replay`, `stop`, `report` | see below |

With real data, replace the CIF files, the training table and the outcomes. The training table must
hold descriptors computed **as those of the candidates**: same columns, same units, same kind of
geometry. The feature set is checked and another one is refused; when the model was trained on relaxed
structures and the candidates are described as built (or the reverse), the `predict` stage says so.

## What replaying shows, and what comparing shows

- `mofsift campaign replay` chooses every past batch again from what was frozen and compares the tables
  byte for byte. It shows that the **record** is complete. It says nothing about whether the choice was good.
- `compare_strategies.py` asks the other question on a synthetic pool whose outcomes are all known:
  random choice, a frozen model and a model retrained after every round, with the same first training
  table, the same pool and the same number of calculations, failures counted. It repeats this over
  many pools and prints the differences with intervals. In a real campaign the outcomes of the rows
  that were not chosen are unknown, so this comparison cannot be made there unless a part of every batch
  is chosen at random ([campaigns.md](../../docs/campaigns.md)).

What it printed here (30 pools, 32 calculations each, a hit is an invented gap below 1.1 eV):

| First training table | Random | Frozen | Retrained | Retrained minus frozen (95 % interval) |
|---|---|---|---|---|
| follows the rule of the pool | 5.4 hits | 22.9 | 22.9 | 0.03 (-0.13 to 0.23) |
| 1 eV too high for copper and nickel | 5.4 hits | 11.9 | 11.8 | -0.03 (-0.43 to 0.33) |

The second row is the instructive one. Half of the hits are copper, the model believes copper is
high, a greedy choice therefore never computes copper, and so retraining never learns that it was wrong.
Retraining corrects only what was sampled: keep a part of each batch for random or diverse choices.
The numbers are a property of the invented rule. On the data of the reference study retraining changed
the error by 0.01 to 0.02 eV and the model did not find more low gaps than chance
([uncertainty.md](../../docs/uncertainty.md),
[candidate-selection.md](../../docs/candidate-selection.md)).
