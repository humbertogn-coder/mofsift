# Final audit (2026-12-25)

An independent review of `dev/platform` by a reviewer (an automated agent, not a person) who had written none
of it, in five roles: computational chemist, machine-learning reviewer, package maintainer, reproducibility
reviewer, first-time user. It reported what it could reproduce. **It does not replace a review by the authors.**

## Findings and what was done

| # | Severity | Finding | State |
|---|---|---|---|
| 1 | P0 | A DFT run without a gap became an accepted label with an empty value | fixed, tested; validation numbers updated |
| 2 | P0 | `campaign update` recorded labels as used that the model never saw | fixed, tested |
| 3 | P1 | Frozen-against-retrained comparison leaked through duplicate structures | fixed, tested |
| 4 | P1 | The same comparison is biased when a model chose the labels; no page said so | stated in the report and the page |
| 5 | P1 | Floats read back differently under pandas 2 (false alarms in `replay` and `ingest`) | fixed; run with pandas 2 |
| 6 | P1 | Linker strain contained isomerisation energy | fixed, tested |
| 7 | P1 | An edited or removed last journal line was not found | fixed, tested |
| 8 | P1 | `status` and `report` failed on the damage they should report | fixed, tested |
| 9 | P1 | `campaign select` froze an outdated pool under a newer config | refused now, tested |
| 10 | P1 | Records missing from a later or earlier pool broke `prepare` and the comparison | fixed, tested (comparison) |
| 11 | P1 | One foreign record blocked `ingest` from the DFT tables | skipped and named, tested |
| 12 | P1 | "Rows of one structure never sit on both sides" was false without identity columns | fixed as far as features tell; stated; tested |
| 13 | P1 | A Unicode line separator in a reason made a campaign unreadable | fixed, tested |
| 14 | P2 | Config and campaign on different Windows drives | falls back to an absolute path; not run on Windows |
| 15, 16 | P2 | Same random seed and batch label in every round | seed per round, `round-N`; tested |
| 17 | P2 | `dft.job.template` resolved against the current folder | fixed |
| 18 | P2 | Building-unit connectivity counted terminal ligands | fixed, tested |
| 19, 20 | P2 | A false sentence in `benchmarks.md`; a dead link; an outdated progress table | fixed |
| 21 | P2 | `--max-cost` is blind when costs are unknown | warning, tested |
| 22, 23 | P2 | Unused `shap`; slow start of the command line | removed; `scipy.stats` imported on first use |
| 24 | P2 | An incomplete last journal line blocked every command without help | the message says what to do; tested |

## Checked by the reviewer and found correct

The six committed result files regenerate byte for byte; every number of the xTB benchmark table equals the
result file; a work folder made at `ccd3f77` validates, exports, merges and re-describes with nothing
recomputed; the commands of the README, `campaigns.md` and `examples.md` run as written; importing the package
loads no optional tool; no overclaim on conductivity, magnetic states or ground states was found by a text search.

## Not covered

New xTB runs, CHGNet or MACE relaxations, real VASP output, Windows, macOS, a cluster, the chemistry checks and
the magnetic enumeration beyond their wording, the tutorial.
