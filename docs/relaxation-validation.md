# Does the CHGNet pre-relaxation anticipate DFT structural failures?

A check of the [pre-relaxation](relax.md) against the one data set in which the answer is known:
the 45 frameworks of the [MOF45 benchmark](benchmarks.md), of which five collapsed or sheared in
the DFT relaxation.

*Later work:* [relaxation-value.md](relaxation-value.md) relaxed all 45 frameworks again, looked at why the five were
not found, and compares the geometry, the pores and xTB with those at the DFT geometry. This page stays as the
record of the archived data.

**Question.** Would a criterion computed on the CHGNet result, before any DFT calculation, have
flagged the frameworks that then failed structurally in DFT?

**Answer for this data set.** No, not with the rule mofsift applies. `relax_pass` passed all 44
archived CHGNet structures, the five later failures included: it anticipated 0 of 5 (95 % interval
of the recall 0.00 to 0.52). The volume and angle limits, the repeated structural checks and the
convergence flag flagged none of them either, and the failures changed their volume less under
CHGNet than most frameworks that DFT accepted. A change of the coordination number of a metal atom
between the as-assembled and the CHGNet structure was found in 4 of the 5 failures (0.28 to 0.99)
and in 2 of 35 accepted frameworks. That count holds for one definition of a bond only, the four
come from three node building blocks, and both accepted frameworks it would have removed have a
gap below 0.5 eV. It is an observation on this set, not a validated criterion.

The data set is small and selected: five positives, one study, one potential. Nothing on this page
supports a statement about other frameworks.

## Data

The reference study pre-relaxed its PORMAKE structures with CHGNet and archived, for 44 of its 45
frameworks, the relaxed structure and one log row (largest force before and after, steps,
converged, volumes). Its script uses the FIRE optimiser with a force limit of 0.05 eV/angstrom, at
most 1500 steps, the cell relaxed with the atoms, and pins chgnet 0.4.2. `describe.relax` of
mofsift uses the same optimiser and the same limits, but it is another implementation: the
archived structures were not made by mofsift. No trajectory and no energy is archived, and nothing
was relaxed again for this page.

The DFT outcome of each framework comes from the benchmark manifest:

<!-- table:population -->
| DFT outcome | Frameworks | With a CHGNet archive | DFT started as assembled | DFT started from CHGNet |
|---|---|---|---|---|
| DFT structural failure (positive) | 5 | 5 | 3 | 2 |
| Accepted DFT label (negative) | 36 | 35 | 2 | 34 |
| Electronic failure (separate) | 3 | 3 | 0 | 3 |
| Wall-time exclusion (separate) | 1 | 1 | 0 | 1 |
| **All** | **45** | **44** | **5** | **40** |

- **Positive**: structural failure in DFT (collapse or shear), as the study recorded it.
- **Negative**: an accepted DFT label. The study accepted a relaxation whose volume changed by at
  most 20 % and whose cell angles changed by at most 10 degrees against the as-assembled
  structure, among other conditions; "accepted" therefore includes volume changes of up to 14.5 %.
  One accepted framework has no CHGNet archive and cannot be screened.
- **Separate**: three electronic failures and one relaxation that was not finished in its wall
  time. These relaxations did not end, so it is not known whether the framework keeps its shape in
  DFT. They are neither positives nor negatives and are reported in their own columns.

## Method

`benchmarks/mof45/chgnet_validation.py` works in two stages that do not share data.

1. **Screen.** The criteria are computed from the as-assembled CIF, the archived CHGNet structure
   and the CHGNet log row. This stage reads the source through an object that refuses every path
   outside `data/catalogue/cifs/` and `data/prerelaxed/`, so a final DFT geometry or a DFT table
   cannot enter a criterion; a test checks the refusal.
2. **Outcome.** Outcome class, gap and cost are joined to the flags afterwards.

Criteria (a flag means "predicted to fail structurally"):

| Criterion | Flag when |
|---|---|
| `relax_pass_false` | `relax_pass` of mofsift would be false: one of the next three |
| `volume_change_above_20pct`, `..._10pct` | the cell volume changed by more than 20 % (the limit of mofsift) or 10 % |
| `angle_change_above_10deg`, `..._5deg` | a cell angle changed by more than 10 degrees (the limit of mofsift) or 5 degrees |
| `qc_recheck_failed` | the relaxed structure fails the structural checks (`mofsift.qc.check_atoms`, default thresholds), including a new contact between atoms that are not bonded in the building blocks |
| `not_converged` | the log does not mark the run converged (largest force above the limit) |
| `bond_graph_changed` | a bond appeared or disappeared between the as-assembled and the relaxed structure |
| `metal_coordination_changed` | the number of bonded neighbours of a metal atom changed |

A bond is defined as in the structural checks of mofsift: two atoms closer than 1.20 times the sum
of their covalent radii. The relaxed files list the atoms grouped by element; they are matched to
the CIF by element and order, and the two bond criteria were also evaluated without that
correspondence (multisets of atom environments and of metal coordination numbers), with the same
flags for all 44 frameworks. The contact check uses the bond list in the CIF and ran for all 44.

Volume change is `100 * (V_relaxed / V_assembled - 1)`; angle change is the largest absolute
change of a cell angle, with the cells as stored.

Every proportion is given as `k/n = value (95 % interval)` with an exact binomial
(Clopper-Pearson) interval. The interval of the balanced accuracy combines the intervals of recall
and specificity (Bonferroni) and is conservative. **With five positives the intervals are wide:**
a recall of 0/5 is compatible with a true recall of up to 0.52, and 4/5 with anything from 0.28
to 0.99.

## Results

<!-- table:summary -->
- `relax_pass`, the rule mofsift applies, is false for 0 of the 44 archived CHGNet results. It flagged 0 of the 5 DFT structural failures: recall 0/5 = 0.00 (0.00 to 0.52).
- Criteria that flagged no framework at all: `relax_pass_false`, `volume_change_above_20pct`, `angle_change_above_10deg`, `angle_change_above_5deg`, `qc_recheck_failed`, `not_converged`.
- The CHGNet volume change of the structural failures is at most 3.23 % in absolute value; that of the accepted frameworks reaches 12.437 %. ROC-AUC of the absolute volume change: 0.15 (0.5 is no separation; below 0.5 the failures changed less).
- `metal_coordination_changed` flagged 4 of the 5 structural failures (recall 4/5 = 0.80 (0.28 to 0.99)) and 2 of the 35 accepted frameworks (false-rejection rate 2/35 = 0.06 (0.01 to 0.19)). `bond_graph_changed` flagged 4 and 4.
- With bond factors from 1.10 to 1.30, `metal_coordination_changed` flagged 2 to 4 of the 5 failures and 2 to 13 of the 35 accepted frameworks.
- Of the 2 structural failures whose DFT relaxation started from the CHGNet structure, `relax_pass_false` flagged 0 and `metal_coordination_changed` 1.
- The 5 structural failures used 5,760.0 of 38,004.1 core-hours (15.2 %). `relax_pass_false` would have avoided 0.0 core-hours of them; `metal_coordination_changed` 4,224.0, while removing 2 accepted labels that cost 1,462.0 core-hours, 2 below 0.5 eV and 2 below 1 eV.
- The archived CHGNet runs of the 44 frameworks took 5,033 s in total according to the log.

<!-- table:criteria -->
| Criterion | Flagged | TP | FP | FN | TN | Recall | False-rejection rate | Precision | Balanced accuracy | Retention |
|---|---|---|---|---|---|---|---|---|---|---|
| `relax_pass_false` | 0/44 | 0 | 0 | 5 | 35 | 0/5 = 0.00 (0.00 to 0.52) | 0/35 = 0.00 (0.00 to 0.10) | not defined | 0.50 (0.44 to 0.79) | 44/44 = 1.00 (0.92 to 1.00) |
| `volume_change_above_20pct` | 0/44 | 0 | 0 | 5 | 35 | 0/5 = 0.00 (0.00 to 0.52) | 0/35 = 0.00 (0.00 to 0.10) | not defined | 0.50 (0.44 to 0.79) | 44/44 = 1.00 (0.92 to 1.00) |
| `volume_change_above_10pct` | 3/44 | 0 | 3 | 5 | 32 | 0/5 = 0.00 (0.00 to 0.52) | 3/35 = 0.09 (0.02 to 0.23) | 0/3 = 0.00 (0.00 to 0.71) | 0.46 (0.37 to 0.78) | 41/44 = 0.93 (0.81 to 0.99) |
| `angle_change_above_10deg` | 0/44 | 0 | 0 | 5 | 35 | 0/5 = 0.00 (0.00 to 0.52) | 0/35 = 0.00 (0.00 to 0.10) | not defined | 0.50 (0.44 to 0.79) | 44/44 = 1.00 (0.92 to 1.00) |
| `angle_change_above_5deg` | 0/44 | 0 | 0 | 5 | 35 | 0/5 = 0.00 (0.00 to 0.52) | 0/35 = 0.00 (0.00 to 0.10) | not defined | 0.50 (0.44 to 0.79) | 44/44 = 1.00 (0.92 to 1.00) |
| `qc_recheck_failed` | 0/44 | 0 | 0 | 5 | 35 | 0/5 = 0.00 (0.00 to 0.52) | 0/35 = 0.00 (0.00 to 0.10) | not defined | 0.50 (0.44 to 0.79) | 44/44 = 1.00 (0.92 to 1.00) |
| `not_converged` | 0/44 | 0 | 0 | 5 | 35 | 0/5 = 0.00 (0.00 to 0.52) | 0/35 = 0.00 (0.00 to 0.10) | not defined | 0.50 (0.44 to 0.79) | 44/44 = 1.00 (0.92 to 1.00) |
| `bond_graph_changed` | 9/44 | 4 | 4 | 1 | 31 | 4/5 = 0.80 (0.28 to 0.99) | 4/35 = 0.11 (0.03 to 0.27) | 4/8 = 0.50 (0.16 to 0.84) | 0.84 (0.47 to 0.99) | 35/44 = 0.80 (0.65 to 0.90) |
| `metal_coordination_changed` | 7/44 | 4 | 2 | 1 | 33 | 4/5 = 0.80 (0.28 to 0.99) | 2/35 = 0.06 (0.01 to 0.19) | 4/6 = 0.67 (0.22 to 0.96) | 0.87 (0.51 to 1.00) | 37/44 = 0.84 (0.70 to 0.93) |

Recall is TP / (TP + FN); the false-rejection rate is FP / (FP + TN), the share of accepted
frameworks that the criterion would have removed; retention is the share of the 44 screened
frameworks that are kept.

### What a criterion would have cost and saved

<!-- table:consequences -->
| Criterion | Electronic failures flagged | Wall-time exclusions flagged | Core-hours avoided on structural failures | Core-hours of flagged accepted frameworks | Labels below 0.5 eV removed | Labels below 1 eV removed |
|---|---|---|---|---|---|---|
| `relax_pass_false` | 0/3 | 0/1 | 0.0 of 5,760.0 | 0.0 | 0/15 | 0/27 |
| `volume_change_above_20pct` | 0/3 | 0/1 | 0.0 of 5,760.0 | 0.0 | 0/15 | 0/27 |
| `volume_change_above_10pct` | 0/3 | 0/1 | 0.0 of 5,760.0 | 1,205.6 | 1/15 | 2/27 |
| `angle_change_above_10deg` | 0/3 | 0/1 | 0.0 of 5,760.0 | 0.0 | 0/15 | 0/27 |
| `angle_change_above_5deg` | 0/3 | 0/1 | 0.0 of 5,760.0 | 0.0 | 0/15 | 0/27 |
| `qc_recheck_failed` | 0/3 | 0/1 | 0.0 of 5,760.0 | 0.0 | 0/15 | 0/27 |
| `not_converged` | 0/3 | 0/1 | 0.0 of 5,760.0 | 0.0 | 0/15 | 0/27 |
| `bond_graph_changed` | 1/3 | 0/1 | 4,224.0 of 5,760.0 | 5,052.0 | 3/15 | 4/27 |
| `metal_coordination_changed` | 1/3 | 0/1 | 4,224.0 of 5,760.0 | 1,462.0 | 2/15 | 2/27 |

Core-hours are those of the compute logs of the study, every job counted whatever its end state.
The two clusters have nodes of different size and the hours are not normalised. The low-gap
columns count accepted labels with a CHGNet archive.

### The five structural failures

<!-- table:structural_failures -->
| Framework | DFT started from | DFT: volume, angle | CHGNet: volume, angle | `relax_pass` | Bonds added / removed | Metal atoms with changed coordination | Core-hours |
|---|---|---|---|---|---|---|---|
| `cds__Zn-N153__short-H` | as assembled | -14.8 %, 24.8 deg | -0.27 %, 0.10 deg | true | 2 / 0 | 4 of 4 | 1,152.0 |
| `pcu__Mn-N548__short-Nring1` | as assembled | -49.0 %, 22.6 deg | +1.90 %, 4.19 deg | true | 2 / 3 | 3 of 3 | 1,152.0 |
| `pcu__Mn-N548__short-H` | as assembled | -51.3 %, 24.1 deg | -3.23 %, 1.81 deg | true | 2 / 0 | 2 of 3 | 1,152.0 |
| `cds__Mn-N288__short-F4` | CHGNet | -20.9 %, 8.7 deg | +1.50 %, 0.15 deg | true | 4 / 0 | 4 of 4 | 768.0 |
| `bcu__Fe-N350__short-H` | CHGNet | -25.3 %, 5.4 deg | +0.62 %, 0.32 deg | true | 0 / 0 | 0 of 8 | 1,536.0 |

The DFT columns describe the outcome (last geometry of the DFT relaxation against the
as-assembled structure); they are not inputs of any criterion.

### Continuous quantities

<!-- table:descriptors -->
| Quantity of the CHGNet result | ROC-AUC | Structural failures: min, median, max | Accepted: min, median, max |
|---|---|---|---|
| absolute volume change, % | 0.15 | 0.266, 1.499, 3.23 (n = 5) | 0.284, 4.363, 12.437 (n = 35) |
| largest cell-angle change, degrees | 0.70 | 0.101, 0.32, 4.187 (n = 5) | 0.017, 0.18, 0.959 (n = 35) |
| bonds that appeared or disappeared | 0.83 | 0, 2, 5 (n = 5) | 0, 0, 6 (n = 35) |
| share of the metal atoms whose coordination number changed | 0.89 | 0, 1, 1 (n = 5) | 0, 0, 0.375 (n = 35) |
| largest displacement of an atom, angstrom | 0.74 | 0.272, 0.965, 1.917 (n = 5) | 0.179, 0.513, 1.827 (n = 35) |
| largest force before the relaxation, eV/angstrom | 0.60 | 6.404, 12.003, 22.574 (n = 5) | 2.467, 7.416, 31.21 (n = 35) |
| optimiser steps | 0.48 | 61, 169, 817 (n = 5) | 89, 249, 523 (n = 35) |

The ROC-AUC is the probability that a structural failure has the larger value than an accepted
framework; 0.5 means no separation. No threshold was chosen from these numbers.

### The bond criteria depend on the definition of a bond

<!-- table:bond_factor_sensitivity -->
| Bond factor | Bond graph: failures flagged | Bond graph: accepted flagged | Metal coordination: failures flagged | Metal coordination: accepted flagged | Metal-ligand coordination: failures flagged | Metal-ligand coordination: accepted flagged |
|---|---|---|---|---|---|---|
| 1.10 | 3/5 | 9/35 | 3/5 | 9/35 | 3/5 | 1/35 |
| 1.15 | 2/5 | 4/35 | 2/5 | 4/35 | 2/5 | 2/35 |
| 1.20 | 4/5 | 4/35 | 4/5 | 2/35 | 3/5 | 2/35 |
| 1.25 | 3/5 | 5/35 | 3/5 | 4/35 | 2/5 | 2/35 |
| 1.30 | 3/5 | 16/35 | 3/5 | 13/35 | 2/5 | 4/35 |

The factor 1.20 is the default of mofsift and was fixed before this analysis; it is also the
factor at which the criteria flag most failures. The third pair of columns counts only non-metal
neighbours of a metal atom, so that a metal-metal contact that crosses the distance limit is not a
change. A criterion that loses one or two of its four hits when a distance limit moves by 4 % is
not robust.

## Which geometry DFT started from

Five DFT relaxations, all in iteration 0, started from the as-assembled structure; the other 40
started from the CHGNet structure (the input file has the checksum of the archived one). Six
frameworks of iteration 0 had a first DFT relaxation from the as-assembled structure that was
given up and restarted from the CHGNet structure (four were later accepted, two failed
electronically).

<!-- table:by_dft_start -->
| Criterion | Started as assembled: TP / FP / FN / TN | Started from CHGNet: TP / FP / FN / TN | Recall, started as assembled | Recall, started from CHGNet |
|---|---|---|---|---|
| `relax_pass_false` | 0 / 0 / 3 / 1 | 0 / 0 / 2 / 34 | 0/3 = 0.00 (0.00 to 0.71) | 0/2 = 0.00 (0.00 to 0.84) |
| `volume_change_above_20pct` | 0 / 0 / 3 / 1 | 0 / 0 / 2 / 34 | 0/3 = 0.00 (0.00 to 0.71) | 0/2 = 0.00 (0.00 to 0.84) |
| `volume_change_above_10pct` | 0 / 0 / 3 / 1 | 0 / 3 / 2 / 31 | 0/3 = 0.00 (0.00 to 0.71) | 0/2 = 0.00 (0.00 to 0.84) |
| `angle_change_above_10deg` | 0 / 0 / 3 / 1 | 0 / 0 / 2 / 34 | 0/3 = 0.00 (0.00 to 0.71) | 0/2 = 0.00 (0.00 to 0.84) |
| `angle_change_above_5deg` | 0 / 0 / 3 / 1 | 0 / 0 / 2 / 34 | 0/3 = 0.00 (0.00 to 0.71) | 0/2 = 0.00 (0.00 to 0.84) |
| `qc_recheck_failed` | 0 / 0 / 3 / 1 | 0 / 0 / 2 / 34 | 0/3 = 0.00 (0.00 to 0.71) | 0/2 = 0.00 (0.00 to 0.84) |
| `not_converged` | 0 / 0 / 3 / 1 | 0 / 0 / 2 / 34 | 0/3 = 0.00 (0.00 to 0.71) | 0/2 = 0.00 (0.00 to 0.84) |
| `bond_graph_changed` | 3 / 0 / 0 / 1 | 1 / 4 / 1 / 30 | 3/3 = 1.00 (0.29 to 1.00) | 1/2 = 0.50 (0.01 to 0.99) |
| `metal_coordination_changed` | 3 / 0 / 0 / 1 | 1 / 2 / 1 / 32 | 3/3 = 1.00 (0.29 to 1.00) | 1/2 = 0.50 (0.01 to 0.99) |

What can be concluded:

- For the frameworks whose DFT relaxation started from the CHGNet structure, the screen and the
  DFT input are the same structure, and the question is well posed. Two of them failed
  structurally. `relax_pass` anticipated neither; the bond criteria flagged one of the two. Two
  positives constrain almost nothing (recall interval 0.00 to 0.84 for 0/2).
- CHGNet does not reproduce the collapse: the three frameworks that DFT collapsed or sheared from
  the as-assembled structure (volume changes of -15 % to -51 %) were relaxed by CHGNet from the
  same structure with volume changes of at most 3.3 % in absolute value.

What cannot be concluded:

- Whether these three would have failed in DFT from the CHGNet structure. They were never
  started from it. Their flags by the bond criteria describe the CHGNet result, but the outcome
  belongs to another starting point, so "3 of 3" is not evidence that the criterion anticipates a
  failure of the calculation that would follow it.
- Whether the starting geometry causes or prevents a collapse. No framework was relaxed to the end
  in DFT from both structures, and the starting geometry is confounded with the iteration and with
  the node families: after iteration 0 the study excluded the node families that had failed.

## Limits

- **Five positives**, from four node building blocks (two share one). The four that the bond
  criteria flag come from three node blocks, and all accepted frameworks they flag are built on
  the two M4 nodes of the `bcu` net, one of which is the node of the failure they miss. The
  criterion may be telling node types apart rather than anticipating a collapse.
- **A selected set.** The frameworks were chosen by an acquisition rule and, after the first
  iteration, by eligibility rules written from the failures. They are not a sample of any
  population of hypothetical MOFs.
- **One potential, one setting, archived results.** Another model, another optimiser or a longer
  run was not tried, and could not be without relaxing again. The rule of mofsift is evaluated on
  structures relaxed by the script of the study, not by `describe.relax`.
- **The bond criteria were evaluated after the data existed.** Their definition is the default of
  mofsift, but nothing here is a prospective test.
- **"Before DFT" means computable before DFT.** For three of the failures the archived CHGNet run
  was made after their DFT relaxation.
- **Negatives are defined by the acceptance rules of the study**, which include relaxations
  stopped by hand.
- **Cost** is counted in core-hours of two different clusters.

## Reproduce

```bash
git clone https://github.com/humbertogn-coder/MOF_3D_Generator
python benchmarks/mof45/chgnet_validation.py --source MOF_3D_Generator --out out --markdown
```

The script reads tag v1.1 (`5c27865`) of the reference repository from its git objects, changes
nothing in it, and takes about fifteen seconds. It prints the tables of this page and writes
`out/relaxation_validation_mof45.json`, which is identical to
[`data/relaxation_validation_mof45.json`](data/relaxation_validation_mof45.json), and
`out/chgnet_criteria.csv` with one row per framework. The per-framework table is computed from a
folder that the licence file of the reference does not name and is not part of mofsift.

The study: C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena, *Active learning for low-band-gap
3D metal-organic frameworks (code and data)*, <https://github.com/humbertogn-coder/MOF_3D_Generator>
(data under CC BY 4.0). See [benchmarks.md](benchmarks.md) for the licence terms and the citation.
