# The MOF45 reference benchmark

MOF45 (a provisional name) is the set of DFT calculations of the study mofsift comes from: 45
hypothetical frameworks built with PORMAKE and computed with PBE-D3(BJ), with their outcome, their
cost and, for 36 of them, an accepted band-gap label. It is the only data set at hand in which a
screening step of mofsift can be compared with what a DFT calculation then did, failures included.

It lives in [`benchmarks/mof45/`](../benchmarks/mof45/README.md), outside the package: nothing of it
is imported by mofsift, and the data stay in the repository of the study. mofsift holds a script
that imports them from a checkout at a named commit, a manifest with checksums, and the analyses.

## What it holds

<!-- table:counts -->
| Part of the split | Primary frameworks | Accepted labels | Without a label | Spin runs |
|---|---|---|---|---|
| Iteration 0 | 11 | 6 | 5 | 4 |
| Iteration 1 | 8 | 6 | 2 | 3 |
| Iteration 2 | 8 | 6 | 2 | 3 |
| Pool completion | 18 | 18 | 0 | 15 |
| **Total** | **45** | **36** | **9** | **25** |

- **Primary framework**: one design, `<topology>__<metal>-<node block>__<linker>`, with its original
  name. The three iterations are the batches the study selected; the pool completion is the 18
  frameworks that were eligible in iteration 2 and not selected, computed afterwards. It is not a
  ranked selection and not a fourth iteration.
- **Accepted label**: the PBE gap of a relaxation and a static run that passed the acceptance rules
  of the study. The labels span 0.014 to 3.52 eV; 15 are below 0.5 eV and 28 below 1 eV.
- **Without a label**: five structural failures (collapse or shear in the DFT relaxation), three
  electronic failures (SCF or stability) and one relaxation that was not finished in its wall time.
  The class comes from the outcome the authors recorded and is checked against a second record.
- **Spin-sensitivity run**: a second or third electronic solution of a primary framework at the same
  geometry, from another start of the magnetic moments. These 25 runs belong to 23 frameworks.
  **They are never counted as observations.** For 13 of the 36 labels the accepted gap is the gap
  of such a run (the lowest converged solution); the manifest names the run for every label.

By metal: Co 13 frameworks (12 labels), Fe 11 (9), Zn 9 (8), Cu 8 (7), Mn 3 (0), Ni 1 (0). By net:
`cds` 26 (22), `pcu` 10 (8), `bcu` 7 (6), `nbo` 1 (0), `dia` 1 (0). The cells hold 48 to 304 atoms.
All jobs together used 38,004.1 core-hours, 11,894.0 of them on the nine frameworks without a
label.

## Import

```bash
git clone https://github.com/humbertogn-coder/MOF_3D_Generator
python benchmarks/mof45/import_mof45.py --source MOF_3D_Generator --out mof45
```

The script reads one commit of the reference repository from its git objects (`git archive`); the
default is tag v1.1 (`5c27865`), the released state the study cites. It does not read or change the
working tree, so the checkout may be at any commit. `--commit main` reads another state and the
output says which commit was read; `--worktree` reads the checked-out files instead and requires
them to be identical to the commit. `--check` writes nothing and fails when the committed files
differ from a new import.

The import stops with an error when the source does not hold the data set: other counts than
45 / 36 / 9 / 25 or another split than 11 + 8 + 8 + 18, a spin run without its framework, a label
that is not the gap of the run it names, tables that contradict each other or the structure files,
a failure whose class cannot be established.

It writes:

| File | Content | In mofsift |
|---|---|---|
| `manifest.json` | Source commit, checksums of the 16 files read, licence and citation, counts, and one record per framework | committed |
| `frameworks.csv` | One flat row per framework | committed |
| `geometry_changes.json` | Volume and cell-angle changes computed from structure files | generated, not committed |

A record of the manifest ([schema](../benchmarks/mof45/manifest.schema.json), `schema_version`
1.0) holds: identifier, part of the split and position in the original batch; metal, node block
and family, topology, linker; references to the as-assembled CIF, the CHGNet structure, the DFT
input and the last DFT geometry, each by path and SHA-256; which geometry the DFT relaxation
started from; the accepted gap in eV and the run it comes from; every spin solution with gap,
energy and moments; the convergence flags; the failure class with the recorded reason; and the
cost in core-hours over every job, failed ones included. A value the source does not give is
`null`, never zero.

Volume change is `100 * (V_final / V_initial - 1)` and angle change the largest absolute change of
a cell angle, with the cells as stored. The values the DFT tables record are in the manifest; the
ones the script computes from the structure files (27 final DFT geometries, 44 CHGNet structures)
are in the generated file, where they are checked against the tables.

The data tables are the same at v1.0 (`532093b`), v1.1 and `main` on 2026-12-24 (`3cadf19`): the
45 records are identical, and the manifests differ only in the commit and in the checksum of one
file that is not a data table (`CITATION.cff` at `main`) or whose numbers are printed with more
digits (`results/final/table_excluded.csv` at v1.0).

## Three uses

**1. A verified record of what the DFT did.** The counts, the failure classes and the cost per
framework can be read from `frameworks.csv` without the reference repository. Any analysis of cost
has to include the nine frameworks without a label.

**2. Relaxation validation.** [relaxation-validation.md](relaxation-validation.md) asks whether
the archived CHGNet pre-relaxation would have flagged the five structural failures. It did not,
with the rule mofsift applies.

**3. Electronic benchmark: xTB against the DFT gaps.** Run on 2026-12-25; the numbers are
[below](#result-xtb-against-the-dft-gaps). Two scripts:

```bash
python benchmarks/mof45/prepare_xtb_benchmark.py --source MOF_3D_Generator --out mof45_xtb \
    --geometry as_assembled prerelaxed_chgnet
cd mof45_xtb/as_assembled
mofsift generate mofsift.yaml
mofsift qc mofsift.yaml
mofsift describe mofsift.yaml
cd ../prerelaxed_chgnet
mofsift generate mofsift.yaml
mofsift qc mofsift.yaml
mofsift describe mofsift.yaml
cd ../..
python benchmarks/mof45/xtb_benchmark.py \
    --table mof45_xtb/as_assembled/work/03_describe.csv \
    --mapping mof45_xtb/as_assembled/id_map.csv \
    --table mof45_xtb/prerelaxed_chgnet/work/03_describe.csv \
    --mapping mof45_xtb/prerelaxed_chgnet/id_map.csv \
    --columns xtb_gap xtb_gap_closed_shell xtb_frontier_separation \
        xtb_singly_to_empty_separation xtb_filled_to_singly_separation \
    --out xtb_benchmark.json --summary xtb_benchmark_mof45.json
```

The first script writes, per geometry, the structures (45 as assembled; 44 from the CHGNet archive,
converted to CIF), the mapping from record IDs to benchmark identifiers, and this config:

```yaml
project: mof45_as_assembled
workdir: work
generate:
  source: cifs
  cif_dir: cifs
describe:
  only_qc_passed: false     # a benchmark describes every structure; qc_pass stays in the table
  relax:
    enabled: false          # the geometry is the one of the files
  geometry:
    enabled: false
  xtb:
    enabled: true
    on_missing: error
    method: GFN1-xTB
    spin: high_spin
    max_atoms: 304          # the largest structure of the benchmark, so that none is skipped
```

The second script joins the tables with the manifest and reports, for every column named in
`--columns`: MAE, RMSE and mean signed error (xTB minus DFT), Pearson and Spearman correlation,
all with bootstrap intervals; classification of low gaps (`--low-gap`, `--xtb-threshold`) with
exact binomial intervals and the ROC-AUC; hits among the smallest xTB values against random
selection (`--top-k`); coverage of the labels and the failure rate of the calculations. Its rules:

- A column is evaluated on its own. New xTB columns are evaluated by naming them in `--columns`.
- A statistic is computed inside one geometry and one shell class, decided by the number of
  unpaired electrons the calculation used. For a cell with unpaired electrons the legacy `xtb_gap`
  is a distance between occupation classes of a spin-restricted model, not a band gap, so rows
  with and without unpaired electrons are not pooled unless `--pool-shells` is given for a column
  that means the same for both.
- Strata inside a shell class: metal, node family, topology, open- or closed-shell metal, whether
  the label comes from a spin-sensitivity run, and whether the spin solutions of the framework
  differ by more than `--spin-gap-range` (default 0.1 eV; true for 13 of the 19 labels with two
  converged solutions).
- Every line shows its sample size. Below `--min-n` rows (default 5) no error statistic is
  computed, below `--min-n-rank` (default 8) no correlation, classification or enrichment; the
  output says so instead of giving a number.
- A framework counts once per geometry; a spin-sensitivity run cannot be a row.

With 8 closed-shell labels and 28 open-shell ones, most strata are small. The calculation is light
(GFN1-xTB at the Gamma point; four cells of 50 to 68 atoms took under two seconds each on one
core), but the largest cell has 304 atoms.

### Result: xTB against the DFT gaps

GFN1-xTB (tblite 0.8.0), periodic, Gamma point, `high_spin`, 500 K, on all 45 as-assembled and
all 44 CHGNet-relaxed structures; no calculation failed. Reference: the accepted DFT gap, 36
labels (35 for the relaxed set). Intervals are 95 % bootstrap intervals. "Constant" is the MAE of
predicting each label by the mean of the other labels of the same class: a descriptor with a
larger MAE says less about the size of the gap than no descriptor at all. The aggregates are in
`docs/data/xtb_benchmark_mof45.json`.

| Column | Structures | Labels | MAE (eV) | Constant (eV) | Mean signed error (eV) | Spearman |
|---|---|---|---|---|---|---|
| `xtb_gap_closed_shell` | as assembled | 8 | 0.47 [0.29, 0.66] | 0.23 | -0.37 | 0.48 [-0.33, 0.90] |
| `xtb_gap_closed_shell` | CHGNet-relaxed | 8 | 0.18 [0.09, 0.27] | 0.23 | -0.15 | 0.88 [0.39, 1.00] |
| `xtb_gap`, unpaired electrons | as assembled | 28 | 0.59 [0.51, 0.67] | 0.27 | +0.32 | -0.11 [-0.49, 0.40] |
| `xtb_gap`, unpaired electrons | CHGNet-relaxed | 27 | 0.64 [0.53, 0.75] | 0.27 | +0.32 | -0.02 [-0.42, 0.38] |
| `xtb_frontier_separation`, unpaired electrons | as assembled | 28 | 1.93 [1.71, 2.14] | 0.27 | +1.93 | -0.22 [-0.56, 0.20] |
| `xtb_frontier_separation`, unpaired electrons | CHGNet-relaxed | 27 | 2.21 [1.97, 2.47] | 0.27 | +2.21 | -0.39 [-0.67, -0.00] |
| `xtb_filled_to_singly_separation` | as assembled | 7 | 0.20 [0.14, 0.25] | 0.22 | -0.09 | not computed |
| `xtb_filled_to_singly_separation` | CHGNet-relaxed | 6 | 0.16 [0.08, 0.24] | 0.23 | -0.07 | not computed |
| `xtb_singly_to_empty_separation` | as assembled | 7 | 0.33 [0.16, 0.51] | 0.22 | +0.03 | not computed |
| `xtb_singly_to_empty_separation` | CHGNet-relaxed | 6 | 0.17 [0.08, 0.26] | 0.23 | +0.11 | not computed |

Picking low gaps with `xtb_gap` among the frameworks with unpaired electrons (15 of them have a
DFT gap below 0.5 eV): the five smallest values hold 1 of them on the assembled structures, where
2.7 are expected at random, and 4 on the relaxed ones, where 2.8 are expected (P = 0.24 for a
random choice to do as well). ROC-AUC 0.55 and 0.67.

What this says, on these frameworks only:

- **With unpaired electrons, no xTB column available for all rows is shown to order the
  frameworks by their DFT gap**, and the error is larger than that of a constant. A filter on
  `xtb_gap` is not supported by these data for such frameworks. With `spin: low_spin` a rank correlation of 0.70
  appears, which comes from the metals and vanishes among frameworks of one node
  ([relaxation-value.md](relaxation-value.md#xtb-before-and-after)).
- For the eight closed-shell labels, all of one node (Zn4O) on one net, the relaxed geometry gives
  a smaller error and a positive rank correlation; on the assembled geometry the error is above
  that of a constant. Eight related frameworks do not establish an accuracy, and the
  MAE interval on the relaxed geometry includes the constant.
- Among the labelled frameworks the two separations around the singly occupied levels exist only for copper
  (6 or 7 labels); errors near or below a constant on so few rows are an observation, not a
  validation. DFT gaps of open-shell cells also depend on the magnetic solution.
- The other open-shell cells have fractionally occupied levels at 500 K and are marked
  `unreliable` by `xtb_reliability`: 28 of the 45 as-assembled structures.
- Most DFT relaxations started from the CHGNet structure, so the relaxed set is closer to the
  geometry of the label; this is not evidence on the pre-relaxation itself.

### What the study itself found with xTB

From the tables of the study (`results/xtb/xtb_summary.csv`,
`results/xtb_candidates/xtb_candidates_summary.csv`; its numbers, not recomputed here):

- On a sample of 2,000 QMOF structures stratified by PBE gap, periodic GFN1-xTB against PBE gave
  an MAE of 0.40 eV and a Spearman correlation of 0.90 for closed-shell structures (n = 791), and
  0.73 eV and 0.29 for structures with open-shell 3d metals (n = 1,205).
- On the 18 labels of iterations 0 to 2: for the five Zn4O frameworks an MAE of 0.14 eV at the DFT
  geometry, 0.23 eV at the CHGNet geometry and 0.43 eV as assembled; for the open-shell frameworks
  0.52, 0.53 and 0.61 eV (n = 13, 12 and 13).

These numbers use the gap definition that is `xtb_gap` in mofsift. For cells with unpaired
electrons that quantity is not a band gap (see [limitations.md](limitations.md)), and the initial
audit of mofsift found that it is decided by occupation differences of about 1e-5. That is why the
benchmark keeps the shell classes apart and takes the column names as arguments.

## The surrogate of the study

Two more scripts use the archive of the surrogate models (`data/al/iter0` to `iter3` of the
reference, read at commit `3cadf19`, which holds the training labels of each model).

**Archived predictions against the DFT labels.** `surrogate_evaluation.py` compares the archived
predictions of the four models with the 36 accepted gaps of the manifest: errors on labels a
model was not trained with, the frozen first model against the retrained ones on the same rows,
spreads against errors, the applicability flag, and trivial baselines. Nothing is trained. The
tables and what they do and do not show are on
[uncertainty.md](uncertainty.md#what-the-archived-predictions-of-the-reference-study-show); the
result file is `docs/data/surrogate_evaluation_mof45.json`.

```bash
python benchmarks/mof45/surrogate_evaluation.py --source MOF_3D_Generator --out mof45
```

**Reproduction of the first model.** `reproduce_surrogate.py` trains the preset
`mofal_extra_trees` on the QMOF table as the study did and compares its predictions for the 131
candidates with the archive of iteration 0. It needs `qmof.csv` (QMOF Database, not redistributed;
nothing is downloaded). Run on 2026-12-25 with scikit-learn 1.9.1 (the version of the study) and 1.10.0:
all 131 predictions, both spreads and the applicability flags are identical
(`docs/data/surrogate_reproduction_mof45.json`).

```bash
python benchmarks/mof45/reproduce_surrogate.py --qmof qmof.csv --source MOF_3D_Generator --out mof45
```

## Licence and citation

The licence file of the reference repository puts its code under MIT (copyright 2026 C. H.
Guerrero Navarro, M. Ghotbi, P. B. Balbuena) and the data files of `data/catalogue`, `data/al`,
`data/dft` and `results` under CC BY 4.0. It does not name `data/prerelaxed`, `data/xtb`,
`data/pormake_audit` or `runs`.

mofsift therefore redistributes only `manifest.json` and `frameworks.csv`, which are derived from
the CC BY 4.0 tables. Changes made: values were selected, renamed, rounded and joined per
framework; failure classes, the relation between a label and its run, energy differences, gap
ranges and sums of core-hours were added. Structure files are not copied. Files of the folders the
licence does not name are referenced by path and SHA-256, and numbers computed from them go into
`geometry_changes.json` and `chgnet_criteria.csv`, which the scripts write on request and which
are not committed. One category per framework comes from comparing such files: which geometry the
DFT relaxation started from. The result file of the relaxation validation holds aggregate counts
and the CHGNet volume and angle change of the five failures.

If you use the benchmark, cite the study and its repository, as its `CITATION.cff` asks ("If you
use this code or data, please cite the article and this repository."):

> C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena, *Active learning guided screening of
> three-dimensional metal-organic frameworks: prospective DFT validation and the limits of band gap
> prediction* (manuscript, as named in the README of the repository), and
> *Active learning for low-band-gap 3D metal-organic frameworks (code and data)*,
> <https://github.com/humbertogn-coder/MOF_3D_Generator>, tag v1.1 (commit `5c27865`).

The raw VASP outputs are the Zenodo record 10.5281/zenodo.25618593 (version 1.1, CC BY 4.0). The labels and
decisions of the benchmark were checked against it: [dft.md](dft.md#validation-against-the-raw-outputs).

## Limits

- **Small and selected.** 45 frameworks chosen by an acquisition rule and by eligibility rules
  written after the first failures; four metals, three nets and three node families among the
  labels. No general statement about a method rests on it.
- **One level of theory.** PBE-D3(BJ) without a Hubbard U, two or three magnetic starts per
  framework. The lowest solution found is not known to be the ground state, and 13 labels change
  by 0.07 to 0.74 eV with the start.
- **Labels near zero are fragile.** Several Fe and Co gaps of 0.01 to 0.2 eV separate partly
  occupied from empty states and depend on the occupation threshold (see the audit of the
  reference in `docs/development/audit/reference.md`).
- **Acceptance had exceptions**: relaxations stopped by hand are among the accepted labels.
- **Final DFT geometries of the 18 pool frameworks are not in the repository**, only in the
  record of raw outputs (10.5281/zenodo.25618593, CC BY 4.0); the manifest says `null` for them, and
  `relaxation_value.py prepare --raw` reads them from there.
- **At least three labels are not the lowest solution.** The magnetic controls of the study found lower ones
  ([magnetism.md](magnetism.md#lower-solutions-found-after-the-labels)); the benchmark keeps the labels as published.
- **Cost** is in core-hours of two clusters with nodes of different size.
- **The name is provisional.**
