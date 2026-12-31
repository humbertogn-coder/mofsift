# Worked examples

Thirteen complete examples. "Run here" says what was executed on the development machine (Linux) and what
was not.

| # | Example | Where | Run here |
|---|---|---|---|
| 1 | A first screening, for newcomers | [tutorial.md](tutorial.md) | yes |
| 2 | Screening your own CIF files | `examples/existing_cifs.yaml`; [tutorial.md](tutorial.md) | yes |
| 3 | MOFs from SMILES linkers | `examples/linkers_from_smiles.yaml`; [generate-and-qc.md](generate-and-qc.md) | yes |
| 4 | Pore geometry and electronic descriptors | `examples/pormake_small.yaml`; [describe.md](describe.md), [electronic-descriptors.md](electronic-descriptors.md) | yes |
| 5 | Training a property predictor | `examples/prediction/`; [machine-learning.md](machine-learning.md) | yes, on **synthetic** data |
| 6 | Choosing candidates with a limited DFT budget | below; [candidate-selection.md](candidate-selection.md) | yes |
| 7 | Preparing VASP calculations | below; [dft.md](dft.md) | inputs yes; VASP no |
| 8 | Parsing archived calculations | below; [dft.md](dft.md) | yes, on the archive of the reference study |
| 9 | Replaying a historical campaign | below; [candidate-selection.md](candidate-selection.md) | yes |
| 10 | A reproducible benchmark | below; [benchmarks.md](benchmarks.md) | yes |
| 11 | From a folder of CIF files to a table, in Python | [python.md](python.md); without and with a relaxation | yes, both |
| 12 | A campaign from training to a second round | [examples/advanced_campaign](../examples/advanced_campaign/README.md) | yes, on **synthetic** data; no VASP |
| 13 | The four example structures, step by step | [first_screening.ipynb](../examples/notebooks/first_screening.ipynb), a Jupyter notebook; plain install | yes, in a new environment |

**New to mofsift: 13 or 11, then 1.** 5 to 10 and 12 are for later.

Examples 8 to 10 read a checkout of the reference repository and change nothing in it:

```bash
git clone https://github.com/humbertogn-coder/MOF_3D_Generator
```

## 6. A limited DFT budget

`cost` says what a candidate would cost. Here it is a power of the number of atoms; **the two
numbers are placeholders**: fit them to your own finished calculations. The batch takes the smallest
predicted gaps until eight are chosen or 5,000 core-hours are spent, with at most three per net.

```yaml
select:
  enabled: true
  strategy: greedy
  column: xtb_gap_closed_shell
  direction: minimise
  batch_size: 8
  caps: {topology: 3}
  cost:
    source: power_law
    coefficient: 0.02        # placeholder
    exponent: 2.0            # placeholder
    unit: core-hours
    budget: 5000
```

`mofsift select CONFIG` writes `work/06_select.csv`. Every row says why it was chosen or not
(`select_reason`). For several rounds use a [campaign](campaigns.md).

## 7. VASP inputs

```bash
mofsift dft prepare examples/campaign.yaml --dry-run    # after 'mofsift run'
mofsift dft prepare examples/campaign.yaml
```

Each folder holds POSCAR, INCAR, KPOINTS, `POTCAR.spec` and a job script with `EDIT_` placeholders.
You build the POTCAR from your licensed files, fill the placeholders and submit.

## 8. Archived calculations

```bash
python benchmarks/mof45/dft_validation.py --source MOF_3D_Generator --out out
```

reads the archived VASP outputs of the reference study with the parsers of mofsift and compares
gaps, energies and decisions with the published tables. For your own runs: `mofsift dft parse CONFIG`.

## 9. A historical campaign

```bash
python benchmarks/mof45/replay_selection.py --source MOF_3D_Generator --out out
```

chooses the three batches of the study again from what was known at each iteration; all three come out
row for row. A campaign made with mofsift is replayed with `mofsift campaign replay DIR`.

## 10. A benchmark

```bash
python benchmarks/mof45/import_mof45.py --source MOF_3D_Generator --out mof45
python benchmarks/mof45/chgnet_validation.py --source MOF_3D_Generator --out out --markdown
```

The first command verifies the counts of the data set and writes its manifest; the second answers
whether the pre-relaxation foresaw the DFT failures (it did not:
[relaxation-validation.md](relaxation-validation.md)). The xTB benchmark takes longer:
[benchmarks.md](benchmarks.md).
