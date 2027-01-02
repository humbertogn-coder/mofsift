# Changelog

All notable changes are listed here. The format follows Keep a Changelog; versions follow SemVer.

## [Unreleased]

The extension towards a discovery platform, by topic, and
below it the pipeline of milestones 1 to 8, none of which has been released yet. What a user of
an earlier state of the repository must know is in [docs/migration.md](docs/migration.md).

### Preparation of the first release

#### Added
- `docs/cli.md`, `docs/validation.md` (maturity of each part, evidence, negative results; it was
  `docs/development/VALIDATION_REPORT.md`) and a draft of the release notes.
- `.zenodo.json`, kept equal to `CITATION.cff` by a test; a title and keywords for the citation.
- `scripts/build_deposit.py` and `scripts/pending_permission.txt`: a curated archive for a deposit by hand, without the
  files whose licence is not settled.
- A workflow that uploads the files of a GitHub release to PyPI, started by hand, without a stored token. Not in use.
- CI: a job with scikit-learn, and the tests of the sdist run from the sdist.
- The first example of the README is a test.
- `tests/test_scenarios.py`: six complete uses, from one CIF file to the choice that a relaxation changes, with the
  results that the website gives.
- `examples/notebooks/first_screening.ipynb`: a first screening with the plain install; a test runs its cells.
- Links to the website, its explorer and its recipes in the README, the package metadata and `CITATION.cff`.
- The relaxation study gives a second interval, which resamples nodes and not frameworks.

#### Changed
- README and install page: a clone and a commit, not an index that holds no mofsift; three ways to start.
- `docs/validation.md` and `docs/releasing.md` name the jobs of the continuous integration and link to its runs. They no
  longer repeat a result of one day.
- The sdist holds the source, the tests that need nothing else, and the examples. The documentation and the benchmark stay
  in the repository.

#### Fixed
- The extra `generate` asks for PORMAKE below 1.0. Version 1.0.0, published on December 31, 2026, builds some nets on several
  cells, and every such structure failed the composition check.
- `docs/relaxation-value.md` said that relaxing with CHGNet improves the limiting pore diameter. Between nodes the change
  cannot be told from zero, and it is worse for the Co4 clusters.
- Pages that still said that Windows, macOS and the CHGNet job were never run.

### Python interface

#### Added
- `mofsift.screen` and `mofsift.load`: a folder of CIF files, one CIF file, a config file or a set of
  PORMAKE blocks in, a `Screening` out, with `table`, `selected`, `excluded`, `problems`, `summary()`,
  `columns`, `structure()` and `export()`, and one method per stage. The call writes its arguments as a config
  (`work/screen.yaml`) and runs the stages of the command line; the tables are the same byte for byte.
  `docs/python.md`.
- Four example structures with their expected results inside the package (`mofsift.example_cifs`,
  `mofsift.example_expected`), assembled for this purpose and free to redistribute, and `mofsift example`.
- `generate.cif_dir` accepts one CIF file.
- Relaxation: columns `relax_n_bonds_broken`, `relax_n_bonds_formed`, `relax_cell_mode`, `relax_warnings`; the
  worker asks the calculator for forces, stress and elements before the first step and says which relaxation is
  possible; the record names the optimiser, the precision and the capabilities.
- `predict`: the model card records on which geometry (as built or relaxed) the training rows were described, and a
  run with descriptors of another geometry says so.
- `examples/advanced_campaign`: training, uncertainty, batch, VASP inputs, archived outcomes and a second round, on
  synthetic data; and random, frozen and retrained choices at equal budget.
- `benchmarks/mof45/relaxation_value.py` and `finetuning_inventory.py`; `docs/relaxation-value.md`.
- `examples/slurm/smoke_test.slurm`, a table of what each extra installs, and steps for WSL (`docs/install.md`).

#### Changed
- `mofsift run` and `mofsift describe` import only the optional tools the config uses. PyTorch is not loaded for
  a run without a relaxation.

#### Fixed
- CIF files in a work folder or a bundle that lies inside `cif_dir` were read as new candidates.

### Raw VASP outputs of the reference study

#### Added
- `benchmarks/mof45/raw_outputs.py`: the readers and the acceptance rules on the 45 frameworks of the Zenodo record, with
  nothing supplied from a table; `benchmarks/mof45/potential_errors.py`: forces, pressure and energies of CHGNet, with
  and without D3(BJ), against DFT along the relaxations. Results in `docs/data`.
- `relaxation_value.py prepare --raw`: the 18 DFT geometries that the repository does not hold.
- Columns `dft_energy_source` and `dft_relax_steps_source`.

#### Fixed
- A run with a complete `vasprun.xml` and no `OSZICAR` was rejected as unreadable. Its steps and energies are now
  read from `vasprun.xml`, and the row says so.

### Portability

#### Fixed
- `benchmarks/mof45` reads a commit with the line ends stored in it. Git for Windows
  (`core.autocrlf=true`) converted them in `git archive`, so every checksum of a text file differed
  from the one of the same commit on another system.
- The tests do not depend on the terminal (forced colours, width) or on the line ends the system
  writes. The job script of the DFT interface is run by the bash of Git for Windows in the tests on
  Windows, not skipped there.

### Relaxation backends and orbital character

#### Added
- The pre-relaxation runs behind one interface built on ASE calculators
  (`describe.relax.backend`): `chgnet` (the default, as before), `mace` (a MACE model file through
  the calculator of mace-torch) and `calculator` (a function of the user, named as
  `package.module:function` with keyword arguments, imported in the worker process only). One
  worker runs the same optimisation, checks and outputs for all three. `docs/relax.md`.
- Config keys `describe.relax.backend`, `model_version`, `model_path`, `model_name`,
  `allow_model_download`, `device`, `precision`, `calculator`, `calculator_kwargs`. A key that
  the chosen backend does not read is a config error.
- mofsift never downloads model weights unless the config says `allow_model_download: true`; a
  named MACE model without that permission is refused by the config and by the backend.
- Provenance of every backend in the stored record: backend and package version, model with the
  SHA-256 of its file, device and precision where they are settings, and for a user calculator
  its import path, arguments, the class it returned and the checksum of its source file. A
  changed model file is told from a changed package version (`describe.reuse.model_changed`,
  `backend_changed`).
- Columns `relax_backend` and `relax_model_checksum` (read from the stored record, also for
  relaxations stored earlier) and `relax_n_metal_coordination_changed` (reported only: not part
  of `relax_pass`, not a validated criterion).
- Orbital character of the xTB frontier levels, 30 columns: mean Mulliken populations of three
  level sets (the filled levels within 0.05 eV of the highest filled one, the empty levels within
  0.05 eV of the lowest empty one, the singly occupied levels) on metal atoms, carbon, nitrogen,
  oxygen, the other non-metals and the d shells of the metals, the dominant element, an inverse
  participation ratio, the number of levels averaged, the state of the analysis and the negative
  population. Definitions, the check of the conventions of tblite on ethylene and the measured
  cost are in `docs/electronic-descriptors.md`. `describe.xtb.orbital_character: false` switches
  the analysis off.

#### Changed
- The xTB sub-stage is at algorithm version 3; versions 1 and 2 are read. A stored result of an
  older version keeps every value, its new columns are empty, and its `describe_xtb_origin` is
  `archived` (it was `current` for a result of version 2). Nothing is computed again by default.
- The relaxation stays at algorithm version 1: the chgnet backend computes what it computed, and
  the settings of a config without the new keys are unchanged.
- A calculator that returns a non-finite energy or force gives a failed relaxation with that
  reason (category `backend_failure`).

#### Not done
- No MACE model was loaded or run: mace-torch 0.3.17 could not be imported with the PyTorch of
  the development machine (2.16.0). The adapter is tested against a stand-in package, and no
  `mace` extra is declared.

### Selection

- New optional stage `select` after `filter` (`mofsift select CONFIG`; run by `mofsift run` when
  `select.enabled` is true; off by default). It chooses a batch among the eligible rows and writes
  `work/06_select.csv`: no row is removed, and every row gets `select_selected`, its score, rank
  and a reason (`select_reason`). Documentation: `docs/candidate-selection.md`.
- Strategies: `greedy`, `random` (seeded), `lcb`, `ucb`, `maxmin`, `pareto`, `weighted_sum`,
  `per_cost`, and `mofal_acquisition`, the acquisition rule of the reference study as a
  compatibility preset. Constraints: batch size, caps per value of any column, forced rows,
  eligibility conditions in the filter language, a cost budget. The order is total (score,
  `select.tie_break`, record ID). A row with a missing value is never ranked as if it were zero.
- Cost of a row from a column or from a power law with coefficients given in the config (none are
  shipped), summed for the batch and reported with its unit.
- With `select.enabled`, `mofsift export` carries the select columns; the exported rows and the
  bundle format (`schema_version` 1.0.0) are unchanged.
- `benchmarks/mof45/replay_selection.py`: the three batches of the reference study are chosen
  again from the archived predictions and settings, using only what was known at each iteration;
  all three are reproduced row for row (`docs/data/selection_replay_mof45.json`).
- `benchmarks/mof45/selection_retrospective.py`: what the study's rule, greedy and a lower
  confidence bound would have selected from the completed pool of iteration 2, against random
  selection (exact, by enumeration). No rule is shown to do better than random selection
  (`docs/data/selection_retrospective_mof45.json`).

### Prediction

#### Added
- Package `mofsift.predict` and three commands: `mofsift train` (a model from a labelled table,
  written as a folder with the estimator and a model card), `mofsift predict` (the optional stage
  of a run, or any table) and `mofsift evaluate` (a model, a preset on a split, or existing
  predictions against labels). They need scikit-learn (`pip install "mofsift[ml]"`); everything
  else works without it. Guide: `docs/machine-learning.md`.
- Optional stage `predict` between `score` and `filter` (config section `predict`, off by
  default; table `work/04a_predict.csv`). When it is on, the filters read its table and can use
  the prediction columns.
- Feature registry and the compatibility preset `mofal_c`: the 64 descriptors of the reference
  study, equal bit for bit to the study's code on its 131 catalogue frameworks.
- Model preset `mofal_extra_trees` (5 ExtraTrees members of 300 trees, seeds 42, 123, 456, 789,
  2024), equal to the study's training code on the same rows; baselines `mean` and `ridge`;
  ensembles of other sizes through the training spec.
- Prediction columns: `prediction` with unit, target and model; the two spreads
  `prediction_sigma_tree` and `prediction_sigma_seed`, never merged; split conformal intervals
  (`prediction_lower`, `prediction_upper`) from a calibration set kept apart from training; the
  applicability flag `prediction_ood` with its reason (presets `mofal_range`, the study's rule,
  and `zscore_distance`); `prediction_reliability`, a category from status, applicability and
  interval.
- Model cards (`model_card.json`, schema 1.0.0) with feature set, target and unit, checksums and
  row counts of the training data, hyperparameters, seeds, library versions, calibration scores,
  applicability bounds and the SHA-256 of the estimator file. A model is loaded only after its
  card and checksum have been checked; another scikit-learn version is refused unless accepted.
- Splits that keep rows of one structure on one side (random, by group, leave one group out),
  and evaluation reports with bootstrap intervals, baselines on the same rows, results per
  group, measured interval coverage, and a refusal to compute a statistic from fewer than a
  stated number of rows.
- `benchmarks/mof45/surrogate_evaluation.py`: the archived predictions of the reference study
  against its 36 accepted DFT labels, without retraining (`docs/uncertainty.md`, result in
  `docs/data/surrogate_evaluation_mof45.json`). `benchmarks/mof45/reproduce_surrogate.py`: the
  study's surrogate trained again on the QMOF table and compared with the archive; all 131
  predictions are identical (`docs/data/surrogate_reproduction_mof45.json`). Evaluation of the preset on
  20,372 QMOF rows: `docs/machine-learning.md`.
- `examples/prediction/`: a script that writes synthetic tables and a training spec, for trying
  the commands without any data set.

#### Changed
- `mofsift doctor` names what scikit-learn is used for. `CONTRIBUTING.md` and
  `docs/limitations.md` no longer say that models trained by mofsift are out of scope: the
  training code is part of the package; trained models and training data are not shipped.
- A filter that names a prediction column while the `predict` stage is off is reported by
  `mofsift doctor` and before `mofsift run` starts.

### DFT interface

#### Added
- Command group `mofsift dft`, outside the pipeline (`mofsift run` does not call it):
  `prepare` writes VASP input folders for chosen rows, `parse` reads finished runs into
  `work/dft/results.csv` and `work/dft/labels.csv`, `compare` prints the magnetic solutions found
  for each framework, `check-potcar` compares the titles of a POTCAR with a `POTCAR.spec`, `preset`
  prints a preset with the source of every value. Pages `docs/dft.md` and `docs/magnetism.md`.
- No POTCAR is written, stored or printed, and no job is submitted: `POTCAR.spec` names one dataset
  per element, and `run.slurm` comes from a generic template whose site-specific values are
  placeholders (`examples/slurm/vasp_run.slurm`).
- Config section `dft` (optional): preset `mofal_v2`, which reproduces the inputs of the reference
  study tag by tag; user tags per stage, with tags that contradict what mofsift writes refused;
  Gamma-centred meshes by the rule of the preset, Gamma only, or a stated density rule; datasets
  and initial moments per element, never guessed for an element the preset does not hold.
- Magnetic configurations: ferromagnetic, alternating, isolated pairs (the broken-symmetry start
  of the study), explicit moments, and an enumeration of flipped subsets with duplicates under
  global spin inversion and, on request, under symmetry removed, in a fixed order and up to a cap.
- Readers for `OSZICAR`, `EIGENVAL` and `CONTCAR` (validated against the archived runs of the
  reference study) and for `OUTCAR` and `vasprun.xml` (tested on synthetic fragments only). A
  missing or truncated file gives missing values and a recorded reason.
- Acceptance rule set `mofal_labels_v1`, which reproduces the rules of the study with adjustable
  thresholds, gives every run a category and its reasons, never assumes a quantity the files do
  not hold (`undetermined`), and flags fragile cases separately (fractional occupations, a gap
  near zero or dependent on the occupation rule, no ionic convergence, a non-uniform spin state).
- `benchmarks/mof45/dft_validation.py` and `docs/data/dft_validation_mof45.json`: parsed values,
  decisions and rewritten inputs compared with the archive of the reference study, every
  disagreement listed with its likely cause.
- Optional-dependency group `dft` (empty: the interface needs the core only).

#### Changed
- CONTRIBUTING and `docs/limitations.md`: writing DFT inputs and reading results are in scope;
  submitting jobs, pseudopotential files and results of a study are not.
- The config has a new section, so `config_hash` changed for every config; the hashes of the
  stages did not.

### Campaigns

- Command group `mofsift campaign` (`init`, `status`, `select`, `prepare`, `ingest`, `update`,
  `report`, `replay`, `stop`): frozen snapshots per round, outcomes with failures and costs, numbered
  models, stopping rules, a hash-linked journal, and a replay that compares the tables byte for byte.
  It starts no calculation. `docs/campaigns.md`, `examples/campaign.yaml`.

### Secondary building units and linker strain

- `score.sbu`: families of inorganic units (nuclearity, bridges, binding groups, coordination,
  connectivity), seven `sbu_` columns. They agree with the node descriptions of the reference
  catalogue for 130 of 131 frameworks.
- `score.strain`, reserved until now, can be enabled: MMFF94s strain of the linker, six
  `linker_strain` columns, `indeterminate` with a reason when the linker cannot be extracted. Not
  validated; on structures that were not relaxed it measures the assembly.
- Both are off by default and never part of the aggregate.
- `docs/examples.md`: ten worked examples, and which of them were run.

### Corrected after the final audit

Found by an independent review of the branch; each has a test.

- A DFT run without a gap was accepted with an empty label; it is now `undetermined`.
- `campaign update` counted labels as used whose rows lacked a feature; the comparison of models counted a
  structure under another record ID as unseen; records absent from an earlier pool were dropped from it.
- The last line of the campaign journal is protected; a damaged folder is reported, not a traceback; a filter
  table older than the config is refused.
- Linker strain keeps the stereochemistry of the structure (a cis linker was compared with its trans isomer).
- The connectivity of a building unit counts linkers, not terminal ligands.
- Tables are read with exact floats under pandas 2, too: its default parser changed last digits.
- Splits of a table without identity columns keep rows with identical features together and say that nothing
  else is known.
- The `ml` extra no longer installs `shap`, which nothing used.

### Release readiness

- The build needs `hatchling>=1.27`: the declared minimum (1.24) could not read the licence fields.
- `scipy` is declared as a dependency (it was imported directly and arrived only through ASE).
- `docs/development/` (audit, plan, progress pages) is not part of the sdist.
- The packaged config schema is compared with the generated one in full; a test checks that every
  config key has a line in the template of `mofsift init` (`generate.linkers.connection_distance`,
  `conformers`, `qc.require_single_framework` and four keys of `qc.chemistry` were missing).
- Two tests with the real tools no longer encode the orientation PORMAKE gives a phenyl ring: the
  cavity diameter of the reference framework is bounded for every orientation, and a structure on
  which Zeo++ stops is found by what happened in the run instead of being named in the test.
- Statements corrected: `score_aggregate` lies between 1/n and 1, not 0 and 1; `linker_smiles` is
  also known for PORMAKE's metal-free blocks; the relaxation stops on forces and, with
  `relax_cell`, on the cell stress; a record ID names a design, not a framework.

### Stored results, failures and retry

#### Added
- Stored results of relaxation, pore geometry and xTB carry their provenance: checksum of the
  structure file, settings, algorithm version of the sub-stage, backend and backend version as
  installed where the calculation ran, the CHGNet model with the checksum of its checkpoint
  file, library versions, mofsift and Python version, platform, thread settings, time and
  duration, and a checksum of the record itself. `docs/reproducibility.md` describes the record.
- The key of a stored result now holds the algorithm version of its sub-stage
  (`ALGORITHM_VERSION` in `describe/relax.py`, `geometry.py` and `xtb.py`).
- A stored result is validated when it is read (structure, required values, types, finite
  numbers, checksum). An invalid one is computed again where possible and is a `failed` row
  otherwise; it is never shown as `ok`.
- Reuse policy, config section `describe.reuse` (`algorithm_changed`, `backend_changed`,
  `model_changed`, `no_provenance`, `backend_missing`; values `recompute`, `keep`, `reject`). A
  result that the present method would not produce in the same way is computed again or shown
  as an archived result with its original provenance, never as a result of the present method.
- New columns `describe_<sub-stage>_origin` (`current`, `archived`, `no_provenance`) and
  `describe_<sub-stage>_backend` for `relax`, `geometry` and `xtb`.
- Failure categories: new columns `describe_<sub-stage>_failure_category` (also for
  `composition`) with one of `timeout`, `memory_error`, `missing_dependency`,
  `invalid_structure`, `electronic_nonconvergence`, `geometry_nonconvergence`,
  `backend_failure`, `interrupted`, `unknown`. The free-text reason is unchanged.
- The attempts made for a structure are kept in its record (`history`), also after a later
  attempt succeeded.
- `mofsift describe --retry-failed` and `--retry-reason CATEGORY[,CATEGORY]`; config key
  `describe.retry.max_attempts` (default 3). An interrupted attempt, and a time-limit failure
  after the limit was raised, are computed again without being asked.
- A sub-stage module can declare `COMPATIBLE_ALGORITHM_VERSIONS`, `upgrade_stored` and
  `OPTIONAL_COLUMNS`; a backend can return `stored_extra`, which is kept with the record.
- `docs/migration.md`.

#### Changed
- `tools` in `03_describe.meta.json` and in the manifest lists the versions that computed the
  values, read from the stored results, with a warning when a table holds several versions of
  one tool. It no longer lists what is installed on the machine that writes the table, and
  nothing for a sub-stage that is disabled.
- Work folders written by 0.1.0.dev0 keep working: their results are used, not computed again,
  and marked `no_provenance`.

#### Fixed
- `relax_pass` compared the limits with values rounded to 0.01, so a volume change of 20.004 %
  passed a limit of 20 %. The limits are now applied to the exact change of the cell.
- `describe.<sub-stage>.max_atoms` was ignored when the table had no `n_atoms` column. The atoms
  of the structure file are counted then.
- One stored file with text in a numeric value stopped the whole describe stage. It now costs
  one row.

### xTB descriptors

- xTB frontier descriptors from occupation classes (filled, singly occupied, fractional, empty;
  tolerance 0.05 electron). New columns `xtb_gap_closed_shell`, `xtb_frontier_separation`,
  `xtb_filled_to_singly_separation`, `xtb_singly_to_empty_separation`,
  `xtb_fractional_occupation_flag`, `xtb_occupation_sensitivity`, `xtb_spin_assumption`,
  `xtb_reliability` and `xtb_reliability_reason`. A column whose precondition is not met is empty.
- `xtb_gap`, `xtb_homo` and `xtb_lumo` are unchanged, bit for bit, and are now documented as
  legacy quantities: with unpaired electrons `xtb_gap` is a spacing between two levels chosen by
  occupation noise, not a HOMO-LUMO gap. The earlier description (highest doubly occupied level;
  distance from the doubly to the singly occupied levels) was wrong for such rows and is corrected
  in the column dictionary, `docs/describe.md`, `docs/limitations.md` and the tutorial.
- `mofsift describe` prints a note, and a bundle carries a notice, when a table holds rows
  computed with unpaired electrons, saying which columns can be compared. The notice also states
  that `high_spin` and `low_spin` are not magnetic configurations.
- An xTB result holds the levels around the frontier (`stored_extra`), from which the new columns
  can be derived again without a calculation (`mofsift.describe.xtb.recompute_from_stored`).
  Results stored by earlier versions are reused: `mofsift.describe.xtb.upgrade_stored` keeps their
  legacy values and marks them `not_assessed`.
- A calculation with non-finite orbital energies or occupations fails with that reason.
- `docs/electronic-descriptors.md` (definitions, decision table, sensitivity study) and
  `docs/migration.md`.

### Structural checks: dimensionality, identity, duplicates

#### Added
- Periodic dimensionality in the qc stage (`qc.dimensionality`, on by default): the rank of the
  lattice translations that connect an atom to its own periodic images, for every connected
  component of the bonds, computed with integer arithmetic. New columns `qc_dimensionality`,
  `qc_periodic_rank`, `qc_n_periodic_networks`, `qc_n_finite_components`,
  `qc_interpenetration_candidate`, `qc_dimensionality_pass` and `qc_dimensionality_reason`. New
  keys `accepted_dimensions` (default `[2, 3]`), `allow_interpenetration` (true) and
  `guest_policy` (`fail`, `report` or `ignore`; default `fail`). The check of a relaxed structure
  uses the same rules.
- `geometry_hash` for every structure: a hash of the cell and the atoms in it, invariant to the
  order of the atoms and to lattice translations, independent of the text of the CIF.
- Optional search for rows that hold the same periodic structure (`qc.duplicates`, off by
  default; pymatgen `StructureMatcher`): `structure_id`, `duplicate_of`, `duplicate_kind` (`exact`,
  `same_cell`, `other_cell`, `supercell`), and `composition_group` and `conformation_group` for
  rows of one composition that do not match. Nothing is merged or removed.
- `qc_structure_notes`, and a note of the generate stage, for a CIF with several data blocks or
  partly occupied sites.
- `docs/dimensionality.md` and `docs/migration.md`.

#### Changed
- **`qc_pass` depends on the dimensionality.** With the default config a molecule in a box and a
  chain now fail, and stacked sheets and interpenetrated frameworks now pass; a framework with a
  detached fragment fails as before, with another reason. `qc.dimensionality.enabled: false`
  gives the earlier verdicts. See `docs/migration.md`.
- `qc.require_single_framework` defaults to `null` instead of `true`. Given explicitly, `true`
  and `false` keep their earlier meaning.
- The valence check no longer fails a carbon between a non-metal and a metal (cyanide, carbonyl)
  or a hydrogen with a metal farther than the sum of the covalent radii.
- A CIF without atoms is reported as `the file contains no atoms` instead of `StopIteration`.

### Chemistry checks (optional)

#### Added
- Optional chemistry checks in the qc stage, the new package `mofsift.chemistry` and the config
  section `qc.chemistry` (off by default): charge balance, plausibility of oxidation states,
  coordination numbers, coordination geometry, donor atoms, connectivity of the linker,
  carboxylate groups and their number, protonation, metal-ligand distances and composition.
  Each check gives `pass`, `warning`, `fail`, `indeterminate` or `not_applicable` with a reason
  (columns `chem_<check>` and `chem_<check>_reason`, summary in `chem_overall`). Oxidation
  states can be given per metal element (`oxidation_states`) and are otherwise estimated by
  charge counting or from pymatgen's bond-valence statistics, and labelled as estimates
  (`chem_metal_oxidation_states`, `chem_oxidation_state_source`). The checks do not change
  `qc_pass` unless `qc.chemistry.affects_qc_pass` names them; `indeterminate` never rejects a
  structure. New status columns `qc_chemistry_status` and `qc_chemistry_skip_reason`.
- `docs/chemistry.md`, `docs/migration.md`, and `scripts/check_chemistry_catalogue.py`, which runs
  the checks over the frameworks of the reference catalogue.

### Reference benchmark

- Reference benchmark MOF45 (provisional name) in `benchmarks/mof45/`, outside the package: the 45
  frameworks, 36 accepted DFT labels, 9 frameworks without a label and 25 spin-sensitivity runs of
  the study mofsift comes from. `import_mof45.py` reads one commit of a checkout of
  MOF_3D_Generator (default: tag v1.1) from its git objects without changing it, verifies the
  counts and the consistency of the tables, and writes a manifest (JSON Schema, checksums, licence
  and citation, failure classes, cost, and the run each label comes from) and a table per framework.
  The manifest and the table of v1.1 are committed; structure files are referenced by path and
  SHA-256 and not copied.
- `benchmarks/mof45/chgnet_validation.py` and `docs/relaxation-validation.md`: the archived CHGNet
  pre-relaxation of the study against the five DFT structural failures. On this data set
  `relax_pass` flagged none of them (recall 0/5, 95 % interval 0.00 to 0.52). Result file:
  `docs/data/relaxation_validation_mof45.json`.
- `benchmarks/mof45/prepare_xtb_benchmark.py` and `xtb_benchmark.py`: input and statistics of a
  comparison of xTB columns with the accepted DFT gaps, by geometry and shell class, with sample
  sizes, intervals, a constant baseline and a minimum number of rows. Run on 45 as-assembled and
  44 relaxed structures (`docs/data/xtb_benchmark_mof45.json`): for frameworks with unpaired
  electrons `xtb_gap` does not order the DFT gaps (Spearman -0.11 and -0.02).
- `docs/benchmarks.md`; pytest marker `reference` for the tests that need a checkout of the
  reference repository (`MOFSIFT_REFERENCE_REPO`); `benchmarks/` is part of the sdist.

### The pipeline (milestones 1 to 8)

#### Added
- Optional pre-relaxation, the new sub-stage `describe.relax`: every structure that passed qc is
  relaxed with the pretrained CHGNet potential (FIRE, cell and atoms, on the CPU). New columns
  `relax_model`, `relax_converged`, `relax_n_steps`, `relax_fmax_initial`, `relax_fmax_final`,
  `relax_energy_change`, `relax_volume`, `relax_density`, `relax_volume_change`,
  `relax_max_angle_change`, `relax_pass` and `relax_reasons`. `relax_pass` is false when the cell
  volume or a cell angle changed more than the limits of the config, or when the relaxed
  structure no longer passes the structural checks. Off by default
  (`describe.relax.enabled: false`); new extra `relax` (chgnet), which is not part of `all`.
- Pore geometry and xTB read the relaxed structure of a row when it has `relax_pass` true, and
  skip rows with `relax_pass` false (`describe.only_relax_passed`). The new column
  `descriptor_structure` says for every row which structure was read, `relaxed` or `generated`,
  and an export carries that structure.
- Relaxations are stored per structure with the relaxed file and work with `--only relax`,
  `--block` and `--force` like the other slow sub-stages. A row whose relaxation is still to
  come is not described until it has run.
- `docs/relax.md`.
- Tutorial, `docs/tutorial.md`: a first screening from the config to the bundle, with the real
  output of every command, a filter with undecided rows, reading a bundle from Python, opening
  it in MOF Discovery Studio, and the variation that starts from existing CIF files. A test in
  the external tier runs its commands and compares the outcome with the page.
- Reference pages generated from the code: `docs/config.md` (every key of the config, with type,
  limits and default) and `docs/columns.md` (every column, with type, unit and meaning).
  `python -m mofsift.docgen docs` writes them; a test keeps them in step.
- `docs/README.md` (index of the documentation), `docs/troubleshooting.md` (common messages and
  what to do), `docs/releasing.md` (release steps and what is still to be checked before 0.1.0).
- `CONTRIBUTING.md` and issue forms for GitHub.
- Tests of the documentation: commands, options and config snippets shown in the pages exist and
  validate, links resolve, messages quoted in the troubleshooting page are the ones in the code,
  and the version is the same in the package and in `CITATION.cff`.
- `filter` step (`mofsift filter`, table `work/05_filter.csv`): the filters of the config are
  evaluated on every row and recorded in `filter_pass` and `filter_rejected_by`. No row is
  removed. A filter whose answer depends on a missing value is undecided: the row does not pass
  and the missing columns are named; so is a division by zero. `column == None` and
  `column != None` test for a missing value. A filter on a column that no stage writes is reported by `doctor` and stops `run`
  before anything is computed.
- `export` stage (`mofsift export`): the rows that passed are written as a bundle in
  `export/<project>/`: `candidates.csv` (or parquet), `candidates.json` (one JSON record per
  row), `structures/<id>.cif` and `manifest.json`. The manifest holds the config, the filters
  with their counts, what every stage reported, tool versions, a SHA-256 of every file and a
  dictionary of the columns (type, stage, unit, description).
- The export warns, and records in the manifest, when a work table is older than its input or
  than the section of the config it depends on.
- `mofsift validate DIR`: checks a bundle from the folder alone (manifest schema, checksums,
  table, records against the candidate schema and against the table, structure files, counts).
- `mofsift merge A B ... --out DIR`: union of records and columns; missing values are filled
  from the other bundle; different values, or different structure files, for the same record
  stop the merge unless `--on-conflict first|last` is given. The manifest lists the sources.
- JSON Schemas for the manifest and for a candidate record, in `mofsift/schemas/`.
- `mofsift run` now ends with `filter` and `export`.
- New config key `export.out_dir`; new extra `parquet` (pyarrow), part of `all`.
- `docs/export.md`.
- `score` stage (`mofsift score`, table `work/04_score.csv`): linker components (`linker_sa`,
  `linker_sc`, `linker_size`, `linker_rotatable_bonds`) and precedent components
  (`precedent_topology`, `precedent_node`, `precedent_linker`, `precedent_pair`) as separate
  columns, with `score_notes` for what could not be computed. Optional rank-based
  `score_aggregate`.
- Precedent reference built from the synthesised structures of the QMOF database (CC BY 4.0):
  10,595 distinct MOFs. `scripts/build_precedent_reference.py` rebuilds it.
- Validation benchmark, `scripts/validate_score_components.py`, and its result in
  `docs/score-validation.md`: ROC-AUC of every component for synthesised against hypothetical
  MOFs of QMOF, with cross-validated precedent counts. `precedent_node` does not separate the
  sets and cannot be given a weight in the aggregate.
- `linker_smiles` is now also filled for PORMAKE's metal-free blocks (the acid they stand for).
- `docs/score.md`, `docs/running.md` (commands for Windows, a Slurm cluster and GitHub).
- `describe` stage with three sub-stages, each with its own status columns: composition
  descriptors (no extra tool), pore geometry from Zeo++ (pyzeo, or the `network` binary) and
  periodic GFN-xTB gap and frontier levels (tblite).
- Geometry and xTB results are stored per structure and reused; failures are stored with their
  reason. Each structure is computed in its own process, so a tool that ends the process costs
  one row.
- `mofsift describe CONFIG [--only ...] [--block I/N] [--force]`; `--block` is for cluster job
  arrays, and the table can be assembled later on a machine without the tools.
- When Zeo++ stops on a structure it is tried again with the settings in
  `describe.geometry.fallback` (default DEF, then off); the column `zeo_high_accuracy` records
  which setting produced each row.
- Linker scores as functions (`mofsift.score.linker_scores`): SA score (RDKit), SCScore, size and
  rotatable bonds. SCScore is not on PyPI, so its code (ported to current Python) and its original
  weights are included under `src/mofsift/score/_scscore/` with their MIT licence.
- `examples/slurm/grace_describe_array.slurm` and install steps for Grace (TAMU HPRC).
- By default geometry and xTB run only on structures that passed qc (`describe.only_qc_passed`).
- A visible warning when geometry or xTB cannot run because the tool is missing.
- `work/run.log`: what ran, what was skipped and why.
- New config keys: `describe.only_qc_passed`; `describe.geometry.timeout_minutes`;
  `describe.xtb.spin`, `electronic_temperature`, `max_iterations`, `timeout_minutes`.
- Docs: `docs/describe.md`, `docs/install.md` (Linux, Windows with WSL, Slurm clusters); a Slurm
  job-array template in `examples/slurm/`.
- `generate` stage. `source: pormake` enumerates topology x node x edge combinations (nodes are
  matched to vertices by coordination number; `edges: []` connects nodes directly), builds them
  with PORMAKE and records failures and oversized candidates instead of stopping. `source: cifs`
  takes existing CIF files. Structures already in the work folder are reused; `--force` rebuilds.
- `qc` stage: distance, connectivity, valence, composition and node-misfit checks with thresholds
  from the config; `qc_pass` and the reasons per structure. New config key `qc.max_node_rmsd`.
- Working tables (`work/01_generate.csv`, `work/02_qc.csv`) with typed columns, written
  deterministically, plus a `.meta.json` per stage.
- CLI: `mofsift generate`, `mofsift qc`, `mofsift run`. `mofsift doctor CONFIG` now checks the
  topology and block names and reports the number of candidates before anything is built.
- User building blocks (`generate.building_block_dir`); their content is part of the record ID.
- Linkers from SMILES (`generate.linkers`, inline or from a `.smi` file), next to PORMAKE's
  bundled blocks: carboxylic acids are found automatically, `[*]` marks explicit connection
  points; two connection points give an edge, three or more an organic node. The block is
  embedded and optimised with RDKit and written in PORMAKE's format. New column `linker_smiles`.
- Docs: `docs/generate-and-qc.md`; three example configs under `examples/`.
- CI: a job that installs PORMAKE and runs the tests marked `external`.

#### Changed
- The notice about `xtb_gap` in a manifest names the column `descriptor_structure` instead of
  saying that the geometry is unrelaxed, since that now depends on the row.
- The Slurm templates ask for `--only relax,geometry,xtb`, so one array task relaxes (when the
  config turns it on) and describes its block.
- Every key of the config has a description (also in `config.schema.json`). `tools.xtb` is
  described as reserved: this version runs xTB through tblite.
- Each `.meta.json` also records `stage_config_hash`, the hash of the part of the config its
  stage reads.
- `linker_smiles` is empty when a metal-free node is joined to an edge (the two form one larger
  linker, which is not derived); before, the SMILES of both blocks were listed.
- `score.components` lists all eight components by default; new component `precedent_linker`.
- `describe.geometry.high_accuracy` takes `OCC` (default), `DEF` or `false` instead of true/false.
- `generate.edges` may be empty.

#### Fixed
- `score_aggregate` was wrong with pandas 2 when a weighted component that holds whole numbers
  (`precedent_*`, `linker_size`, `linker_rotatable_bonds`) had a missing value: pandas 2 gave the
  missing value a rank. The ranks are now computed the same way on pandas 2 and 3; results with
  pandas 3 are unchanged.
- `mofsift doctor` left a `runtime.log` file in the current folder when PORMAKE was installed
  (PORMAKE creates it on import). PORMAKE is now imported without that side effect and without
  its console output.

#### Added in the first skeleton
- Package skeleton with `src/` layout, MIT licence and three-author metadata.
- Config model (pydantic) with YAML loading, strict validation (unknown keys are errors, with
  suggestions), deterministic config hash and a published JSON Schema.
- Safe filter-expression validation (no function calls, attributes or subscripts).
- Stable record IDs for assembled candidates and for structures read from files.
- Stage contract helpers: status and skip-reason columns, and a checker that a stage only adds columns.
- Tool detection adapters for PORMAKE, pyzeo, tblite, scikit-learn and the Zeo++ and xtb binaries.
- Stage planning shared by `doctor` and the future runner.
- CLI: `mofsift init`, `mofsift doctor [CONFIG] [--json]`, `mofsift --version`.
- CI workflow: ruff, tests on Python 3.11–3.13 (Linux) and the core tier on Windows, wheel build and clean-install smoke test.
