# Limitations

Read this before using any number produced with mofsift.

## Structures

- Every structure is hypothetical: assembled in silico from building blocks, or supplied by you.
- Passing QC means the geometry passed geometric and compositional checks (no overlapping atoms,
  a bonded network that is periodic in two or three directions without detached fragments,
  sensible H and C coordination, expected formula, node that fits its vertex). It does not
  establish thermodynamic or mechanical stability, or that the framework can be synthesised.
- The periodic dimensionality, the interpenetration flag and the duplicate groups follow from
  bonds detected with covalent radii. A long bond that is missed, or a close contact that is
  taken for a bond, changes them ([dimensionality.md](dimensionality.md#limits-and-cost)). The
  interpenetration flag does not see two sheets woven into one layer, and it says nothing on
  catenation.
- A CIF with several data blocks or partly occupied sites is read as one ordered structure;
  `qc_structure_notes` says when that happened. The numbers of such a row describe that one
  structure, not the disordered crystal.
- Assembled geometries are not relaxed unless the [pre-relaxation](relax.md) is turned on. They
  can contain compressed bonds at node-linker junctions (counted in `qc_n_short_bonds`). Pore
  descriptors and xTB gaps computed on unrelaxed geometries change after relaxation; the column
  `descriptor_structure` says which geometry a row was described on.
- `relax_pass` comes, by default, from a machine-learned potential (CHGNet) trained mostly on inorganic
  crystals, without a dispersion correction. It is a screen for frameworks that lose their
  shape, not evidence of stability, and it can be wrong in both directions. A relaxation stops in the nearest
  minimum: for the five frameworks of the reference study that collapsed in DFT, CHGNet itself puts the collapsed
  structure lower in energy, and does not reach it ([relaxation-value.md](relaxation-value.md)).
- Bonds are detected from covalent radii. Unusual coordination (bridging hydrides, agostic
  contacts, disordered sites in experimental CIFs) can fail the valence check without being wrong;
  the thresholds and the individual checks can be switched in the `qc` section.

## Chemistry checks

- The optional [chemistry checks](chemistry.md) are heuristics on a bond graph made from covalent
  radii. A category is a grade of plausibility, not a statement about synthesis or stability.
- Oxidation states that you do not give are estimates (charge counting, or pymatgen's
  bond-valence statistics) and are labelled as such. They are not the states a calculation or a
  measurement would find.
- Charge balance assumes a neutral framework with every ion in the file and ligands whose charge
  follows from their neighbours. Redox-active ligands, missing hydrogen atoms and frameworks that
  are charged by design cannot be judged; `indeterminate` is the honest answer and never rejects
  a structure.
- In structures that are not relaxed, a contact inside the bond cutoff counts as a bond. The
  warnings it causes (over-bound carboxylates, linker atoms with unexpected neighbours) describe
  the geometry as built. The relaxed structure is not checked again.

## Generation

- Building blocks are PORMAKE blocks (bundled, or your own in PORMAKE's `.xyz` format) and
  linkers converted from SMILES.
- A linker from SMILES is one conformer: the lowest in MMFF94 energy of a small set embedded by
  RDKit. For a rigid aromatic linker that is the geometry; for a flexible one it is one choice
  among many, and bent linkers are flagged but still built.
- Carboxylic acid groups are removed from a SMILES linker because PORMAKE's carboxylate nodes
  already contain the carboxylate. With a node that does not, the framework would lack those
  atoms: mark the connection points with `[*]` instead. mofsift cannot tell which kind of node a
  block is.
- The coordinates RDKit produces can differ in the last digits between RDKit versions and
  platforms. Record IDs do not: they depend on the SMILES, the seed and the conversion settings.
- `linker_smiles` is known for linkers given as SMILES and for PORMAKE's bundled blocks without a
  metal, whose SMILES is derived from the block; it is empty for a block that holds a metal.
- Every edge type of a topology receives the same edge block. Mixed-linker frameworks cannot be
  declared yet.
- The orientation of a linear linker about its own axis is not determined by the topology. PORMAKE
  picks one, and the pick can differ between versions of its numerical libraries, so the same
  record ID can have different coordinates on two machines. Generate once and reuse the files.
- A node is only placed on a vertex with the same number of connection points. The shape can
  still be wrong (a square node on a tetrahedral vertex); that is what `node_rmsd` and
  `qc.max_node_rmsd` are for.

## Pore geometry

- Zeo++ treats the framework as rigid hard spheres. The numbers describe the geometry named in
  `descriptor_structure`: the generated one, which is not relaxed, unless the pre-relaxation is
  on.
- Accessible surface and volume depend on the probe radius; compare values only at the same one.
- With `high_accuracy: OCC` Zeo++ ends on some structures. They are computed with the next setting
  in `fallback`, so one table can contain rows from different accuracy settings; the column
  `zeo_high_accuracy` says which. The settings can differ by a few tenths of an angstrom.

## Filters and bundles

- A filter decides on the values in the table. It does not know how reliable a value is: a
  filter on `xtb_gap` selects on a proxy (see below).
- A row for which a filter cannot be decided, because a value it needs was not computed, is not
  exported. Look at `filter_rejected_by` in `work/05_filter.csv` before concluding that few
  candidates qualify; the stage that computes the value may simply not have run.
- `mofsift validate` checks that a bundle is complete and consistent with itself. It does not
  check that the numbers are right.
- A merged bundle can hold rows computed with different settings or tool versions; its manifest
  lists them per source. A merge detects two different structure files for one record, but only
  when both bundles include the files; without them it cannot know that the values of two
  bundles belong to the same geometry. `score_aggregate` ranks within one source table and is not comparable
  across the sources of a merged bundle.
- The manifest contains the config as written, paths included.

## Electronic descriptors

- A band gap, from any method, is not electrical conductivity, carrier mobility or a transport
  mechanism.
- xTB gaps are proxies from a semi-empirical method. How well they follow DFT gaps depends on the
  chemistry. For open-shell transition-metal frameworks, which are often the low-gap candidates,
  treat them as unvalidated. Check the proxy against a reference method on your own chemical space
  before relying on it.
- xTB orbital energies are not experimental observables. They are not ionisation energies,
  electron affinities or band edges on an absolute scale.
- The xTB calculation is spin-restricted with a fixed number of unpaired electrons, chosen by a
  rule of thumb for Mn, Fe, Co, Ni and Cu; every other metal counts zero. The method has no spin
  polarisation: `high_spin` and `low_spin` are two ways to occupy one set of levels, not magnetic
  configurations, and comparing them says nothing about ferro- or antiferromagnetic order.
- For a structure with unpaired electrons `xtb_gap` is a spacing between two levels chosen by
  occupation noise; it is not a HOMO-LUMO gap. The separation between doubly and singly occupied
  levels is not a band gap either. `xtb_gap_closed_shell`, `xtb_frontier_separation` and
  `xtb_reliability` say what is defined for each row
  (see [electronic-descriptors.md](electronic-descriptors.md)).
- In the manganese, iron and cobalt frameworks examined, the occupations are fractional at the
  default settings and no frontier quantity beyond a bracket is defined (`xtb_reliability` is
  `unreliable`).
- Only the Gamma point of the given cell is sampled. For small cells that is a coarse sampling.
- A finite cluster cut from a framework is a different system. Keep `periodic: true`.
- Semi-local DFT (PBE) underestimates band gaps. A low PBE-level gap is a screening descriptor,
  not evidence of a low experimental gap.

## Predictions of a surrogate model

- A prediction is the output of a regression model trained on a table. It is not a calculation
  and not a measurement, and a low predicted gap establishes nothing about conductivity.
- mofsift ships no trained model and no training data. What a model is worth depends on the
  table it was trained on, and that is the responsibility of whoever trains it.
- A model trained on a database of synthesised, relaxed frameworks and applied to hypothetical,
  as-assembled ones works outside its training distribution. Hypothetical frameworks are an
  unlabelled set: nothing is known about them until some are computed.
- `prediction_sigma_tree` and `prediction_sigma_seed` are spreads of an ensemble, not calibrated
  uncertainties. On the 36 DFT labels of the reference study no relation between `sigma_tree`
  and the absolute error could be shown.
- A conformal interval has its nominal coverage only for rows that are exchangeable with the
  calibration rows. For hypothetical frameworks they are not, and the coverage is unknown until
  it is measured on labels of such frameworks.
- `prediction_ood` flags rows that are unusual for the training set in a simple sense. A row
  without the flag is not known to be predicted well.
- The feature set `mofal_c` sees composition, density, cell volume and two pore diameters. It
  does not see connectivity, spin state, defects or solvent, and its per-cell counts depend on
  the choice of unit cell.
- The preset `mofal_extra_trees` reproduces the surrogate of the reference study exactly.
  On held-out QMOF rows its mean absolute error was 0.43 eV, and it recognised 9 % of the gaps below
  0.5 eV ([machine-learning.md](machine-learning.md#on-the-qmof-table)).
- On the labels of the reference study the surrogate had a mean absolute error of about 0.4 eV,
  retraining with DFT labels changed that by less than 0.02 eV, and the mean DFT gap per metal
  of the labels known at the time was the better predictor
  ([uncertainty.md](uncertainty.md#what-the-archived-predictions-of-the-reference-study-show)).
  These are 36 selected frameworks of four metals; no general claim rests on them.
- A model folder holds a pickle file. Loading it runs code; load only models you trust.

## Synthetic-accessibility components

- There is no accepted single metric of MOF synthesisability. mofsift reports separate, named
  components; none is a probability.
- The SA score and SCScore were developed for drug-like organic molecules and are applied here to
  linkers only. Nodes, the assembly of the framework and the synthesis conditions are not scored.
- Precedent counts come from one database (QMOF, a part of the CSD). Zero means "not in this
  reference". The node is compared at the level of the metal element only.
- The validation measures resemblance to MOFs that have been made, against hypothetical sets that
  are not known to be unmakeable. Its outcome changes with the hypothetical set
  ([score-validation.md](score-validation.md)).
- The optional aggregate is a rank within one table with weights you choose. It orders
  candidates; it is not validated and not comparable across tables.
- The linker of a candidate is known only when it is given as SMILES or is one of PORMAKE's
  metal-free blocks used on its own; otherwise the linker components are empty.

## DFT interface

The optional DFT interface ([dft.md](dft.md), [magnetism.md](magnetism.md)) writes VASP inputs and
reads finished runs. What it does not tell you:

- **A low gap is not conductivity, and a converged relaxation is not stability.** A PBE gap is a
  screening descriptor (semi-local functionals underestimate gaps, and the preset has no Hubbard U);
  a relaxation that converged says nothing about thermodynamic or dynamic stability, about
  synthesis, or about solvent, defects and charge-balancing ions that the model does not hold.
- **A magnetic solution is not the ground state.** The solutions compared are those found from the
  starts that were run; the lowest one found may not be the lowest that exists. In the reference
  study the start changed the accepted gap of 13 frameworks by 0.07 to 0.74 eV.
- **The preset is the protocol of one study**, not a recommendation: its tags reproduce the inputs
  of MOF_3D_Generator for 3d-metal carboxylate frameworks. mofsift tuned nothing for other
  chemistry, and elements outside the preset need a dataset and an initial moment from you.
- **Acceptance is a rule set, not a judgement.** `mofal_labels_v1` reproduces the rules of the study,
  exceptions included (relaxations stopped by hand, a relaxation SCF accepted through the static
  forces). An accepted run can be fragile; read `dft_fragile_reasons` and `dft_unchecked`.
- **Gaps near zero are fragile.** They depend on which occupations count as occupied (the rule acts
  on four-decimal occupations) and on the smearing; mofsift reports the gap under three rules and
  flags the difference, it does not decide which is right.
- **What was validated**: reading `OSZICAR`, `EIGENVAL` and `CONTCAR`, the rule set and the written
  inputs, against the archived runs of 27 frameworks of one study, one code version and one
  protocol. **Not validated**: reading `OUTCAR` and `vasprun.xml` (synthetic fragments only), the
  categories `timeout` and `backend_failure`, and anything about the 18 frameworks whose outputs are
  not in the reachable archive.
- **Nothing was run.** mofsift ran no DFT calculation; the job script template has not been run on
  a cluster; whether a calculation fits a time limit or a memory limit is for you to find out. In
  the study 9 of 27 frameworks ended without a label, and those runs cost as much as the others.
- The k-meshes of all stages are fixed from the start structure. A cell that changes much in the
  relaxation keeps the mesh of the start in the static stage, as in the study.

## Campaigns, building units, linker strain

- A campaign records decisions. It does not show that a strategy beats random selection
  ([campaigns.md](campaigns.md#what-a-campaign-does-not-show)).
- SBU families follow from bonds by covalent radii. Long bonds change coordination numbers and with
  them the name of the family.
- Linker strain is a force-field value for a free anion. It is not validated, and on structures as
  assembled it is mostly an artefact of the assembly ([score.md](score.md#linker-strain)).

## Not included

- No DFT calculation is run or submitted by mofsift, and no pseudopotential is shipped: the DFT
  interface writes input folders and reads finished runs ([dft.md](dft.md)).
- No trained model and no training data: `mofsift train` fits a model to a table you provide
  ([machine-learning.md](machine-learning.md)); the pre-relaxation uses the pretrained CHGNet
  model as it is.
- No generative models and no server-side computation.
