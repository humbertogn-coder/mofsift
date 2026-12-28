"""Text of the example config written by ``mofsift init``."""

EXAMPLE_CONFIG = """\
# mofsift example config. Every key is validated; unknown keys are an error.
# Paths are relative to the folder that holds this file.

project: demo_irmof          # short name: letters, digits, '_', '-' or '.'
seed: 42                     # same config + same seed = same table and same record IDs
workdir: work                # intermediate tables and structures

generate:
  source: pormake            # pormake = assemble structures | cifs = read existing CIF files
  topologies: [pcu]          # PORMAKE topology names
  nodes: [N16]               # PORMAKE node building blocks (N16 = Zn4O(CO2)6, the IRMOF node)
  edges: [E14, E34]          # PORMAKE edge building blocks (E14 -> BDC, E34 -> BPDC);
                             # [] = connect the nodes directly (for example tbo with N10 and N409)
  # linkers:                 # linkers given as SMILES, used next to the PORMAKE blocks above
  #   smiles:                # 2 connection points -> edge; 3 or more -> organic node
  #     bdc: "OC(=O)c1ccc(cc1)C(=O)O"     # carboxylic acids are found automatically
  #     core: "[*]c1ccc([*])cc1"          # or mark the connection points with [*]
  #   smiles_file: linkers.smi            # one "SMILES name" per line
  #   connection_distance: 0.75           # angstrom from the anchor atom to the connection point
  #   conformers: 10                      # conformers embedded per linker; the lowest in energy is kept
  max_atoms: 400             # skip larger structures; null = no limit
  # building_block_dir: my_blocks/   # extra blocks in PORMAKE .xyz format
  # cif_dir: my_cifs/                # required when source: cifs

qc:                          # built-in structural checks; distances in angstrom
  min_distance: 0.70         # no pair of atoms closer than this
  min_distance_heavy: 1.00   # no heavy-heavy or H-H pair closer than this
  nonbonded_factor: 0.80     # non-bonded contacts > factor x (sum of covalent radii)
  bond_factor: 1.20          # multiplier on covalent radii to detect bonds
  check_valence: true
  check_composition: true    # formula = sum of the building blocks (PORMAKE structures only)
  max_node_rmsd: 0.30        # node-to-vertex misfit reported by PORMAKE; null = do not check
  # require_single_framework: true   # the rule of earlier versions (exactly one connected piece);
  #                                  # leave it out and dimensionality below decides (docs/migration.md)
  dimensionality:            # in how many directions the bonded network is periodic
    enabled: true
    accepted_dimensions: [2, 3]    # 0 molecules | 1 chains | 2 sheets | 3 frameworks
    allow_interpenetration: true   # false = fail two networks that pass through each other
    guest_policy: fail             # finite fragments next to a network: fail | report | ignore
  duplicates:                # rows that hold the same periodic structure (pymatgen StructureMatcher)
    enabled: false           # true = compare the structures in pairs; nothing is merged or removed
    ltol: 0.05               # tolerance on cell lengths (fraction)
    stol: 0.10               # tolerance on atom positions, in units of (volume / atoms)^(1/3)
    angle_tol: 2.0           # tolerance on cell angles (degrees)
    max_atoms: 500           # larger structures are compared by geometry_hash only
    max_group_size: 100      # more structures of one composition are compared by geometry_hash only
  # chemistry:               # optional chemistry checks (docs/chemistry.md); they grade, and
  #   enabled: true          # do not change qc_pass unless affects_qc_pass names a check
  #   oxidation_states: {Zn: 2}        # per metal element; otherwise estimated and labelled so
  #   formal_charges: {O: -1}          # e.g. node oxygens that stand for hydroxide (default O: -2)
  #   max_csm: 10.0                    # coordination geometry: largest symmetry measure that passes
  #   short_bond_ratio: 0.8            # metal-ligand bond below this fraction of the covalent radii: warning
  #   near_contact_factor: 1.4         # contacts between bond_factor and this multiple: warning
  #   affects_qc_pass: {charge_balance: fail}

describe:
  only_qc_passed: true       # relaxation, pore geometry and xTB only for structures that passed qc
  only_relax_passed: true    # no pore geometry or xTB for structures with relax_pass false
  composition: true          # composition statistics (always available)
  relax:                     # pre-relaxation with an interatomic potential (CHGNet by default)
    enabled: false           # false | true | auto. Minutes per structure; needs mofsift[relax]
    backend: chgnet          # chgnet | mace (a MACE model file) | calculator (a function of yours)
    model: chgnet            # the potential of the chgnet backend
    # model_version: null    # chgnet: a pretrained model of the installed package, e.g. "0.3.0"
    # model_path: null       # mace: the model file (its SHA-256 is recorded); optional for calculator
    # model_name: null       # mace: a named foundation model; only with allow_model_download: true
    # allow_model_download: false   # mofsift never downloads model weights unless this is true
    # device: cpu            # mace: cpu | cuda | cuda:1 | mps
    # precision: float64     # mace: float32 | float64
    # calculator: null       # calculator: "package.module:function" returning an ASE calculator
    # calculator_kwargs: {}  # calculator: keyword arguments of that function
    fmax: 0.05               # eV/angstrom: stop when the largest force is below this
    max_steps: 1500          # more steps needed -> relax_converged is false
    relax_cell: true         # false = atoms only, fixed cell
    max_atoms: 500           # larger structures are not relaxed
    max_volume_change: 20.0  # percent; above it relax_pass is false
    max_angle_change: 10.0   # degrees; above it relax_pass is false
    use_for_descriptors: true   # pore geometry and xTB read the relaxed structure when it passed
    timeout_minutes: null    # per structure
    on_missing: skip         # used when enabled: true and the backend is missing: skip | error
  geometry:                  # pore diameters, accessible surface and volume from Zeo++
    enabled: auto            # auto = run if the tool is installed, else skip and say so
    tool: pyzeo              # pyzeo (pip) | zeopp (the 'network' binary)
    probe_radius: 1.86       # angstrom
    high_accuracy: OCC       # Zeo++ -ha setting: OCC | DEF (much slower) | false
    fallback: [DEF, false]   # tried in this order if Zeo++ stops; zeo_high_accuracy says which was used
    timeout_minutes: null    # per structure
    on_missing: skip         # used when enabled: true and the tool is missing: skip | error
  xtb:                       # gap and frontier levels from periodic GFN-xTB (tblite)
    enabled: auto
    method: GFN1-xTB         # GFN1-xTB | GFN2-xTB
    periodic: true           # keep true for frameworks
    max_atoms: 300           # larger structures are skipped, not truncated
    spin: high_spin          # high_spin (rule of thumb for Mn-Cu) | low_spin; not magnetic states
    electronic_temperature: 500.0   # kelvin
    max_iterations: 500
    orbital_character: true  # where the frontier levels sit (metal, C, N, O, metal d); false = not computed
    timeout_minutes: null    # per structure
    on_missing: skip
  reuse:                     # stored results that the present method would not produce the same way
    algorithm_changed: keep  # keep | recompute (when the tool is here and asked for) | reject
    backend_changed: keep    # another backend or backend version than the one installed here
    model_changed: recompute # a relaxation with a model the installed package does not hold
    no_provenance: keep      # results stored before mofsift recorded what produced them
    backend_missing: keep    # keep | reject: the backend is not installed here, nothing to compare
  retry:
    max_attempts: 3          # failed attempts per structure before --retry-failed leaves it alone

score:                       # synthetic-accessibility components, reported separately
  components:
    - linker_sa              # SA score of the linker: 1 (easy) to 10 (hard)
    - linker_sc              # SCScore of the linker: 1 (simple) to 5 (complex)
    - linker_size            # heavy atoms
    - linker_rotatable_bonds
    - precedent_topology     # distinct synthesised MOFs (QMOF) with this topology
    - precedent_node         # ... with this metal in the node
    - precedent_linker       # ... with this linker
    - precedent_pair         # ... with this metal and this linker
  sbu: {enabled: false}      # families of the inorganic units: nuclearity, coordination, connectivity
  strain: {enabled: false}   # MMFF94s strain of the linker; meaningful for relaxed structures only
  aggregate:                 # optional rank-based indicator within this table; not a probability
    enabled: false
    weights: {}              # for example {linker_sc: 1, precedent_linker: 1}

# predict:                   # optional: predictions of a trained surrogate model (docs/machine-learning.md)
#   enabled: true            # default false; true writes work/04a_predict.csv between score and filter
#   model: models/my_model   # folder written by 'mofsift train'; loading it runs code: trusted sources only
#   on_missing_feature: skip # a row lacks an input of the model: skip | fail | impute (training median)
#   interval_level: 0.9      # nominal coverage of the conformal interval; null = no interval
#   applicability: auto      # rule behind prediction_ood: auto | none | mofal_range | zscore_distance
#   on_version_mismatch: error   # model written with another scikit-learn version: error | warn

filter:                      # a row is exported when every filter is true for it;
  - "qc_pass == True"        # rejected rows stay in work/05_filter.csv with the reason
  # - "xtb_gap < 1.5 and xtb_unpaired_electrons == 0"
  # - "topology in ['pcu', 'dia']"
  # - "lcd != None"          # == None / != None test for a value that was not computed
  # - "prediction < 1.0 and prediction_ood == False"   # needs predict.enabled: true

# select:                    # optional: choose a batch among the rows that passed the filters
#   enabled: true            # (docs/candidate-selection.md); no row is removed, the choice is a column
#   strategy: lcb            # greedy | random | lcb | ucb | maxmin | pareto | weighted_sum | per_cost
#                            # | mofal_acquisition (the rule of the reference study)
#   batch_size: 8            # rows to choose
#   batch: batch-1           # label written to select_batch
#   column: prediction       # greedy: the column to rank by; per_cost: the benefit (never negative)
#   direction: minimise      # greedy: minimise | maximise
#   mean_column: prediction  # lcb, ucb, mofal_acquisition: the predicted value
#   spread_column: null      # its spread; null = prediction_uncertainty
#                            # (for mofal_acquisition: prediction_sigma_tree)
#   ood_column: prediction_ood    # mofal_acquisition: true/false, outside the applicability domain
#   kappa: 1.0               # weight of the spread
#   seed: null               # random: null = the seed at the top of this file
#   objectives:              # pareto (two or more) and weighted_sum
#     - column: prediction
#       direction: minimise
#       weight: 1.0          # weighted_sum only
#   normalisation: range     # weighted_sum: range | zscore | none
#   features: [density, lcd] # maxmin: the columns that span the feature space
#   standardisation: zscore  # maxmin: zscore | range | none
#   acquisition:             # mofal_acquisition: mean - kappa*spread - alpha/max(1, N_group) + beta*I_ood
#     alpha: 0.3
#     beta: 0.5
#     group_column: topology
#     labels_per_group: {}   # accepted labels already held per group, e.g. {pcu: 3, cds: 4}
#   caps: {topology: 4, primary_metal: 2}   # most rows of the batch per value of a column
#   forced: []               # record IDs taken first; they count toward the caps and are not tested
#   forced_not_eligible: error    # error | skip
#   eligible: ["n_atoms <= 160"]  # conditions in the language of the filters
#   require_filter_pass: true     # rows with filter_pass false are not eligible
#   tie_break: []            # columns compared when scores are equal; the record ID is always last
#   cost:                    # cost of computing a row, and a budget for the batch
#     source: none           # none | column | power_law (coefficient * size_column ** exponent)
#     column: null           # source: column
#     unit: core_h           # required with a source
#     coefficient: null      # source: power_law; fit it to your own compute logs, there is no default
#     exponent: null
#     size_column: n_atoms
#     budget: null           # largest summed cost of the batch

export:                      # the bundle: table + records for a viewer + structures + manifest
  # out_dir: export/demo_irmof   # default: export/<project>, next to this file
  viewer_bundle: true        # write candidates.json (the rows as JSON records)
  include_cifs: true         # copy the structure file of every exported row
  table_format: csv          # csv | parquet (parquet needs pyarrow)

# dft:                       # optional: VASP inputs and parsing ('mofsift dft ...'); not used by 'run'.
#                            # No POTCAR is written and no job is submitted. See docs/dft.md.
#   preset: mofal_v2         # the inputs of the reference study (PBE-D3(BJ), 520 eV, spin-polarised)
#   out_dir: dft             # inside the work folder
#   structure: descriptor    # descriptor (as the describe stage chose) | generated | relaxed
#   stages: [relax, static]
#   incar:                   # your INCAR tags on top of the preset; null removes a tag (VASP default)
#     all: {}                # for example {ENCUT: 600}; SYSTEM and MAGMOM cannot be set
#     relax: {}
#     static: {}
#     allow_unknown_tags: []
#   kpoints:
#     mode: preset           # preset | gamma | density
#     length: null           # angstrom, with mode: density: n_i = max(1, round(length / a_i))
#   potcar:
#     datasets: {}           # for example {V: V_sv}; names only, the POTCAR is yours to build
#     library: null          # for example potpaw_PBE.54; default: the one the preset names
#   magnetism:
#     initial_moments: {}    # Bohr magneton per element, for example {V: 3.0}
#     configurations: [ferro]   # ferro | alternating | pairs | enumerate | a label of 'explicit'
#     explicit: {}           # for example {ud_du: [1, -1, -1, 1]}: moments of the magnetic sites
#     sibling_stages: static # static (at the geometry of the reference run) | all
#     enumerate:
#       max_configurations: 4
#       remove_symmetry_equivalent: false
#       symmetry_tolerance: 0.01   # angstrom
#   job:
#     template: null         # your own job-script template; default: the generic Slurm one
#     variables: {}          # for example {time: "12:00:00", ntasks: "48", launcher: srun}
#   acceptance:
#     rule_set: mofal_labels_v1
#     max_volume_change: 20.0      # percent
#     max_angle_change: 10.0       # degrees
#     collapse_reference: generated   # generated | poscar
#     stopped_max_force: 0.25      # eV/angstrom
#     static_force_limit: 0.05     # eV/angstrom
#     max_ligand_moment: 0.3       # Bohr magneton
#     solution_energy_margin: 0.001   # eV per cell
#     occupation_threshold: 1.0e-8
#     occupation_decimals: 4
#     fragile_gap_margin: 0.1      # eV
#     fragile_gap_shift: 0.001     # eV
#     moment_uniform_tolerance: 0.5   # Bohr magneton
#     moment_min: 0.15             # Bohr magneton

# tools:                     # explicit paths to external binaries (default: look on PATH)
#   zeopp: /path/to/network
#   xtb: /path/to/xtb
"""

EXAMPLE_CIFS_CONFIG = """\
# Four small structures, screened with the core install. 'mofsift example' wrote this file.
project: example_cifs
workdir: work

generate:
  source: cifs
  cif_dir: cifs              # a folder with CIF files, or one CIF file

describe:
  geometry:
    enabled: auto            # pore geometry: runs when pyzeo is installed (mofsift[zeo])
  xtb:
    enabled: auto            # electronic proxies: run when tblite is installed (mofsift[xtb])
  relax:
    enabled: false           # true = relax with CHGNet first (mofsift[relax])

filter:
  - "qc_pass == True"
"""
"""Text of the config written by ``mofsift example``."""
