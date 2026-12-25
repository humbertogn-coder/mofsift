# Scientific assumptions and decisions

One entry per assumption that affects a number, a default or a claim. Status: **decided** (implemented as stated),
**open** (needs the owner or new data), **constraint** (a limit on what may be claimed).

## Constraints on claims (apply to code, documentation and messages)

| # | Statement |
|---|---|
| C1 | A low band gap does not establish electrical conductivity. |
| C2 | A converged geometry optimisation does not establish thermodynamic stability. |
| C3 | Passing the structural checks does not establish that a framework can be synthesised. |
| C4 | A pre-relaxation with a machine-learned potential is a screen, not a result. In the reference data it did not anticipate the DFT collapses (volume change at most 3.3 % for the five frameworks that collapsed in DFT). |
| C5 | xTB orbital energies are not experimental observables. For cells with unpaired electrons the separation between doubly and singly occupied levels is not a band gap. |
| C6 | The spread of an ensemble is not a calibrated uncertainty until its coverage has been measured. |
| C7 | Hypothetical MOFs are an unlabelled set, not failed syntheses. |
| C8 | A value that was not computed stays missing; it is never replaced by zero or a default. |
| C9 | DFT can converge to different magnetic solutions; the lowest one found is not known to be the ground state. |
| C10 | Failed calculations count in every cost analysis. |
| C11 | Retrospective enrichment of a ranking does not establish prospective savings. The study's prospective test is a null result (3 hits against 3.08 expected at random) and is reported as such. |
| C12 | A retrained model is compared with the frozen model before any claim about active learning. |
| C13 | The reference data set (45 frameworks) is small and selected. No general performance claim rests on it. |

## Decisions

| # | Topic | Decision | Reason | Status |
|---|---|---|---|---|
| D1 | `xtb_gap`, `xtb_homo`, `xtb_lumo` | Kept with their present definition (levels with occupation above half the largest occupation count as filled) so that existing tables and the reference study reproduce. Documented as the legacy quantity. | The brief forbids a silent change of meaning. | decided |
| D2 | New xTB quantities | Added under explicit names, from occupation classes with a stated tolerance (filled, partially occupied, empty): separation between the highest filled and the lowest empty level, a closed-shell gap that is empty unless the cell has no unpaired electrons and no partially occupied level, a flag for fractional occupations, a measure of how much the legacy gap moves when its threshold moves, the spin assumption used, and a reliability category with its reason. | The legacy gap of open-shell cells is set by occupation noise of 1e-5 (audit, 5b). | decided |
| D3 | Spin in xTB | `high_spin` and `low_spin` are described as constraints on the number of unpaired electrons in a spin-restricted model. They are not magnetic configurations and are never compared with ferro- or antiferromagnetic DFT solutions. Metals without a rule are named in the output. | tblite's `uhf` moves occupations only (audit, 5c). | decided |
| D4 | Dimensionality | Computed for every structure from the periodic bond graph (rank of the lattice translations that connect an atom to its own images), per connected component. Default: accepted dimensions 2 and 3, interpenetration allowed, finite fragments next to a framework fail (as before). | 2D frameworks are a main class of conducting MOFs and PORMAKE builds 2D nets; a detached fragment in a generated structure is an assembly error. The brief's example (`accepted_dimensions: [3]`, `guest_policy: report`) is available as configuration. | decided; default open to the owner |
| D5 | Bonds | Detected from covalent radii times a factor, as before. Dimensionality, coordination and chemistry checks inherit this definition and say so. | One definition for all checks. | decided |
| D6 | Oxidation states | Heuristic (bond valence and user input). Reported as an estimate with a category; `indeterminate` never fails a structure. | Brief, 5.2. | decided |
| D7 | Stored results | The key holds what is known without the tool (sub-stage, settings, structure checksum, algorithm version). Tool and model versions are recorded with each result and reported in the manifest; whether a result made with another tool version is reused is a setting. | Tables must be assembled on machines without the tools. | decided |
| D8 | Record identity | `id` keeps its meaning (the design: topology and blocks, or the content of a file). A geometry hash and a structure group are added as columns; nothing is merged or dropped automatically. | One framework can have several designs (four for MOF-5). | decided |
| D9 | Reference data | The study data are imported by a script from a checkout of the reference repository at a named commit; they are not copied into the package. Only tables under CC BY 4.0 are redistributed, with attribution. | Licence file of the reference; brief 6.1. | decided |
| D10 | Counting | 45 primary frameworks, 36 accepted labels, 9 without a label; the 25 spin runs are siblings of primary frameworks and are never counted as independent observations. | Verified from the two DFT tables. | decided |
| D11 | Surrogate preset | 5 ExtraTrees members of 300 trees, `max_features="sqrt"`, `min_samples_leaf=2`, seeds 42, 123, 456, 789, 2024. `sigma_tree` is the standard deviation over all 1,500 trees pooled (it mixes trees and seeds); `sigma_seed` is the standard deviation of the five member means. Both are kept, under these names. | Reference, `surrogate.py`. | decided |
| D12 | Feature set C | Reproduced exactly, including its quirks (mean atomic number and electronegativity skip elements outside a 28-element table; four per-atom fractions duplicate four element fractions), as a compatibility preset named `mofal_c`. | Numerical agreement with the study. | decided |
| D13 | Acquisition preset | `mu - 1.0*sigma_tree - 0.3/max(1, N_topology) + 0.5*I_ood`, lower is better; `N_topology` is fixed during a batch. | Reference, `acquisition.py`. | decided |
| D14 | Older algorithm versions | A stored result of an older algorithm version that a sub-stage declares readable is kept by default and marked `archived`; its new columns stay empty. A version that is not declared readable is computed again. | A readable version is one whose stored values are still computed the same way. Repeating hours of calculation is a decision of the user. | decided; default open to the owner |
| D15 | xTB occupation classes | Tolerance 0.05 electron: a level within it of 2, 1 or 0 is filled, singly occupied or empty; anything else is fractional. A module constant, not a config key. | 2.9 kT from the Fermi level at 500 K; measured occupation noise is 1e-7; 0.01 would flag thermal tails of closed-shell cells. | decided; open to the owner |
| D16 | Chemistry categories | `fail` only for what is impossible on its own terms (a user-given state outside the known range, a bond to a valence-saturated atom, a carboxylate count that contradicts the linker); unusual chemistry is `warning`; `indeterminate` never fails. Off by default and without effect on `qc_pass` unless `affects_qc_pass` names a check. | Brief 5.2. | decided |

## Open questions for the owner

1. Default of `qc.dimensionality.accepted_dimensions` (D4): `[2, 3]` as implemented, or `[3]` as in the brief's example.
2. Whether `data/prerelaxed`, `data/xtb` and `runs/` of the reference may be redistributed in derived benchmark tables: the licence file does not name them.
3. Whether trained models may be shipped in bundles (today `validate` rejects them).
4. Default of `describe.reuse.algorithm_changed` (D14).
5. The occupation tolerance and the reliability categories of the xTB columns (D15).
6. Whether three-coordinate metals and near contacts warn by default in the chemistry checks.
