# The score stage

`mofsift score config.yaml` adds synthetic-accessibility **components** to the table. Each is a
separate, named column with its own meaning and units. There is no single score by default, and
none of the components is a probability that a MOF can be made.

| Column | What it is | Better when |
|---|---|---|
| `linker_sa` | SA score of the linker (Ertl and Schuffenhauer 2009, RDKit implementation), 1 to 10 | smaller |
| `linker_sc` | SCScore of the linker (Coley et al. 2018), 1 to 5 | smaller |
| `linker_size` | Heavy atoms of the linker | smaller |
| `linker_rotatable_bonds` | Rotatable bonds of the linker | smaller |
| `precedent_topology` | Distinct synthesised MOFs in the reference with this topology | larger |
| `precedent_node` | ... whose primary metal is this candidate's primary metal | (does not separate, see below) |
| `precedent_linker` | ... that contain this linker | larger |
| `precedent_pair` | ... that contain this linker together with this metal | larger |
| `score_notes` | Why a component is empty for this row | |
| `score_status`, `score_skip_reason` | `ok` when at least one component was computed | |

Choose the components in `score.components`; only those columns are written.

## Where the inputs come from

- **Linker**: the `linker_smiles` column written by `generate`. It holds the linker when it is
  known: a linker you gave as SMILES, or the acid that one of PORMAKE's metal-free blocks stands
  for (a connection point on a carbon atom is read as a carboxylic acid group, one on nitrogen as
  a donor atom). It is empty when a metal-free node is joined to an edge, because the two then
  form one larger linker that mofsift does not derive, and for structures read from CIF files.
  With several linkers the worst value counts: the largest SA, SC, size and rotatable-bond count,
  the smallest precedent count.
- **Metal**: `primary_metal` from the describe stage (or from the formula).
- **Topology**: the `topology` column (empty for structures read from CIF files).
- A linker written with `[*]` is scored with hydrogen in place of each `[*]`, and it has no
  precedent unless the reference contains exactly that SMILES.

A component that cannot be computed is empty, and `score_notes` says why.

## The precedent reference

Counts come from the QMOF database (Rosen et al., Matter 2021, 4, 1578; npj Comput. Mater. 2022,
8, 195; data under CC BY 4.0): the 16,881 structures flagged as synthesised, of which 13,683 have a
MOFid decomposition into nodes, linkers and (for 3,912 distinct MOFs) a topology. Identical MOFs
(same primary metal, linkers and topology) are counted once, which leaves 10,595 distinct MOFs,
4,115 linkers and 8,600 metal-linker pairs. Linkers are compared as neutral molecules, so an acid
and its anion are the same linker.

The reference is a small file in the package (`src/mofsift/score/data/qmof_precedent.json.gz`,
derived counts only). `scripts/build_precedent_reference.py qmof.csv` rebuilds it.

Read the counts with this in mind:

- A count of 0 means "not in this reference", not "never made". QMOF covers a part of the CSD,
  and MOFid assigns a topology to only about a third of it.
- `precedent_node` is evaluated at the level of the metal element, not of the whole cluster
  (Zn4O and a zinc paddlewheel both count as Zn).

## Read from the structure (optional)

Two parts look at the assembled or relaxed structure instead of the names of the blocks. Both are
off by default, are reported on their own, and never enter the aggregate or fail a row.

```yaml
score:
  sbu: {enabled: true}
  strain: {enabled: true}
```

### Families of secondary building units

`precedent_node` counts synthesised MOFs with the same **metal**. Zn4O(CO2)6 and the zinc
paddlewheel share the metal and are different nodes. `score.sbu` describes each inorganic unit by
nuclearity, bridging atoms, binding groups, coordination numbers and connectivity:

| Node | `sbu_family` |
|---|---|
| IRMOF-1 | `Zn4(mu4-O)(O2C)6 CN4,4,4,4 6-c` |
| Copper paddlewheel | `Cu2(O2C)4 CN4,4 4-c` |
| Mn3(CO2)6 | `Mn3(O2C)6 CN6,4,4 6-c` |

The connectivity (`6-c`) counts the binding groups of pieces that bind through at least two groups; an
acetate or a solvent molecule is listed and not counted. Metals belong to one unit when they share a donor atom, are bridged by the two oxygens of one
carboxylate (phosphonate, sulfonate), or by two nitrogens bonded to each other. A rod or layer has
no nuclearity (`sbu_infinite`). Checked on the 131 frameworks of the reference catalogue against
the node descriptions of the study: metal, nuclearity, central oxide and number of carboxylates
agree for 130; in the other a fluorine of the linker lies within the bond cutoff of two
magnesium atoms and is counted as a ligand. Coordination numbers depend on that cutoff too (a
long Co-O contact gives `CN6,3,3`). The family is a description. It is not looked up in any
database, and a family that nobody has made is **novel, not unlikely**: no component penalises it.

### Linker strain

    E_strain = E_constrained_linker - E_relaxed_linker

Both are MMFF94s energies of the same molecule, the linker cut out at its metal-ligand bonds with
its acid groups as carboxylates. Constrained: heavy atoms where the structure has them, hydrogens
relaxed. Relaxed: the lowest energy among minimisations from that shape and from ten embedded
conformers (fixed seed). `linker_strain` is the largest value in the cell, in kJ/mol.

`linker_strain_category` is `indeterminate`, with the reason, when the linker is not known as a
complete molecule (`[*]` SMILES), when there are several linkers, when the organic part is
periodic, or when the atoms, bonds or hydrogens in the structure are not those of the SMILES.

**Use it on relaxed structures only, relaxed in the same way.** On a structure as assembled it
measures the assembly. The same framework, Zn4O(BDC)3 on `pcu`, gives 176 kJ/mol with PORMAKE's
bundled edge E14 and 40 kJ/mol with the same linker built from its SMILES; the difference is the
bond lengths of the two blocks. The value also holds the repulsion of the charged ends of a free
anion. It has not been validated against DFT or against synthesis outcomes.

### Precedent, novelty, accessibility

These are different statements. `precedent_*` counts what is in the reference database. A count of
zero means *not in the reference*, never *cannot be made*. Chemical and structural novelty are not
scored. `linker_sa` and `linker_sc` describe the linker molecule alone.

## Validation

How well each component ranks synthesised MOFs above hypothetical ones is measured in
[score-validation.md](score-validation.md). In short: the linker-based components separate the
two sets to a moderate degree and `precedent_linker` separates them best; `precedent_node` does
not separate them and therefore **cannot be given a weight** in the aggregate.

## Optional aggregate

```yaml
score:
  aggregate:
    enabled: true
    weights: {linker_sc: 1, precedent_linker: 1}
```

`score_aggregate` is the weighted mean of each weighted component's rank within the table, as a
fraction of the number of rows: 1 for a row that is best in every component, and never below
1 / (number of rows). It is a **synthetic accessibility indicator** for ordering the candidates of
one table: it depends on which candidates are in the table, means nothing across tables, and is
not a probability. It is empty for a row that lacks any weighted component. The weights are
echoed in `work/04_score.meta.json`.
