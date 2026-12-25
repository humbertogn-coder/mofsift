# Dimensionality and structure identity

Two things the qc stage works out for every structure, next to its checks:

- in how many directions the bonded network is **periodic** (a molecule in a box, a chain, a
  sheet and a framework are told apart), and what stands next to it;
- what **identifies** the structure: a hash of its geometry, and, on request, the rows of the
  table that hold the same periodic structure.

Both rest on the bonds of the qc stage: two atoms are bonded when they are closer than
`qc.bond_factor` (1.2) times the sum of their covalent radii. Nothing here is a statement on
stability or synthesis.

## Periodic dimensionality

### What is computed

A connected component of the bonds of one unit cell says nothing on dimensionality: a molecule
in a box, a polymer chain, graphene and a framework are all "one component". What tells them
apart is whether an atom is bonded, along some path, to its own periodic images, and in how many
independent directions.

Every bond carries the integer cell offset `S` of its second atom: the bond vector is
`r_j - r_i + S . cell`. Within one connected component a breadth-first search gives every atom
the cell offset `t` at which it is first reached (`t = 0` for the atom the search starts from).
Each bond `(i, j, S)` then closes a path from an atom to an image of itself displaced by

```text
c = t_i + S - t_j
```

an integer vector that is zero for the bonds the search went along. The vectors `c` generate a
lattice `L`: the set of all lattice translations that map the infinite bonded network onto
itself. The **periodic rank** of the component is the rank of `L`:

| Rank | The component is | Example |
|---|---|---|
| 0 | finite: a molecule, a cluster, a single atom | benzene in a box; a guest molecule |
| 1 | a chain | a polymer strand |
| 2 | a sheet | graphene; a slab with vacuum above it |
| 3 | a framework | diamond; MOF-5 |

`L` is reduced to its Hermite normal form with integer row operations only, so the rank is exact:
there is no tolerance and no rounding, and the same bonds always give the same answer.

One component of the cell can stand for several separate networks of the crystal. This happens
when `L` does not hold every lattice translation along its own directions: for example two
interpenetrated nets related by a centring translation, described in the primitive cell, are one
component there. The number of networks that a component stands for is the index of `L` in the
lattice of all integer vectors of its span. It is the greatest common divisor of the r x r minors
of a basis of `L` (r = rank), and the absolute determinant for r = 3. With it the number of
frameworks does not depend on the cell that describes the crystal.

### Columns

| Column | Meaning |
|---|---|
| `qc_periodic_rank` | Highest periodic rank of a component, 0 to 3 |
| `qc_dimensionality` | Every rank that occurs, lowest first: `3D`, `2D`, `0D+3D` (a framework with finite fragments), `1D+3D` |
| `qc_n_periodic_networks` | Separate networks of rank 1 to 3 per unit cell. For frameworks the number is a property of the crystal; chains and sheets are counted per cell, so a supercell holds more of them |
| `qc_n_finite_components` | Components of rank 0 per unit cell: molecules, clusters and single atoms |
| `qc_interpenetration_candidate` | Two separate periodic networks whose translations together span three dimensions (see below) |
| `qc_dimensionality_pass` | The structure is accepted by the settings of `qc.dimensionality`. Part of `qc_pass` |
| `qc_dimensionality_reason` | Why not, separated by `; `. An entry that starts with `note:` does not fail the structure |

`qc_n_components` and `qc_n_isolated_atoms` keep their meaning: connected components of the cell
and atoms without a bond.

### Settings

```yaml
qc:
  dimensionality:
    enabled: true
    accepted_dimensions: [2, 3]    # [3] = frameworks only
    allow_interpenetration: true
    guest_policy: fail             # fail | report | ignore
```

- **`accepted_dimensions`**. Every periodic network of the structure must have one of these
  ranks, and a structure without any periodic network needs 0 in the list. The default accepts
  sheets and frameworks: two-dimensional frameworks are a main class of conducting MOFs, and
  PORMAKE builds two-dimensional nets.
- **`allow_interpenetration`**. With `false`, a structure with `qc_interpenetration_candidate`
  true fails.
- **`guest_policy`** decides on finite components next to a periodic network. `fail` (default):
  the structure fails; in an assembled structure a detached fragment is an assembly error.
  `report`: it passes, and `qc_dimensionality_reason` holds a note; this suits experimental CIFs
  with solvent or counter-ions. `ignore`: it passes without a note. The count is in
  `qc_n_finite_components` in every case. When 0 is the only kind of component (a molecular
  crystal), there is no guest and the key plays no part.
- **`enabled: false`**. Nothing is computed, the seven columns stay empty, and the rule of
  earlier versions applies: more than one connected component, or an atom without a bond, fails.

The key `qc.require_single_framework` of earlier versions still works:

| `require_single_framework` | Components next to the main network |
|---|---|
| not given (`null`) | `guest_policy` and `allow_interpenetration` decide |
| `true` | As before: more than one connected component, or an atom without a bond, fails with `N connected components`. Stricter than any setting of the two keys, which are then not consulted |
| `false` | As before: no number of components fails, whatever the two keys say |

In all three cases `accepted_dimensions` is applied to the network of the highest rank.
[migration.md](migration.md) lists what changes for a config of an earlier version.

### Examples

Structures of the test suite (`tests/periodic_structures.py`), with the default settings:

| Structure | `qc_dimensionality` | Networks | Finite | Candidate | `qc_pass` |
|---|---|---|---|---|---|
| Benzene in a 20 A box | `0D` | 0 | 1 | false | false |
| Polyethylene chain | `1D` | 1 | 0 | false | false |
| Graphene; a three-layer copper slab with vacuum | `2D` | 1 | 0 | false | true |
| Graphite, two sheets per cell | `2D` | 2 | 0 | false | true |
| Diamond; hexagonal diamond | `3D` | 1 | 0 | false | true |
| Cubic framework of Fe joined by cyanide | `3D` | 1 | 0 | false | true |
| Two such frameworks, interpenetrated (conventional or primitive cell) | `3D` | 2 | 0 | true | true |
| The framework with a methane in its cavity | `0D+3D` | 1 | 1 | false | false |
| The framework with a carbon chain through its channel | `1D+3D` | 2 | 0 | true | false |

The reasons read, for example, `0D: 1 finite component(s) and no periodic network; accepted: 2D,
3D`, `1 finite component(s) next to the periodic network (guest molecules or detached
fragments)` and `1 1D network(s) next to the 3D network; accepted: 2D, 3D`.

The result is the same for the atoms in another order, for atoms moved by lattice vectors, for
a rigid translation, and for another unit cell of the same lattice. In a supercell the rank, the
label, the flag and the number of frameworks stay; chains, sheets and finite components are
counted per cell.

### What the interpenetration flag means

`qc_interpenetration_candidate` is true when the structure holds two separate periodic networks
whose translation lattices together have rank 3. Then each network runs without end through the
space that the other one occupies:

- two frameworks (rank 3 and rank 3): the usual interpenetration;
- a framework with a sheet or a chain through its pores;
- two sheets in planes that are not parallel;
- a chain that crosses a sheet.

It is false for parallel sheets and for parallel or crossed chains. Two parallel sheets may be
stacked layers, as in graphite, or two sheets woven into one layer; the bond graph alone does not
tell, so nothing is claimed. A false flag therefore does not exclude the parallel interpenetration
of sheets; `qc_n_periodic_networks` shows that there are several.

What the flag does not say: whether the networks are catenated ring through ring, the degree or
the class of the interpenetration, or whether the structure is chemically sensible. It follows
from the bonds as detected: a bond that is longer than the cutoff splits one network into two and
can produce a false candidate, and a spurious bond between two networks hides a real one.

### Comparison with ASE and pymatgen

The rank defined above is that of the rank determination algorithm of Larsen, Pandey, Strange and
Jacobsen, Phys. Rev. Materials 3, 034003 (2019), which is implemented in ASE
(`ase.geometry.dimensionality`) and in pymatgen
(`pymatgen.analysis.dimensionality.get_dimensionality_larsen`). The tests feed the same bonds to
all three, for the structures of the table above and for random bond graphs: the ranks of the
components agree with pymatgen in every case, and the set of ranks agrees with ASE in every case.
They differ in these points:

- **Bonds.** The functions of ASE and pymatgen that start from a structure choose the bonds
  themselves (ASE scores a range of bond cutoffs; pymatgen takes a neighbour-finding class).
  mofsift uses the bonds of its other checks. On another set of bonds any implementation gives
  another answer.
- **Number of networks.** Both give one rank per component of the cell. Two nets that are one
  component of a primitive cell are reported there as one component of rank 3; mofsift reports two
  networks and the candidate flag, as it does for the conventional cell.
- **Components joined only through the cell boundary.** ASE starts from the atoms that are bonded
  inside the cell and merges what its search finds to be connected through the boundary. On a
  graph without bonds inside the cell it can leave apart atoms that belong to one network (a case
  is in `tests/test_dimensionality.py`, checked by a search of the infinite graph). The structures
  of the table above are not affected.
- **Label.** ASE writes the type of the table's last row as `13D`; mofsift writes `1D+3D`.

### Limits and cost

- Bonds come from covalent radii and one factor. Long metal-ligand bonds can be missed, and large
  metals (K, Cs, Ba, the lanthanides) reach far: K-O counts as a bond up to 3.2 A. A dimension can
  be too low or too high for that reason. Change `qc.bond_factor` to see how firm a result is.
- A slab or a layered structure whose layers are closer than a bond cutoff is a framework for this
  analysis.
- The rank says that a network is periodic, not that it is a sensible framework: fcc copper is
  `3D`.
- Cost: one pass over the bonds. On the 131 frameworks of the reference catalogue of
  MOF_3D_Generator (48 to 432 atoms, median 108) the analysis took 0.5 ms per structure, against
  14 ms for all checks and 107 ms for reading the CIF (one core).

## Structure identity

Three levels are kept apart, and existing identifiers keep their meaning.

| Level | Column | Says |
|---|---|---|
| Design | `id` | What defines the candidate: topology and building blocks, or the text of a file. One framework can have several designs (PORMAKE's edge E14 and terephthalic acid written as SMILES give the same framework under two IDs) |
| Geometry | `geometry_hash` | The cell and the atoms in it, exactly. Always written |
| Structure | `structure_id` | The periodic structure, within tolerances and whatever cell describes it. Written when `qc.duplicates.enabled` is true |

Nothing is merged or removed on the strength of these columns. A filter can use them:
`duplicate_of == None` keeps one row per structure.

### `geometry_hash`

`g1-` and 16 hexadecimal characters: a SHA-256 of the six cell parameters, of the handedness of
the cell vectors, and of the sorted list of (atomic number, fractional coordinates) with the
coordinates taken into the cell.

- **Rounding.** Cell lengths (angstrom), cell angles (degrees) and fractional coordinates are
  rounded to the nearest multiple of 2^-20 (9.5e-7; about 1e-5 A of position in a cell of 10 A). A
  power of two is used so that a number written with a fixed number of decimals, as in a CIF,
  never lies on the boundary between two rounded values, where an error of 1e-16 would decide.
- **Equal** for the same atoms in another order, for atoms moved by lattice vectors, and for the
  crystal turned as a whole.
- **Different** for another origin, another unit cell or supercell, the mirror image, and any
  change of a number beyond the rounding. Two files that differ in the sixth decimal of one
  coordinate have different hashes: for a comparison within tolerances use the matching below.
- It is made from the numbers of the structure only. Comments and labels of the file play no
  part, so it does not change with the header that PORMAKE writes (`Type (np.int64(0),
  np.int64(0))` with NumPy 2), which changes the checksum of the file.
- The digit after `g` is the version of this definition.

### Matching structures

```yaml
qc:
  duplicates:
    enabled: true
    ltol: 0.05         # cell lengths, fraction
    stol: 0.10         # atom positions, in units of (volume / atoms)^(1/3)
    angle_tol: 2.0     # cell angles, degrees
    max_atoms: 500
    max_group_size: 100
```

Rows with the same reduced composition are compared with pymatgen's `StructureMatcher`
(`scale=False`: structures of different volume are different structures). The tolerances have
pymatgen's meaning. Its own defaults (0.2, 0.3, 5 degrees) are wide; the defaults here are
tighter, because two conformations of one framework should not be called duplicates. In MOF-5 as
built (53 atoms in 2183 A3) `stol: 0.10` accepts displacements up to 0.35 A and `stol: 0.3` up to
1.04 A; a phenyl ring turned by 20 degrees about its axis moves its hydrogens by 0.75 A.

| `duplicate_kind` | Relation to the row named in `duplicate_of` |
|---|---|
| `exact` | The same `geometry_hash` |
| `same_cell` | Matches; as many atoms, and cell parameters equal within `ltol` and `angle_tol`. Typical: another origin, small displacements |
| `other_cell` | Matches; as many atoms, other cell parameters: another basis of the same lattice |
| `supercell` | Matches after both are reduced to primitive cells: a supercell, or a centred cell against the primitive one |

Two more columns report rows that share a composition and are **not** the same structure. They
are groups, not verdicts:

- `composition_group`: the rows of one reduced composition, when they hold more than one
  structure. They are potential polymorphs (another net, another interpenetration) or different
  conformations of one framework. The comparison does not decide which.
- `conformation_group`: within such a group, the rows that were assembled on the same net from
  the same nodes (columns `topology` and `nodes`) and have the same bonds around every atom (equal
  coordination sequences up to 6 bonds), in more than one structure. These are conformations, or
  spellings, of one design. It is empty for structures read from files, where net and nodes are
  not known.

Every group is named by the smallest record ID in it; `duplicate_of` is that ID for every other
row of a structure group. Rows are worked through in the order of their IDs, so the columns of a
row depend on which rows are in the table and not on their order. A structure is compared with
the first member of each group found so far and joins the first one it matches. Matching within a
tolerance is not transitive: near the tolerance a structure can match two groups that do not
match each other; it is then in the group of the smaller ID.

### Cost and limits

- Structures are compared in pairs within one reduced composition, and only when their hashes
  differ: at most k(k-1)/2 comparisons for k different structures of one composition, usually far
  fewer, since a structure stops at its first match. Compositions that occur once cost nothing.
- One comparison took 0.01 to 0.02 s at 50 to 150 atoms and 0.13 s at 432 atoms (frameworks of
  the reference catalogue, one core). The qc stage with the matching on took 33 s for the 131
  frameworks of that catalogue, of which 106 share their composition with another one (35 groups
  of two to five nets); most of that time is reading the CIFs.
- `max_atoms`: a larger structure is compared by its hash only. `max_group_size`: when one
  composition has more different structures than this, none of them is matched. In both cases
  `duplicate_note` says so, and equal hashes are still found. A comparison that fails is recorded
  in `duplicate_note` too and counts as no match.
- The primitive cell is searched with a position tolerance of `stol` times (volume /
  atoms)^(1/3).
- Not covered: structures that differ by a change of volume beyond `ltol`, and structures of
  different composition (a framework with and without its guests).

### Files that hold more than one ordered structure

A CIF with several data blocks, or with partly occupied sites, does not describe one ordered
structure. The reader takes the last data block that holds atoms, keeps one element on a site
shared by several, and reads every partly occupied site as a full atom. The structure it returns
is the same as in earlier versions; what is new is that it says so:

- the generate stage (`source: cifs`) prints a note per file, kept in `work/run.log`;
- the qc stage writes `qc_structure_notes`, for example `2 data blocks with atoms: the last one
  was read` or `3 site(s) with partial occupancy were read as full atoms`.

A note does not change `qc_pass`. To leave such rows out, filter on
`qc_structure_notes == None`.
