# Migration notes

What changes for a config or a table made with an earlier version of mofsift. Existing columns
keep their meaning; this page lists the defaults that give another result than before, and how to
get the earlier result.

## Structural checks (dimensionality, identity)

### `qc_pass` now depends on the periodic dimensionality

Earlier versions counted the connected components of the bonds in one unit cell. That count does
not tell a framework from a molecule: benzene in a box, a polymer chain and graphene passed, while
graphite, two interpenetrated frameworks and a framework with one guest molecule failed with the
same reason, `2 connected components`. The qc stage now works out in how many directions each
bonded network is periodic ([dimensionality.md](dimensionality.md)), and `qc_pass` uses it.

With a config that does not mention the keys below, these verdicts change:

| Structure | Before | Now | Reason now |
|---|---|---|---|
| Molecule or cluster in a box (0D) | pass | **fail** | `0D: 1 finite component(s) and no periodic network; accepted: 2D, 3D` |
| Chain (1D) | pass | **fail** | `1D bonded network (chain); accepted: 2D, 3D` |
| Several sheets per cell (graphite) | fail | **pass** | |
| Two interpenetrated frameworks | fail | **pass** | `qc_interpenetration_candidate` is true |
| Framework with a guest or a detached fragment | fail | fail | `1 finite component(s) next to the periodic network (guest molecules or detached fragments)` instead of `2 connected components` |
| Building blocks that did not join into a network | fail | fail | `0D: 24 finite component(s) and no periodic network; ...` instead of `24 connected components` |
| One sheet (2D), one framework (3D) | pass | pass | |

On the 131 assembled frameworks of the reference catalogue of MOF_3D_Generator no verdict
changes: all are one 3D network, and all pass before and after.

Why the default changed: a check that passes a molecule as a framework is wrong for every user,
and the screening rests on `qc_pass`. Sheets are accepted by default because two-dimensional
frameworks are a main class of conducting MOFs and PORMAKE builds two-dimensional nets;
interpenetration is accepted because it is common in real frameworks and is now reported in its
own column; a detached fragment still fails, because in an assembled structure it is an assembly
error.

To choose otherwise:

```yaml
qc:
  dimensionality:
    accepted_dimensions: [3]        # frameworks only
    allow_interpenetration: false   # fail interpenetration candidates
    guest_policy: report            # accept solvent and counter-ions of experimental CIFs, with a note
```

To get the verdicts of the earlier version exactly:

```yaml
qc:
  dimensionality:
    enabled: false
```

### `qc.require_single_framework`

The key is still accepted and keeps both of its meanings. Its default changed from `true` to
`null` (not given).

| In the config | Effect |
|---|---|
| not given | New: `qc.dimensionality.guest_policy` and `allow_interpenetration` decide on components next to the main network. With `qc.dimensionality.enabled: false` the earlier rule (`true`) applies |
| `true` | As before: more than one connected component, or an atom without a bond, fails (`N connected components`, `N isolated atom(s)`). In addition the network must have an accepted dimension, so a molecule in a box no longer passes |
| `false` | As before: no number of components fails, whatever `guest_policy` and `allow_interpenetration` say. The network must still have an accepted dimension |

A config written by `mofsift init` of an earlier version contains `require_single_framework:
true` and therefore keeps the strict rule; remove the line to use the new keys. The template
written by this version no longer contains it.

### Valence check

Two failures that were wrong no longer occur. Rows that failed for one of them now pass:

- a carbon with one non-metal neighbour that also binds a metal (cyanide, carbonyl, acetylide)
  was counted in `qc_n_bad_c`;
- a hydrogen with its one non-metal neighbour and a metal within 1.2 times the sum of the covalent
  radii (K-H up to 2.8 A) was counted in `qc_n_bad_h`. The metal now counts only when it is closer
  than the plain sum of the radii.

No structure that passed this check before fails it now. The catalogue check above shows no
change of `qc_n_bad_h` or `qc_n_bad_c` on the 131 frameworks.

### New columns in `02_qc.csv` and in bundles

`qc_dimensionality`, `qc_periodic_rank`, `qc_n_periodic_networks`, `qc_n_finite_components`,
`qc_interpenetration_candidate`, `qc_dimensionality_pass`, `qc_dimensionality_reason`,
`qc_structure_notes`, `geometry_hash`, and (empty unless `qc.duplicates.enabled`) `structure_id`,
`duplicate_of`, `duplicate_kind`, `composition_group`, `conformation_group`, `duplicate_note`.
They stand between the existing columns of the qc stage, before `qc_status`. A table written by
an earlier version does not have them: run `mofsift qc` again (about 0.1 s per structure of 100
atoms, most of it reading the file) and the stages after it.

The new keys change the hash of the `qc` section, so `mofsift export` reports a `02_qc.csv` of an
earlier version as older than its config, and a stored relaxation check is worked out again.

### Reading CIF files

The structure read from a file is the same as before. Two things are new: a file with several
data blocks or partly occupied sites is reported (`qc_structure_notes`, and a note of the generate
stage), and a file without atoms gives the reason `the file contains no atoms` where earlier
versions gave `StopIteration`.

The description of `id` in the column dictionary now says that it identifies the design. Its
value has not changed.
