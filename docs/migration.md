# Migration notes

What a user of an earlier version must know before using tables, work folders and bundles with
this version. Changes that need no action are in the [changelog](../CHANGELOG.md).

## xTB descriptors

- **Nothing you have changes value.** `xtb_gap`, `xtb_homo`, `xtb_lumo` and
  `xtb_unpaired_electrons` are computed and rounded exactly as before. Filters and scripts that
  use them give the same result.
- **What they mean was described wrongly.** Earlier pages said that `xtb_homo` is the highest
  doubly occupied level and that, with unpaired electrons, `xtb_gap` is the distance from the
  doubly to the singly occupied levels. That holds only when the singly occupied levels carry an
  occupation of exactly 1. In general the levels are split by occupation noise of about 1e-5, and
  `xtb_gap` of a row with unpaired electrons is a spacing between two levels chosen by that noise
  (0.025 eV for the copper framework of the tutorial, whose doubly-to-singly occupied separation
  is 0.637 eV). Such values must not be used as gaps, also not in tables you already exported.
  The three columns are now documented as legacy quantities
  ([electronic-descriptors.md](electronic-descriptors.md)).
- **New columns** next to them: `xtb_gap_closed_shell`, `xtb_frontier_separation`,
  `xtb_filled_to_singly_separation`, `xtb_singly_to_empty_separation`,
  `xtb_fractional_occupation_flag`, `xtb_occupation_sensitivity`, `xtb_spin_assumption`,
  `xtb_reliability` and `xtb_reliability_reason`. A filter such as
  `xtb_gap < 1.5 and xtb_unpaired_electrons == 0` can become `xtb_gap_closed_shell < 1.5`: the
  column is empty for every row where the gap is not a HOMO-LUMO gap, including closed-shell rows
  whose frontier levels are thermally populated (below about 0.3 eV at 500 K), which the old
  filter kept.
- **Stored results are reused.** An xTB result in `work/describe/xtb/` written by an earlier
  version keeps its legacy values. Its new columns are empty, except `xtb_spin_assumption`
  (from the stored settings) and `xtb_reliability`, which is `not_assessed` with the reason.
  To fill them, compute those rows again: `mofsift describe CONFIG --only xtb --force`
  (about 15 s for 200 atoms).
- **A note in the output.** `mofsift describe` prints a note, and a bundle carries a notice, when
  a table holds rows computed with unpaired electrons. Nothing fails because of it.
- **The config is unchanged.** No key was added; `describe.xtb.spin` keeps its values. Its
  description now says that `high_spin` and `low_spin` are constraints on the number of unpaired
  electrons of a spin-restricted calculation and not magnetic configurations.
- **Non-finite levels fail the row.** A calculation that returns a non-finite orbital energy or
  occupation is now `failed` with the reason `xTB failed: non-finite orbital energies` (or
  `occupations`); before, such a value could reach the table.
