# P1-XTB: reliable xTB electronic descriptors

Branch `feat/xtb` (from `dev/platform` at `17a5e3b`). Brief section 5.3; decisions D1, D2, D3;
constraints C5, C8.

## Status

**TESTED** on this branch: unit, regression, property and failure-mode tests pass, and the whole
core tier passes (numbers below). The definitions are **not VALIDATED** against independent
data: no comparison with DFT or experiment was made and none is claimed. What was checked
against real calculations is that the columns are what their definitions say (tblite 0.8.0, six
molecules or molecular models and seven frameworks).

**One step is left for the integration** and cannot be done here: the describe stage
(`describe/stage.py`, owned by P1-STORE) must carry `xtb.OPTIONAL_COLUMNS`. Until it does, the
describe table holds the four legacy columns only; nothing fails. See "Contract with the stage".

## What was done

- `xtb_gap`, `xtb_homo`, `xtb_lumo`, `xtb_unpaired_electrons`: unchanged, bit for bit
  (`frontier_levels` is untouched; a test compares with a written-out copy of algorithm 1 on 300
  random level sets and on two spin channels). Documented as legacy quantities.
- Nine new columns from occupation classes with tolerance 0.05 electron (list below).
- `ALGORITHM_VERSION = 2`, `COMPATIBLE_ALGORITHM_VERSIONS = (1,)`, `upgrade_stored`,
  `recompute_from_stored`, `stored_extra`.
- Non-finite levels are rejected; new separations are differences of the reported (rounded)
  edges; the legacy rounding is kept.
- A note in the output of `mofsift describe`, in `03_describe.meta.json`, in `run.log` and in the
  notices of a bundle when a table holds rows with unpaired electrons.
- `docs/electronic-descriptors.md`, `docs/migration.md`; `docs/describe.md`,
  `docs/limitations.md`, `docs/tutorial.md`, `docs/export.md`, `docs/README.md`, column dictionary
  and generated pages updated.

## Columns

| Column | Definition |
|---|---|
| `xtb_gap`, `xtb_homo`, `xtb_lumo` | legacy: threshold at half the largest occupation; unchanged |
| `xtb_unpaired_electrons` | imposed number U; unchanged |
| `xtb_gap_closed_shell` | `xtb_lumo - xtb_homo`; empty unless U = 0 and no level is partially occupied |
| `xtb_frontier_separation` | lowest empty minus highest filled level |
| `xtb_filled_to_singly_separation` | lowest singly occupied minus highest filled level; only when every partially occupied level is singly occupied |
| `xtb_singly_to_empty_separation` | lowest empty minus highest singly occupied level; same condition |
| `xtb_fractional_occupation_flag` | some level is neither filled, singly occupied nor empty |
| `xtb_occupation_sensitivity` | larger of \|G(t - 0.05) - G(t)\| and \|G(t + 0.05) - G(t)\|, G = legacy gap with threshold t |
| `xtb_spin_assumption` | `high_spin` or `low_spin`, then `; no rule for <metals>` |
| `xtb_reliability` | `ok`, `limited`, `unreliable`, `not_assessed` (exact conditions in `docs/electronic-descriptors.md`) |
| `xtb_reliability_reason` | what the category rests on |

Not added, and why: `xtb_gap_legacy` (a copy of `xtb_gap` under a second name adds confusion,
not clarity); `xtb_gap_interpretable` (the same information as `xtb_gap_closed_shell` being
filled and `xtb_reliability == ok`).

## Scientific decisions

1. **Tolerance 0.05 electron**, one constant for the classes and for the sensitivity. With Fermi
   smearing a level x kT from the Fermi level of its spin channel deviates from an integer by
   1/(1 + exp(x)); 0.05 is 2.9 kT (0.13 eV at 500 K). Measured noise of the occupations is 1e-7.
   0.01 was tried first and rejected: the Cu4 framework has thermal tails of 2.7e-3 and a
   closed-shell framework with a gap of 0.35 eV has frontier occupations of 1.965 and 0.035, so
   0.01 would have marked ordinary rows as fractional. Not a config key: a key would enter
   the settings and with them the key of every stored result. Another tolerance can be applied
   to the stored levels (`frontier_descriptors(..., tolerance=...)`).
2. **`xtb_gap_closed_shell` follows D2 literally** (U = 0 and no partially occupied level). A
   closed-shell row with a gap below about 0.32 eV at 500 K therefore has no closed-shell gap;
   its `xtb_reliability` is `limited` and the reason says that `xtb_gap` separates the levels on
   either side of the Fermi level. The decision table of the docs names the columns to use.
3. **`xtb_reliability` grades the definition, not the accuracy.** `ok` = closed shell with
   integer occupations; `limited` = open shell with integer occupations, or thermally populated
   frontier without unpaired electrons; `unreliable` = fractional occupations with unpaired
   electrons, or occupations that contradict the imposed number.
4. **A metal without a spin rule is named, and does not lower the category by itself.** The
   occupations catch the cases where zero unpaired electrons is wrong (half-filled levels); for
   Zr(IV) or a Cr2 paddlewheel zero is right. Named are transition metals of groups 3 to 11 and
   f-block metals other than Mn, Fe, Co, Ni, Cu; main-group elements and group 12 are not.
5. **New separations are computed from energies rounded to 0.0001 eV**, so each is exactly the
   difference of its edges; `xtb_gap_closed_shell` can differ from `xtb_gap` by 0.0001 eV
   (about a quarter of the rows), which the docs state.
6. **`xtb_occupation_sensitivity` is measured from the reported gap**, so it is not zero for a
   row whose reported gap happens to equal one of the shifted values only on one side. It is
   zero exactly when no occupation lies within 0.05 of the threshold (tested).
7. **Degenerate cases keep their earlier behaviour**: when the legacy rule cannot separate
   filled from empty levels the row fails with the same reason as before.

## Sensitivity numbers (tblite 0.8.0, GFN1-xTB, 500 K unless stated)

- Regression vectors (levels -0.2, -0.19, -0.1, 0.0 hartree): occupations 2, 1, 1, 0 give
  `xtb_gap` 0.2721 eV; 2, 1.00001, 0.99999, 0 give 2.4490 eV. Both give frontier separation
  5.4423, filled-to-singly 0.2721, singly-to-empty 2.7211 eV.
- Cu12 framework of the tutorial (204 atoms, U = 12): `xtb_gap` 0.0253; filled-to-singly 0.6371;
  singly-to-empty 0.9956; frontier separation 2.1398 eV; sensitivity 0.9703 eV; `limited`.
- The legacy gap of an open-shell system is, depending on occupations that differ from 1 by
  less than 1e-4: the filled-to-singly separation (CH3 4.3355 eV; O2 5.3078 eV), the
  singly-to-empty separation (Cu2(HCOO)4 2.6970 eV; O2 at 3000 K 16.9926 eV) or a spacing
  inside the singly occupied levels (Cu4 framework 0.2543 eV, Cu12 framework 0.0253 eV).
- Noise: identical results for identical input; atoms moved by 1e-6 angstrom change levels by
  up to 1.9e-4 eV and occupations by up to 1.3e-7.
- Frameworks at default settings: Zn4O 2.8622 eV `ok`; Mg3 0.3478 eV `ok`; Cu4 `limited`
  (frontier separation 2.1459 eV); Mn3, Fe3, Co3 `unreliable` (5, 10 and 4 fractional levels;
  `xtb_gap` 0.3031, 0.0555, 0.2518 eV; frontier separation 2.1723, 2.0978, 2.2904 eV).
- Electronic temperature: Zn4O gap 2.8622 (300 K) to 2.8698 eV (3000 K); Mg3 gap 0.3342
  (100 K) to 0.4438 eV (1500 K); `xtb_gap` of the Cu4 framework 0.2663, 0.2543, 0.0677 eV at 300,
  500, 1500 K, of the Fe3 framework 0.2510, 0.0555, 0.0634 eV.
- `high_spin` against `low_spin`: O2 has identical levels (2e-14 hartree) for U = 0 and 2. The
  `high_spin` constraint raises the energy by 0.0140 (Cu2(HCOO)4), 0.0218 (Cu4), 0.1568 (Mn3),
  0.1144 (Fe3), 0.0883 hartree (Co3); for the Cu12 framework the audit measured 0.0691 hartree.
- Nearly degenerate levels (H4 rectangle): `xtb_gap` with U = 0 goes 0.0000, 0.0135, 0.1341,
  0.2657, 0.6458 eV for a distortion of 0, 0.001, 0.01, 0.02, 0.05 angstrom; with U = 2 it is 6.3
  to 5.8 eV for the same structures.
- Tolerance: table in `docs/electronic-descriptors.md` (1e-4 to 0.2).

## Contract with the stage (P1-STORE)

Declared in `describe/xtb.py`:

- `COLUMNS`: the four legacy columns, required of every result (unchanged).
- `OPTIONAL_COLUMNS` (name to dtype): the nine new columns. The worker returns every key, with
  JSON null where a precondition is not met.
- `stored_extra` in the worker's result (not a table column): `algorithm_version`,
  `occupation_tolerance`, `spin`, `metals_without_spin_rule`, `n_levels`, `n_electrons`,
  `max_occupation`, `window_start`, `energies_ev` (eV, 4 decimals), `occupations` (6 decimals):
  the levels from 4 below the first that is not full to 4 above the last that is not empty;
  both lists null with `levels_not_stored` when that exceeds 256 levels.
- `upgrade_stored(values, stored)` and `recompute_from_stored(values, stored_extra)`.

What the stage has to do: table columns `{**xtb.COLUMNS, **xtb.OPTIONAL_COLUMNS}`; require only
`xtb.COLUMNS`; keep the optional values (null allowed) and `stored_extra` in the record; pass a
record of algorithm 1 through `upgrade_stored` when it is reused.

`P1-XTB-stage-hook.patch` in this folder does exactly that against the stage of `17a5e3b`
(10 lines added, 6 removed). It is **not applied** on this branch; it is a reference for the
integration. `tests/test_xtb_stage.py` holds three tests that skip themselves until
`describe.VALUE_COLUMNS["xtb"]` contains the optional columns and then run without change.

## Files

Added: `docs/electronic-descriptors.md`, `docs/migration.md`, `tests/test_xtb_frontier.py`,
`tests/test_xtb_stage.py`, `tests/test_xtb_external.py`, this page and the patch file.

Changed: `src/mofsift/describe/xtb.py`, `src/mofsift/describe/xtb_worker.py` (what is computed
after the single point; the error paths are untouched), `docs/describe.md`,
`docs/limitations.md`, `docs/tutorial.md`, `docs/export.md`.

Shared files, each edit additive and local: `src/mofsift/columns.py` (entries of the xTB group),
`src/mofsift/config.py` (description of `describe.xtb.spin` only), `src/mofsift/templates.py`
(comment of the `spin` line), `src/mofsift/runner.py` (import, three lines for the note in
`run_describe`), `src/mofsift/cli.py` (two lines printing the note), `docs/README.md` (two
rows), `CHANGELOG.md` (block `<!-- P1-XTB -->`). Also `src/mofsift/export/bundle.py`
(`notices(columns, table=None)` and its one call).

Generated, to be regenerated after a merge: `docs/columns.md`, `docs/config.md`,
`src/mofsift/schemas/config.schema.json`, `src/mofsift/schemas/candidate.schema.json`.

Not touched: `describe/stage.py`, `describe/cache.py`, `describe/isolate.py`, `plan.py`,
`pyproject.toml`, `README.md`.

## Tests executed (2026-12-24, Linux, Python 3.12, tblite 0.8.0, `PYTHONUNBUFFERED` unset)

| Command | Result |
|---|---|
| `pytest -q -m "not external and not relax"` | **542 passed, 3 skipped**, 27 deselected (baseline 499 passed). The 3 skipped are the stage tests that wait for the integration |
| `pytest -q -m "external and not relax"` | **22 passed, 2 failed**, 548 deselected (baseline 16 passed, 2 failed). The two failures are the baseline ones, `test_mof5_descriptors` and `test_a_zeopp_crash_costs_one_row_not_the_run`; the six new tests of `tests/test_xtb_external.py` and the tutorial test pass |
| `ruff check .` and `ruff format --check .` | clean |
| With `P1-XTB-stage-hook.patch` applied locally (not committed): `tests/test_xtb_stage.py` and nine other test files that touch the stage, tables, schemas and bundles | 221 passed, 0 skipped: the three waiting tests pass |
| The same, one real calculation through `describe.run` (Cu2(HCOO)4 in a box) | row `ok`, `xtb_gap` 2.697, `xtb_frontier_separation` 3.9908, `xtb_reliability` `limited`; record of 1,427 bytes with 14 stored levels; the record cut down to the four legacy values is reused as `not_assessed` with identical legacy values |

New tests: `tests/test_xtb_frontier.py` 34 (regression vectors, synthetic patterns, legacy
values against a written-out copy of algorithm 1, failure modes, properties of the classes,
spin assumption, `stored_extra`, `upgrade_stored`, column dictionary, notices);
`tests/test_xtb_stage.py` 6 (3 wait for the stage); `tests/test_xtb_external.py` 6 (real tblite:
H2O, CH3, NO, O2, levels independent of the number of unpaired electrons, copper paddlewheel
with both spin settings). No existing assertion was changed.

Scratch scripts and the saved levels of every calculation of the study:
`/tmp/claude-0/s/314411397848/scratchpad/p1xtb/` (`e01` to `e08`, `data/*.npz`).

## Outstanding limitations

- The stage does not carry the new columns on this branch (above). The statements of the docs
  about table columns and about `stored_extra` in the stored record hold after the integration.
- No validation against DFT. The benchmark against the archived labels is P2-BENCH; it should
  use `xtb_gap_closed_shell` for closed-shell labels and must not use `xtb_gap` of open-shell
  rows as a gap.
- The class limits are thresholds too: an occupation within numerical noise (1e-7) of 0.05,
  0.95, 1.05 or 1.95 can change class between two machines. Such occupations occur only in
  thermally smeared states, which are flagged.
- No nickel framework was computed (256 atoms and more in the catalogue); nickel is covered by
  the paddlewheel molecule. No 4d, 5d or f-block system was computed.
- GFN2-xTB was checked on two molecules only.
- Two spin channels (a spin-polarised method) are handled by the legacy rule only; the new
  columns are `not_assessed` for them. tblite does not return such levels for the methods used.
- `tests/test_tutorial_external.py` allows 0.3 eV on `xtb_gap`; the tutorial table does not show
  the new columns yet (it cannot, before the stage carries them).

## Next steps

1. Integration: stage hook (P1-STORE), then run `tests/test_xtb_stage.py`; regenerate the
   generated files; add the new columns to the tutorial table and its test.
2. P2-BENCH: xTB against the archived DFT labels, by reliability class.
3. Owner: confirm the tolerance (0.05) and the three reliability categories; decide whether a
   metal without a spin rule should lower the category.

## Integration notes (2026-12-24, on `dev/platform`)

- Merged after P1-STORE. The stage of that package already carries `OPTIONAL_COLUMNS`,
  `stored_extra` and `upgrade_stored`, so the patch file named above was not applied and has
  been removed from the repository. The three stage tests that waited for it run and pass.
- A stored xTB result of algorithm version 1 is kept by default
  (`describe.reuse.algorithm_changed: keep`); see the integration notes of P1-STORE.
