"""``mofsift dft parse``, ``compare`` and ``check-potcar`` on run folders filled with synthetic outputs.

The outputs are written by ``dft_fixtures`` with numbers chosen by hand:

* reference run ``fm`` of a copper framework: relaxation of two ionic steps to -100.0 eV whose
  cell grew by 2 % in volume; static calculation at -100.1 eV with a gap of 1.5 eV;
* sibling run ``afm``: static calculation at -100.5 eV with a gap of 1.75 eV and an OUTCAR fragment;
* a zinc framework whose job was cancelled at its time limit during the relaxation.
"""

from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

import mofsift.cli as cli
from conftest import write_cif
from dft_fixtures import (
    EIGEN_OCCUPATIONS,
    oszicar_text,
    outcar_text,
    potcar_titles_text,
    scaled,
    toy_framework,
    vasprun_text,
    write_poscar,
    write_static_outputs,
)
from mofsift.config import QCConfig
from mofsift.dft import parse as parsing
from mofsift.dft import results
from mofsift.dft.inputs import sorted_structure
from mofsift.dft.parse import RunSpec, qc_structure_check, summarise_run
from mofsift.io.tables import read_table

runner = CliRunner()
CHECK = qc_structure_check(QCConfig())


@pytest.fixture
def prepared(tmp_path):
    """Two prepared records: a copper framework with runs fm and afm, a zinc framework with fm."""
    write_cif(tmp_path / "cifs" / "cu2.cif", toy_framework("Cu", repeat=(2, 1, 1)))
    write_cif(tmp_path / "cifs" / "zn.cif", toy_framework("Zn"))
    config = tmp_path / "run.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "project": "dft",
                "generate": {"source": "cifs", "cif_dir": "cifs"},
                "dft": {"magnetism": {"configurations": ["ferro", "alternating"]}},
            }
        ),
        newline="\n",
    )
    assert runner.invoke(cli.app, ["generate", str(config), "-q"]).exit_code == 0
    table = read_table(tmp_path / "work" / "01_generate.csv")
    ids = {name: record_id for record_id, name in table["name"].items()}
    done = runner.invoke(cli.app, ["dft", "prepare", str(config), "--ids", f"{ids['cu2']},{ids['zn']}"])
    assert done.exit_code == 0, done.output
    return config, tmp_path / "work" / "dft", ids


def _fill_copper(dft_dir, cu):
    """The synthetic outputs of the two copper runs (see the module docstring)."""
    fm, afm = dft_dir / "runs" / cu / "fm", dft_dir / "runs" / cu / "afm"
    start = sorted_structure(toy_framework("Cu", repeat=(2, 1, 1)))
    final = scaled(start, 1.02)
    (fm / "relax" / "OSZICAR").write_text(
        oszicar_text([(30, -99.5, -99.5, 2.0), (8, -100.0, -100.0, 2.0)]), newline="\n"
    )
    write_poscar(fm / "relax" / "CONTCAR", final)
    (fm / "relax" / "RELAX_DONE").write_text("", newline="\n")
    write_static_outputs(fm / "static", energy=-100.1, magnetization=2.0, geometry=final)
    write_static_outputs(afm / "static", energy=-100.5, magnetization=0.0, cbm_shift=0.5, geometry=final)
    (afm / "static" / "OUTCAR").write_text(
        outcar_text(
            forces=[[0.0, 0.0, 0.0]] * 7 + [[0.06, 0.08, 0.0]],
            moments=[0.52, -0.54, 0.01, 0.0, 0.0, -0.02, 0.0, 0.0],
            elapsed=1800.0,
            cores=48,
        ),
        newline="\n",
    )
    return fm, afm


def _row(table, record, run):
    rows = table[(table["id"] == record) & (table["run"] == run)]
    assert len(rows) == 1
    return rows.iloc[0]


# ------------------------------------------------------------------------- end to end
def test_parse_writes_the_two_tables_with_the_documented_columns(prepared):
    config, dft_dir, ids = prepared
    _fill_copper(dft_dir, ids["cu2"])
    done = runner.invoke(cli.app, ["dft", "parse", str(config)])
    assert done.exit_code == 0, done.output
    assert "dft parse: 3 run(s) of 2 record(s): 2 ok, 1 skipped (not run yet), 0 failed" in done.output
    table = results.read(dft_dir / "results.csv", results.RESULT_TYPES)
    labels = results.read(dft_dir / "labels.csv", results.LABEL_TYPES)
    assert list(table.columns) == list(results.RESULT_COLUMNS) and list(labels.columns) == list(
        results.LABEL_COLUMNS
    )
    assert {str(t) for t in table.dtypes} <= {"string", "Int64", "Float64", "boolean"}
    assert list(zip(table["id"], table["run"], strict=True)) == sorted(
        [(ids["cu2"], "fm"), (ids["cu2"], "afm"), (ids["zn"], "fm")], key=lambda k: (k[0], k[1] != "fm")
    )
    assert set(table["dft_status"]) <= set(results.STATUSES)
    # the pipeline tables are not touched and hold no DFT column
    pipeline = read_table(dft_dir.parent / "01_generate.csv")
    assert not [c for c in pipeline.columns if c.startswith("dft_")]
    assert sorted(p.name for p in dft_dir.iterdir()) == ["labels.csv", "results.csv", "runs"]


def test_values_of_the_reference_run(prepared):
    config, dft_dir, ids = prepared
    _fill_copper(dft_dir, ids["cu2"])
    assert runner.invoke(cli.app, ["dft", "parse", str(config)]).exit_code == 0
    row = _row(results.read(dft_dir / "results.csv", results.RESULT_TYPES), ids["cu2"], "fm")
    assert row.dft_status == "ok" and row.dft_role == "reference" and row.dft_stages == "relax+static"
    assert (
        row.dft_preset == "mofal_v2"
        and row.dft_source_structure == "generated"
        and row.dft_configuration == "ferro"
    )
    assert row.dft_initial_magmom == "2*1 6*0"
    assert (
        row.dft_relax_ionic_steps,
        row.dft_relax_scf_steps,
        row.dft_relax_nelm,
        row.dft_relax_steps_at_nelm,
    ) == (2, 8, 120, 0)
    assert row.dft_relax_energy == -100.0 and row.dft_relax_magnetization == 2.0
    assert row.dft_relax_converged_electronic and row.dft_relax_converged_ionic
    assert row.dft_relax_converged_ionic_source == "marker" and not row.dft_relax_stopped
    # cell 8 x 4 x 4 = 128 angstrom^3, final 1.02 times that; angles unchanged
    assert row.dft_volume_initial == pytest.approx(128.0) and row.dft_volume_final == pytest.approx(130.56)
    assert row.dft_volume_change == pytest.approx(2.0) and row.dft_max_angle_change == pytest.approx(
        0.0, abs=1e-6
    )
    assert row.dft_volume_change_generated == pytest.approx(2.0)
    assert row.dft_structure_check_passed
    assert (row.dft_energy, row.dft_free_energy, row.dft_scf_steps, row.dft_nelm) == (-100.1, -100.1, 20, 300)
    assert row.dft_converged_electronic and row.dft_total_magnetization == 2.0
    assert (row.dft_n_kpoints, row.dft_n_bands, row.dft_n_electrons) == (2, 3, 4)
    assert (row.dft_gap, row.dft_vbm, row.dft_cbm, row.dft_gap_direct) == (1.5, -1.0, 0.5, False)
    assert (row.dft_gap_up, row.dft_gap_down, row.dft_vbm_down, row.dft_cbm_up) == (2.0, 5.0, -4.5, 1.0)
    assert row.dft_gap_source == "EIGENVAL" and row.dft_n_fractional_states == 0
    assert row.dft_gap_half_occupation == 1.5 and row.dft_gap_unrounded == 1.5
    assert row.dft_occupation_rule == "occupied when the occupation, rounded to 4 decimals, is above 1e-08"
    # nothing an OUTCAR would say is filled in
    only_in_outcar = "dft_fmax dft_relax_fmax dft_abs_magnetization dft_metal_moments dft_wall_time dft_cores"
    for column in (*only_in_outcar.split(), "dft_core_hours", "dft_moments_uniform", "dft_gap_vasprun"):
        assert row.isna()[column], column
    assert row.dft_accepted and row.dft_category == "accepted" and row.isna()["dft_failure_category"]
    assert row.dft_unchecked == "magnetic moments on non-metal atoms (OUTCAR)"
    assert (
        row.isna()["dft_fragile"] and row.dft_fragile_unchecked == "uniformity of the metal moments (OUTCAR)"
    )
    assert (
        row.dft_relative_energy == pytest.approx(0.4) and not row.dft_lowest_found and not row.dft_gives_label
    )


def test_values_of_the_sibling_run_and_the_label(prepared):
    config, dft_dir, ids = prepared
    _fill_copper(dft_dir, ids["cu2"])
    assert runner.invoke(cli.app, ["dft", "parse", str(config)]).exit_code == 0
    row = _row(results.read(dft_dir / "results.csv", results.RESULT_TYPES), ids["cu2"], "afm")
    assert row.dft_role == "sibling" and row.dft_stages == "static" and row.dft_initial_magmom == "1 -1 6*0"
    assert row.dft_gap == 1.75 and row.dft_cbm == 0.75 and row.dft_energy == -100.5  # the next empty state
    assert row.isna()["dft_relax_ionic_steps"] and row.isna()["dft_volume_change"]
    assert row.dft_volume_change_generated == pytest.approx(2.0)  # the geometry of the reference run
    assert row.dft_fmax == pytest.approx(0.1) and row.dft_wall_time == 1800.0 and row.dft_cores == 48
    assert row.dft_core_hours == 24.0  # 1800 s x 48 / 3600
    assert row.dft_abs_magnetization == pytest.approx(1.09) and row.dft_mag_sum_abs_metal == pytest.approx(
        1.06
    )
    assert row.dft_mag_max_abs_nonmetal == 0.02 and row.dft_metal_moments == "+0.52 -0.54"
    assert row.dft_moments_uniform and row.dft_moments_resemble_start and row.isna()["dft_moments_note"]
    assert (
        row.dft_accepted
        and row.isna()["dft_unchecked"]
        and row.dft_fragile == 0
        and not row.isna()["dft_fragile"]
    )
    assert row.dft_relative_energy == 0.0 and row.dft_lowest_found and row.dft_gives_label

    label = results.read(dft_dir / "labels.csv", results.LABEL_TYPES).set_index("id").loc[ids["cu2"]]
    assert label.dft_label_accepted and label.dft_label_run == "afm" and label.dft_label_gap == 1.75
    assert label.dft_label_category == "accepted" and label.dft_label_spin_solution == "sibling"
    assert label.dft_label_energy_gain == pytest.approx(-0.4)
    assert (label.dft_n_runs, label.dft_n_solutions, label.dft_lowest_found_run) == (2, 2, "afm")
    assert (label.dft_solution_gap_min, label.dft_solution_gap_max) == (1.5, 1.75)
    assert (
        label.dft_label_fragile == 0
        and not label.isna()["dft_label_fragile"]
        and label.dft_rule_set == "mofal_labels_v1"
    )


def test_a_run_that_was_not_started_is_skipped_and_stays_empty(prepared):
    config, dft_dir, _ = prepared
    assert runner.invoke(cli.app, ["dft", "parse", str(config)]).exit_code == 0
    table = results.read(dft_dir / "results.csv", results.RESULT_TYPES)
    assert list(table["dft_status"]) == ["skipped"] * 3 and list(table["dft_category"]) == ["not_run"] * 3
    assert (
        table["dft_accepted"].isna().all()
        and table["dft_gap"].isna().all()
        and table["dft_energy"].isna().all()
    )
    assert table["dft_fragile"].isna().all() and (table["dft_reason"] == "not run yet: no output file").all()
    labels = results.read(dft_dir / "labels.csv", results.LABEL_TYPES)
    assert labels["dft_label_accepted"].isna().all() and list(labels["dft_label_category"]) == ["not_run"] * 2
    text = (dft_dir / "results.csv").read_text()
    assert ",0.0," not in text and "nan" not in text.lower().replace(
        "unknown", ""
    )  # missing is an empty cell


def test_a_job_cancelled_at_its_time_limit(prepared):
    config, dft_dir, ids = prepared
    zn = dft_dir / "runs" / ids["zn"] / "fm"
    (zn / "relax" / "OSZICAR").write_text(
        oszicar_text([(40, -50.0, -50.0, 0.0)] * 3, unfinished=11), newline="\n"
    )
    write_poscar(zn / "relax" / "CONTCAR", scaled(toy_framework("Zn"), 0.97))
    (zn / "slurm-4242.out").write_text(
        "== synthetic scheduler output\n"
        "slurmstepd: error: *** JOB 4242 ON node01 CANCELLED AT 2026-01-01T00:00:00 DUE TO TIME LIMIT ***\n",
        newline="\n",
    )
    payload = json.loads(runner.invoke(cli.app, ["dft", "parse", str(config), "--json"]).output)
    assert payload["category"] == {"timeout": 1, "not_run": 2} and payload["rule_set"] == "mofal_labels_v1"
    row = _row(results.read(dft_dir / "results.csv", results.RESULT_TYPES), ids["zn"], "fm")
    assert row.dft_status == "failed" and row.dft_reason == "static: no output file"
    assert (
        row.dft_accepted == 0
        and not row.isna()["dft_accepted"]
        and row.dft_category == "timeout"
        and row.dft_failure_category == "timeout"
    )
    assert row.dft_categories == "timeout; incomplete"
    assert "the scheduler stopped the job at its time limit" in row.dft_reasons
    assert "not known: whether the relaxation reached ionic convergence" in row.dft_unchecked
    assert row.dft_relax_ionic_steps == 3 and row.isna()["dft_relax_converged_ionic"]
    assert row.dft_volume_change == pytest.approx(-3.0) and row.isna()["dft_gap"] and row.isna()["dft_energy"]
    label = results.read(dft_dir / "labels.csv", results.LABEL_TYPES).set_index("id").loc[ids["zn"]]
    assert (
        label.dft_label_accepted == 0
        and label.dft_label_category == "timeout"
        and label.isna()["dft_label_gap"]
    )


# ------------------------------------------------------------ single runs, by RunSpec
def _spec(tmp_path, stages=("relax", "static"), **more):
    folder = tmp_path / "run"
    return RunSpec("rec", "fm", {name: folder / name for name in stages}, folder, **more)


def _relaxed(tmp_path, *, steps, marker: str | None = "", nelm=120, nsw=300, factor=1.0, metal="Cu"):
    start = sorted_structure(toy_framework(metal, repeat=(2, 1, 1)))
    relax = tmp_path / "run" / "relax"
    write_poscar(relax / "POSCAR", start)
    write_poscar(relax / "CONTCAR", scaled(start, factor))
    (relax / "INCAR").write_text(f"NELM = {nelm}\nNSW = {nsw}\nMAGMOM = 2*1 6*0\n", newline="\n")
    (relax / "OSZICAR").write_text(oszicar_text(steps), newline="\n")
    if marker is not None:
        (relax / "RELAX_DONE").write_text(marker, newline="\n")
    return start, scaled(start, factor)


def _static(tmp_path, final, *, nelm=300, **more):
    static = tmp_path / "run" / "static"
    write_static_outputs(static, geometry=final, **more)
    (static / "INCAR").write_text(f"NELM = {nelm}\nMAGMOM = 2*1 6*0\n", newline="\n")
    return static


def test_collapse_is_measured_against_the_generated_structure(tmp_path):
    _, final = _relaxed(tmp_path, steps=[(10, -90.0, -90.0, 2.0)], factor=0.75)
    _static(tmp_path, final, energy=-91.0)
    generated = toy_framework("Cu", repeat=(2, 1, 1))
    result = summarise_run(_spec(tmp_path, generated=generated), structure_check=CHECK)
    assert result.row["dft_volume_change"] == pytest.approx(-25.0) and result.row[
        "dft_volume_change_generated"
    ] == pytest.approx(-25.0)
    assert result.decision.accepted is False and result.decision.category == "collapse_or_shear"
    assert (
        "volume -25.0 %" in result.row["dft_reasons"]
        and "against the generated structure" in result.row["dft_reasons"]
    )
    # without the generated structure the rule cannot be applied, and that is said
    unknown = summarise_run(_spec(tmp_path), structure_check=CHECK)
    assert unknown.row.get("dft_volume_change_generated") is None and unknown.row[
        "dft_volume_change"
    ] == pytest.approx(-25.0)
    assert "change of the cell against the reference structure" in unknown.row["dft_unchecked"]
    from mofsift.dft.config import DftAcceptanceConfig

    by_poscar = summarise_run(_spec(tmp_path), DftAcceptanceConfig(collapse_reference="poscar"), CHECK)
    assert (
        by_poscar.decision.category == "collapse_or_shear"
        and "against the first POSCAR" in by_poscar.row["dft_reasons"]
    )


def test_scf_convergence_is_the_step_count_against_nelm(tmp_path):
    _, final = _relaxed(tmp_path, steps=[(10, -90.0, -90.0, 2.0), (120, -90.5, -90.5, 2.0)])
    _static(tmp_path, final, energy=-91.0, scf_steps=300)
    result = summarise_run(_spec(tmp_path), structure_check=CHECK)
    assert (
        result.row["dft_relax_converged_electronic"] is False and result.row["dft_relax_steps_at_nelm"] == 1
    )
    assert result.row["dft_converged_electronic"] is False and result.row["dft_scf_steps"] == 300
    assert result.decision.categories == ["electronic_nonconvergence"]
    assert result.row["dft_reasons"].startswith(
        "relaxation not converged (the last SCF cycle used all NELM steps)"
    )
    assert "static SCF not converged" in result.row["dft_reasons"]
    (tmp_path / "run" / "static" / "INCAR").unlink()  # NELM of the static stage is no longer known
    unknown = summarise_run(_spec(tmp_path), structure_check=CHECK)
    assert unknown.row["dft_converged_electronic"] is None and unknown.row["dft_nelm"] is None


def test_ionic_convergence_comes_from_outcar_marker_or_nsw_and_is_otherwise_unknown(tmp_path):
    _, final = _relaxed(tmp_path, steps=[(10, -90.0, -90.0, 2.0)] * 3, marker=None, nsw=3)
    _static(tmp_path, final, energy=-91.0)
    spec = _spec(tmp_path)
    used_all = summarise_run(spec, structure_check=CHECK)
    assert (
        used_all.row["dft_relax_converged_ionic"] is False
        and used_all.row["dft_relax_converged_ionic_source"] == "nsw"
    )
    (tmp_path / "run" / "relax" / "INCAR").write_text("NELM = 120\nNSW = 300\n", newline="\n")
    unknown = summarise_run(spec, structure_check=CHECK)
    assert unknown.row["dft_relax_converged_ionic"] is None and unknown.decision.accepted is None
    assert unknown.decision.category == "undetermined"
    relax = tmp_path / "run" / "relax"
    (relax / "OUTCAR").write_text(outcar_text(forces=[[0.0, 0.03, 0.04]] * 8, reached=True), newline="\n")
    by_outcar = summarise_run(spec, structure_check=CHECK)
    assert (
        by_outcar.row["dft_relax_converged_ionic"] is True
        and by_outcar.row["dft_relax_converged_ionic_source"] == "outcar"
    )
    assert by_outcar.row["dft_relax_fmax"] == pytest.approx(0.05) and by_outcar.decision.accepted is True
    (relax / "OUTCAR").write_text(
        outcar_text(forces=[[0.0, 0.3, 0.4]] * 8, reached=False, finished=False), newline="\n"
    )
    (relax / "RELAX_DONE").write_text("stopped after 3 steps (allocation limit)\n", newline="\n")
    stopped = summarise_run(spec, structure_check=CHECK)
    assert stopped.row["dft_relax_stopped"] is True and stopped.row["dft_relax_converged_ionic"] is False
    assert stopped.decision.category == "geometry_nonconvergence"  # 0.5 eV/angstrom is above 0.25
    assert "stopped by hand with a largest force of 0.500" in stopped.row["dft_reasons"]
    (relax / "OUTCAR").write_text(
        outcar_text(forces=[[0.0, 0.12, 0.16]] * 8, reached=False, finished=False), newline="\n"
    )
    accepted = summarise_run(spec, structure_check=CHECK)
    assert accepted.decision.accepted is True and accepted.decision.fragile is True
    assert "relaxation without ionic convergence (stopped by hand)" in accepted.row["dft_fragile_reasons"]


def test_missing_and_truncated_files_give_missing_values_and_a_reason(tmp_path):
    _, final = _relaxed(tmp_path, steps=[(10, -90.0, -90.0, 2.0)])
    static = _static(tmp_path, final, energy=-91.0)
    text = (static / "EIGENVAL").read_text().splitlines(keepends=True)
    (static / "EIGENVAL").write_text("".join(text[:-3]), newline="\n")
    (tmp_path / "run" / "relax" / "CONTCAR").write_text("cut\n", newline="\n")
    result = summarise_run(_spec(tmp_path), structure_check=CHECK)
    row = result.row
    assert row["dft_status"] == "failed"
    assert row["dft_reason"] == (
        "relax: CONTCAR is cut short (1 lines, no atom positions); "
        "static: EIGENVAL is cut short: band 1 of 3 at k-point 2 of 2"
    )
    for column in (
        "dft_gap",
        "dft_vbm",
        "dft_n_kpoints",
        "dft_volume_final",
        "dft_volume_change",
        "dft_structure_check_passed",
    ):
        assert row.get(column) is None, column
    assert row["dft_energy"] == -91.0 and row["dft_volume_initial"] == pytest.approx(
        128.0
    )  # what was read stays
    assert row["dft_fragile"] is None and "gap and occupations (EIGENVAL)" in row["dft_fragile_unchecked"]
    (static / "OSZICAR").write_text(oszicar_text([], unfinished=50), newline="\n")
    cut = summarise_run(_spec(tmp_path), structure_check=CHECK)
    assert cut.row.get("dft_energy") is None and cut.decision.category == "interrupted"
    assert "static unreadable: OSZICAR holds no finished ionic step" in cut.row["dft_reasons"]


def test_fragile_cases_from_the_files(tmp_path):
    _, final = _relaxed(tmp_path, steps=[(10, -90.0, -90.0, 2.0)])
    occupations = EIGEN_OCCUPATIONS.copy()
    occupations[0, 1, 1] = 0.69  # the highest occupied state, at -1.0 eV
    occupations[1, 0, 1] = 0.37  # the lowest empty state, at 0.5 eV
    static = _static(tmp_path, final, energy=-91.0, occupations=occupations)
    (static / "OUTCAR").write_text(
        outcar_text(moments=[2.5, 1.0, 0.1, 0, 0, 0, 0, 0], forces=[[0.0, 0.0, 0.01]] * 8), newline="\n"
    )
    result = summarise_run(_spec(tmp_path), structure_check=CHECK)
    row = result.row
    assert (row["dft_gap"], row["dft_gap_half_occupation"], row["dft_n_fractional_states"]) == (0.25, 1.5, 2)
    assert row["dft_moments_uniform"] is False and row["dft_moments_note"] == "Cu: 1.00 to 2.50 muB"
    assert row["dft_accepted"] is True and row["dft_fragile"] is True
    assert row["dft_fragile_reasons"] == (
        "2 state(s) with a fractional occupation; the gap is 1.5000 eV with a threshold of 0.5; "
        "spin state not uniform over the metal atoms (Cu: 1.00 to 2.50 muB)"
    )


def test_vasprun_is_a_cross_check_and_the_source_of_the_gap_only_without_eigenval(tmp_path):
    static = tmp_path / "run" / "static"
    write_static_outputs(static, energy=-1.25, scf_steps=2, geometry=sorted_structure(toy_framework("Cu")))
    (static / "INCAR").write_text("NELM = 4\n", newline="\n")
    (static / "vasprun.xml").write_text(vasprun_text(scf_steps=2, nelm=4, energy=-1.25), newline="\n")
    spec = _spec(tmp_path, stages=("static",))
    both = summarise_run(spec, structure_check=CHECK)
    assert both.row["dft_gap"] == 1.5 and both.row["dft_gap_source"] == "EIGENVAL"
    assert (
        both.row["dft_gap_vasprun"] == 1.5
        and both.row["dft_energy_vasprun"] == -1.25
        and both.row["dft_status"] == "ok"
    )
    (static / "EIGENVAL").unlink()
    only_xml = summarise_run(spec, structure_check=CHECK)
    assert only_xml.row["dft_gap"] == 1.5 and only_xml.row["dft_gap_source"] == "vasprun.xml"
    assert (
        only_xml.row["dft_vbm"] == -4.5 and "occupation of vasprun.xml" in only_xml.row["dft_occupation_rule"]
    )
    assert only_xml.row["dft_status"] == "failed" and "EIGENVAL not found" in only_xml.row["dft_reason"]
    (static / "vasprun.xml").write_text(vasprun_text(scf_steps=4, nelm=4, energy=-1.25), newline="\n")
    disagree = summarise_run(spec, structure_check=CHECK)
    assert (
        "OSZICAR and vasprun.xml disagree on the convergence of the SCF cycle" in disagree.row["dft_reason"]
    )
    (static / "vasprun.xml").write_text(vasprun_text(cut=True), newline="\n")
    cut = summarise_run(spec, structure_check=CHECK)
    assert (
        cut.row.get("dft_gap") is None and "vasprun.xml holds no finished ionic step" in cut.row["dft_reason"]
    )


def test_without_an_oszicar_the_steps_come_from_vasprun_and_the_row_says_so(tmp_path):
    """Two relaxations of the reference archive kept OUTCAR and vasprun.xml and no OSZICAR."""
    static = tmp_path / "run" / "static"
    write_static_outputs(static, energy=-1.25, scf_steps=2, geometry=sorted_structure(toy_framework("Cu")))
    (static / "INCAR").write_text("NELM = 4\n", newline="\n")
    (static / "vasprun.xml").write_text(vasprun_text(scf_steps=2, nelm=4, energy=-1.25), newline="\n")
    spec = _spec(tmp_path, stages=("static",))
    with_both = summarise_run(spec, structure_check=CHECK)
    assert with_both.row["dft_energy_source"] == "OSZICAR"
    (static / "OSZICAR").unlink()
    result = summarise_run(spec, structure_check=CHECK)
    row = result.row
    assert row["dft_energy_source"] == "vasprun.xml" and row["dft_status"] == "ok", row["dft_reason"]
    for column in ("dft_energy", "dft_scf_steps", "dft_converged_electronic", "dft_gap"):
        assert row[column] == with_both.row[column], column
    assert row["dft_total_magnetization"] is None  # vasprun.xml does not hold it; nothing is made up
    assert result.decision.accepted == with_both.decision.accepted
    # an OSZICAR that is there and cannot be read is a problem, not a reason to look elsewhere
    (static / "OSZICAR").write_text("", newline="\n")
    broken = summarise_run(spec, structure_check=CHECK)
    assert "OSZICAR" in broken.row["dft_reason"] and broken.row.get("dft_energy") is None


def test_fatal_message_in_a_log_and_exclusion_by_hand(tmp_path):
    _relaxed(tmp_path, steps=[(120, -90.0, -90.0, 34.0)], marker=None)
    relax = tmp_path / "run" / "relax"
    (relax / "vasp_round1.log").write_text(
        " synthetic log\n ZBRENT: fatal error in bracketing\n", newline="\n"
    )
    (tmp_path / "run" / "EXCLUDED").write_text("unstable relaxation\n", newline="\n")
    result = summarise_run(_spec(tmp_path), structure_check=CHECK)
    assert result.decision.category == "backend_failure"
    assert result.decision.categories == [
        "backend_failure",
        "electronic_nonconvergence",
        "incomplete",
        "excluded_by_user",
    ]
    assert result.row["dft_reasons"].startswith("excluded: unstable relaxation; relaxation not converged")
    assert "VASP stopped with: ZBRENT: fatal" in result.row["dft_reasons"]


def test_energies_of_runs_with_other_settings_are_not_compared(tmp_path):
    final = sorted_structure(toy_framework("Cu", repeat=(2, 1, 1)))
    specs = []
    for label, energy, encut in (("fm", -10.0, 520), ("afm", -10.4, 520), ("flip_2", -12.0, 400)):
        folder = tmp_path / label / "static"
        write_static_outputs(folder, energy=energy, geometry=final)
        (folder / "INCAR").write_text(
            f"NELM = 300\nENCUT = {encut}\nMAGMOM = 2*1 6*0\nKPAR = {2 if label == 'fm' else 4}\n",
            newline="\n",
        )
        (folder / "KPOINTS").write_text("Automatic kpoint scheme\n0\nGamma\n3 6 6\n", newline="\n")
        specs.append(
            RunSpec(
                "rec",
                label,
                {"static": folder},
                folder.parent,
                role="reference" if label == "fm" else "sibling",
            )
        )
    runs, labels = parsing.parse_runs(specs, structure_check=CHECK)
    by_label = {r.spec.label: r.row for r in runs}
    assert by_label["afm"]["dft_relative_energy"] == 0.0 and by_label["fm"][
        "dft_relative_energy"
    ] == pytest.approx(0.4)
    assert (
        by_label["flip_2"]["dft_relative_energy"] is None and by_label["flip_2"]["dft_lowest_found"] is False
    )
    assert labels[0]["dft_label_run"] == "afm" and labels[0]["dft_n_solutions"] == 2
    assert labels[0]["dft_label_notes"] == (
        "flip_2: INCAR differs from the reference run in ENCUT; "
        "flip_2: settings differ from the reference run; its energy is not compared"
    )


def test_a_poscar_that_is_not_the_prepared_one_is_not_taken_as_the_start(prepared):
    config, dft_dir, ids = prepared
    fm, _ = _fill_copper(dft_dir, ids["cu2"])
    write_poscar(
        fm / "relax" / "POSCAR", scaled(sorted_structure(toy_framework("Cu", repeat=(2, 1, 1))), 1.01)
    )
    assert runner.invoke(cli.app, ["dft", "parse", str(config)]).exit_code == 0
    row = _row(results.read(dft_dir / "results.csv", results.RESULT_TYPES), ids["cu2"], "fm")
    assert (
        row.isna()["dft_volume_initial"]
        and row.isna()["dft_volume_change"]
        and "there is no POSCAR.start" in row.dft_reason
    )
    assert row.dft_volume_change_generated == pytest.approx(2.0)
    write_poscar(fm / "relax" / "POSCAR.start", sorted_structure(toy_framework("Cu", repeat=(2, 1, 1))))
    assert runner.invoke(cli.app, ["dft", "parse", str(config)]).exit_code == 0
    row = _row(results.read(dft_dir / "results.csv", results.RESULT_TYPES), ids["cu2"], "fm")
    assert row.dft_volume_change == pytest.approx(2.0) and row.dft_status == "ok"


# ------------------------------------------------------------------- other commands
def test_compare_prints_the_solutions_with_the_wording_of_the_project(prepared):
    config, dft_dir, ids = prepared
    missing = runner.invoke(cli.app, ["dft", "compare", str(config)])
    assert missing.exit_code == 1 and "run 'mofsift dft parse" in missing.output
    _fill_copper(dft_dir, ids["cu2"])
    assert runner.invoke(cli.app, ["dft", "parse", str(config)]).exit_code == 0
    shown = runner.invoke(cli.app, ["dft", "compare", str(config), "--ids", ids["cu2"]])
    assert shown.exit_code == 0, shown.output
    assert "The lowest one found is not known to be the magnetic ground state." in shown.output
    lines = {
        line.split()[0]: line
        for line in shown.output.splitlines()
        if line.startswith("  ") and "run " not in line
    }
    assert "0.4000" in lines["fm"] and "1.5000" in lines["fm"] and "lowest found" not in lines["fm"]
    assert lines["fm"].split()[-2:] == ["yes", "-"]  # SCF converged; no moments to compare with the start
    assert "0.0000" in lines["afm"] and "1.7500" in lines["afm"] and "1.090" in lines["afm"]
    assert lines["afm"].rstrip().endswith("lowest found gives the label")
    assert ids["zn"] not in shown.output
    assert runner.invoke(cli.app, ["dft", "compare", str(config), "--ids", "nope"]).exit_code == 2


def test_check_potcar_command(prepared):
    _, dft_dir, ids = prepared
    run = dft_dir / "runs" / ids["cu2"] / "fm"
    potcar = run / "POTCAR"
    potcar.write_text(potcar_titles_text(["Cu_pv", "O"]), newline="\n")
    good = runner.invoke(cli.app, ["dft", "check-potcar", str(potcar)])
    assert good.exit_code == 0 and "the 2 dataset(s) match POTCAR.spec, in order: Cu_pv O" in good.output
    potcar.write_text(potcar_titles_text(["O", "Cu_pv"]), newline="\n")
    bad = runner.invoke(cli.app, ["dft", "check-potcar", str(potcar), "--spec", str(run / "POTCAR.spec")])
    assert (
        bad.exit_code == 1 and "does NOT match" in bad.output and "expected, in order: Cu_pv O" in bad.output
    )
    assert (
        "synthetic test file" not in bad.output and "01Jan1900" not in bad.output
    )  # no line of the file is printed
    as_json = json.loads(runner.invoke(cli.app, ["dft", "check-potcar", str(potcar), "--json"]).output)
    assert as_json["ok"] is False and as_json["found"] == ["O", "Cu_pv"]
    assert runner.invoke(cli.app, ["dft", "check-potcar", str(run / "nothing")]).exit_code == 2
    potcar.unlink()


def test_parse_reports_a_folder_it_cannot_use_and_fails_without_runs(prepared, tmp_path):
    config, dft_dir, ids = prepared
    meta = dft_dir / "runs" / ids["zn"] / "fm" / "mofsift_dft.json"
    meta.write_text("{not json", newline="\n")
    done = runner.invoke(cli.app, ["dft", "parse", str(config)])
    assert done.exit_code == 0 and "mofsift_dft.json cannot be used" in done.output
    assert "2 run(s) of 1 record(s)" in done.output
    empty = tmp_path / "empty.yaml"
    empty.write_text(
        "project: x\nworkdir: elsewhere\ngenerate: {source: cifs, cif_dir: cifs}\n", newline="\n"
    )
    none = runner.invoke(cli.app, ["dft", "parse", str(empty)])
    assert (
        none.exit_code == 1 and "no run folder under" in none.output and "mofsift dft prepare" in none.output
    )


def test_preset_command_and_column_dictionary():
    shown = runner.invoke(cli.app, ["dft", "preset"])
    assert shown.exit_code == 0 and "ENCUT" in shown.output and "[src/mofal/vasp.py:29-32]" in shown.output
    payload = json.loads(runner.invoke(cli.app, ["dft", "preset", "mofal_v2", "--json"]).output)
    assert payload["name"] == "mofal_v2" and payload["potcar_datasets"][0]["Fe"] == "Fe_pv"
    assert runner.invoke(cli.app, ["dft", "preset", "other"]).exit_code == 2
    for columns, types in (
        (results.RESULT_COLUMNS, results.RESULT_TYPES),
        (results.LABEL_COLUMNS, results.LABEL_TYPES),
    ):
        assert list(columns) == list(types)
        for name, info in columns.items():
            assert info.description.endswith(".") and info.group == "dft", name
            assert name in ("id", "run") or name.startswith("dft_"), name
    with_unit = {n for n, c in results.RESULT_COLUMNS.items() if c.unit}
    for name in (
        "dft_gap",
        "dft_energy",
        "dft_fmax",
        "dft_volume_change",
        "dft_total_magnetization",
        "dft_wall_time",
    ):
        assert name in with_unit
    energy_like = [n for n in results.RESULT_TYPES if results.RESULT_TYPES[n] == "Float64"]
    assert all(results.RESULT_COLUMNS[n].unit for n in energy_like)  # every number has a unit
    with pytest.raises(ValueError, match="not a column of the table: dft_invented"):
        results.frame([{"id": "a", "dft_invented": 1}], results.RESULT_TYPES)
