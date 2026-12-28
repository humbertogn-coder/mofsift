"""The import of the MOF45 benchmark (``benchmarks/mof45/import_mof45.py``).

Most tests run on a synthetic tree that ``bench_helpers.write_reference`` writes: it has the layout
of the reference repository and invented values. The tests marked ``reference`` run on a real
checkout of MOF_3D_Generator, given by the environment variable ``MOFSIFT_REFERENCE_REPO``, and
are skipped without it.
"""

from __future__ import annotations

import json
import re

import pytest

from bench_helpers import (
    BENCH,
    ROOT,
    SYNTHETIC_EXPECTED,
    edit_csv,
    git,
    import_mof45,
    make_git_checkout,
    reference_checkout,
    write_reference,
)
from bench_helpers import A as ZN
from bench_helpers import B as MN
from bench_helpers import C as CU
from bench_helpers import D as FE
from bench_helpers import E as CO
from bench_helpers import F as FE_LONG

BenchmarkError = import_mof45.BenchmarkError


@pytest.fixture
def tree_root(tmp_path):
    return write_reference(tmp_path / "reference")


def build(root, expected=SYNTHETIC_EXPECTED):
    return import_mof45.build(import_mof45.open_source(root, worktree=True), expected)


def by_id(benchmark):
    return {f["id"]: f for f in benchmark.frameworks}


# ------------------------------------------------------------ small pieces
def test_a_spin_run_is_recognised_by_the_last_part_of_its_name():
    assert import_mof45.is_spin_run("cds__Cu-N409__short-NH2__afm2")
    assert import_mof45.is_spin_run("cds__Cu-N409__short-F4__afmbs")
    assert not import_mof45.is_spin_run("cds__Cu-N409__short-NH2")
    assert not import_mof45.is_spin_run("afm")
    assert import_mof45.parent_of("cds__Cu-N409__short-NH2__afm2") == "cds__Cu-N409__short-NH2"


def test_empty_cells_stay_missing_and_are_never_zero():
    assert import_mof45.as_number("", 3) is None
    assert import_mof45.as_number("nan", 3) is None
    assert import_mof45.as_number("inf", 3) is None
    assert import_mof45.as_number("0.2263999999999999", 6) == 0.2264
    assert str(import_mof45.as_number("-0.0", 6)) == "0.0"  # no negative zero in the output
    assert import_mof45.as_boolean("") is None and import_mof45.as_boolean("False") is False
    assert import_mof45.as_integer("22.0") == 22 and import_mof45.as_integer("") is None
    with pytest.raises(BenchmarkError):
        import_mof45.as_integer("2.5")
    with pytest.raises(BenchmarkError):
        import_mof45.as_boolean("yes")


def test_the_licence_class_follows_the_text_of_the_licence_file(tree_root):
    tree = import_mof45.open_source(tree_root, worktree=True)
    folders = import_mof45._licence_folders(tree)
    assert folders == ["data/catalogue", "data/al", "data/dft", "results"]
    assert import_mof45.licence_of("data/dft/dft_results.csv", folders) == "CC-BY-4.0"
    assert import_mof45.licence_of("results/final/table_excluded.csv", folders) == "CC-BY-4.0"
    assert import_mof45.licence_of("data/prerelaxed/x.vasp", folders) == import_mof45.NOT_NAMED
    assert import_mof45.licence_of("runs/iter0/x/relax/POSCAR", folders) == import_mof45.NOT_NAMED
    assert import_mof45.licence_of("scripts/09_prerelax_chgnet.py", folders) == "MIT"
    (tree_root / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="licence boundary"):
        build(tree_root)


def test_cell_change_is_the_documented_formula():
    from bench_helpers import scaled, sheared, toy_framework

    start = toy_framework("Zn")
    volume, angle = import_mof45.cell_change(start, sheared(scaled(start, 0.8), 75.0))
    assert volume == pytest.approx(100 * (0.8 * 0.9659258 - 1), abs=1e-4)  # sin(75 degrees)
    assert angle == pytest.approx(15.0)
    assert import_mof45.cell_change(start, start) == (0.0, 0.0)


def test_two_files_of_one_geometry_are_recognised_whatever_the_atom_order():
    from bench_helpers import grouped_by_element, scaled, toy_framework

    cif_order = toy_framework("Fe", grouped=False)
    poscar_order = grouped_by_element(cif_order)
    assert cif_order.get_chemical_symbols() != poscar_order.get_chemical_symbols()
    assert import_mof45.same_geometry(cif_order, poscar_order)
    assert not import_mof45.same_geometry(cif_order, scaled(poscar_order, 1.001))
    assert not import_mof45.same_geometry(cif_order, toy_framework("Co"))
    order = import_mof45.species_order(["O", "Fe", "O", "O"], ["Fe", "O", "O", "O"])
    assert order.tolist() == [1, 0, 2, 3]
    assert import_mof45.species_order(["O", "Fe"], ["Fe", "Fe"]) is None


# ------------------------------------------------------- the synthetic tree
def test_the_synthetic_tree_gives_its_counts_and_keeps_the_original_order(tree_root):
    benchmark = build(tree_root)
    counts = benchmark.manifest["counts"]
    for key, value in SYNTHETIC_EXPECTED.items():
        assert counts[key] == value
    assert counts["accepted_by_split"] == {
        "iteration_0": 1,
        "iteration_1": 1,
        "iteration_2": 0,
        "pool_completion": 1,
    }
    assert counts["spin_runs_by_split"] == {
        "iteration_0": 0,
        "iteration_1": 2,
        "iteration_2": 1,
        "pool_completion": 1,
    }
    assert [f["id"] for f in benchmark.frameworks] == [ZN, MN, CU, FE, CO, FE_LONG]
    assert [f["split"] for f in benchmark.frameworks] == [
        "iteration_0",
        "iteration_0",
        "iteration_1",
        "iteration_2",
        "pool_completion",
        "pool_completion",
    ]
    found = by_id(benchmark)
    assert found[MN]["batch_position"] == 2 and found[MN]["selection_rank"] == 2
    assert found[CO]["selection_rank"] is None  # the pool completion is not a ranked selection
    assert found[CO]["iteration"] == 3
    assert found[CU]["node_block"] == "N3" and found[CU]["linker_block"] == "E1"
    import_mof45.validate_manifest(benchmark.manifest)


def test_the_counts_of_the_benchmark_are_enforced(tree_root):
    """Without the synthetic expectations the import must refuse the synthetic tree, loudly."""
    with pytest.raises(BenchmarkError) as error:
        import_mof45.build(import_mof45.open_source(tree_root, worktree=True))
    message = str(error.value)
    assert "primary_frameworks: found 6, expected 45" in message
    assert "accepted_labels: found 3, expected 36" in message
    assert "primary_without_label: found 3, expected 9" in message
    assert "spin_sensitivity_runs: found 4, expected 25" in message


def test_a_spin_run_is_never_a_framework_and_never_a_label(tree_root):
    benchmark = build(tree_root)
    assert not any(import_mof45.is_spin_run(f["id"]) for f in benchmark.frameworks)
    assert len(benchmark.frameworks) == 6  # ten rows in the DFT tables, six frameworks
    runs = [
        s["run_id"] for f in benchmark.frameworks for s in f["magnetic_solutions"] if s["start"] != "fm-start"
    ]
    assert sorted(runs) == sorted([CU + "__afm", CU + "__afm2", FE + "__afmbs", CO + "__afmbs"])
    assert all(row["id"] in by_id(benchmark) for row in benchmark.table)

    # a spin run that is marked as a label is a contradiction of the source
    edit_csv(
        tree_root / "data/dft/dft_results.csv",
        lambda rows: [{**r, "label_ok": "True"} if r["name"] == CU + "__afm" else r for r in rows],
    )
    with pytest.raises(BenchmarkError, match="marked as a label"):
        build(tree_root)


def test_a_spin_run_without_its_framework_stops_the_import(tree_root):
    orphan = {"name": "cds__Ni-N9__short-H__afm", "iteration": "1", "label_ok": "False", "gap_eV": "0.5"}
    edit_csv(tree_root / "data/dft/dft_results.csv", lambda rows: [*rows, orphan])
    with pytest.raises(BenchmarkError, match="has no primary framework"):
        build(tree_root)


def test_a_label_taken_from_a_spin_run_names_that_run(tree_root):
    found = by_id(build(tree_root))
    label = found[CU]["label"]
    assert label["run_kind"] == "sibling" and label["run_id"] == CU + "__afm2"
    assert label["start"] == "afm2-start" and label["gap_eV"] == 0.7 and label["unit"] == "eV"
    accepted = [s["run_id"] for s in found[CU]["magnetic_solutions"] if s["accepted"]]
    assert accepted == [CU + "__afm2"]
    energies = {s["start"]: s["energy_minus_fm_start_eV"] for s in found[CU]["magnetic_solutions"]}
    assert energies == {"fm-start": 0.0, "afm-start": -0.1, "afm2-start": -0.5}
    assert found[CU]["spin"]["gap_min_eV"] == 0.2 and found[CU]["spin"]["gap_range_eV"] == 0.5

    # two solutions, the first accepted: the label is the framework's own run
    assert found[CO]["label"]["run_kind"] == "primary" and found[CO]["label"]["run_id"] == CO
    assert [s["accepted"] for s in found[CO]["magnetic_solutions"]] == [True, False]
    # one run only: no solutions listed, and nothing invented about its spin start
    assert found[ZN]["magnetic_solutions"] == [] and found[ZN]["label"]["start"] is None
    assert found[ZN]["spin"]["n_solutions"] == 0 and found[ZN]["spin"]["gap_range_eV"] is None


def test_a_label_that_is_not_the_gap_of_its_run_stops_the_import(tree_root):
    edit_csv(
        tree_root / "data/dft/dft_results.csv",
        lambda rows: [{**r, "gap_eV": "0.65"} if r["name"] == CU else r for r in rows],
    )
    with pytest.raises(BenchmarkError, match="accepted gap is not the gap of the run afm2-start"):
        build(tree_root)


def test_spin_tables_and_dft_tables_must_list_the_same_runs(tree_root):
    edit_csv(
        tree_root / "data/dft/spin_solutions.csv",
        lambda rows: [r for r in rows if r["start"] != "afm-start"],
    )
    with pytest.raises(BenchmarkError, match="different spin runs"):
        build(tree_root)


def test_an_unconverged_solution_gets_no_energy_difference_and_no_label(tree_root):
    iron = by_id(build(tree_root))[FE]
    assert iron["label"]["accepted"] is False and iron["label"]["gap_eV"] is None
    assert iron["label"]["rejected_gap_eV"] == 0.02  # tabulated by the source, not a label
    assert iron["spin"]["source_spin_solution"] == "undetermined"
    assert iron["spin"]["unconverged_starts"] == ["fm-start"] and iron["spin"]["n_converged"] == 1
    assert [s["energy_minus_fm_start_eV"] for s in iron["magnetic_solutions"]] == [None, None]
    assert not any(s["accepted"] for s in iron["magnetic_solutions"])


def test_failure_classes_come_from_the_recorded_outcome(tree_root):
    found = by_id(build(tree_root))
    assert found[MN]["failure"]["class"] == "structural"
    assert found[MN]["failure"]["source_outcome"] == "collapse/shear"
    assert found[MN]["failure"]["reason"].startswith("excluded: framework collapse in DFT relaxation")
    assert found[FE]["failure"]["class"] == "electronic"
    assert found[FE_LONG]["failure"]["class"] == "walltime_or_budget"
    assert found[ZN]["failure"] is None and found[ZN]["convergence"]["status"] == "accepted"
    assert found[MN]["convergence"]["status"] == "no_label"
    assert found[MN]["convergence"]["relaxation_converged_ionic"] is None  # the source has no value


def test_a_failure_class_is_refused_when_a_second_record_contradicts_it(tree_root):
    excluded = tree_root / "results/final/table_excluded.csv"

    def outcome(name, text):
        return lambda rows: [{**r, "outcome": text} if r["name"] == name else r for r in rows]

    edit_csv(excluded, outcome(FE, "collapse/shear"))  # its reasons speak of the SCF, not of a collapse
    with pytest.raises(BenchmarkError, match="name no collapse or shear"):
        build(tree_root)
    edit_csv(excluded, outcome(FE, "SCF not converged (static)"))

    edit_csv(excluded, outcome(MN, "relaxation unfinished"))  # reasons do not say so
    with pytest.raises(BenchmarkError, match="reached the wall time"):
        build(tree_root)
    edit_csv(excluded, outcome(MN, "collapse/shear"))

    # an outcome the mapping does not know is 'other': recorded as such, never guessed
    edit_csv(excluded, outcome(FE, "something new"))
    expected = {
        **SYNTHETIC_EXPECTED,
        "failure_classes": {"structural": 1, "electronic": 0, "walltime_or_budget": 1, "other": 1},
    }
    assert by_id(build(tree_root, expected))[FE]["failure"]["class"] == "other"
    with pytest.raises(BenchmarkError, match="failure_classes"):
        build(tree_root)

    edit_csv(excluded, lambda rows: [r for r in rows if r["name"] != FE])
    with pytest.raises(BenchmarkError, match=r"no row in results/final/table_excluded\.csv"):
        build(tree_root)


def test_a_wall_time_exclusion_needs_jobs_that_ran_out_of_time(tree_root):
    log = tree_root / "data/dft/pool_completion_compute_log.csv"
    edit_csv(
        log, lambda rows: [{**r, "state": "COMPLETED"} if r["structure"] == FE_LONG else r for r in rows]
    )
    with pytest.raises(BenchmarkError, match="reached the wall time"):
        build(tree_root)


def test_the_split_has_to_agree_with_the_batch_files(tree_root):
    edit_csv(tree_root / "data/al/iter0/selected_batch.csv", lambda rows: rows[:1])
    with pytest.raises(BenchmarkError, match="do not hold the same frameworks"):
        build(tree_root)


def test_the_pool_completion_is_the_ranking_minus_the_batch(tree_root):
    edit_csv(tree_root / "data/al/iter2/acquisition_ranking.csv", lambda rows: rows[:2])
    with pytest.raises(BenchmarkError, match="pool completion is not"):
        build(tree_root)


def test_cost_counts_every_job_including_failed_ones_and_spin_run_folders(tree_root):
    benchmark = build(tree_root)
    found = by_id(benchmark)
    copper = found[CU]["cost"]
    assert copper["core_h"] == 611.0 and copper["n_jobs"] == 3  # 576 (timed out) + 24 + 11 (__afm2)
    assert copper["jobs_by_state"] == {"COMPLETED": 2, "TIMEOUT": 1}
    assert copper["core_h_in_spin_run_folders"] == 11.0
    assert found[MN]["cost"]["core_h"] == 1152.0  # a failed framework keeps its cost
    totals = benchmark.manifest["cost_totals"]
    assert totals["all_frameworks"] == 100.0 + 1152.0 + 611.0 + 700.0 + 300.5 + 576.1
    assert totals["frameworks_without_label"] == 1152.0 + 700.0 + 576.1
    assert totals["by_failure_class"] == {
        "structural": 1152.0,
        "electronic": 700.0,
        "walltime_or_budget": 576.1,
        "other": 0.0,
    }
    # the two records of the source of the cost of a failure must agree
    edit_csv(
        tree_root / "results/final/table_excluded.csv",
        lambda rows: [{**r, "core_h": "999"} if r["name"] == MN else r for r in rows],
    )
    with pytest.raises(BenchmarkError, match="core-h"):
        build(tree_root)


def test_the_start_geometry_of_dft_is_established_not_assumed(tree_root):
    found = by_id(build(tree_root))
    start = {name: f["geometry"]["dft_start"] for name, f in found.items()}
    assert start[ZN]["started_from"] == "as_assembled" and "as-assembled CIF" in start[ZN]["evidence"]
    assert start[CU]["started_from"] == "prerelaxed" and "SHA-256" in start[CU]["evidence"]
    assert start[CU]["sha256"] == found[CU]["geometry"]["prerelaxed"]["sha256"]
    assert start[FE]["started_from"] == "prerelaxed"  # CIF atoms not grouped by element
    assert found[ZN]["geometry"]["prerelaxed"] is None and found[CO]["geometry"]["dft_final"] is None
    attempts = found[CU]["geometry"]["dft_earlier_attempts"]
    assert [a["started_from"] for a in attempts] == ["as_assembled"]
    assert attempts[0]["path"] == f"runs/iter1/{CU}/attempt1/relax/POSCAR"

    # a start file that is neither geometry is 'undetermined', and the expected counts catch it
    from bench_helpers import _write_structure, grouped_by_element, scaled, toy_framework

    odd = grouped_by_element(scaled(toy_framework("Zn"), 1.10))
    _write_structure(tree_root / "runs/iter0" / ZN / "relax/POSCAR", odd, "vasp")
    with pytest.raises(BenchmarkError, match="dft_started_from"):
        build(tree_root)
    relaxed = {
        **SYNTHETIC_EXPECTED,
        "dft_started_from": {"as_assembled": 1, "prerelaxed": 4, "undetermined": 1},
    }
    again = by_id(build(tree_root, relaxed))
    assert again[ZN]["geometry"]["dft_start"]["started_from"] == "undetermined"
    assert again[ZN]["geometry"]["dft_start"]["evidence"] is None


def test_computed_geometry_changes_stay_out_of_the_committed_files(tree_root):
    benchmark = build(tree_root)
    changes = {row["id"]: row for row in benchmark.geometry["frameworks"]}
    assert changes[ZN]["dft_final_vs_as_assembled"] == {
        "volume_change_pct": -5.0,
        "max_angle_change_deg": 0.0,
    }
    assert changes[ZN]["prerelaxed_vs_as_assembled"] is None  # no CHGNet archive: missing, not zero
    assert changes[CU]["prerelaxed_vs_as_assembled"]["volume_change_pct"] == 3.0
    assert changes[CU]["dft_final_vs_dft_start"]["volume_change_pct"] == pytest.approx(-0.971, abs=1e-3)
    assert changes[CU]["earlier_attempts"][0]["final_vs_as_assembled"]["volume_change_pct"] == -1.0
    # the source table has no numbers for the collapsed framework; the files give them
    assert by_id(benchmark)[MN]["geometry"]["change_recorded_in_source"]["volume_change_pct"] is None
    assert changes[MN]["dft_final_vs_as_assembled"]["max_angle_change_deg"] == 20.0
    assert changes[CO]["dft_final_vs_as_assembled"] is None

    files = import_mof45.outputs(benchmark)
    assert set(files) == {"manifest.json", "frameworks.csv", "geometry_changes.json"}
    assert import_mof45.COMMITTED == ("manifest.json", "frameworks.csv")
    committed = files["manifest.json"] + files["frameworks.csv"]
    assert "prerelaxed_vs_as_assembled" not in committed and "dft_final_vs" not in committed
    # what the manifest says about a file in a folder the licence does not name: where it is, and its hash
    for framework in benchmark.frameworks:
        for key in ("prerelaxed", "dft_final"):
            reference = framework["geometry"][key]
            if reference is not None:
                assert set(reference) == {"path", "sha256", "licence"}
                assert reference["licence"] == import_mof45.NOT_NAMED
        assert framework["geometry"]["as_assembled"]["licence"] == "CC-BY-4.0"


def test_the_tables_are_checked_against_the_structure_files(tree_root):
    edit_csv(
        tree_root / "data/dft/dft_results.csv",
        lambda rows: [{**r, "vol_change_pct": "-9.0"} if r["name"] == ZN else r for r in rows],
    )
    with pytest.raises(BenchmarkError, match="is not the value of the DFT table"):
        build(tree_root)


def test_the_same_tree_gives_the_same_bytes(tree_root, tmp_path):
    first = import_mof45.outputs(build(tree_root))
    second = import_mof45.outputs(build(write_reference(tmp_path / "again")))
    assert first == second
    assert first["manifest.json"].endswith("}\n") and "NaN" not in first["manifest.json"]
    table = first["frameworks.csv"].splitlines()
    assert table[0].split(",") == list(import_mof45.TABLE_COLUMNS) and len(table) == 7
    row = dict(zip(table[0].split(","), table[2].split(","), strict=True))
    assert row["id"] == MN and row["gap_eV"] == "" and row["failure_class"] == "structural"
    assert row["label_accepted"] == "false" and row["core_h"] == "1152.0"


def test_the_manifest_carries_source_licence_and_citation(tree_root):
    manifest = build(tree_root).manifest
    assert manifest["schema_version"] == "1.0" and manifest["benchmark"]["name"] == "MOF45"
    assert manifest["source"] == {
        "repository": import_mof45.REPOSITORY,
        "commit": None,  # a folder without git history: nothing is claimed about a commit
        "read_from": "working tree",
        "files_match_commit": None,
    }
    attribution = manifest["attribution"]
    assert attribution["authors"] == ["A. Tester"] and attribution["licence_of_data"] == "CC-BY-4.0"
    assert attribution["raw_outputs_doi"] is None  # the README of the synthetic tree names none
    assert attribution["folders_not_named_in_licence_file"] == [
        "data/prerelaxed",
        "data/xtb",
        "data/pormake_audit",
        "runs",
    ]
    paths = [entry["path"] for entry in manifest["files"]]
    assert paths == sorted(paths) and "data/dft/dft_results.csv" in paths and "LICENSE" in paths
    by_path = {entry["path"]: entry for entry in manifest["files"]}
    assert by_path["data/prerelaxed/prerelax_log.csv"]["licence"] == import_mof45.NOT_NAMED
    assert re.fullmatch(r"[0-9a-f]{64}", by_path["data/dft/dft_results.csv"]["sha256"])


def test_a_manifest_that_breaks_the_schema_is_refused(tree_root):
    manifest = build(tree_root).manifest
    manifest["frameworks"][0]["label"]["gap_eV"] = "3.0"
    with pytest.raises(BenchmarkError, match="does not follow its schema"):
        import_mof45.validate_manifest(manifest)


def test_a_missing_column_is_named(tree_root):
    path = tree_root / "data/dft/dft_results.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("label_ok", "label_okay", 1), encoding="utf-8")
    with pytest.raises(BenchmarkError, match=r"dft_results\.csv: missing column\(s\) label_ok"):
        build(tree_root)


# -------------------------------------------------------------------- git
def test_a_commit_is_read_from_the_git_objects_and_the_repository_is_left_alone(tree_root):
    commit = make_git_checkout(tree_root)
    table = tree_root / "data/dft/dft_results.csv"
    table.write_text(table.read_text(encoding="utf-8").replace("3.0", "9.9", 1), encoding="utf-8")
    (tree_root / "untracked.txt").write_text("left by the user\n", encoding="utf-8")
    before = git(tree_root, "status", "--porcelain")
    index = (tree_root / ".git" / "index").read_bytes()

    tree = import_mof45.open_source(tree_root, commit)
    benchmark = import_mof45.build(tree, SYNTHETIC_EXPECTED)
    assert benchmark.manifest["source"] == {
        "repository": import_mof45.REPOSITORY,
        "commit": commit,
        "read_from": "git archive",
        "files_match_commit": True,
    }
    assert by_id(benchmark)[ZN]["label"]["gap_eV"] == 3.0  # the commit, not the edited file
    assert git(tree_root, "status", "--porcelain") == before
    assert (tree_root / ".git" / "index").read_bytes() == index
    assert git(tree_root, "rev-parse", "HEAD").strip() == commit
    assert import_mof45.open_source(tree_root, "HEAD").commit == commit  # any revision name


def test_the_working_tree_is_read_only_when_it_is_the_commit(tree_root):
    commit = make_git_checkout(tree_root)
    clean = import_mof45.build(import_mof45.open_source(tree_root, commit, worktree=True), SYNTHETIC_EXPECTED)
    assert clean.manifest["source"]["read_from"] == "working tree"
    assert (
        clean.manifest["source"]["commit"] == commit
        and clean.manifest["source"]["files_match_commit"] is True
    )

    table = tree_root / "data/dft/dft_results.csv"
    table.write_text(table.read_text(encoding="utf-8").replace("\n", "\r\n"), encoding="utf-8", newline="")
    with pytest.raises(BenchmarkError, match="differ from commit"):
        import_mof45.build(import_mof45.open_source(tree_root, commit, worktree=True), SYNTHETIC_EXPECTED)

    git(tree_root, "checkout", "-q", "--", "data/dft/dft_results.csv")
    git(
        tree_root,
        "-c",
        "user.name=T",
        "-c",
        "user.email=t@example.org",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "next",
    )
    with pytest.raises(BenchmarkError, match="the checkout is at"):
        import_mof45.open_source(tree_root, commit, worktree=True)


def test_a_commit_reads_the_same_when_git_converts_line_ends(tree_root, monkeypatch):
    """Git for Windows sets core.autocrlf=true; the checksums must be those of the commit all the same."""
    commit = make_git_checkout(tree_root)
    plain = import_mof45.open_source(tree_root, commit)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.autocrlf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "true")
    converted = import_mof45.open_source(tree_root, commit)
    for path in ("data/dft/dft_results.csv", "LICENSE"):
        assert b"\r" not in converted.read_bytes(path)
        assert converted.sha256(path) == plain.sha256(path)


def test_a_folder_without_git_needs_the_worktree_option(tree_root):
    if import_mof45.is_git_checkout(tree_root):
        pytest.skip("the temporary folder is inside a git checkout")
    with pytest.raises(BenchmarkError, match="not a git checkout"):
        import_mof45.open_source(tree_root)
    with pytest.raises(BenchmarkError, match="is not a folder"):
        import_mof45.open_source(tree_root / "nowhere")


# ---------------------------------------------------------------- command
def test_the_command_writes_checks_and_reports(tree_root, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(import_mof45, "EXPECTED", SYNTHETIC_EXPECTED)
    out = tmp_path / "out"
    arguments = ["--source", str(tree_root), "--worktree", "--out", str(out)]
    assert import_mof45.main(arguments) == 0
    printed = capsys.readouterr().out
    assert (
        "verified: 6 primary frameworks, 3 accepted labels, 3 without a label, 4 spin-sensitivity runs"
        in printed
    )
    assert "commit read: None (working tree)" in printed
    assert sorted(p.name for p in out.iterdir()) == [
        "frameworks.csv",
        "geometry_changes.json",
        "manifest.json",
    ]
    import_mof45.load_manifest(out / "manifest.json")
    assert import_mof45.main([*arguments, "--check"]) == 0

    (out / "frameworks.csv").write_text("changed\n", encoding="utf-8")
    assert import_mof45.main([*arguments, "--check"]) == 1
    assert "differs from a new import: frameworks.csv" in capsys.readouterr().err
    assert (out / "frameworks.csv").read_text(encoding="utf-8") == "changed\n"  # --check writes nothing


def test_the_command_fails_loudly_on_another_data_set(tree_root, tmp_path, capsys):
    code = import_mof45.main(["--source", str(tree_root), "--worktree", "--out", str(tmp_path / "out")])
    assert code == 1 and not (tmp_path / "out").exists()
    assert "does not hold the data set the benchmark is defined by" in capsys.readouterr().err


# ------------------------------------------------- the committed benchmark
def test_the_committed_manifest_holds_the_benchmark():
    manifest = import_mof45.load_manifest()  # validates against the schema
    counts = manifest["counts"]
    for key, value in import_mof45.EXPECTED.items():
        assert counts[key] == value
    assert (counts["primary_frameworks"], counts["accepted_labels"]) == (45, 36)
    assert (counts["primary_without_label"], counts["spin_sensitivity_runs"]) == (9, 25)
    assert manifest["source"]["commit"] == import_mof45.DEFAULT_COMMIT
    assert manifest["source"]["read_from"] == "git archive"

    frameworks = manifest["frameworks"]
    ids = [f["id"] for f in frameworks]
    assert len(set(ids)) == 45 and not any(import_mof45.is_spin_run(name) for name in ids)
    labels = [f for f in frameworks if f["label"]["accepted"]]
    assert all(isinstance(f["label"]["gap_eV"], float) and f["label"]["unit"] == "eV" for f in labels)
    from_sibling = [f for f in labels if f["label"]["run_kind"] == "sibling"]
    assert len(from_sibling) == 13
    for framework in from_sibling:  # the relation is explicit: the run exists and has the accepted gap
        (run,) = [s for s in framework["magnetic_solutions"] if s["accepted"]]
        assert run["run_id"] == framework["label"]["run_id"] != framework["id"]
        assert run["gap_eV"] == framework["label"]["gap_eV"]
    siblings = [s for f in frameworks for s in f["magnetic_solutions"] if s["start"] != "fm-start"]
    assert len(siblings) == 25 and all(import_mof45.parent_of(s["run_id"]) in ids for s in siblings)
    failures = [f for f in frameworks if not f["label"]["accepted"]]
    assert all(f["label"]["gap_eV"] is None and f["failure"]["reason"] for f in failures)
    assert sum(f["cost"]["core_h"] for f in frameworks) == pytest.approx(
        manifest["cost_totals"]["all_frameworks"]
    )


def test_the_committed_files_hold_no_structure_and_nothing_computed_from_unnamed_folders():
    manifest_text = (BENCH / "manifest.json").read_text(encoding="utf-8")
    table_text = (BENCH / "frameworks.csv").read_text(encoding="utf-8")
    for text in (manifest_text, table_text):
        assert "_atom_site" not in text and "_cell_length" not in text and "Direct" not in text
    manifest = json.loads(manifest_text)
    assert import_mof45.to_json(manifest) == manifest_text  # written by the one serialiser
    assert import_mof45.to_csv(import_mof45.flat_table(manifest["frameworks"])) == table_text
    for framework in manifest["frameworks"]:
        geometry = framework["geometry"]
        assert set(geometry["dft_start"]) == {"path", "sha256", "licence", "started_from", "evidence"}
        for key in ("prerelaxed", "dft_final"):
            assert geometry[key] is None or set(geometry[key]) == {"path", "sha256", "licence"}
    ignored = (BENCH / ".gitignore").read_text(encoding="utf-8").split()
    assert "geometry_changes.json" in ignored and "chgnet_criteria.csv" in ignored


@pytest.mark.parametrize("page", ["docs/benchmarks.md", "benchmarks/mof45/README.md"])
def test_the_pages_quote_the_counts_of_the_manifest(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    assert import_mof45.counts_table(import_mof45.load_manifest()) in text
    assert import_mof45.DEFAULT_COMMIT[:7] in text and "CC BY 4.0" in text


# ---------------------------------------------------- the real repository
@pytest.mark.reference
def test_the_import_of_the_reference_reproduces_the_committed_files_byte_for_byte(tmp_path):
    checkout = reference_checkout()
    before = git(checkout, "status", "--short")
    head = git(checkout, "rev-parse", "HEAD")
    benchmark = import_mof45.build(import_mof45.open_source(checkout, import_mof45.DEFAULT_COMMIT))
    files = import_mof45.outputs(benchmark)
    for name in import_mof45.COMMITTED:
        assert files[name].encode("utf-8") == (BENCH / name).read_bytes(), name
    # the command line gives the same files, and --check accepts the committed ones
    assert import_mof45.main(["--source", str(checkout), "--out", str(tmp_path)]) == 0
    for name in import_mof45.COMMITTED:
        assert (tmp_path / name).read_bytes() == (BENCH / name).read_bytes(), name
    assert import_mof45.main(["--source", str(checkout), "--out", str(BENCH), "--check"]) == 0
    assert git(checkout, "status", "--short") == before == ""
    assert git(checkout, "rev-parse", "HEAD") == head


KNOWN_COMMITS = {
    "v1.0": "532093b9e65dfcc6a8e4a88ae1db31f11f21e0a9",
    "v1.1": "5c27865be4b548d89ea48546e67f584bdf86c728",
    "main on 2026-12-24": "3cadf199ce85fffec705f60606786564fbcc5432",
}


@pytest.mark.reference
@pytest.mark.parametrize("commit", KNOWN_COMMITS.values(), ids=KNOWN_COMMITS.keys())
def test_the_frameworks_are_the_same_at_the_known_commits_of_the_reference(commit):
    """The data tables did not change between the two tags and the branch; only the provenance differs."""
    checkout = reference_checkout()
    try:
        tree = import_mof45.open_source(checkout, commit)
    except BenchmarkError:
        pytest.skip(f"the checkout does not hold commit {commit}")
    benchmark = import_mof45.build(tree)
    committed = import_mof45.load_manifest()
    assert benchmark.manifest["source"]["commit"] == commit
    assert benchmark.manifest["counts"] == committed["counts"]
    assert benchmark.frameworks == committed["frameworks"]
    assert benchmark.manifest["cost_totals"] == committed["cost_totals"]


@pytest.mark.reference
def test_the_checked_out_state_of_the_reference_is_imported_and_named():
    """The script works on whatever is checked out, from the git objects and from the files, and says so."""
    checkout = reference_checkout()
    head = git(checkout, "rev-parse", "HEAD").strip()
    for worktree in (False, True):
        benchmark = import_mof45.build(import_mof45.open_source(checkout, "HEAD", worktree=worktree))
        source = benchmark.manifest["source"]
        assert source["commit"] == head and source["files_match_commit"] is True
        assert source["read_from"] == ("working tree" if worktree else "git archive")
        assert benchmark.manifest["counts"]["primary_frameworks"] == 45
    assert git(checkout, "status", "--short") == ""
