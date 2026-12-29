"""The Python interface. The first tests are the usage examples of the documentation, word for word."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from ase.build import bulk
from typer.testing import CliRunner

import mofsift as ms
from conftest import write_cif
from docs_helpers import fenced_blocks
from mofsift import api, cli, runner
from mofsift.columns import COLUMN_INFO
from mofsift.export import validate_bundle

CORE_EXPECTED = ("name", "formula", "n_atoms", "density", "qc_pass", "qc_dimensionality")
EMT = "ase.calculators.emt:EMT"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty current folder whose path has a space, as many of our users' have."""
    here = tmp_path / "my project"
    here.mkdir()
    monkeypatch.chdir(here)
    return here


@pytest.fixture
def without_tools(monkeypatch):
    """A machine with the core install only."""
    real = api.available_tools
    names = ("pormake", "pyzeo", "tblite", "chgnet", "scikit-learn", "zeo++ (network)")
    monkeypatch.setattr(api, "available_tools", lambda cfg: {**real(cfg), **dict.fromkeys(names, False)})


def copper(path, a=3.75):
    """fcc copper with a cell too large for the EMT potential: a relaxation shrinks it by 12 %."""
    atoms = bulk("Cu", "fcc", a=a, cubic=True)
    path.parent.mkdir(exist_ok=True)
    return write_cif(path, atoms)


# --------------------------------------------------------------------- the usage examples
def test_the_first_example(folder):
    ms.example_cifs("cifs")
    run = ms.screen("cifs/", workdir="work", descriptors=["composition"])
    shown = run.table[["id", "formula", "qc_pass"]]
    out = run.export("results/")

    assert len(shown) == 4 and shown["qc_pass"].tolist() == [False, True, True, True]
    assert shown["id"].is_unique and shown["id"].str.startswith("msf-").all()
    assert out.n_selected == 3 and out.warnings == []
    assert validate_bundle("results").ok
    assert len(list((folder / "results" / "structures").glob("*.cif"))) == 3


def test_the_example_gives_the_results_that_ship_with_it(folder):
    run = ms.screen(ms.example_cifs(), workdir="work")
    expected = ms.example_expected().set_index("name")
    table = run.table.set_index("name")
    assert set(table.index) == set(expected.index)
    for name, row in expected.iterrows():
        assert table.loc[name, "id"] == row["id"]
        for column in CORE_EXPECTED[1:]:
            got, wanted = table.loc[name, column], row[column]
            if isinstance(wanted, float):
                assert got == pytest.approx(wanted, abs=1e-4), (name, column)
            else:
                assert got == wanted, (name, column)


def test_one_cif_file(folder):
    ms.example_cifs("cifs")
    alone = ms.screen("cifs/zn4o_bdc.cif", workdir="one")
    assert alone.table["name"].tolist() == ["zn4o_bdc"]
    every = ms.screen("cifs", workdir="all").table.set_index("name")
    assert alone.table["id"][0] == every.loc["zn4o_bdc", "id"]  # the ID comes from the file, not the folder


def test_a_config_file_is_an_entry_too(folder):
    ms.example_cifs("cifs")
    config = {
        "project": "mine",
        "generate": {"source": "cifs", "cif_dir": "cifs"},
        "filter": ["n_atoms < 55"],
    }
    for tool in ("geometry", "xtb"):
        config.setdefault("describe", {})[tool] = {"enabled": False}
    (folder / "mine.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    run = ms.screen("mine.yaml")
    assert run.config.project == "mine" and run.workdir == (folder / "work").resolve()
    assert run.selected["name"].tolist() == ["damaged_zn4o_bdc", "zn4o_bdc"]
    assert not (folder / "work" / api.CONFIG_NAME).exists()  # the file of the user is the config
    with pytest.raises(ms.ConfigError, match="is a complete config; write descriptors there"):
        ms.screen("mine.yaml", descriptors=["zeo"])


def test_one_stage_at_a_time(folder):
    run = ms.load(ms.example_cifs(), workdir="work")
    with pytest.raises(ms.RunnerError, match="nothing has run"):
        _ = run.table
    assert run.generate()["generate_status"].eq("ok").all()
    assert "qc_pass" not in run.table and "qc_pass" in run.qc()
    with pytest.raises(ms.RunnerError, match="filters have not been applied"):
        _ = run.selected
    assert "metal_electronegativity" in run.describe() or "describe_composition_status" in run.table
    assert "linker_sa" in run.score() and "filter_pass" in run.filter()
    whole = ms.screen("cifs", workdir="whole")
    pd.testing.assert_frame_equal(run.table, whole.table)
    # a later session reads what is on disk
    pd.testing.assert_frame_equal(ms.load("cifs", workdir="work").table, whole.table)


# ------------------------------------------------------------------- one pipeline, two entrances
def test_python_and_the_command_line_write_the_same_files(folder):
    ms.example_cifs("cifs")
    run = ms.screen("cifs", workdir="work")
    run.export()
    tables = {p.name: p.read_bytes() for p in run.workdir.glob("0*.csv")}
    assert len(tables) == 5
    # the config that the call wrote, run in another work folder by the command line
    again = folder / "again"
    again.mkdir()
    (again / "screen.yaml").write_bytes(run.config_path.read_bytes())
    done = CliRunner().invoke(cli.app, ["run", str(again / "screen.yaml"), "-q"])
    assert done.exit_code == 0, done.output
    assert {p.name: p.read_bytes() for p in again.glob("0*.csv")} == tables
    for name in ("candidates.csv", "candidates.json"):
        assert (again / "export/cifs" / name).read_bytes() == (
            run.workdir / "export/cifs" / name
        ).read_bytes()


def test_the_example_command_and_the_example_function_give_the_same_rows(folder):
    assert CliRunner().invoke(cli.app, ["example", "demo"]).exit_code == 0
    refused = CliRunner().invoke(cli.app, ["example", "demo"])
    assert refused.exit_code == 1 and "exists; choose another folder" in refused.output
    spaced = CliRunner().invoke(cli.app, ["example", "two words"])
    assert f'mofsift run "{Path("two words") / "example.yaml"}"' in spaced.output  # can be pasted as it is
    config = yaml.safe_load((folder / "demo/example.yaml").read_text("utf-8"))
    for tool in ("geometry", "xtb"):  # the same answer on a machine that has the tools
        config["describe"][tool]["enabled"] = False
    (folder / "demo/example.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    done = CliRunner().invoke(cli.app, ["run", "demo/example.yaml", "-q"])
    assert done.exit_code == 0, done.output
    pd.testing.assert_frame_equal(ms.load("demo/example.yaml").table, ms.screen("demo/cifs").table)


def test_the_order_of_the_stages_comes_from_the_runner(folder, monkeypatch):
    called = []
    for stage in ("generate", "qc", "describe", "score", "filter"):
        real = getattr(runner, f"run_{stage}")

        def spy(*args, _real=real, _stage=stage, **kwargs):
            called.append(_stage)
            return _real(*args, **kwargs)

        monkeypatch.setattr(runner, f"run_{stage}", spy)
    ms.screen(ms.example_cifs())
    assert called == list(runner.TABLE_STAGES)


# --------------------------------------------------------------------------- what can go wrong
def test_a_file_that_is_no_structure_costs_one_row(folder):
    ms.example_cifs("cifs with spaces")
    (folder / "cifs with spaces" / "broken file.cif").write_text("data_x\n_cell_length_a oops\n")
    run = ms.screen("cifs with spaces", workdir="work folder")
    table = run.table.set_index("name")
    assert len(table) == 5 and table["qc_pass"].sum() == 3
    assert table.loc["broken file", "generate_status"] == "failed"
    assert pd.isna(table.loc["broken file", "qc_pass"])  # not checked is not "did not pass"
    why = run.excluded.set_index("name")["reason"]
    assert why["broken file"].startswith("cannot read the CIF") and "closer than" in why["damaged_zn4o_bdc"]
    problems = run.problems.set_index("name")
    assert problems.loc["damaged_zn4o_bdc", "status"] == "rejected"
    assert "failed" in set(problems.loc[["broken file"], "status"])
    text = run.summary()
    assert "4 ok, 1 failed" in text and "left out: broken file: cannot read the CIF" in text
    assert "does not make a structure stable" in text
    assert run.export("results").n_selected == 3


def test_a_missing_tool_that_was_asked_for_stops_the_run_first(folder, without_tools):
    ms.example_cifs("cifs")
    with pytest.raises(ms.MissingToolError) as err:
        ms.screen("cifs", descriptors=["zeo", "xtb"])
    text = str(err.value)
    assert "pyzeo is not installed" in text and "mofsift[zeo]" in text  # how to install it
    assert "on_missing='skip'" in text  # and how to go on without it
    assert not (folder / "work" / "01_generate.csv").exists()
    with pytest.raises(ms.MissingToolError, match=r"chgnet is not installed .*mofsift\[relax\]"):
        ms.screen("cifs", relax="chgnet")
    with pytest.raises(ms.MissingToolError, match="pormake is not installed"):
        ms.screen({"topologies": ["pcu"], "nodes": ["N16"], "edges": ["E14"]}, workdir="built")


def test_a_missing_tool_can_be_skipped_and_the_table_says_so(folder, without_tools):
    run = ms.screen(ms.example_cifs(), descriptors=["zeo", "xtb"], relax="chgnet", on_missing="skip")
    table = run.table
    assert table[["lcd", "xtb_gap", "relax_volume_change"]].isna().all().all()
    good = table[table["qc_pass"]]
    assert good["describe_geometry_status"].eq("skipped").all()
    assert good["describe_geometry_skip_reason"].str.contains("pyzeo is not installed").all()
    assert good["descriptor_structure"].eq("generated").all()
    assert any("describe.xtb did not run" in w for w in run.warnings)
    assert len(run.selected) == 3  # the filter reads qc_pass only


def test_arguments_that_make_no_sense_are_named(folder):
    ms.example_cifs("cifs")
    with pytest.raises(ms.ConfigError, match="unknown descriptor 'zoe'; did you mean 'zeo'"):
        ms.screen("cifs", descriptors=["zoe"])
    with pytest.raises(ms.ConfigError, match="unknown relax 'chgnett'"):
        ms.screen("cifs", relax="chgnett")
    with pytest.raises(ms.ConfigError, match="needs model_path"):
        ms.screen("cifs", relax="mace")
    with pytest.raises(ms.ConfigError, match=r"nowhere does not exist"):
        ms.screen("nowhere")
    with pytest.raises(ms.ConfigError, match=r"filter: no stage writes the column 'qc_pas'"):
        ms.screen("cifs", filters="qc_pas == True")
    (folder / "empty").mkdir()
    with pytest.raises(ms.GenerateError, match=r"no \.cif files"):
        ms.screen("empty")
    with pytest.raises(ms.ConfigError, match="did you mean 'max_atoms'"):
        ms.screen("cifs", settings={"describe": {"xtb": {"max_atom": 3}}})
    (folder / "mine").mkdir()
    (folder / "mine" / api.CONFIG_NAME).write_text("project: mine\n")
    with pytest.raises(ms.ConfigError, match=r"was not written by mofsift\.screen"):
        ms.screen("cifs", workdir="mine")


def test_what_a_run_wrote_among_the_cif_files_is_not_read_as_input(folder):
    ms.example_cifs("cifs")
    first = ms.screen("cifs", workdir="cifs/work").table
    ms.load("cifs", workdir="cifs/work").export("cifs/results")
    assert (folder / "cifs/work/structures").is_dir() and (folder / "cifs/results/structures").is_dir()
    again = ms.screen("cifs", workdir="elsewhere")
    pd.testing.assert_frame_equal(again.table, first)
    notes = again.outcomes["generate"].notes
    assert any("an earlier run wrote into work were not read" in note for note in notes)
    # the work folder can be the folder of the CIF files itself, on every call
    for _ in range(2):
        pd.testing.assert_frame_equal(ms.screen("cifs", workdir="cifs").table, first)
    # and a bundle is a good source when it is the source
    assert len(ms.screen("cifs/results", workdir="from_bundle").table) == 3


# ------------------------------------------------------ a second run, and a run with another config
def test_a_second_run_reuses_and_a_changed_config_is_followed(folder):
    copper(folder / "metals" / "cu.cif")
    settings = {"describe": {"relax": {"max_steps": 300}}}
    first = ms.screen("metals", relax=EMT, settings=settings, progress=False)
    did = first.outcomes["describe"].details["substages"]["relax"]
    assert (did["computed"], did["from_cache"]) == (1, 0)
    again = ms.screen("metals", relax=EMT, settings=settings, progress=False)
    did = again.outcomes["describe"].details["substages"]["relax"]
    assert (did["computed"], did["from_cache"]) == (0, 1)
    pd.testing.assert_frame_equal(again.table, first.table)

    # read before it is run again: the tables are those of the old config, and that is said
    settings = {"describe": {"relax": {"max_steps": 300, "relax_cell": False}}}
    changed = ms.load("metals", relax=EMT, settings=settings)
    assert any("before 'describe'" in w and "was changed" in w for w in changed.warnings)
    changed.run(progress=False)
    assert changed.warnings == []
    assert changed.table["relax_cell_mode"][0] == "fixed" and changed.table["relax_volume_change"][0] == 0
    assert first.config.describe.relax.relax_cell is True


# ------------------------------------------------------------------------------- the relaxation
def test_both_geometries_are_kept_and_named(folder):
    copper(folder / "metals" / "cu.cif")
    run = ms.screen("metals", relax=EMT, progress=False)
    row = run.table.iloc[0]
    assert row["descriptor_structure"] == "relaxed" and row["relax_cell_mode"] == "variable"
    before, after = run.structure(row["id"], "initial"), run.structure(row["id"], "relaxed")
    assert before.cell.lengths()[0] == pytest.approx(3.75) and after.cell.lengths()[0] < 3.65
    assert run.structure_path(row["id"]) == run.structure_path(row["id"], "relaxed")
    bundle = run.export("results")
    kept = folder / "results" / "structures" / f"{row['id']}.cif"
    assert bundle.n_structures == 1
    assert kept.read_bytes() == run.structure_path(row["id"], "relaxed").read_bytes()
    record = run.record(row["id"], "relax")
    assert record["settings"]["fmax"] == 0.05 and record["provenance"]["optimizer"]["name"] == "FIRE"
    assert record["provenance"]["capabilities"] == {"energy": True, "forces": True, "stress": True}
    timings = run.timings
    assert timings["stage"].tolist() == ["relax"] and timings["seconds"][0] == record["seconds"]
    with pytest.raises(ms.RunnerError, match="no xtb calculation is stored"):
        run.record(row["id"], "xtb")
    with pytest.raises(KeyError):
        run.structure("msf-0")
    with pytest.raises(ValueError, match="which must be"):
        run.structure(row["id"], "final")


def test_a_deformed_structure_stays_with_a_warning_unless_it_is_excluded(folder):
    copper(folder / "metals" / "cu.cif")
    settings = {"describe": {"relax": {"max_volume_change": 5}}}
    run = ms.screen("metals", relax=EMT, settings=settings, progress=False)
    row = run.table.iloc[0]
    assert not row["relax_pass"] and row["relax_converged"]  # deformed, and numerically converged
    assert row["relax_warnings"].startswith("deformed: volume changed by -1")
    assert row["descriptor_structure"] == "generated" and len(run.selected) == 1
    assert run.problems["status"].tolist() == ["warning"]
    assert "warning: cu: describe.relax: deformed" in run.summary()

    strict = ms.screen("metals", relax=EMT, settings=settings, exclude_deformed=True, progress=False)
    assert len(strict.selected) == 0 and len(strict.table) == 1
    assert strict.excluded["not_satisfied"].tolist() == ["relax_pass == True"]
    assert strict.excluded["reason"][0].startswith("volume changed by")


def test_a_relaxation_that_stops_early_says_so(folder):
    copper(folder / "metals" / "cu.cif")
    settings = {"describe": {"relax": {"max_steps": 1}}}
    run = ms.screen("metals", relax=EMT, settings=settings, progress=False)
    assert run.table["relax_warnings"][0] == "not converged within 1 steps" and run.table["relax_pass"][0]


# ------------------------------------------------------------------------- what the results carry
def test_units_versions_and_meanings_are_at_hand(folder):
    run = ms.screen(ms.example_cifs())
    columns = run.columns.set_index("column")
    assert list(columns.index) == list(run.table.columns)
    assert columns.loc["density", "unit"] == "g/cm3" and columns.loc["lcd", "stage"] == "describe.geometry"
    assert columns["description"].notna().all()
    assert run.versions["mofsift"] == ms.__version__ and run.versions["ase"]
    assert {p.stage: p.action for p in run.plan()}["describe.xtb"] == "skip"
    manifest = json.loads((run.export("out").out_dir / "manifest.json").read_text("utf-8"))
    assert manifest["project"] == "cifs"
    assert "relax_warnings" in COLUMN_INFO


def test_importing_mofsift_loads_nothing_heavy(tmp_path):
    code = (
        "import sys, mofsift as ms\n"
        "assert 'pandas' not in sys.modules and 'ase' not in sys.modules\n"
        "assert set(ms.__all__) <= set(dir(ms))\n"
        "ms.screen(ms.example_cifs(), progress=False).summary()\n"
        "heavy = {'torch', 'chgnet', 'mace', 'tblite', 'pyzeo', 'pormake', 'jax', 'sklearn'}\n"
        "print(sorted(heavy & set(sys.modules)))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
    with pytest.raises(AttributeError, match="no attribute 'scren'"):
        _ = ms.scren


def test_every_example_file_says_what_it_is():
    folder = Path(api.__file__).parent / "data" / "example_cifs"
    readme = (folder / "README.md").read_text("utf-8")
    for path in folder.glob("*.cif"):
        text = path.read_text("utf-8")
        assert "Hypothetical structure" in text and "MIT" in text and path.name in readme
        assert b"\r" not in path.read_bytes()


# ----------------------------------------------------------------- with the real tools
@pytest.mark.external
@pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("pyzeo", "tblite")), reason="needs pyzeo and tblite"
)
def test_pores_and_xtb_of_the_examples(folder):
    run = ms.screen(ms.example_cifs(), descriptors=["zeo", "xtb"], progress=False)
    _compare(
        run, {"lcd": "lcd", "pld": "pld", "xtb_gap": "xtb_gap"}, {"lcd": 0.02, "pld": 0.02, "xtb_gap": 0.01}
    )
    assert "geometry used:     3 generated" in run.summary()


@pytest.mark.external
@pytest.mark.skipif(importlib.util.find_spec("pormake") is None, reason="needs PORMAKE")
def test_structures_from_building_blocks(folder):
    """The Zn4O node N16 has six connections and fits the six-connected net pcu; E14 is the BDC linker."""
    run = ms.screen({"topologies": ["pcu"], "nodes": ["N16"], "edges": ["E14"]}, workdir="built")
    row = run.table.iloc[0]
    assert len(run.table) == 1 and row["qc_pass"] and row["source"] == "pormake"
    assert row["formula"] == "C24H12O13Zn4" == row["expected_formula"]


@pytest.mark.external
@pytest.mark.relax
@pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("chgnet", "pyzeo", "tblite")),
    reason="needs chgnet, pyzeo and tblite",
)
def test_the_second_example_with_chgnet(folder):
    run = ms.screen(ms.example_cifs(), workdir="work_relaxed", relax="chgnet", descriptors=["zeo", "xtb"])
    assert "3 ok, 1 skipped" in run.summary() and run.export("results_relaxed/").n_selected == 3
    names = {"relax_volume_change": "relax_volume_change", "lcd": "relaxed_lcd", "xtb_gap": "relaxed_xtb_gap"}
    _compare(run, names, {"relax_volume_change": 0.3, "lcd": 0.15, "xtb_gap": 0.1})
    good = run.table[run.table["qc_pass"]]
    assert good["relax_converged"].all() and good["relax_pass"].all()
    assert good["descriptor_structure"].eq("relaxed").all()
    assert good[["relax_n_bonds_broken", "relax_n_bonds_formed"]].eq(0).all().all()


def _compare(run, columns, tolerance):
    expected = ms.example_expected().set_index("name")
    table = run.table.set_index("name")
    for name in table.index[table["qc_pass"]]:
        for column, reference in columns.items():
            wanted = pytest.approx(expected.loc[name, reference], abs=tolerance[column])
            assert table.loc[name, column] == wanted, (name, column)


# ------------------------------------------------------------------- the page docs/python.md
ROOT = Path(__file__).resolve().parents[1]
needs_docs = pytest.mark.skipif(not (ROOT / "docs").is_dir(), reason="the sdist holds no documentation")


def test_the_example_of_the_readme_runs_with_the_core_install(folder, without_tools, capsys):
    """The first thing a reader copies: four structures, three pass, and the reason of the fourth."""
    readme = (ROOT / "README.md").read_text("utf-8")
    first = next(body for language, body in fenced_blocks(readme) if language == "python")
    exec(compile(first, "README.md", "exec"), {})
    shown = capsys.readouterr().out
    for line in ("3 of 4 (qc_pass == True)", "left out: damaged_zn4o_bdc: 1 pair(s) closer than 0.7 A"):
        assert line in shown and line in readme
    assert validate_bundle("results").ok


def _python_page() -> list[str]:
    page = ROOT / "docs" / "python.md"
    return [body for language, body in fenced_blocks(page.read_text("utf-8")) if language == "python"]


@needs_docs
def test_the_code_of_the_python_page_runs_with_the_core_install(folder, without_tools, capsys):
    blocks = _python_page()
    first = next(b for b in blocks if "ms.example_cifs" in b)
    exec(compile(first, "docs/python.md", "exec"), {})
    assert "left out: damaged_zn4o_bdc: 1 pair(s) closer than 0.7 A" in capsys.readouterr().out
    assert validate_bundle("results").ok
    stages = next(b for b in blocks if "ms.load(" in b)
    names: dict = {}
    exec(compile(stages, "docs/python.md", "exec"), names)
    assert len(names["run"].selected) == 3


@needs_docs
def test_the_other_code_of_the_python_page_names_real_settings(folder, monkeypatch):
    """What needs the optional tools is prepared, which validates every argument, and not run."""
    ms.example_cifs("cifs")
    monkeypatch.setattr(ms, "screen", ms.load, raising=False)
    done = 0
    for block in _python_page():
        if "ms.example_cifs" in block or "ms.load(" in block:
            continue
        code = block.split("print(")[0]  # there is nothing to print before a run
        exec(compile(code.replace("run.columns ", "# "), "docs/python.md", "exec"), {"ms": ms})
        done += 1
    assert done == 3
