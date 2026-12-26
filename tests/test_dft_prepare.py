"""``mofsift dft prepare``: which rows, which geometry, what is written, and what never is.

The structures are toys built here; the pipeline tables are written by ``mofsift generate`` from
them, and the table of the select stage (another work package) is written by hand with the one
column this package reads.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

import mofsift
import mofsift.cli as cli
from conftest import write_cif
from dft_fixtures import scaled, toy_framework, two_dimers
from mofsift.config import load_config
from mofsift.describe.relax import relaxed_path
from mofsift.dft import jobscript
from mofsift.dft.prepare import METADATA_NAME, PrepareError, prepare, select_rows, source_structure
from mofsift.io.tables import read_table, sha256_file, write_table

runner = CliRunner()
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path):
    """A work folder with three generated structures: Cu (two metals), Zn, V (not in the preset)."""
    write_cif(tmp_path / "cifs" / "cu2.cif", toy_framework("Cu", repeat=(2, 1, 1)))
    write_cif(tmp_path / "cifs" / "zn.cif", toy_framework("Zn"))
    write_cif(tmp_path / "cifs" / "v.cif", toy_framework("V"))
    config = tmp_path / "run.yaml"
    config.write_text(
        yaml.safe_dump({"project": "dft", "generate": {"source": "cifs", "cif_dir": "cifs"}}), newline="\n"
    )
    done = runner.invoke(cli.app, ["generate", str(config), "-q"])
    assert done.exit_code == 0, done.output
    table = read_table(tmp_path / "work" / "01_generate.csv")
    ids = {name: record_id for record_id, name in table["name"].items()}
    return config, tmp_path / "work", ids


def _set(config: Path, **dft) -> None:
    data = yaml.safe_load(config.read_text())
    data["dft"] = dft
    config.write_text(yaml.safe_dump(data), newline="\n")


def _select(work: Path, chosen: list[str]) -> None:
    table = read_table(work / "01_generate.csv")
    table["select_selected"] = pd.array([i in chosen for i in table.index], dtype="boolean")
    write_table(table, work / "06_select.csv")


def _files(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()
    }


# ------------------------------------------------------------------------- selection
def test_default_selection_needs_the_table_of_the_select_stage(project):
    config, work, ids = project
    with pytest.raises(
        PrepareError, match=r"06_select.csv does not exist: by default .* --ids, --ids-file or --where"
    ):
        select_rows(work)
    write_table(read_table(work / "01_generate.csv"), work / "06_select.csv")
    with pytest.raises(PrepareError, match="has no column select_selected"):
        select_rows(work)
    _select(work, [ids["cu2"], ids["zn"]])
    chosen = select_rows(work)
    assert sorted(chosen.rows.index) == sorted([ids["cu2"], ids["zn"]])
    assert chosen.how == "select_selected is true in 06_select.csv"
    failed = runner.invoke(cli.app, ["dft", "prepare", str(config), "--table", str(work / "nothing.csv")])
    assert failed.exit_code == 1 and "dft prepare cannot run" in failed.output


def test_selection_by_ids_and_by_expression(project):
    _, work, ids = project
    named = select_rows(work, ids=[ids["zn"], ids["cu2"], ids["zn"]])
    assert list(named.rows.index) == [ids["zn"], ids["cu2"]] and named.table_path.name == "01_generate.csv"
    with pytest.raises(PrepareError, match="has no row with the ID nope"):
        select_rows(work, ids=["nope"])
    where = select_rows(work, where="n_atoms > 4")
    assert list(where.rows.index) == [ids["cu2"]] and where.how == "'n_atoms > 4' is true in 01_generate.csv"
    undecided = select_rows(work, where="node_rmsd < 1")  # the column is empty for structures from CIFs
    assert len(undecided.rows) == 0 and "3 row(s) of 01_generate.csv were not selected" in undecided.notes[0]
    with pytest.raises(PrepareError, match=r"--where: .*no_such_column"):
        select_rows(work, where="no_such_column > 1")
    with pytest.raises(PrepareError, match="not both"):
        select_rows(work, ids=["a"], where="n_atoms > 1")


# -------------------------------------------------------------------------- geometry
def test_geometry_follows_descriptor_structure_and_can_be_overridden(project):
    _, work, ids = project
    cu = ids["cu2"]
    table = read_table(work / "01_generate.csv")
    row = table.loc[cu]
    plain = source_structure(cu, row, work, "descriptor")
    assert (
        plain.kind == "generated"
        and plain.relative == row["cif_path"]
        and "no descriptor_structure" in plain.rule
    )
    relaxed = relaxed_path(work, cu)
    write_cif(relaxed, scaled(toy_framework("Cu", repeat=(2, 1, 1)), 1.05))
    described = row.copy()
    described["descriptor_structure"] = "relaxed"
    chosen = source_structure(cu, described, work, "descriptor")
    assert (
        chosen.kind == "relaxed"
        and chosen.path == relaxed
        and "descriptor_structure of the row is 'relaxed'" in chosen.rule
    )
    described["descriptor_structure"] = (
        "generated"  # relaxed but did not pass: the describe stage used the generated one
    )
    assert source_structure(cu, described, work, "descriptor").kind == "generated"
    assert source_structure(cu, described, work, "relaxed").kind == "relaxed"
    described["descriptor_structure"] = "relaxed"
    assert source_structure(cu, described, work, "generated").kind == "generated"
    relaxed.unlink()
    with pytest.raises(
        PrepareError, match="no relaxed structure in the work folder although descriptor_structure says"
    ):
        source_structure(cu, described, work, "descriptor")
    with pytest.raises(PrepareError, match=r"no relaxed structure in the work folder$"):
        source_structure(cu, row, work, "relaxed")


def test_a_row_without_its_structure_is_reported_and_the_others_are_prepared(project):
    config, work, ids = project
    (work / read_table(work / "01_generate.csv").loc[ids["zn"], "cif_path"]).unlink()
    report = prepare(load_config(config), work, ids=[ids["zn"], ids["cu2"]])
    assert report.skipped == [(ids["zn"], f"structure file not found: structures/{ids['zn']}.cif")]
    assert [r.record_id for r in report.runs] == [ids["cu2"]]


# ----------------------------------------------------------------------- what is written
def test_run_folder_of_the_reference_configuration(project):
    config, work, ids = project
    cu = ids["cu2"]
    report = prepare(load_config(config), work, ids=[cu])
    assert [(r.label, r.action) for r in report.runs] == [("fm", "written")] and not report.skipped
    folder = work / "dft" / "runs" / cu / "fm"
    assert sorted(_files(folder)) == [
        "POTCAR.spec", "mofsift_dft.json", "relax/INCAR", "relax/KPOINTS", "relax/POSCAR", "run.slurm",
        "static/INCAR", "static/KPOINTS",
    ]  # fmt: skip
    # cell 8 x 4 x 4 angstrom: n = round(25 / 8) = 3, round(25 / 4) = 6; no vector reaches 12: no Gamma rule
    assert (folder / "relax" / "KPOINTS").read_text() == "Automatic kpoint scheme\n0\nGamma\n3 6 6\n"
    assert (folder / "static" / "KPOINTS").read_text() == (folder / "relax" / "KPOINTS").read_text()
    relax = (folder / "relax" / "INCAR").read_text().splitlines()
    assert relax[0] == f"SYSTEM = {cu} fm (relax)" and relax[-2:] == ["MAGMOM = 2*1 6*0", "KPAR = 2"]
    static = (folder / "static" / "INCAR").read_text()
    assert (
        "ISMEAR = -5" in static and "SIGMA" not in static and "NSW = 0" in static
    )  # 108 k-points, ALGO Normal
    poscar = (folder / "relax" / "POSCAR").read_text().splitlines()
    assert poscar[5].split() == ["Cu", "O"] and poscar[6].split() == ["2", "6"]
    spec = [ln for ln in (folder / "POTCAR.spec").read_text().splitlines() if not ln.startswith("#")]
    assert spec == ["Cu Cu_pv", "O O"]

    meta = json.loads((folder / METADATA_NAME).read_text())
    table = read_table(work / "01_generate.csv")
    assert meta["record_id"] == cu and meta["run"] == "fm" and meta["role"] == "reference"
    assert meta["mofsift_version"] == mofsift.__version__ and meta["preset"] == {
        "name": "mofal_v2",
        "version": 1,
    }
    assert meta["source_structure"]["kind"] == "generated"
    assert meta["source_structure"]["path"] == table.loc[cu, "cif_path"]
    assert meta["source_structure"]["sha256"] == sha256_file(work / table.loc[cu, "cif_path"])
    assert meta["poscar"] == {
        "element_order": ["Cu", "O"],
        "element_counts": [2, 6],
        "n_atoms": 8,
        "sha256": sha256_file(folder / "relax" / "POSCAR"),
    }
    assert (
        meta["magnetic_configuration"]["magmom"] == "2*1 6*0"
        and meta["magnetic_configuration"]["kind"] == "ferro"
    )
    assert meta["magnetic_configuration"]["magnetic_sites"] == [1, 2]
    assert [s["name"] for s in meta["stages"]] == ["relax", "static"]
    assert meta["stages"][0]["kpoints"]["grid"] == [3, 6, 6]
    assert meta["stages"][1]["poscar"] == "copied by the job script from relax/CONTCAR when the stage starts"
    assert meta["stages"][0]["incar"]["origin"]["ENCUT"] == "preset mofal_v2 (src/mofal/vasp.py:29-32)"
    assert meta["settings"]["preset"] == "mofal_v2" and meta["settings"]["kpoints"]["mode"] == "preset"
    assert meta["potcar_spec"][0] == {
        "element": "Cu",
        "dataset": "Cu_pv",
        "from": "preset mofal_v2 (hpc/make_potcar.sh:7, 10-11)",
    }
    for name, entry in meta["files"].items():
        assert entry == {"sha256": sha256_file(folder / name), "bytes": (folder / name).stat().st_size}
    assert any("Build POTCAR" in step for step in meta["to_do"]) and any(
        "mofsift never submits" in s for s in meta["to_do"]
    )
    assert "EDIT_TIME" in " ".join(meta["to_do"])
    assert not re.search(r"\d{4}-\d{2}-\d{2}", (folder / METADATA_NAME).read_text())  # no date in any input


def test_no_potcar_is_ever_written(project):
    config, work, ids = project
    _set(config, magnetism={"configurations": ["ferro", "alternating", "enumerate"]})
    prepare(load_config(config), work, ids=[ids["cu2"], ids["zn"]])
    names = {p.name for p in (work / "dft").rglob("*") if p.is_file()}
    assert "POTCAR" not in names and not any(
        n.upper().startswith("POTCAR") and n != "POTCAR.spec" for n in names
    )
    assert names == {"POTCAR.spec", "mofsift_dft.json", "INCAR", "KPOINTS", "POSCAR", "run.slurm"}


def test_the_same_input_gives_the_same_bytes(project, tmp_path):
    config, work, ids = project
    cfg = load_config(config)
    prepare(cfg, work, ids=[ids["cu2"]])
    first = _files(work / "dft")
    again = prepare(cfg, work, ids=[ids["cu2"]])
    assert [r.action for r in again.runs] == ["up to date"] and _files(work / "dft") == first
    other = tmp_path / "elsewhere"
    other.mkdir()
    shutil.copytree(work, other / "work")  # another place on disk: no path enters a file
    shutil.rmtree(other / "work" / "dft")
    prepare(cfg, other / "work", ids=[ids["cu2"]])
    assert _files(other / "work" / "dft") == first


def test_dry_run_lists_sizes_and_writes_nothing(project):
    config, work, ids = project
    before = _files(work)
    shown = runner.invoke(cli.app, ["dft", "prepare", str(config), "--ids", ids["cu2"], "--dry-run"])
    assert shown.exit_code == 0 and _files(work) == before and not (work / "dft").exists()
    lines = shown.output.strip().splitlines()
    listed = {line.split(None, 1)[1]: int(line.split(None, 1)[0]) for line in lines}
    assert len(lines) == 8 and all(re.fullmatch(r"\s*\d+  \S.*", line) for line in lines)  # nothing else
    real = runner.invoke(cli.app, ["dft", "prepare", str(config), "--ids", ids["cu2"]])
    assert real.exit_code == 0
    written = {str(p): p.stat().st_size for p in (work / "dft").rglob("*") if p.is_file()}
    assert listed == written
    assert (
        runner.invoke(
            cli.app, ["dft", "prepare", str(config), "--ids", ids["cu2"], "--dry-run"]
        ).output.strip()
        == ""
    )


def test_existing_folders_are_kept_reported_and_replaced_only_with_force(project):
    config, work, ids = project
    cu, zn = ids["cu2"], ids["zn"]
    prepare(load_config(config), work, ids=[cu])
    folder = work / "dft" / "runs" / cu / "fm"
    (folder / "relax" / "OSZICAR").write_text("an output of the user\n", newline="\n")
    _set(config, incar={"all": {"ENCUT": 600}})
    report = prepare(load_config(config), work, ids=[cu, zn])  # resumed with a changed config
    assert [(r.record_id, r.action) for r in report.runs] == [(cu, "exists"), (zn, "written")]
    assert (
        "use --force" in report.runs[0].detail and "ENCUT = 520" in (folder / "relax" / "INCAR").read_text()
    )
    forced = prepare(load_config(config), work, ids=[cu, zn], force=True)
    assert [(r.record_id, r.action) for r in forced.runs] == [(cu, "overwritten"), (zn, "up to date")]
    assert "ENCUT = 600" in (folder / "relax" / "INCAR").read_text()
    assert (folder / "relax" / "OSZICAR").read_text() == "an output of the user\n"  # outputs are not touched
    (folder / METADATA_NAME).unlink()  # a preparation that was interrupted before its last file
    assert [r.action for r in prepare(load_config(config), work, ids=[cu]).runs] == ["completed"]


# -------------------------------------------------------------- magnetic configurations
def test_sibling_configurations_run_a_static_stage_on_the_reference_geometry(project):
    config, work, ids = project
    cu = ids["cu2"]
    _set(config, magnetism={"configurations": ["ferro", "alternating", "pairs", "enumerate"]})
    report = prepare(load_config(config), work, ids=[cu])
    assert [r.label for r in report.runs] == ["fm", "afm"]
    notes = " | ".join(report.notes)
    assert (
        "configuration pairs: the magnetic sites do not all form isolated pairs" in notes
    )  # 4 angstrom in three directions
    assert "configuration flip_2 has the initial moments of afm (or their inversion); prepared once" in notes
    afm = work / "dft" / "runs" / cu / "afm"
    assert sorted(_files(afm)) == [
        "POTCAR.spec",
        "mofsift_dft.json",
        "run.slurm",
        "static/INCAR",
        "static/KPOINTS",
    ]
    assert "MAGMOM = 1 -1 6*0" in (afm / "static" / "INCAR").read_text()
    assert "ISYM" not in (afm / "static" / "INCAR").read_text()
    meta = json.loads((afm / METADATA_NAME).read_text())
    assert (
        meta["role"] == "sibling"
        and meta["reference_run"] == "fm"
        and meta["geometry_from"] == "../fm/relax/CONTCAR"
    )
    assert meta["magnetic_configuration"]["flipped_magnetic_sites"] == [2]
    assert any("Run the reference run 'fm' first" in step for step in meta["to_do"])
    assert 'STATIC_GEOMETRY="../fm/relax/CONTCAR"' in (afm / "run.slurm").read_text()
    assert 'STATIC_GEOMETRY="relax/CONTCAR"' in (work / "dft" / "runs" / cu / "fm" / "run.slurm").read_text()


def test_pairs_enumeration_cap_and_explicit_moments(project, tmp_path):
    config, work, ids = project
    write_cif(tmp_path / "cifs" / "dimers.cif", two_dimers("Cu"))
    assert runner.invoke(cli.app, ["generate", str(config), "-q"]).exit_code == 0
    table = read_table(work / "01_generate.csv")
    dimers = next(i for i, name in table["name"].items() if name == "dimers")
    _set(
        config,
        magnetism={
            "configurations": ["ferro", "pairs", "enumerate", "ud_du"],
            "explicit": {"ud_du": [1, -1, -1, 1]},
            "sibling_stages": "all",
            "enumerate": {"max_configurations": 3},
        },
    )
    report = prepare(load_config(config), work, ids=[dimers, ids["zn"]])
    labels = [r.label for r in report.runs if r.record_id == dimers]
    assert labels == ["fm", "afmbs", "flip_1", "flip_2", "ud_du"]  # fm of the enumeration is the reference
    assert any(
        "the cap of 3 configuration(s) cut the list for 4 magnetic sites: 8 exist" in n for n in report.notes
    )
    runs = work / "dft" / "runs" / dimers
    assert "MAGMOM = 2 -2 2 -2 4*0" in (runs / "afmbs" / "relax" / "INCAR").read_text()
    assert "ISYM = 0" in (runs / "afmbs" / "static" / "INCAR").read_text()
    assert "MAGMOM = -1 3*1 4*0" in (runs / "flip_1" / "relax" / "INCAR").read_text()
    assert "MAGMOM = 1 2*-1 1 4*0" in (runs / "ud_du" / "static" / "INCAR").read_text()
    assert (runs / "afmbs" / "relax" / "POSCAR").read_bytes() == (
        runs / "fm" / "relax" / "POSCAR"
    ).read_bytes()
    # zinc has no magnetic site: only the reference run, and the reasons are given
    assert [r.label for r in report.runs if r.record_id == ids["zn"]] == ["fm"]
    zn_notes = [n for n in report.notes if n.startswith(ids["zn"])]
    assert len(zn_notes) == 3 and any("2 moments given" not in n and "nothing to flip" in n for n in zn_notes)
    assert "MAGMOM = 4*0" in (work / "dft" / "runs" / ids["zn"] / "fm" / "relax" / "INCAR").read_text()


def test_elements_outside_the_preset_stop_their_structure_with_a_clear_message(project):
    config, work, ids = project
    report = prepare(load_config(config), work, ids=[ids["v"], ids["zn"]])
    assert [r.record_id for r in report.runs] == [ids["zn"]]
    assert report.skipped == [
        (
            ids["v"],
            "no initial magnetic moment for V: the preset mofal_v2 has none, and "
            "dft.magnetism.initial_moments does not name it",
        )
    ]
    _set(config, magnetism={"initial_moments": {"V": 3.0}})
    report = prepare(load_config(config), work, ids=[ids["v"]])
    assert "no pseudopotential dataset is named for V" in report.skipped[0][1] and not report.runs
    _set(
        config,
        magnetism={"initial_moments": {"V": 3.0}},
        potcar={"datasets": {"V": "V_sv"}, "library": "potpaw_PBE.54"},
    )
    report = prepare(load_config(config), work, ids=[ids["v"]])
    folder = work / "dft" / "runs" / ids["v"] / "fm"
    assert [r.action for r in report.runs] == ["written"] and "MAGMOM = 3 3*0" in (
        folder / "relax" / "INCAR"
    ).read_text()
    spec = (folder / "POTCAR.spec").read_text()
    assert "V V_sv\n" in spec and "potpaw_PBE.54" in spec
    failed = runner.invoke(
        cli.app, ["dft", "prepare", str(config), "--ids", ids["v"], "--structure", "relaxed"]
    )
    assert failed.exit_code == 1 and "no relaxed structure in the work folder" in failed.output


def test_user_settings_reach_the_files(project):
    config, work, ids = project
    _set(
        config,
        stages=["static"],
        kpoints={"mode": "gamma"},
        incar={"all": {"ENCUT": 400, "NCORE": None}, "static": {"LCHARG": True}},
        job={"variables": {"time": "02:00:00", "ntasks": "16", "launcher": "srun"}},
    )
    prepare(load_config(config), work, ids=[ids["zn"]])
    folder = work / "dft" / "runs" / ids["zn"] / "fm"
    assert sorted(p.name for p in (folder / "static").iterdir()) == ["INCAR", "KPOINTS", "POSCAR"]
    assert not (folder / "relax").exists()
    incar = (folder / "static" / "INCAR").read_text()
    assert (
        "ENCUT = 400" in incar and "NCORE" not in incar and "LCHARG = .TRUE." in incar and "KPAR" not in incar
    )
    assert (folder / "static" / "KPOINTS").read_text().splitlines()[3] == "1 1 1"
    script = (folder / "run.slurm").read_text()
    assert (
        "#SBATCH --time=02:00:00" in script and "#SBATCH --ntasks=16" in script and 'LAUNCH="srun"' in script
    )
    assert 'STATIC_GEOMETRY=""' in script and "EDIT_VASP_STD" in script
    meta = json.loads((folder / METADATA_NAME).read_text())
    assert meta["stages"][0]["incar"]["left_to_vasp_default"] == {
        "NCORE": "removed by the user (dft.incar): VASP default"
    }
    assert any("EDIT_NODES" in s and "EDIT_TIME" not in s for s in meta["to_do"])
    _set(config, incar={"all": {"ENCUTT": 400}})
    report = prepare(load_config(config), work, ids=[ids["cu2"]])
    assert "ENCUTT is not an INCAR tag known to pymatgen" in report.skipped[0][1]


# --------------------------------------------------------------------------- job script
def _job_texts() -> dict[str, str]:
    texts = {"packaged template": jobscript.builtin_template()}
    for path in sorted((ROOT / "examples" / "slurm").glob("vasp_*.slurm")):
        texts[str(path.relative_to(ROOT))] = path.read_text(encoding="utf-8")
    return texts


def test_the_example_is_the_packaged_template():
    texts = _job_texts()
    assert len(texts) == 2 and len(set(texts.values())) == 1


@pytest.mark.parametrize("name", sorted(_job_texts()))
def test_job_scripts_hold_no_account_user_or_absolute_path(name):
    text = _job_texts()[name]
    for match in re.finditer(r"--account[= ](\S+)", text):
        assert match.group(1) == "YOUR_ACCOUNT", f"{name}: an account is written into the script"
    assert not re.search(r"^#SBATCH\s+(-A|--account)", text, re.M)
    assert not re.search(r"--(mail-user|uid|gid)\b|\$USER\b|\bwhoami\b|@[a-z0-9-]+\.(edu|com|org)", text)
    assert not re.search(
        r"(?<![\w.$}\"-])/(home|scratch|sw|opt|usr|projects?|work|data|apps|tmp|users?)\b", text
    )
    without_shebang = text.split("\n", 1)[1]
    assert not re.search(r"(^|[\s=\"'(:])/[A-Za-z]", without_shebang), f"{name}: an absolute path"
    assert not re.search(r"^\s*module\s+load\s+\S+/\d", text, re.M)  # no module versions of a cluster
    assert "sbatch --account=YOUR_ACCOUNT run.slurm" in text and "mofsift does not submit" in text


def test_every_site_value_of_the_template_is_a_placeholder():
    template = jobscript.builtin_template()
    found = jobscript.placeholders(template)
    assert set(found) == set(jobscript.RUN_VARIABLES) | set(jobscript.SITE_VARIABLES)
    run = dict.fromkeys(jobscript.RUN_VARIABLES, "x")
    text, left = jobscript.render(template, run, {})
    assert left == list(jobscript.SITE_VARIABLES) and "{{" not in text
    for name in jobscript.SITE_VARIABLES:
        assert f"EDIT_{name.upper()}" in text
    filled, left = jobscript.render(template, run, dict.fromkeys(jobscript.SITE_VARIABLES, "v"))
    assert left == [] and "EDIT_VASP" not in filled and "EDIT_TIME" not in filled
    with pytest.raises(jobscript.JobScriptError, match="record is set by mofsift"):
        jobscript.render(template, run, {"record": "mine"})
    with pytest.raises(jobscript.JobScriptError, match="the template has no placeholder queue"):
        jobscript.render(template, run, {"queue": "long"})


def test_the_script_never_submits_and_guards_its_placeholders():
    template = jobscript.builtin_template()
    code = "\n".join(line for line in template.splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r"\b(sbatch|qsub|srun --|ssh|scp|rsync|curl|wget)\b", code)
    assert "grep -v '^#' \"$0\" | grep -q 'EDIT''_[A-Z]'" in template
    assert "ln -sf ../POTCAR relax/POTCAR" in template and "cp POTCAR" not in template
    assert "touch RELAX_DONE" in template and "STATIC_DONE" in template and "POSCAR.start" in template


def test_a_template_of_the_user(project, tmp_path):
    config, work, ids = project
    mine = tmp_path / "my.slurm"
    mine.write_text("#!/bin/bash\n# {{record}} {{run}} on {{queue}}\nvasp > log\n", newline="\n")
    _set(config, job={"template": str(mine), "variables": {"queue": "long"}})
    prepare(load_config(config), work, ids=[ids["zn"]])
    script = (work / "dft" / "runs" / ids["zn"] / "fm" / "run.slurm").read_text()
    assert script == f"#!/bin/bash\n# {ids['zn']} fm on long\nvasp > log\n"
    _set(config, job={"template": str(tmp_path / "missing.slurm")})
    with pytest.raises(PrepareError, match=r"dft\.job\.template: cannot read"):
        prepare(load_config(config), work, ids=[ids["zn"]])


# ---------------------------------------------------------------------------------- CLI
def test_prepare_from_the_command_line(project, tmp_path):
    config, work, ids = project
    _select(work, [ids["cu2"]])
    done = runner.invoke(cli.app, ["dft", "prepare", str(config)])
    assert done.exit_code == 0, done.output
    assert "rows where select_selected is true in 06_select.csv" in done.output
    assert "geometry: descriptor" in done.output and "start structures: 1 generated" in done.output
    assert f"runs/{ids['cu2']}/fm: written" in done.output and "mofsift submits nothing" in done.output
    listed = tmp_path / "ids.txt"
    listed.write_text(f"# two rows\n{ids['zn']}\n{ids['v']}  # vanadium\n", newline="\n")
    mixed = runner.invoke(cli.app, ["dft", "prepare", str(config), "--ids-file", str(listed), "--json"])
    payload = json.loads(mixed.output)
    assert mixed.exit_code == 0 and payload["counts"] == {"written": 1}
    assert payload["skipped"][0]["id"] == ids["v"] and payload["runs"][0]["files"][0]["path"] == "POTCAR.spec"
    by_expression = runner.invoke(
        cli.app, ["dft", "prepare", str(config), "--where", "n_atoms == 4", "--dry-run"]
    )
    assert by_expression.exit_code == 0 and ids["cu2"] not in by_expression.output
    assert runner.invoke(cli.app, ["dft", "prepare", str(config), "--structure", "best"]).exit_code == 1
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "project: x\ngenerate: {source: cifs, cif_dir: cifs}\ndft: {presett: mofal_v2}\n", newline="\n"
    )
    wrong = runner.invoke(cli.app, ["dft", "prepare", str(bad)])
    assert wrong.exit_code == 2 and "dft.presett: unknown key; did you mean 'preset'?" in wrong.output


def test_the_pipeline_does_not_know_the_dft_section(project):
    """`mofsift run` neither reads the section nor writes anything of it."""
    config, work, _ = project
    import inspect

    from mofsift import runner as pipeline

    assert "dft" not in inspect.getsource(pipeline).replace("mofsift.dft", "")
    before = sha256_file(work / "01_generate.csv")
    _set(config, preset="mofal_v2", magnetism={"configurations": ["ferro", "pairs"]})
    assert runner.invoke(cli.app, ["generate", str(config), "-q"]).exit_code == 0
    assert sha256_file(work / "01_generate.csv") == before and not (work / "dft").exists()


# ------------------------------------------------- the job script, run with a stand-in program
def _find_bash() -> str | None:
    """A bash that runs scripts. On Windows ``bash`` on the PATH is often the launcher of WSL, which fails
    without a distribution; the one of Git for Windows is looked for instead."""
    if sys.platform != "win32":
        return shutil.which("bash")
    git = shutil.which("git")
    if git is None:
        return None
    inside = subprocess.run([git, "--exec-path"], capture_output=True, text=True, check=True).stdout.strip()
    found = (folder / "bin" / "bash.exe" for folder in Path(inside).parents)
    return next((str(path) for path in found if path.is_file()), None)


BASH = _find_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="needs bash (on Windows: Git for Windows)")
_FAKE_VASP = """#!/bin/bash
# Stand-in for VASP in the tests: writes the files the job script looks at. Synthetic content.
cp POSCAR CONTCAR
printf '   1 F= -.10000000E+02 E0= -.10000000E+02  d E =0.000000E+00  mag=     0.0000\\n' > OSZICAR
printf ' reached required accuracy - stopping structural energy minimisation\\n' > OUTCAR
printf ' General timing and accounting informations for this job:\\n' >> OUTCAR
echo "fake vasp ran in $(basename "$PWD")"
"""


@needs_bash
def test_the_job_script_runs_its_stages_with_a_stand_in_for_vasp(project, tmp_path):
    """No scheduler and no VASP: the script is run by bash, and a small program plays VASP."""
    config, work, ids = project
    fake = tmp_path / "fake_vasp"
    fake.write_text(_FAKE_VASP, newline="\n")
    fake.chmod(0o755)
    variables = {
        "time": "00:10:00",
        "nodes": "1",
        "ntasks": "1",
        "launcher": "env",
        "setup": "# nothing to load",
    }
    _set(
        config,
        magnetism={"configurations": ["ferro", "alternating"]},
        job={"variables": {**variables, "vasp_std": fake.as_posix(), "vasp_gam": fake.as_posix()}},
    )
    prepare(load_config(config), work, ids=[ids["cu2"]])
    fm, afm = (work / "dft" / "runs" / ids["cu2"] / label for label in ("fm", "afm"))
    assert subprocess.run([BASH, "-n", "run.slurm"], cwd=fm).returncode == 0  # valid shell syntax

    no_potcar = subprocess.run([BASH, "run.slurm"], cwd=fm, capture_output=True, text=True)
    assert no_potcar.returncode == 2 and "POTCAR is missing: build it as POTCAR.spec says" in no_potcar.stderr
    early = subprocess.run([BASH, "run.slurm"], cwd=afm, capture_output=True, text=True)
    assert early.returncode == 2  # no POTCAR there either
    for run in (fm, afm):
        (run / "POTCAR").write_text("synthetic stand-in, no pseudopotential data\n", newline="\n")
    waiting = subprocess.run([BASH, "run.slurm"], cwd=afm, capture_output=True, text=True)
    assert waiting.returncode == 1 and "no finished relaxation at ../fm/relax/CONTCAR" in waiting.stderr
    assert not (afm / "static" / "OSZICAR").exists()  # the sibling does not run on an unrelaxed geometry

    done = subprocess.run([BASH, "run.slurm"], cwd=fm, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "relaxation converged in round 1" in done.stdout
    assert (fm / "relax" / "RELAX_DONE").is_file() and (fm / "static" / "STATIC_DONE").is_file()
    assert (fm / "relax" / "POSCAR.start").read_bytes() == (fm / "relax" / "POSCAR").read_bytes()
    assert (fm / "static" / "POSCAR").read_bytes() == (fm / "relax" / "CONTCAR").read_bytes()
    assert (fm / "relax" / "POTCAR").read_bytes() == (fm / "POTCAR").read_bytes()
    if sys.platform != "win32":  # the bash of Git for Windows copies where others link
        assert (fm / "relax" / "POTCAR").is_symlink()
    assert (fm / "relax" / "OUTCAR.round1").is_file()
    again = subprocess.run([BASH, "run.slurm"], cwd=fm, capture_output=True, text=True)
    assert again.returncode == 0
    assert (
        "-- relax round" not in again.stdout and "-- static" not in again.stdout
    )  # finished stages are skipped

    sibling = subprocess.run([BASH, "run.slurm"], cwd=afm, capture_output=True, text=True)
    assert sibling.returncode == 0 and (afm / "static" / "STATIC_DONE").is_file()
    assert (afm / "static" / "POSCAR").read_bytes() == (fm / "relax" / "CONTCAR").read_bytes()

    parsed = runner.invoke(cli.app, ["dft", "parse", str(config)])
    assert parsed.exit_code == 0 and "2 run(s) of 1 record(s)" in parsed.output


@needs_bash
def test_the_job_script_refuses_to_run_with_placeholders_left(project):
    config, work, ids = project
    prepare(load_config(config), work, ids=[ids["zn"]])
    run = work / "dft" / "runs" / ids["zn"] / "fm"
    (run / "POTCAR").write_text("synthetic stand-in, no pseudopotential data\n", newline="\n")
    result = subprocess.run([BASH, "run.slurm"], cwd=run, capture_output=True, text=True)
    assert result.returncode == 2 and "run.slurm still holds EDIT_ values" in result.stderr
    assert not (run / "relax" / "OSZICAR").exists() and not (run / "relax" / "POTCAR").exists()
