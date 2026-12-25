"""The pre-relaxation with a stand-in for CHGNet: what is relaxed, what the descriptors then read."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

import mofsift.cli as cli
from conftest import MOLECULE_QC, methane, write_cif
from mofsift import describe, generate, qc
from mofsift.config import ConfigError, QCConfig, parse_config
from mofsift.describe import relax
from mofsift.describe.isolate import WorkerError
from mofsift.export import validate_bundle
from mofsift.export.bundle import notices
from mofsift.io.structures import read_structure
from mofsift.io.tables import read_table, sha256_file
from mofsift.plan import plan_stages

TOOLS = {"pyzeo": True, "tblite": True, "chgnet": True}
NO_CHGNET = {**TOOLS, "chgnet": False}
GEO = {
    "zeo_high_accuracy": "OCC",
    "lcd": 5.0,
    "pld": 4.0,
    "lcd_free_path": 5.0,
    "accessible_surface_m2_g": 100.0,
    "accessible_surface_m2_cm3": 50.0,
    "accessible_volume_fraction": 0.5,
    "accessible_volume_cm3_g": 1.0,
}
XTB = {"xtb_gap": 2.5, "xtb_homo": -6.0, "xtb_lumo": -3.5, "xtb_unpaired_electrons": 0}


class Relaxer:
    """Stands in for CHGNet: changes the cell volume by ``volume`` and writes the structure.

    ``by_atoms`` gives another volume factor to structures with that many atoms, ``fail`` and
    ``break_up`` name numbers of atoms whose relaxation stops or tears a hydrogen off.
    """

    def __init__(self, volume=0.97, by_atoms=None, fail=(), break_up=(), converged=True, shear=0.0):
        self.volume, self.by_atoms = volume, dict(by_atoms or {})
        self.fail, self.break_up, self.converged, self.shear = set(fail), set(break_up), converged, shear
        self.calls: list[str] = []

    def __call__(self, cif, options, timeout, *, target):
        self.calls.append(cif.stem)
        start = read_structure(cif)
        if len(start) in self.fail:
            raise WorkerError("the relaxation failed: no parameters for this element")
        atoms = start.copy()
        factor = self.by_atoms.get(len(start), self.volume)
        cellpar = atoms.cell.cellpar()
        cellpar[:3] *= factor ** (1 / 3)
        cellpar[3] += self.shear
        atoms.set_cell(cellpar, scale_atoms=False)
        if len(start) in self.break_up:
            atoms.positions[1] += [2.0, 2.0, 2.0]
        write_cif(target, atoms)
        relaxed = read_structure(target)
        volume_change, angle_change = relax.cell_change(start, relaxed)
        return {
            "relax_model": "stand-in 1.0",
            "relax_converged": self.converged,
            "relax_n_steps": 12,
            "relax_fmax_initial": 3.5,
            "relax_fmax_final": 0.04,
            "relax_energy_change": -0.12,
            "relax_volume": round(float(relaxed.cell.volume), 3),
            "relax_density": round(relax.density(relaxed), 5),
            "relax_volume_change": round(volume_change, 2),
            "relax_max_angle_change": round(angle_change, 2),
        }


class Recording:
    """A descriptor backend that remembers which structure files it was given."""

    def __init__(self, values):
        self.values, self.files = values, []

    def __call__(self, cif, options, timeout):
        self.files.append(cif)
        return dict(self.values)


@pytest.fixture
def project(tmp_path, cif_dir):
    """Four structures: good (5 atoms) and big (8 atoms) pass qc; clash and two_pieces do not."""
    big = methane()
    for dx in (1.6, 3.2, 4.8):
        big.append("C")
        big.positions[-1] = [5.0 + dx, 5.0, 5.0]
    write_cif(cif_dir / "big.cif", big)

    def make(available=TOOLS, **overrides):
        describe_section = {"relax": {"enabled": True}, **overrides}
        data = {
            "project": "t",
            "generate": {"source": "cifs", "cif_dir": str(cif_dir)},
            "qc": {**MOLECULE_QC, "check_valence": False, "min_distance_heavy": 0.5},
            "describe": describe_section,
        }
        cfg = parse_config(data)
        work = tmp_path / "work"
        table = qc.run(generate.run(cfg, work).table, cfg, work)
        plans = {p.stage: p for p in plan_stages(cfg, available)}
        return cfg, work, table, plans

    return make


def _run(cfg, work, table, plans, relaxer=None, **kwargs):
    relaxer = relaxer if relaxer is not None else Relaxer()
    geo, xt = Recording(GEO), Recording(XTB)
    backends = {"relax": relaxer, "geometry": geo, "xtb": xt}
    result = describe.run(table, cfg, work, plans=plans, backends=backends, **kwargs)
    return result, relaxer, geo, xt


def _ids(table):
    return {name: record_id for record_id, name in table["name"].items()}


# ------------------------------------------------------------- off and on
def test_the_relaxation_is_off_unless_the_config_turns_it_on(project):
    cfg, work, table, plans = project(relax={})
    assert cfg.describe.relax.enabled is False
    result, relaxer, geo, _ = _run(cfg, work, table, plans)
    t = result.table.set_index("name")
    assert relaxer.calls == []
    assert (t["describe_relax_status"] == "skipped").all()
    assert (t["describe_relax_skip_reason"] == "disabled in the config").all()
    assert t[list(relax.COLUMNS)].isna().all().all() and t["relax_pass"].isna().all()
    # every structure is described as it was built, and the table says so
    assert (t["descriptor_structure"] == "generated").all()
    assert sorted(f.parent.name for f in geo.files) == ["structures", "structures"]
    assert result.reports["relax"].not_run_because == "disabled in the config"
    assert result.reports["relax"].summary == {}


def test_descriptors_are_computed_on_the_relaxed_structure(project):
    cfg, work, table, plans = project()
    result, relaxer, geo, xt = _run(cfg, work, table, plans)
    ids = _ids(table)
    t = result.table.set_index("name")
    assert list(result.table.columns[: len(table.columns)]) == list(table.columns)
    assert sorted(relaxer.calls) == sorted([ids["good"], ids["big"]])  # only what passed qc
    for name in ("good", "big"):
        relaxed = relax.relaxed_path(work, ids[name])
        assert relaxed.is_file() and relaxed.parent == work / "describe" / "relax"
        assert t.loc[name, "describe_relax_status"] == "ok" and t.loc[name, "relax_pass"]
        assert pd.isna(t.loc[name, "relax_reasons"])
        assert t.loc[name, "relax_volume_change"] == pytest.approx(-3.0, abs=0.01)
        assert t.loc[name, "relax_volume"] == pytest.approx(970.0, abs=0.01)
        assert t.loc[name, "relax_model"] == "stand-in 1.0" and t.loc[name, "relax_n_steps"] == 12
        assert t.loc[name, "relax_converged"] and t.loc[name, "relax_max_angle_change"] == 0
        assert t.loc[name, "descriptor_structure"] == "relaxed"
        assert t.loc[name, "describe_geometry_status"] == t.loc[name, "describe_xtb_status"] == "ok"
    expected = sorted(relax.relaxed_path(work, ids[n]) for n in ("good", "big"))
    assert sorted(geo.files) == sorted(xt.files) == expected
    for name in ("clash", "two_pieces"):
        assert t.loc[name, "describe_relax_skip_reason"] == "did not pass qc"
        assert t.loc[name, "descriptor_structure"] == "generated" and pd.isna(t.loc[name, "relax_pass"])
    rep = result.reports["relax"]
    assert rep.counts == {"ok": 2, "skipped": 2, "failed": 0} and (rep.computed, rep.from_cache) == (2, 0)
    assert rep.summary == {"passed": 2, "not_passed": 0, "not_converged": 0}
    # the table survives a round trip through its file
    out = work / "t.csv"
    from mofsift.io.tables import write_table

    pd.testing.assert_frame_equal(read_table(write_table(result.table, out)), result.table)


def test_results_are_stored_with_the_structure_they_go_with(project, monkeypatch):
    cfg, work, table, plans = project()
    first, _, _, _ = _run(cfg, work, table, plans)
    again, relaxer, geo, xt = _run(cfg, work, table, plans)
    assert relaxer.calls == [] and geo.files == [] and xt.files == []
    assert again.reports["relax"].from_cache == 2
    pd.testing.assert_frame_equal(again.table, first.table)
    # a relaxed structure that was removed or edited is relaxed again
    ids = _ids(table)
    relax.relaxed_path(work, ids["good"]).unlink()
    with open(relax.relaxed_path(work, ids["big"]), "a", encoding="utf-8") as fh:
        fh.write("\n# edited\n")
    _, relaxer2, _, _ = _run(cfg, work, table, plans)
    assert sorted(relaxer2.calls) == sorted([ids["good"], ids["big"]])
    # the checks on a relaxed structure are stored as well, until a limit or a qc setting changes
    asked = []
    real = relax.assess
    monkeypatch.setattr(relax, "assess", lambda *a, **k: asked.append(1) or real(*a, **k))
    _run(cfg, work, table, plans)
    assert asked == []
    # other settings of the relaxation are another calculation; other limits are not
    cfg2, _, _, plans2 = project(relax={"enabled": True, "fmax": 0.1})
    _, relaxer3, _, _ = _run(cfg2, work, table, plans2)
    assert len(relaxer3.calls) == 2
    cfg3, _, _, plans3 = project(relax={"enabled": True, "fmax": 0.1, "max_volume_change": 1.0})
    stricter, relaxer4, _, _ = _run(cfg3, work, table, plans3)
    assert relaxer4.calls == [] and len(asked) == 2  # nothing relaxed; two structures checked again
    assert not stricter.table["relax_pass"].dropna().any()


# ------------------------------------------------- structures that do not pass
def test_a_framework_that_loses_its_shape_is_marked_and_not_described(project):
    cfg, work, table, plans = project()
    result, _, geo, _ = _run(cfg, work, table, plans, relaxer=Relaxer(by_atoms={8: 0.7}))
    ids = _ids(table)
    t = result.table.set_index("name")
    assert t.loc["big", "describe_relax_status"] == "ok" and not t.loc["big", "relax_pass"]
    assert t.loc["big", "relax_reasons"] == "volume changed by -30.0 % (limit 20 %)"
    assert t.loc["big", "descriptor_structure"] == "generated"
    assert t.loc["big", "describe_geometry_skip_reason"] == "did not pass the relaxation checks"
    assert t.loc["big", "describe_xtb_status"] == "skipped" and pd.isna(t.loc["big", "lcd"])
    assert geo.files == [relax.relaxed_path(work, ids["good"])]
    assert result.reports["relax"].summary == {"passed": 1, "not_passed": 1, "not_converged": 0}
    # with only_relax_passed false such a row is described as it was built
    cfg2, _, _, plans2 = project(only_relax_passed=False)
    kept, relaxer, geo2, _ = _run(cfg2, work, table, plans2, relaxer=Relaxer(by_atoms={8: 0.7}))
    assert relaxer.calls == []
    k = kept.table.set_index("name")
    assert k.loc["big", "describe_geometry_status"] == "ok" and k.loc["big", "descriptor_structure"] == (
        "generated"
    )
    assert work / table.loc[ids["big"], "cif_path"] in geo2.files


def test_the_relaxed_structure_is_checked_again(project):
    cfg, work, table, plans = project()
    result, _, _, _ = _run(cfg, work, table, plans, relaxer=Relaxer(break_up={5}, shear=12.0))
    t = result.table.set_index("name")
    reasons = t.loc["good", "relax_reasons"].split("; ")
    assert reasons[0] == "a cell angle changed by 12.0 degrees (limit 10)"
    assert "after relaxation: 2 connected components" in reasons
    assert not t.loc["good", "relax_pass"] and not t.loc["big", "relax_pass"]
    assert t.loc["big", "relax_reasons"] == "a cell angle changed by 12.0 degrees (limit 10)"


def test_a_relaxation_that_did_not_converge_is_reported_separately(project):
    cfg, work, table, plans = project()
    result, _, _, _ = _run(cfg, work, table, plans, relaxer=Relaxer(converged=False))
    t = result.table.set_index("name")
    assert not t.loc["good", "relax_converged"] and t.loc["good", "relax_pass"]
    assert t.loc["good", "descriptor_structure"] == "relaxed"
    assert result.reports["relax"].summary == {"passed": 2, "not_passed": 0, "not_converged": 2}


def test_a_failed_relaxation_costs_one_row_and_is_not_repeated(project):
    cfg, work, table, plans = project()
    result, _, geo, _ = _run(cfg, work, table, plans, relaxer=Relaxer(fail={8}))
    ids = _ids(table)
    t = result.table.set_index("name")
    assert t.loc["big", "describe_relax_status"] == "failed"
    assert t.loc["big", "describe_relax_skip_reason"] == (
        "the relaxation failed: no parameters for this element"
    )
    assert pd.isna(t.loc["big", "relax_pass"]) and t.loc["big", "descriptor_structure"] == "generated"
    # the row is still described, on the structure as built
    assert t.loc["big", "describe_geometry_status"] == "ok"
    assert work / table.loc[ids["big"], "cif_path"] in geo.files
    assert not relax.relaxed_path(work, ids["big"]).exists()
    _, relaxer, _, _ = _run(cfg, work, table, plans)
    assert relaxer.calls == []


def test_large_structures_are_not_relaxed(project):
    cfg, work, table, plans = project(relax={"enabled": True, "max_atoms": 7})
    result, relaxer, _, _ = _run(cfg, work, table, plans)
    t = result.table.set_index("name")
    assert relaxer.calls == [_ids(table)["good"]]
    assert t.loc["big", "describe_relax_skip_reason"] == "8 atoms; describe.relax.max_atoms is 7"
    assert t.loc["big", "descriptor_structure"] == "generated"
    assert t.loc["big", "describe_geometry_status"] == "ok"


def test_the_relaxation_can_be_a_screen_only(project):
    cfg, work, table, plans = project(relax={"enabled": True, "use_for_descriptors": False})
    result, _, geo, _ = _run(cfg, work, table, plans, relaxer=Relaxer(by_atoms={8: 0.7}))
    t = result.table.set_index("name")
    assert t.loc["good", "relax_pass"] and t.loc["good", "descriptor_structure"] == "generated"
    assert [f.parent.name for f in geo.files] == ["structures"]  # good, as built; big did not pass
    assert t.loc["big", "describe_geometry_skip_reason"] == "did not pass the relaxation checks"


# ------------------------------------------------------ missing tool, blocks
def test_without_chgnet_the_run_goes_on_and_says_what_was_described(project):
    cfg, work, table, plans = project(available=NO_CHGNET, relax={"enabled": "auto"})
    result, relaxer, geo, _ = _run(cfg, work, table, plans)
    t = result.table.set_index("name")
    assert relaxer.calls == []
    assert t.loc["good", "describe_relax_skip_reason"].startswith("chgnet is not installed")
    assert (t["descriptor_structure"] == "generated").all() and len(geo.files) == 2
    assert result.reports["relax"].not_run_because.startswith("chgnet is not installed")
    # relaxed where the tool exists (a cluster), assembled where it does not (a laptop)
    _, _, _, with_tool = project(relax={"enabled": "auto"})
    _run(cfg, work, table, with_tool)
    assembled, relaxer2, _, _ = _run(cfg, work, table, plans)
    a = assembled.table.set_index("name")
    assert relaxer2.calls == [] and assembled.reports["relax"].from_cache == 2
    assert a.loc["good", "descriptor_structure"] == "relaxed" and a.loc["good", "relax_pass"]


def test_descriptors_wait_for_a_relaxation_that_is_still_to_come(project):
    cfg, work, table, plans = project()
    ids = _ids(table)
    # job 1 relaxes one block of the table (rows 1 and 3 of 4 passed qc); nothing else is asked for
    one, relaxer, geo, _ = _run(cfg, work, table, plans, only=("relax",), block=(1, 4))
    assert len(relaxer.calls) == 1 and geo.files == []
    done = relaxer.calls[0]
    other = ids["good"] if done == ids["big"] else ids["big"]
    assert one.table.loc[other, "describe_relax_skip_reason"] == "outside the block of this call"
    # descriptors asked for too early: the row that is not relaxed yet is left alone
    early, _, geo2, _ = _run(cfg, work, table, plans, only=("geometry",))
    assert geo2.files == [relax.relaxed_path(work, done)]
    assert early.table.loc[other, "describe_geometry_skip_reason"] == (
        "the relaxation of this structure has not run yet"
    )
    assert early.table.loc[other, "describe_relax_skip_reason"] == "not requested in this call"
    # the job with the other structure, then one call that assembles everything
    _, relaxer2, _, _ = _run(cfg, work, table, plans, only=("relax",), block=(3, 4))
    assert relaxer2.calls == [other]
    final, relaxer3, geo3, xt3 = _run(cfg, work, table, plans)
    assert relaxer3.calls == [] and geo3.files == [relax.relaxed_path(work, other)]
    assert len(xt3.files) == 2
    f = final.table.set_index("name")
    for name in ("good", "big"):
        assert f.loc[name, "descriptor_structure"] == "relaxed"
        assert f.loc[name, "describe_geometry_status"] == f.loc[name, "describe_xtb_status"] == "ok"


# ------------------------------------------------------------------- pieces
def test_assess_names_every_reason():
    before = methane()
    after = methane(cell=9.0)
    volume_change, angle_change = relax.cell_change(before, after)
    assert volume_change == pytest.approx(-27.1) and angle_change == 0
    limits = {"max_volume_change": 20.0, "max_angle_change_allowed": 10.0, "qc": QCConfig(**MOLECULE_QC)}
    assert relax.assess(-5.0, 2.0, methane(), **limits) == []
    assert relax.assess(volume_change, angle_change, after, **limits) == [
        "volume changed by -27.1 % (limit 20 %)"
    ]
    assert relax.assess(25.0, 0.0, methane(), **limits) == ["volume changed by +25.0 % (limit 20 %)"]
    torn = methane()
    torn.positions[1] += [2.0, 2.0, 2.0]
    reasons = relax.assess(0.0, 0.0, torn, **limits)
    assert reasons and all(r.startswith("after relaxation: ") for r in reasons)
    # a contact between atoms that are not bonded in the building blocks counts as a change
    squeezed = methane() + methane(center=(5.0, 5.0, 6.2))
    bonds = [[0, i] for i in range(1, 5)] + [[5, i] for i in range(6, 10)]
    with_bonds = relax.assess(0.0, 0.0, squeezed, bonds=bonds, **limits)
    assert any("non-bonded contact" in r for r in with_bonds)


def test_settings_and_paths(tmp_path):
    assert relax.settings("chgnet", 0.05, 1500, True) == {
        "model": "chgnet",
        "optimizer": "FIRE",
        "fmax": 0.05,
        "max_steps": 1500,
        "relax_cell": True,
    }
    assert relax.relaxed_path(tmp_path, "ms-1") == tmp_path / "describe" / "relax" / "ms-1.cif"
    assert relax.density(methane()) == pytest.approx(0.02664, abs=1e-4)


def test_config_keys_are_validated(minimal_dict):
    minimal_dict["describe"] = {"relax": {"enabled": True, "fmax": 0}}
    with pytest.raises(ConfigError, match=r"describe\.relax\.fmax"):
        parse_config(minimal_dict)
    minimal_dict["describe"] = {"relax": {"model": "mace"}}
    with pytest.raises(ConfigError, match=r"describe\.relax\.model"):
        parse_config(minimal_dict)
    minimal_dict["describe"] = {"relax": {"steps": 10}}
    with pytest.raises(ConfigError, match="unknown key"):
        parse_config(minimal_dict)


def test_notices_follow_what_the_bundle_holds():
    plain = " ".join(notices(["qc_pass", "xtb_gap"]))
    assert "computed on an unrelaxed geometry" in plain and "relax_pass" not in plain
    relaxed = " ".join(notices(["qc_pass", "xtb_gap", "relax_pass", "descriptor_structure"]))
    assert "computed on the structure named in descriptor_structure" in relaxed
    assert "not a proof of stability" in relaxed and "unrelaxed geometry" not in relaxed


# ------------------------------------------------------- the command line
runner = CliRunner()


@pytest.fixture
def cli_project(tmp_path, cif_dir, monkeypatch):
    """A config with the relaxation on, the stand-in in place of CHGNet and no other tool."""
    real = cli.default_tools

    def tools(cfg=None):
        found = real(cfg)
        for tool in found:
            if tool.name in ("pyzeo", "tblite", "zeo++ (network)"):
                tool.check = lambda: (False, "not installed")
            if tool.name == "chgnet":
                tool.check = lambda: (True, None)
        return found

    monkeypatch.setattr(cli, "default_tools", tools)
    monkeypatch.setattr(relax, "compute_chgnet", Relaxer(by_atoms={10: 0.7}))
    config = tmp_path / "run.yaml"
    data = {
        "project": "relaxed",
        "generate": {"source": "cifs", "cif_dir": "cifs"},
        "qc": {**MOLECULE_QC, "require_single_framework": False},
        "describe": {"relax": {"enabled": True}},
        "filter": ["qc_pass == True"],
    }
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return config


def test_a_run_exports_the_structure_the_descriptors_refer_to(cli_project):
    res = runner.invoke(cli.app, ["run", str(cli_project)])
    assert res.exit_code == 0, res.output
    assert "relax [1/3] clash: skipped" not in res.output  # rows that are skipped are not listed
    assert "describe.relax: 3 row(s): 2 ok, 1 skipped, 0 failed (computed 2, reused 0)" in res.output
    assert "1 passed the relaxation checks, 1 did not" in res.output
    assert "1 x did not pass qc" in res.output
    work, bundle = cli_project.parent / "work", cli_project.parent / "export" / "relaxed"
    table = read_table(work / "03_describe.csv").set_index("name")
    assert table["descriptor_structure"].to_dict() == {
        "clash": "generated",
        "good": "relaxed",
        "two_pieces": "generated",
    }
    assert table.loc["two_pieces", "relax_reasons"] == "volume changed by -30.0 % (limit 20 %)"
    result = validate_bundle(bundle)
    assert result.ok, result.problems
    exported = read_table(bundle / "candidates.csv")
    ids = {name: record_id for record_id, name in exported["name"].items()}
    assert sorted(ids) == ["good", "two_pieces"]
    # the relaxed file for the row described on it, the file as built for the other
    assert sha256_file(bundle / "structures" / f"{ids['good']}.cif") == sha256_file(
        relax.relaxed_path(work, ids["good"])
    )
    assert sha256_file(bundle / "structures" / f"{ids['two_pieces']}.cif") == sha256_file(
        work / "structures" / f"{ids['two_pieces']}.cif"
    )
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert any("relax_pass" in notice for notice in manifest["notices"])
    groups = {c["name"]: c["group"] for c in manifest["columns"]}
    assert groups["relax_pass"] == groups["descriptor_structure"] == "describe.relax"
    log = (work / "run.log").read_text(encoding="utf-8")
    assert "describe.relax: 2 ok, 1 skipped, 0 failed; computed 2, reused 0" in log
    assert "1 passed the relaxation checks, 1 did not" in log
    # nothing is relaxed twice, and the second export is the same bundle
    before = sha256_file(bundle / "candidates.csv")
    again = runner.invoke(cli.app, ["run", str(cli_project), "--quiet"])
    assert again.exit_code == 0 and "(computed 0, reused 2)" in again.output
    assert sha256_file(bundle / "candidates.csv") == before


def test_rows_without_a_structure_do_not_stop_the_export(cli_project):
    data = yaml.safe_load(cli_project.read_text(encoding="utf-8"))
    del data["filter"]
    cli_project.write_text(yaml.safe_dump(data), encoding="utf-8")
    (cli_project.parent / "cifs" / "broken.cif").write_text("data_x\n", encoding="utf-8")
    res = runner.invoke(cli.app, ["run", str(cli_project), "-q"])
    assert res.exit_code == 0, res.output
    assert "export: 4 of 4 row(s), 3 structure file(s)" in res.output
    table = read_table(cli_project.parent / "work" / "03_describe.csv").set_index("name")
    assert pd.isna(table.loc["broken", "descriptor_structure"])
    assert validate_bundle(cli_project.parent / "export" / "relaxed").ok


def test_the_relaxation_can_be_run_alone_and_in_blocks(cli_project):
    assert runner.invoke(cli.app, ["generate", str(cli_project), "-q"]).exit_code == 0
    assert runner.invoke(cli.app, ["qc", str(cli_project)]).exit_code == 0
    work = cli_project.parent / "work"
    for block in ("1/2", "2/2"):
        res = runner.invoke(cli.app, ["describe", str(cli_project), "--only", "relax", "--block", block])
        assert res.exit_code == 0, res.output
        assert "stored; when every block is done" in res.output
    assert not (work / "03_describe.csv").exists()
    assert len(list((work / "describe" / "relax").glob("*.cif"))) == 2
    res = runner.invoke(cli.app, ["describe", str(cli_project)])
    assert res.exit_code == 0 and "(computed 0, reused 2)" in res.output


def test_a_missing_chgnet_is_said_loudly(cli_project, monkeypatch):
    found = cli.default_tools

    def tools(cfg=None):
        out = found(cfg)
        for tool in out:
            if tool.name == "chgnet":
                tool.check = lambda: (False, "not installed")
        return out

    monkeypatch.setattr(cli, "default_tools", tools)
    res = runner.invoke(cli.app, ["run", str(cli_project), "-q"])
    assert res.exit_code == 0, res.output
    assert "WARNING: describe.relax did not run: chgnet is not installed" in res.output
    assert "pore geometry and xTB used the structures as" in res.output
    doctor = runner.invoke(cli.app, ["doctor", str(cli_project)])
    assert "describe.relax" in doctor.output and "mofsift[relax]" in doctor.output
    # declared mandatory: the stage stops instead
    data = yaml.safe_load(cli_project.read_text(encoding="utf-8"))
    data["describe"]["relax"]["on_missing"] = "error"
    cli_project.write_text(yaml.safe_dump(data), encoding="utf-8")
    res = runner.invoke(cli.app, ["describe", str(cli_project)])
    assert res.exit_code == 1 and "describe.relax cannot run" in res.output
