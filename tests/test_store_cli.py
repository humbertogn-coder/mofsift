"""Stored results and retries through the command line, with a stand-in for tblite."""

from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

import mofsift.cli as cli
from conftest import MOLECULE_QC
from mofsift.describe import cache, provenance, xtb
from mofsift.describe.isolate import WorkerError
from mofsift.export import validate_bundle
from mofsift.io.structures import read_structure
from mofsift.io.tables import read_table, sha256_file

runner = CliRunner()
XTB = {"xtb_gap": 2.5, "xtb_homo": -6.0, "xtb_lumo": -3.5, "xtb_unpaired_electrons": 0}


class Tblite:
    """Stands in for the tblite backend. ``errors`` maps a number of atoms to a ``WorkerError``."""

    def __init__(self, version="0.8.0", errors=None):
        self.version, self.errors, self.calls = version, dict(errors or {}), []

    def __call__(self, cif, options, timeout):
        self.calls.append(cif.stem)
        error = self.errors.get(len(read_structure(cif)))
        if error is not None:
            raise error
        return {**XTB, "provenance": {"backend": {"name": "tblite", "version": self.version}}}


@pytest.fixture
def project(tmp_path, cif_dir, monkeypatch):
    """A config over three CIFs, of which ``good`` (5 atoms) and ``two_pieces`` (10) are described.

    tblite is "installed" and replaced by a stand-in; pyzeo and chgnet are not installed.
    Returns ``(config path, set_backend)``.
    """
    real = cli.default_tools

    def tools(cfg=None):
        found = real(cfg)
        for tool in found:
            if tool.name in ("pyzeo", "chgnet", "zeo++ (network)"):
                tool.check = lambda: (False, "not installed")
            if tool.name == "tblite":
                tool.check = lambda: (True, None)
        return found

    monkeypatch.setattr(cli, "default_tools", tools)
    monkeypatch.setattr(
        provenance,
        "installed_backends",
        lambda cfg: {"relax": None, "geometry": None, "xtb": {"name": "tblite", "version": "0.8.0"}},
    )
    config = tmp_path / "run.yaml"
    data = {
        "project": "stored",
        "generate": {"source": "cifs", "cif_dir": "cifs"},
        "qc": {**MOLECULE_QC, "require_single_framework": False},
    }
    config.write_text(yaml.safe_dump(data), encoding="utf-8")

    def set_backend(backend):
        monkeypatch.setattr(xtb, "compute_tblite", backend)
        return backend

    set_backend(Tblite())
    return config, set_backend


def _prepare(config):
    assert runner.invoke(cli.app, ["generate", str(config), "-q"]).exit_code == 0
    assert runner.invoke(cli.app, ["qc", str(config)]).exit_code == 0


def _table(config):
    return read_table(config.parent / "work" / "03_describe.csv").set_index("name")


def _meta(config):
    return json.loads((config.parent / "work" / "03_describe.meta.json").read_text(encoding="utf-8"))


def _set(config, **describe):
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["describe"] = {**data.get("describe", {}), **describe}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")


TIMEOUT = WorkerError("stopped after 1 min (time limit)", category="timeout")
CRASH = WorkerError("the calculation stopped (exit code 1): Unable to add edge")


# ------------------------------------------------------------ the options
def test_retry_options_are_checked(project):
    config, _ = project
    _prepare(config)
    res = runner.invoke(cli.app, ["describe", str(config), "--retry-reason", "slow"])
    assert res.exit_code == 2
    assert "unknown failure category: slow; choose from timeout, memory_error" in res.output
    assert not (config.parent / "work" / "03_describe.csv").exists()
    res = runner.invoke(cli.app, ["describe", str(config), "--retry-reason", "timeout,slow"])
    assert res.exit_code == 2
    for options in (
        ["--retry-failed"],
        ["--retry-reason", "timeout"],
        ["--retry-reason", "timeout,memory_error", "--retry-reason", "unknown"],
        ["--retry-failed", "--retry-reason", "timeout", "--only", "xtb", "--block", "1/2"],
        ["--retry-failed", "--force"],
    ):
        res = runner.invoke(cli.app, ["describe", str(config), *options, "-q"])
        assert res.exit_code == 0, res.output
    help_text = runner.invoke(cli.app, ["describe", "--help"]).output
    assert "--retry-failed" in help_text and "--retry-reason" in help_text


def test_failures_are_reported_by_category_and_retried_by_category(project):
    config, set_backend = project
    _prepare(config)
    set_backend(Tblite(errors={5: TIMEOUT, 10: CRASH}))
    res = runner.invoke(cli.app, ["describe", str(config)])
    assert res.exit_code == 0, res.output
    assert "describe.xtb: 3 row(s): 0 ok, 1 skipped, 2 failed (computed 2, reused 0)" in res.output
    assert "failures by category: 1 timeout, 1 backend_failure" in res.output
    assert "xtb [2/3] good: failed (stopped after 1 min (time limit))" in res.output
    t = _table(config)
    assert t["describe_xtb_failure_category"].fillna("-").to_dict() == {
        "clash": "-",
        "good": "timeout",
        "two_pieces": "backend_failure",
    }
    assert t.loc["good", "describe_xtb_skip_reason"] == "stopped after 1 min (time limit)"
    meta = _meta(config)["details"]
    assert meta["substages"]["xtb"]["failure_categories"] == {"timeout": 1, "backend_failure": 1}
    assert meta["retry"] is None
    # a plain call leaves the failures; a category that did not occur changes nothing
    working = set_backend(Tblite())
    for options in ([], ["--retry-reason", "memory_error,unknown"]):
        res = runner.invoke(cli.app, ["describe", str(config), *options, "-q"])
        assert res.exit_code == 0 and working.calls == [] and "(computed 0, reused 2)" in res.output
    res = runner.invoke(cli.app, ["describe", str(config), "--retry-reason", "timeout", "-q"])
    assert res.exit_code == 0, res.output
    assert len(working.calls) == 1
    assert "describe.xtb: 3 row(s): 1 ok, 1 skipped, 1 failed (computed 1, reused 1)" in res.output
    assert "1 failure(s) computed again" in res.output
    assert "failures by category: 1 backend_failure" in res.output
    assert _meta(config)["details"]["retry"] == {"failed": False, "categories": ["timeout"]}
    res = runner.invoke(cli.app, ["describe", str(config), "--retry-failed", "-q"])
    assert len(working.calls) == 2 and "describe.xtb: 3 row(s): 2 ok, 1 skipped, 0 failed" in res.output
    assert "failures by category" not in res.output
    t = _table(config)
    assert (
        t["describe_xtb_failure_category"].isna().all()
        and (t["describe_xtb_origin"].dropna() == "current").all()
    )
    log = (config.parent / "work" / "run.log").read_text(encoding="utf-8")
    assert "describe.xtb:   failures by category: 1 timeout, 1 backend_failure" in log
    assert "describe.xtb:   1 failure(s) computed again" in log
    # the attempts are in the record of the structure
    good = next(
        i for i, name in read_table(config.parent / "work" / "02_qc.csv")["name"].items() if name == "good"
    )
    record = json.loads(cache.cache_path(config.parent / "work", "xtb", good).read_text(encoding="utf-8"))
    assert [(e["status"], e["failure_category"]) for e in record["history"]] == [("failed", "timeout")]


def test_the_limit_of_attempts_is_said(project):
    config, set_backend = project
    _set(config, retry={"max_attempts": 2})
    _prepare(config)
    failing = set_backend(Tblite(errors={5: CRASH}))
    for _ in range(4):
        res = runner.invoke(cli.app, ["describe", str(config), "--retry-failed", "-q"])
        assert res.exit_code == 0, res.output
    assert failing.calls.count(failing.calls[0]) + failing.calls.count(failing.calls[1]) == 3
    assert "1 x not retried: describe.retry.max_attempts (2) is reached" in res.output
    assert "describe.xtb: 3 row(s): 1 ok, 1 skipped, 1 failed (computed 0, reused 2)" in res.output
    forced = runner.invoke(cli.app, ["describe", str(config), "--force", "--only", "xtb", "-q"])
    assert "2 computed again because of --force" in forced.output


# --------------------------------------------- what produced the values
def test_the_metadata_and_the_manifest_name_the_tools_that_computed(project):
    config, set_backend = project
    _set(config, geometry={"enabled": False})
    set_backend(Tblite(version="9.9.9"))  # not the version "installed" on this machine (0.8.0)
    res = runner.invoke(cli.app, ["run", str(config), "-q"])
    assert res.exit_code == 0, res.output
    assert "WARNING" not in res.output  # one tool version, results of the present method: nothing to say
    meta = _meta(config)
    assert meta["tools"]["tblite"] == "9.9.9"
    assert set(meta["tools"]) == {"ase", "pymatgen", "tblite"}  # nothing for what is disabled or did not run
    xtb_report = meta["details"]["substages"]["xtb"]
    assert xtb_report["provenance"]["backends"] == {"tblite 9.9.9": 2}
    assert xtb_report["provenance"]["origin"] == {"current": 2}
    assert xtb_report["reuse"]["new"] == 2
    assert "provenance" not in meta["details"]["substages"]["geometry"]
    assert meta["details"]["substages"]["geometry"]["reuse"]["compatible"] == 0
    assert "reuse" not in meta["details"]["substages"]["composition"]
    bundle = config.parent / "export" / "stored"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tools"]["tblite"] == "9.9.9" and "pyzeo" not in manifest["tools"]
    assert validate_bundle(bundle).ok
    columns = {c["name"]: c for c in manifest["columns"]}
    assert columns["describe_xtb_origin"]["group"] == "describe.xtb"
    assert "timeout" in columns["describe_xtb_failure_category"]["description"]
    exported = read_table(bundle / "candidates.csv")
    assert (exported["describe_xtb_backend"].dropna() == "tblite 9.9.9").all()
    # assembling again, on a machine where tblite is not installed at all, reports the same tool
    real = cli.default_tools

    def none(cfg=None):
        found = real(cfg)
        for tool in found:
            if tool.name == "tblite":
                tool.check = lambda: (False, "not installed")
        return found

    before = sha256_file(config.parent / "work" / "03_describe.csv")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "default_tools", none)
        patch.setattr(
            provenance, "installed_backends", lambda cfg: dict.fromkeys(("relax", "geometry", "xtb"))
        )
        res = runner.invoke(cli.app, ["describe", str(config), "-q"])
    assert res.exit_code == 0 and "(computed 0, reused 2)" in res.output
    assert "2 x reused without comparing the backend: the backend is not installed here" in res.output
    assert _meta(config)["tools"]["tblite"] == "9.9.9"
    assert sha256_file(config.parent / "work" / "03_describe.csv") == before


def test_two_versions_in_one_table_are_warned_about_down_to_the_manifest(project):
    config, set_backend = project
    _prepare(config)
    old = set_backend(Tblite(version="0.8.0"))
    assert runner.invoke(cli.app, ["describe", str(config), "--block", "1/2", "-q"]).exit_code == 0
    new = set_backend(Tblite(version="0.9.0"))
    res = runner.invoke(cli.app, ["describe", str(config)])
    assert res.exit_code == 0, res.output
    assert len(old.calls) == 1 and len(new.calls) == 1
    warning = (
        "describe.xtb: the values come from 2 backends or backend versions (tblite 0.8.0: 1 row(s), "
        "tblite 0.9.0: 1 row(s)); the column describe_xtb_backend says which row"
    )
    assert f"WARNING: {warning}" in res.output and "See docs/reproducibility.md." in res.output
    meta = _meta(config)
    assert meta["tools"]["tblite"] == "0.8.0 / 0.9.0"
    assert meta["details"]["provenance_warnings"] == [warning]
    assert sorted(_table(config)["describe_xtb_backend"].dropna()) == ["tblite 0.8.0", "tblite 0.9.0"]
    for command in ("score", "filter", "export"):
        res = runner.invoke(cli.app, [command, str(config)])
        assert res.exit_code == 0, res.output
    assert f"WARNING: {warning}" in res.output
    manifest = json.loads((config.parent / "export" / "stored" / "manifest.json").read_text(encoding="utf-8"))
    assert warning in manifest["warnings"] and manifest["tools"]["tblite"] == "0.8.0 / 0.9.0"
    log = (config.parent / "work" / "run.log").read_text(encoding="utf-8")
    assert f"describe: warning: {warning}" in log


def test_a_work_folder_of_an_earlier_version_keeps_working(project):
    config, set_backend = project
    _prepare(config)
    work = config.parent / "work"
    table = read_table(work / "02_qc.csv")
    options = xtb.settings("GFN1-xTB", True, "high_spin", 500.0, 500)
    records = {}
    for record_id, row in table.iterrows():
        if row["name"] == "clash":
            continue
        path = cache.cache_path(work, "xtb", record_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        early = {
            "key": cache.cache_key("xtb", options, sha256_file(work / row["cif_path"])),
            "status": "ok",
            "values": {**XTB, "xtb_gap": 1.25},
            "settings": options,
            "seconds": 3.0,
        }
        path.write_text(json.dumps(early, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        records[path] = path.read_bytes()
    backend = set_backend(Tblite())
    res = runner.invoke(cli.app, ["describe", str(config)])
    assert res.exit_code == 0, res.output
    assert backend.calls == []  # tblite is "installed" and xTB is asked for: still nothing is computed
    assert "describe.xtb: 3 row(s): 2 ok, 1 skipped, 0 failed (computed 0, reused 2)" in res.output
    assert "2 archived result(s) reused with their original provenance" in res.output
    # an early record is a result of algorithm version 1 of xTB; the present one is 3
    assert "2 x archived: no provenance was recorded; algorithm version 1, now 3" in res.output
    assert (
        "xtb [2/3] good: ok (archived result: no provenance was recorded; algorithm version 1, now 3)"
        in res.output
    )
    assert "WARNING: describe.xtb: 2 row(s) come from stored results without provenance" in res.output
    t = _table(config)
    assert (t.loc[["good", "two_pieces"], "xtb_gap"] == 1.25).all()
    assert (t.loc[["good", "two_pieces"], "describe_xtb_origin"] == "no_provenance").all()
    assert t["describe_xtb_backend"].isna().all()
    assert all(path.read_bytes() == content for path, content in records.items())
    meta = _meta(config)
    assert "tblite" not in meta["tools"]  # which version made them is not known, so none is named
    assert meta["details"]["substages"]["xtb"]["provenance"]["backends"] == {"not recorded": 2}
    # the user can ask for a calculation with the present method instead
    _set(config, reuse={"no_provenance": "recompute"})
    res = runner.invoke(cli.app, ["describe", str(config), "-q"])
    assert len(backend.calls) == 2 and "2 computed again after a method change" in res.output
    assert "2 x recomputed: no provenance was recorded; algorithm version 1, now 3" in res.output
    assert "without provenance" not in res.output  # nothing is left to warn about
    assert (_table(config)["describe_xtb_origin"].dropna() == "current").all()
    assert _meta(config)["tools"]["tblite"] == "0.8.0"


def test_a_damaged_record_is_said_and_does_not_stop_the_stage(project):
    config, _ = project
    assert runner.invoke(cli.app, ["run", str(config), "-q"]).exit_code == 0
    work = config.parent / "work"
    table = read_table(work / "02_qc.csv")
    good = next(i for i, name in table["name"].items() if name == "good")
    path = cache.cache_path(work, "xtb", good)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["values"]["xtb_gap"] = "not a number"
    path.write_text(json.dumps(record), encoding="utf-8")
    res = runner.invoke(cli.app, ["describe", str(config), "--only", "composition"])
    assert res.exit_code == 0, res.output
    assert "describe.xtb: 3 row(s): 1 ok, 1 skipped, 1 failed" in res.output
    assert "failures by category: 1 unknown" in res.output
    t = _table(config)
    assert t.loc["good", "describe_xtb_skip_reason"].startswith("the stored result cannot be used: ")
    assert "xtb_gap is not a number" in t.loc["good", "describe_xtb_skip_reason"]
    res = runner.invoke(cli.app, ["describe", str(config), "-q"])  # xTB may run: it is made again
    assert "describe.xtb: 3 row(s): 2 ok, 1 skipped, 0 failed (computed 1, reused 1)" in res.output
