"""Stored results: what a record holds, when it is reused, archived, computed again or refused.

Stand-in backends throughout. Every call names what is "installed", so that the tests do not
depend on the tools of the machine that runs them.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from conftest import MOLECULE_QC, methane, write_cif
from mofsift import describe, generate, qc
from mofsift.config import ConfigError, parse_config
from mofsift.describe import cache, provenance, relax, reuse, xtb
from mofsift.describe.stage import NOT_PRESENT_METHOD
from mofsift.io.structures import read_structure
from mofsift.io.tables import read_table, sha256_file, write_table
from mofsift.plan import plan_stages

ALL = {"pyzeo": True, "tblite": True, "chgnet": True, "pormake": True}
NONE = {"pyzeo": False, "tblite": False, "chgnet": False, "pormake": True}
TBLITE = {"name": "tblite", "version": "0.8.0"}
PYZEO = {"name": "pyzeo", "version": "0.2.0"}
INSTALLED = {"relax": None, "geometry": PYZEO, "xtb": TBLITE}
NOT_INSTALLED = {"relax": None, "geometry": None, "xtb": None}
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
UTC = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")


class Fake:
    """A backend that returns fixed values, says what it is, and remembers its calls."""

    def __init__(self, values=XTB, *, declare=TBLITE, extra=None, error=None):
        self.values, self.declare, self.extra, self.error = values, declare, extra, error
        self.calls: list[str] = []

    def __call__(self, cif, options, timeout):
        self.calls.append(cif.stem)
        if self.error is not None:
            raise self.error
        out = dict(self.values)
        if self.declare is not None:
            out["provenance"] = {"backend": dict(self.declare)}
        if self.extra is not None:
            out["stored_extra"] = self.extra
        return out


@pytest.fixture
def project(tmp_path, cif_dir):
    """Four structures: good and big pass qc and are described; clash and two_pieces are not."""
    big = methane()
    for dx in (1.6, 3.2, 4.8):
        big.append("C")
        big.positions[-1] = [5.0 + dx, 5.0, 5.0]
    write_cif(cif_dir / "big.cif", big)

    def make(available=ALL, **overrides):
        data = {"project": "t", "generate": {"source": "cifs", "cif_dir": str(cif_dir)}}
        data["qc"] = {**MOLECULE_QC, "check_valence": False, "min_distance_heavy": 0.5}
        data["describe"] = overrides
        cfg = parse_config(data)
        work = tmp_path / "work"
        table = qc.run(generate.run(cfg, work).table, cfg, work)
        plans = {p.stage: p for p in plan_stages(cfg, available)}
        return cfg, work, table, plans

    return make


def _run(cfg, work, table, plans, xt=None, geo=None, installed=INSTALLED, **kwargs):
    # The store is tested with a stand-in method of xTB (algorithm version 1, the four columns
    # of XTB), so that these tests do not move when the real sub-stage gets a new version.
    kwargs.setdefault("modules", {"xtb": _method(1)})
    xt = xt if xt is not None else Fake()
    geo = geo if geo is not None else Fake(GEO, declare=PYZEO)
    result = describe.run(
        table, cfg, work, plans=plans, backends={"geometry": geo, "xtb": xt}, installed=installed, **kwargs
    )
    return result, xt


def _ids(table):
    return {name: record_id for record_id, name in table["name"].items()}


def _record(work, record_id, substage="xtb"):
    return json.loads(cache.cache_path(work, substage, record_id).read_text(encoding="utf-8"))


def _edit(work, record_id, change, substage="xtb", resign=False, replace=None):
    """Change the stored record of one structure.

    ``resign`` writes a checksum that agrees again; ``replace`` is a pair of texts for a change
    that cannot be made on the parsed record (a number that JSON cannot hold).
    """
    path = cache.cache_path(work, substage, record_id)
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    if resign:
        record["record_sha256"] = cache.record_checksum(record)
    text = json.dumps(record)
    path.write_text(text.replace(*replace) if replace else text, encoding="utf-8")


def _write_early_record(work, cfg, table, record_id, status="ok", values=XTB, **extra):
    """A record as mofsift wrote it before the provenance was recorded."""
    options = _xtb_options(cfg)
    structure = sha256_file(work / table.loc[record_id, "cif_path"])
    record = {
        "key": cache.cache_key("xtb", options, structure),
        "status": status,
        "values": dict(values),
        "settings": options,
        "seconds": 1.4,
        **extra,
    }
    path = cache.cache_path(work, "xtb", record_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return path


def _xtb_options(cfg):
    xt = cfg.describe.xtb
    return xtb.settings(xt.method, xt.periodic, xt.spin, xt.electronic_temperature, xt.max_iterations)


def _method(version, compatible=(), **more):
    """A stand-in for the module of a sub-stage: only what declares its method."""
    more.setdefault("COLUMNS", dict(xtb.COLUMNS))
    return SimpleNamespace(ALGORITHM_VERSION=version, COMPATIBLE_ALGORITHM_VERSIONS=compatible, **more)


# ------------------------------------------------------------- the record
def test_a_record_keeps_what_produced_it(project):
    cfg, work, table, plans = project()
    result, _ = _run(cfg, work, table, plans)
    good = _ids(table)["good"]
    record = _record(work, good)
    structure = sha256_file(work / table.loc[good, "cif_path"])
    assert record["record_version"] == 2 and record["substage"] == "xtb"
    assert record["status"] == "ok" and record["values"] == XTB
    assert record["settings"] == _xtb_options(cfg) and record["structure_sha256"] == structure
    assert record["key"] == cache.cache_key("xtb", _xtb_options(cfg), structure, algorithm_version=1)
    assert record["time_limit_seconds"] is None and record["seconds"] >= 0
    assert record["computed_because"] == "first calculation" and "history" not in record
    assert record["record_sha256"] == cache.record_checksum(record)
    info = record["provenance"]
    assert info["algorithm_version"] == 1  # of the stand-in method
    assert info["backend"] == TBLITE
    assert set(info["libraries"]) == {"ase", "numpy"} and info["libraries"]["ase"]
    import platform

    import mofsift

    assert info["mofsift_version"] == mofsift.__version__
    assert info["python"] == platform.python_version() and info["platform"] == platform.platform()
    assert {"machine", "threads", "cpus_available"} <= set(info)
    assert UTC.match(info["started_utc"]) and UTC.match(info["finished_utc"])
    assert info["started_utc"] <= info["finished_utc"]
    # the table says where each value comes from, and holds no time stamp
    t = result.table.set_index("name")
    assert t.loc["good", "describe_xtb_origin"] == "current"
    assert t.loc["good", "describe_xtb_backend"] == "tblite 0.8.0"
    assert t.loc["good", "describe_geometry_backend"] == "pyzeo 0.2.0"
    assert pd.isna(t.loc["good", "describe_xtb_failure_category"])
    for column in ("describe_xtb_origin", "describe_xtb_backend"):
        assert pd.isna(t.loc["clash", column])  # nothing was stored for a row that was skipped
    assert not any(UTC.match(str(v)) for v in result.table.to_numpy().ravel())
    pd.testing.assert_frame_equal(read_table(write_table(result.table, work / "t.csv")), result.table)


def test_the_backend_is_recorded_only_as_far_as_it_is_known(project, monkeypatch):
    cfg, work, table, plans = project()
    good = _ids(table)["good"]
    # a backend that the caller brings and that says nothing about itself: not known
    result, _ = _run(cfg, work, table, plans, xt=Fake(declare=None))
    assert _record(work, good)["provenance"]["backend"] is None
    assert pd.isna(result.table.loc[good, "describe_xtb_backend"])
    assert result.table.loc[good, "describe_xtb_origin"] == "current"
    # the backend of mofsift itself: the tool that is installed where the calculation runs
    own = Fake(declare=None)
    monkeypatch.setattr(xtb, "compute_tblite", own)
    result = describe.run(
        table,
        cfg,
        work,
        plans=plans,
        backends={"geometry": Fake(GEO, declare=PYZEO)},
        installed={**INSTALLED, "xtb": {"name": "tblite", "version": "0.7.5"}},
        force=True,
        only=("xtb",),
    )
    assert len(own.calls) == 2
    assert _record(work, good)["provenance"]["backend"] == {"name": "tblite", "version": "0.7.5"}
    assert result.table.loc[good, "describe_xtb_backend"] == "tblite 0.7.5"


def test_the_key_holds_settings_structure_and_algorithm_version():
    options = {
        "electronic_temperature": 500.0,
        "max_iterations": 500,
        "method": "GFN1-xTB",
        "periodic": True,
        "spin": "high_spin",
    }
    structure = "ea0702df3509262f9bdeb8924d04e1935812c489c1d31809a27c00743564996c"
    # the key that mofsift 0.1.0.dev0 wrote for these settings and this file, read from a work folder
    early = "7e58a73e4098282342ed0898568553b5a32414ddb49b0cb8cd1da976f7e26776"
    assert cache.cache_key("xtb", options, structure) == early
    v1 = cache.cache_key("xtb", options, structure, algorithm_version=1)
    v2 = cache.cache_key("xtb", options, structure, algorithm_version=2)
    assert len({early, v1, v2}) == 3
    assert cache.key_matches({"key": early}, "xtb", options, structure)
    assert not cache.key_matches({"key": early}, "xtb", {**options, "method": "GFN2-xTB"}, structure)
    assert not cache.key_matches({"key": early}, "xtb", options, structure.replace("e", "f"))
    record = {"record_version": 2, "key": v2, "provenance": {"algorithm_version": 2}}
    assert cache.key_matches(record, "xtb", options, structure)
    assert not cache.key_matches(record, "geometry", options, structure)
    # a version edited by hand no longer goes with the key
    assert not cache.key_matches(
        {**record, "provenance": {"algorithm_version": 1}}, "xtb", options, structure
    )


# ------------------------------------------------------------ invalidation
def test_a_changed_structure_is_computed_again(project):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)
    good = _ids(table)["good"]
    with open(work / table.loc[good, "cif_path"], "a", encoding="utf-8") as fh:
        fh.write("\n# edited\n")
    result, xt = _run(cfg, work, table, plans)
    assert xt.calls == [good]
    assert result.reports["xtb"].reuse == {
        "new": 1,
        "recomputed": 0,
        "retried": 0,
        "forced": 0,
        "compatible": 1,
        "archived": 0,
    }
    record = _record(work, good)
    assert record["computed_because"] == "the settings or the structure file changed"
    assert record["structure_sha256"] == sha256_file(work / table.loc[good, "cif_path"])
    (before,) = record["history"]
    assert before["status"] == "ok" and before["key"] != record["key"]
    assert before["replaced_because"] == "the settings or the structure file changed"


def test_a_changed_setting_is_computed_again_and_a_changed_limit_is_not(project):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)
    cfg2, _, _, plans2 = project(xtb={"method": "GFN2-xTB"})
    result, xt = _run(cfg2, work, table, plans2)
    assert len(xt.calls) == 2 and result.reports["geometry"].computed == 0
    assert _record(work, _ids(table)["good"])["settings"]["method"] == "GFN2-xTB"
    # the time limit and the size limit decide whether a calculation is made, not what it gives
    cfg3, _, _, plans3 = project(xtb={"method": "GFN2-xTB", "timeout_minutes": 5, "max_atoms": 100})
    result, xt = _run(cfg3, work, table, plans3)
    assert xt.calls == [] and result.reports["xtb"].from_cache == 2


def test_another_backend_version_is_kept_as_archived_or_computed_again(project):
    cfg, work, table, plans = project()
    first, _ = _run(cfg, work, table, plans)
    newer = {**INSTALLED, "xtb": {"name": "tblite", "version": "0.9.0"}}
    # the default: reuse, say so, and leave the row with the version that made it
    kept, xt = _run(cfg, work, table, plans, installed=newer)
    rep = kept.reports["xtb"]
    assert xt.calls == [] and rep.reuse["archived"] == 2 and rep.reuse["compatible"] == 0
    assert rep.reuse_details == {"archived: made by tblite 0.8.0, installed is tblite 0.9.0": 2}
    assert (kept.table["describe_xtb_backend"].dropna() == "tblite 0.8.0").all()
    pd.testing.assert_frame_equal(kept.table, first.table)  # the table does not depend on the machine
    # the strict setting: a calculation with the installed version
    strict, _, _, plans_strict = project(reuse={"backend_changed": "recompute"})
    again, xt = _run(strict, work, table, plans_strict, installed=newer, xt=Fake(declare=newer["xtb"]))
    rep = again.reports["xtb"]
    assert len(xt.calls) == 2 and rep.reuse["recomputed"] == 2 and rep.computed == 2
    assert rep.reuse_details == {"recomputed: made by tblite 0.8.0, installed is tblite 0.9.0": 2}
    assert (again.table["describe_xtb_backend"].dropna() == "tblite 0.9.0").all()
    record = _record(work, _ids(table)["good"])
    assert record["computed_because"] == (
        NOT_PRESENT_METHOD + "made by tblite 0.8.0, installed is tblite 0.9.0"
    )
    assert record["history"][0]["backend"] == TBLITE
    # the same holds for another backend: pyzeo results where the config now names the binary
    other, xt = _run(cfg, work, table, plans, installed={**INSTALLED, "geometry": {"name": "zeopp"}})
    assert other.reports["geometry"].reuse_details == {"archived: made by pyzeo 0.2.0, installed is zeopp": 2}


class Relaxer:
    """Stands in for CHGNet: shrinks the cell by 3 % and names the model it used."""

    def __init__(self, checksum="aaa", volume=0.97):
        self.checksum, self.volume, self.calls = checksum, volume, []

    def __call__(self, cif, options, timeout, *, target):
        self.calls.append(cif.stem)
        start = read_structure(cif)
        atoms = start.copy()
        cellpar = atoms.cell.cellpar()
        cellpar[:3] *= self.volume ** (1 / 3)
        atoms.set_cell(cellpar, scale_atoms=False)
        write_cif(target, atoms)
        volume_change, angle_change = relax.cell_change(start, read_structure(target))
        model = {"name": "CHGNet", "version": "0.3.0", "checksum": self.checksum}
        return {
            "relax_model": "CHGNet 0.3.0",
            "relax_converged": True,
            "relax_n_steps": 12,
            "relax_fmax_initial": 3.5,
            "relax_fmax_final": 0.04,
            "relax_energy_change": -0.12,
            "relax_volume": round(float(atoms.cell.volume), 3),
            "relax_density": round(relax.density(atoms), 5),
            "relax_volume_change": round(volume_change, 2),
            "relax_max_angle_change": round(angle_change, 2),
            "provenance": {"backend": {"name": "chgnet", "version": "0.4.2"}, "model": model},
        }


def test_the_module_of_a_substage_adds_what_it_knows_about_its_own_backend(project, monkeypatch):
    cfg, work, table, plans = project(relax={"enabled": True})
    silent = Relaxer()
    plain = silent.__call__

    def own(cif, options, timeout, *, target):  # as relax.compute_chgnet: the columns and nothing else
        values = plain(cif, options, timeout, target=target)
        del values["provenance"]
        return values

    monkeypatch.setattr(relax, "compute_chgnet", own)
    monkeypatch.setattr(relax, "installed_models", lambda: _chgnet("abc")["relax"]["models"])
    backends = {"geometry": Fake(GEO, declare=PYZEO), "xtb": Fake()}
    describe.run(table, cfg, work, plans=plans, backends=backends, installed=_chgnet("abc"))
    info = _record(work, _ids(table)["good"], "relax")["provenance"]
    assert info["backend"] == {"name": "chgnet", "version": "0.4.2"}  # the installed tool
    assert (
        info["model"] == {"name": "CHGNet", "version": "0.3.0", "checksum": "abc"} and info["device"] == "cpu"
    )
    known = relax.record_provenance({"relax_model": "stand-in 1.0"})
    assert known["model"] is None and known["device"] == "cpu" and known["precision"] == "float32"
    assert known["optimizer"]["name"] == "FIRE" and known["capabilities"]["stress"] is True


def _chgnet(checksum, version="0.3.0"):
    models = [{"name": "CHGNet", "version": version, "checksum": checksum}]
    return {**INSTALLED, "relax": {"name": "chgnet", "version": "0.4.2", "models": models}}


def _relax_run(cfg, work, table, plans, relaxer, installed):
    backends = {"relax": relaxer, "geometry": Fake(GEO, declare=PYZEO), "xtb": Fake()}
    return describe.run(table, cfg, work, plans=plans, backends=backends, installed=installed)


def test_a_replaced_model_is_computed_again(project):
    cfg, work, table, plans = project(relax={"enabled": True})
    first = Relaxer("aaa")
    result = _relax_run(cfg, work, table, plans, first, _chgnet("aaa"))
    good = _ids(table)["good"]
    assert len(first.calls) == 2 and result.table.loc[good, "describe_relax_backend"] == "chgnet 0.4.2"
    model = _record(work, good, "relax")["provenance"]["model"]
    assert model == {"name": "CHGNet", "version": "0.3.0", "checksum": "aaa"}
    assert result.reports["relax"].provenance["models"] == {"CHGNet 0.3.0 (sha256 aaa)": 2}
    # the same model: nothing to do
    same = Relaxer("aaa")
    assert _relax_run(cfg, work, table, plans, same, _chgnet("aaa")).reports["relax"].reuse["compatible"] == 2
    assert same.calls == []
    # other weights under the same name, or another version of the model: another method
    for installed in (_chgnet("bbb"), _chgnet("bbb", version="0.4.0")):
        kept, _, _, plans_kept = project(relax={"enabled": True}, reuse={"model_changed": "keep"})
        archived = _relax_run(kept, work, table, plans_kept, Relaxer("bbb"), installed)
        assert archived.reports["relax"].reuse["archived"] == 2
        assert "is not the installed one" in next(iter(archived.reports["relax"].reuse_details))
    replaced = Relaxer("bbb")
    again = _relax_run(cfg, work, table, plans, replaced, _chgnet("bbb"))
    assert len(replaced.calls) == 2 and again.reports["relax"].reuse["recomputed"] == 2
    record = _record(work, good, "relax")
    assert record["provenance"]["model"]["checksum"] == "bbb"
    assert record["computed_because"].startswith(NOT_PRESENT_METHOD + "the model CHGNet 0.3.0 (sha256 aaa)")
    # what cannot be compared is not called a change: no list of models, or no checksum on one side
    unknown = {**INSTALLED, "relax": {"name": "chgnet", "version": "0.4.2", "models": None}}
    quiet = Relaxer("ccc")
    assert _relax_run(cfg, work, table, plans, quiet, unknown).reports["relax"].reuse["compatible"] == 2
    assert quiet.calls == []


def test_a_changed_algorithm_is_computed_again_when_asked_and_where_that_is_possible(project):
    cfg, work, table, plans = project(reuse={"algorithm_changed": "recompute"})
    _run(cfg, work, table, plans)
    good = _ids(table)["good"]
    old_key = _record(work, good)["key"]
    modules = {"xtb": _method(2, compatible=(1,))}
    # not asked for in this call, or no tool: the old result is shown, as what it is
    for run_kwargs in ({"only": ("geometry",)}, {"block": (2, 2)}):
        archived, xt = _run(cfg, work, table, plans, modules=modules, **run_kwargs)
        assert good not in xt.calls
        assert archived.table.loc[good, "describe_xtb_origin"] == "archived"
        assert archived.table.loc[good, "xtb_gap"] == 2.5
        assert archived.table.loc[good, "describe_xtb_status"] == "ok"
    _, _, _, no_tools = project(available=NONE)
    archived, xt = _run(cfg, work, table, no_tools, modules=modules, installed=NOT_INSTALLED)
    rep = archived.reports["xtb"]
    assert xt.calls == [] and rep.reuse["archived"] == 2
    assert rep.reuse_details == {
        "archived: algorithm version 1, now 2": 2,
        "reused without comparing the backend: the backend is not installed here": 2,
    }
    assert rep.provenance["origin"] == {"archived": 2} and rep.provenance["algorithm_versions"] == {"1": 2}
    (warning,) = rep.warnings
    assert "2 row(s) hold archived results of an older algorithm version" in warning
    assert "describe_xtb_origin" in warning
    # asked for, with the tool: computed with the present method
    new, xt = _run(cfg, work, table, plans, modules=modules, xt=Fake({**XTB, "xtb_gap": 0.3}))
    rep = new.reports["xtb"]
    assert len(xt.calls) == 2 and rep.reuse["recomputed"] == 2 and rep.warnings == []
    assert rep.reuse_details == {"recomputed: algorithm version 1, now 2": 2}
    assert new.table.loc[good, "xtb_gap"] == 0.3 and new.table.loc[good, "describe_xtb_origin"] == "current"
    record = _record(work, good)
    assert record["provenance"]["algorithm_version"] == 2 and record["key"] != old_key
    assert record["computed_because"] == NOT_PRESENT_METHOD + "algorithm version 1, now 2"
    (before,) = record["history"]
    assert (before["algorithm_version"], before["key"], before["status"]) == (1, old_key, "ok")
    # and that result is now the compatible one
    again, xt = _run(cfg, work, table, plans, modules=modules)
    assert xt.calls == [] and again.reports["xtb"].reuse["compatible"] == 2


def test_the_policy_can_keep_or_refuse_results_of_an_older_algorithm(project):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)
    good = _ids(table)["good"]
    modules = {"xtb": _method(2, compatible=(1,))}
    # the default: a result the sub-stage still reads is kept, and no calculation is repeated unasked
    assert cfg.describe.reuse.algorithm_changed == "keep"
    kept, xt = _run(cfg, work, table, plans, modules=modules)
    assert xt.calls == [] and kept.table.loc[good, "describe_xtb_origin"] == "archived"
    assert kept.table.loc[good, "xtb_gap"] == 2.5 and kept.reports["xtb"].reuse["archived"] == 2
    keep, _, _, plans_keep = project(reuse={"algorithm_changed": "keep"})
    kept, xt = _run(keep, work, table, plans_keep, modules=modules)
    assert xt.calls == [] and kept.table.loc[good, "describe_xtb_origin"] == "archived"
    reject, _, _, no_tools = project(available=NONE, reuse={"algorithm_changed": "reject"})
    refused, xt = _run(reject, work, table, no_tools, modules=modules)
    assert xt.calls == [] and refused.table.loc[good, "describe_xtb_status"] == "skipped"
    assert pd.isna(refused.table.loc[good, "xtb_gap"])
    assert refused.table.loc[good, "describe_xtb_skip_reason"] == (
        "the stored result is not used: algorithm version 1, now 2 (describe.reuse.algorithm_changed: "
        "reject); not computed again: tblite is not installed (pip install 'mofsift[xtb]')"
    )
    assert refused.reports["xtb"].reuse["archived"] == 0
    # a version the sub-stage no longer reads is never shown, whatever the policy
    unread, xt = _run(keep, work, table, no_tools, modules={"xtb": _method(3, compatible=(2,))})
    assert xt.calls == [] and unread.table.loc[good, "describe_xtb_status"] == "skipped"
    assert unread.table.loc[good, "describe_xtb_skip_reason"].startswith(
        "the stored result was made by algorithm version 1 of describe.xtb, which version 3 cannot read"
    )
    computed, xt = _run(keep, work, table, plans_keep, modules={"xtb": _method(3, compatible=(2,))})
    assert len(xt.calls) == 2 and computed.reports["xtb"].reuse["recomputed"] == 2


def test_the_policy_keys_are_validated(minimal_dict):
    minimal_dict["describe"] = {"reuse": {"algorithm_changed": "sometimes"}}
    with pytest.raises(ConfigError, match=r"describe\.reuse\.algorithm_changed"):
        parse_config(minimal_dict)
    minimal_dict["describe"] = {"reuse": {"backend_missing": "recompute"}}  # nothing to compute with
    with pytest.raises(ConfigError, match=r"describe\.reuse\.backend_missing"):
        parse_config(minimal_dict)
    minimal_dict["describe"] = {"retry": {"max_attempts": 0}}
    with pytest.raises(ConfigError, match=r"describe\.retry\.max_attempts"):
        parse_config(minimal_dict)
    defaults = parse_config({**minimal_dict, "describe": {}}).describe
    assert defaults.reuse.model_dump() == {
        "algorithm_changed": "keep",
        "backend_changed": "keep",
        "model_changed": "recompute",
        "no_provenance": "keep",
        "backend_missing": "keep",
    }
    assert defaults.retry.max_attempts == 3


# ------------------------------------------------- records of earlier versions
def test_a_record_without_provenance_is_found_used_and_marked(project):
    cfg, work, table, plans = project()
    ids = _ids(table)
    paths = [_write_early_record(work, cfg, table, ids[name]) for name in ("good", "big")]
    before = [p.read_bytes() for p in paths]
    result, xt = _run(cfg, work, table, plans)  # the tool is there and xTB is asked for
    rep = result.reports["xtb"]
    assert xt.calls == [] and (rep.computed, rep.from_cache) == (0, 2)
    assert rep.reuse["archived"] == 2 and rep.reuse_details == {"archived: no provenance was recorded": 2}
    t = result.table.set_index("name")
    for name in ("good", "big"):
        assert t.loc[name, "describe_xtb_status"] == "ok" and t.loc[name, "xtb_gap"] == 2.5
        assert t.loc[name, "describe_xtb_origin"] == "no_provenance"
        assert pd.isna(t.loc[name, "describe_xtb_backend"])  # not recorded, so not invented
    assert rep.provenance == {
        "records": 2,
        "origin": {"no_provenance": 2},
        "backends": {"not recorded": 2},
        "algorithm_versions": {"not recorded": 2},
        "mofsift_versions": {"not recorded": 2},
    }
    (warning,) = rep.warnings
    assert "2 row(s) come from stored results without provenance" in warning
    assert [p.read_bytes() for p in paths] == before  # reading a record never rewrites it
    assert provenance.reported_tools({"xtb": rep.provenance}) == {}


def test_the_policy_for_records_without_provenance(project):
    cfg, work, table, _ = project()
    ids = _ids(table)
    for name in ("good", "big"):
        _write_early_record(work, cfg, table, ids[name])
    reject, _, _, no_tools = project(available=NONE, reuse={"no_provenance": "reject"})
    refused, xt = _run(reject, work, table, no_tools)
    assert xt.calls == [] and (refused.table["describe_xtb_status"] == "skipped").all()
    assert (
        "describe.reuse.no_provenance: reject" in refused.table.loc[ids["good"], "describe_xtb_skip_reason"]
    )
    again, _, _, plans_again = project(reuse={"no_provenance": "recompute"})
    computed, xt = _run(again, work, table, plans_again)
    assert len(xt.calls) == 2 and computed.reports["xtb"].reuse["recomputed"] == 2
    record = _record(work, ids["good"])
    assert record["computed_because"] == NOT_PRESENT_METHOD + "no provenance was recorded"
    assert record["history"][0]["algorithm_version"] is None and record["history"][0]["seconds"] == 1.4
    assert computed.table.loc[ids["good"], "describe_xtb_origin"] == "current"


def test_an_early_record_of_an_older_algorithm_follows_the_stricter_setting(project):
    cfg, work, table, plans = project(reuse={"algorithm_changed": "recompute"})
    assert cfg.describe.reuse.no_provenance == "keep"
    ids = _ids(table)
    for name in ("good", "big"):
        _write_early_record(work, cfg, table, ids[name])
    # early records are results of algorithm version 1: where the config asks for a new
    # calculation after a change of algorithm, that setting wins over no_provenance: keep
    result, xt = _run(cfg, work, table, plans, modules={"xtb": _method(2, compatible=(1,))})
    assert len(xt.calls) == 2
    assert result.reports["xtb"].reuse_details == {
        "recomputed: no provenance was recorded; algorithm version 1, now 2": 2
    }


# --------------------------------------------------------- damaged records
DAMAGE = {
    "a column is missing": (lambda r: r["values"].pop("xtb_lumo"), "no value for xtb_lumo"),
    "text in a number": (lambda r: r["values"].update(xtb_gap="2.5 eV"), "xtb_gap is not a number"),
    "true in a number": (lambda r: r["values"].update(xtb_gap=True), "xtb_gap is not a number"),
    "a fraction in a count": (
        lambda r: r["values"].update(xtb_unpaired_electrons=0.5),
        "xtb_unpaired_electrons is not a whole number",
    ),
    # 1e999 is a number for JSON and infinite for Python
    "an infinite number": (lambda r: r["values"].update(xtb_gap=777.5), "xtb_gap is not a finite number"),
    "no settings": (lambda r: r.pop("settings"), "the settings are missing"),
    "no checksum of the structure": (lambda r: r.pop("structure_sha256"), "checksum of the structure"),
    "another sub-stage": (lambda r: r.update(substage="geometry"), "belongs to the sub-stage 'geometry'"),
    "seconds as text": (lambda r: r.update(seconds="fast"), "seconds is not a number"),
    "an unknown category": (lambda r: r.update(failure_category="slow"), "unknown failure category"),
    "a history that is no list": (lambda r: r.update(history="none"), "the history is not a list"),
}


@pytest.mark.parametrize("damage", sorted(DAMAGE))
def test_a_damaged_record_is_not_ok(project, damage):
    change, problem = DAMAGE[damage]
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)
    ids = _ids(table)
    replace = ("777.5", "1e999") if damage == "an infinite number" else None
    _edit(work, ids["good"], change, resign=True, replace=replace)  # as if mofsift had written it so
    _, _, _, no_tools = project(available=NONE)
    result, xt = _run(cfg, work, table, no_tools, installed=NOT_INSTALLED)
    t = result.table.set_index("name")
    assert xt.calls == []
    assert t.loc["good", "describe_xtb_status"] == "failed"
    assert t.loc["good", "describe_xtb_skip_reason"].startswith("the stored result cannot be used: ")
    assert problem in t.loc["good", "describe_xtb_skip_reason"]
    assert t.loc["good", "describe_xtb_failure_category"] == "unknown"
    assert t.loc[["good"], list(XTB)].isna().all().all() and pd.isna(t.loc["good", "describe_xtb_origin"])
    assert t.loc["big", "describe_xtb_status"] == "ok"  # one bad file costs one row
    assert result.reports["xtb"].categories == {"unknown": 1}
    assert result.reports["xtb"].provenance["records"] == 1
    # where the calculation can be made, it is made again and the record says why
    repaired, xt = _run(cfg, work, table, plans)
    assert xt.calls == [ids["good"]] and (repaired.table["describe_xtb_status"] != "failed").all()
    assert _record(work, ids["good"])["computed_because"].startswith("the stored result was not valid (")


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("{broken", "the file is not valid JSON"),
        ("[1, 2]", "the file does not hold a record"),
        ('{"key": "k", "status": "ok", "values": {"xtb_gap": NaN}}', "the file is not valid JSON"),
        ('{"key": "k", "status": "done", "values": {}}', "the record has the status 'done'"),
        ('{"key": "k", "status": "ok"}', "the record has no values"),
        ('{"status": "ok", "values": {}}', "the record has no key"),
    ],
)
def test_a_file_that_is_no_record_is_not_ok(project, text, problem):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)
    ids = _ids(table)
    cache.cache_path(work, "xtb", ids["good"]).write_text(text, encoding="utf-8")
    _, _, _, no_tools = project(available=NONE)
    result, _ = _run(cfg, work, table, no_tools, installed=NOT_INSTALLED)
    assert result.table.loc[ids["good"], "describe_xtb_status"] == "failed"
    assert problem in result.table.loc[ids["good"], "describe_xtb_skip_reason"]
    repaired, xt = _run(cfg, work, table, plans)
    assert xt.calls == [ids["good"]] and repaired.table.loc[ids["good"], "describe_xtb_status"] == "ok"


def test_a_value_changed_after_writing_is_noticed(project):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)
    ids = _ids(table)
    _edit(work, ids["good"], lambda r: r["values"].update(xtb_gap=99.0))  # a valid number, the wrong one
    _edit(work, ids["big"], lambda r: r["provenance"]["backend"].update(version="9.9.9"))
    _, _, _, no_tools = project(available=NONE)
    result, _ = _run(cfg, work, table, no_tools, installed=NOT_INSTALLED)
    for name in ("good", "big"):
        assert result.table.loc[ids[name], "describe_xtb_status"] == "failed"
        assert (
            "the record was changed after it was written"
            in (result.table.loc[ids[name], "describe_xtb_skip_reason"])
        )
    assert result.table["xtb_gap"].isna().all()


def test_a_record_of_a_later_format_is_not_guessed_at(project):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)
    ids = _ids(table)
    _edit(work, ids["good"], lambda r: r.update(record_version=3), resign=True)
    _, _, _, no_tools = project(available=NONE)
    result, _ = _run(cfg, work, table, no_tools, installed=NOT_INSTALLED)
    assert "the record has the format version 3" in result.table.loc[ids["good"], "describe_xtb_skip_reason"]


def test_an_early_record_is_validated_too(project):
    cfg, work, table, _ = project()
    ids = _ids(table)
    _write_early_record(
        work, cfg, table, ids["good"], values={k: v for k, v in XTB.items() if k != "xtb_lumo"}
    )
    _write_early_record(work, cfg, table, ids["big"], values={**XTB, "xtb_gap": "wide"})
    _, _, _, no_tools = project(available=NONE)
    result, _ = _run(cfg, work, table, no_tools, installed=NOT_INSTALLED)
    t = result.table.set_index("name")
    assert (t.loc[["good", "big"], "describe_xtb_status"] == "failed").all()
    assert "no value for xtb_lumo although the status is ok" in t.loc["good", "describe_xtb_skip_reason"]
    assert "xtb_gap is not a number" in t.loc["big", "describe_xtb_skip_reason"]


def test_a_record_of_other_settings_is_not_called_damaged(project):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)
    ids = _ids(table)
    _edit(work, ids["good"], lambda r: r["values"].update(xtb_gap="wide"), resign=True)
    cfg2, _, _, no_tools = project(available=NONE, xtb={"method": "GFN2-xTB"})
    result, _ = _run(cfg2, work, table, no_tools, installed=NOT_INSTALLED)
    assert result.table.loc[ids["good"], "describe_xtb_status"] == "skipped"
    assert result.table.loc[ids["good"], "describe_xtb_skip_reason"].startswith("tblite is not installed")


def test_a_backend_that_returns_an_invalid_value_is_a_failure(project):
    cfg, work, table, plans = project()
    result, _ = _run(cfg, work, table, plans, xt=Fake({**XTB, "xtb_gap": float("nan"), "xtb_homo": "low"}))
    good = _ids(table)["good"]
    row = result.table.loc[good]
    assert (
        row["describe_xtb_status"] == "failed" and row["describe_xtb_failure_category"] == "backend_failure"
    )
    assert row["describe_xtb_skip_reason"] == (
        "the backend returned an invalid value: xtb_gap is not a finite number; xtb_homo is not a number"
    )
    assert pd.isna(row["xtb_gap"]) and pd.isna(row["xtb_homo"]) and row["xtb_lumo"] == -3.5
    assert _record(work, good)["values"] == {"xtb_lumo": -3.5, "xtb_unpaired_electrons": 0}


# ------------------------------------------- assembling without the backend
def test_a_table_is_assembled_where_the_backend_is_not_installed(project):
    cfg, work, table, plans = project()
    computed, _ = _run(cfg, work, table, plans)
    _, _, _, no_tools = project(available=NONE)
    assembled, xt = _run(cfg, work, table, no_tools, installed=NOT_INSTALLED)
    assert xt.calls == []
    pd.testing.assert_frame_equal(assembled.table, computed.table)
    rep = assembled.reports["xtb"]
    assert rep.reuse["compatible"] == 2 and rep.reuse["archived"] == 0 and rep.warnings == []
    assert rep.reuse_details == {"reused without comparing the backend: the backend is not installed here": 2}
    # what the table reports is the tool that computed, not what this machine has (nothing)
    assert rep.provenance["backends"] == {"tblite 0.8.0": 2}
    tools = provenance.reported_tools({name: r.provenance for name, r in assembled.reports.items()})
    assert tools == {"pyzeo": "0.2.0", "tblite": "0.8.0"}
    # the strict setting refuses what it cannot compare
    reject, _, _, _ = project(available=NONE, reuse={"backend_missing": "reject"})
    refused, _ = _run(reject, work, table, no_tools, installed=NOT_INSTALLED)
    reason = refused.table.loc[_ids(table)["good"], "describe_xtb_skip_reason"]
    assert reason.startswith("the stored result is not used: the backend is not installed here")
    assert "describe.reuse.backend_missing: reject" in reason


def test_several_versions_in_one_table_are_counted_and_warned_about(project):
    cfg, work, table, plans = project()
    ids = _ids(table)
    _run(cfg, work, table, plans)
    cache.cache_path(work, "xtb", ids["big"]).unlink()
    newer = {"name": "tblite", "version": "0.9.0"}
    result, xt = _run(cfg, work, table, plans, xt=Fake(declare=newer), installed={**INSTALLED, "xtb": newer})
    assert xt.calls == [ids["big"]]
    rep = result.reports["xtb"]
    assert rep.provenance["backends"] == {"tblite 0.8.0": 1, "tblite 0.9.0": 1}
    assert rep.provenance["tools"] == {"tblite": {"0.8.0": 1, "0.9.0": 1}}
    (warning,) = rep.warnings
    assert warning == (
        "describe.xtb: the values come from 2 backends or backend versions (tblite 0.8.0: 1 row(s), "
        "tblite 0.9.0: 1 row(s)); the column describe_xtb_backend says which row"
    )
    t = result.table.set_index("name")
    assert t.loc["good", "describe_xtb_backend"] == "tblite 0.8.0"
    assert t.loc["big", "describe_xtb_backend"] == "tblite 0.9.0"
    tools = provenance.reported_tools({name: r.provenance for name, r in result.reports.items()})
    assert tools == {"pyzeo": "0.2.0", "tblite": "0.8.0 / 0.9.0"}
    assert UTC.match(rep.provenance["computed_utc"]["first"])


def test_a_disabled_substage_reports_no_tool(project):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)  # geometry results exist in the work folder
    off, _, _, plans_off = project(geometry={"enabled": False})
    result, _ = _run(off, work, table, plans_off)
    assert result.reports["geometry"].provenance == {} and result.reports["geometry"].warnings == []
    assert result.reports["relax"].provenance == {}
    tools = provenance.reported_tools({name: r.provenance for name, r in result.reports.items()})
    assert tools == {"tblite": "0.8.0"}


# ----------------------------------------- upgrade_stored and stored_extra
def test_stored_extra_is_kept_with_the_record_and_never_written_to_a_table(project):
    cfg, work, table, plans = project()
    extra = {"levels": [-6.0, -3.5], "occupations": [2.0, 0.0], "note": "near the frontier"}
    result, _ = _run(cfg, work, table, plans, xt=Fake(extra=extra))
    good = _ids(table)["good"]
    assert _record(work, good)["stored_extra"] == extra
    assert "stored_extra" not in result.table.columns and "provenance" not in result.table.columns
    assert not any("levels" in str(c) for c in result.table.columns)
    # something that cannot be written as JSON is a failure of the backend, said as such
    result, _ = _run(cfg, work, table, plans, xt=Fake(extra={"levels": {1, 2}}), force=True, only=("xtb",))
    assert result.table.loc[good, "describe_xtb_skip_reason"] == (
        "the backend returned a stored_extra that is not a JSON mapping"
    )
    assert result.table.loc[good, "describe_xtb_failure_category"] == "backend_failure"
    assert result.table.loc[good, "xtb_gap"] == 2.5  # the values it did return are kept, as for any failure


def test_upgrade_stored_fills_what_can_be_derived_from_an_older_result(project):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans, xt=Fake(extra={"homo": -6.25}))
    ids = _ids(table)
    _, _, _, no_tools = project(available=NONE)
    seen = []

    def upgrade_stored(values, stored):
        seen.append((dict(values), stored["stored_extra"], stored["provenance"]["algorithm_version"]))
        stored["values"]["xtb_gap"] = -1.0  # what it is given is a copy
        # version 2 knows how to rebuild the level from what version 1 kept, and nothing else
        return {"xtb_gap": values["xtb_gap"], "xtb_homo": stored["stored_extra"]["homo"]}

    modules = {"xtb": _method(2, compatible=(1,), upgrade_stored=upgrade_stored)}
    result, xt = _run(cfg, work, table, no_tools, modules=modules, installed=NOT_INSTALLED)
    assert xt.calls == [] and len(seen) == 2
    assert seen[0] == (XTB, {"homo": -6.25}, 1)
    t = result.table.set_index("name")
    for name in ("good", "big"):
        assert t.loc[name, "describe_xtb_status"] == "ok"  # missing columns do not change the status
        assert t.loc[name, "describe_xtb_origin"] == "archived"
        assert t.loc[name, "xtb_gap"] == 2.5 and t.loc[name, "xtb_homo"] == -6.25
        assert pd.isna(t.loc[name, "xtb_lumo"]) and pd.isna(t.loc[name, "xtb_unpaired_electrons"])
    assert _record(work, ids["good"])["values"] == XTB  # the record is left as it was
    # without the function the stored values are shown as they are
    plain, _ = _run(
        cfg, work, table, no_tools, modules={"xtb": _method(2, compatible=(1,))}, installed=NOT_INSTALLED
    )
    assert plain.table.loc[ids["good"], "xtb_lumo"] == -3.5
    # a result of the present version is not passed through it
    seen.clear()
    current = {"xtb": _method(1, upgrade_stored=upgrade_stored)}
    _run(cfg, work, table, no_tools, modules=current, installed=NOT_INSTALLED)
    assert seen == []


def test_upgrade_stored_also_serves_records_without_provenance(project):
    cfg, work, table, _ = project()
    ids = _ids(table)
    for name in ("good", "big"):
        _write_early_record(work, cfg, table, ids[name])
    _, _, _, no_tools = project(available=NONE)
    module = _method(2, compatible=(1,), upgrade_stored=lambda values, stored: {"xtb_gap": values["xtb_gap"]})
    result, _ = _run(cfg, work, table, no_tools, modules={"xtb": module}, installed=NOT_INSTALLED)
    row = result.table.loc[ids["good"]]
    assert row["describe_xtb_status"] == "ok" and row["xtb_gap"] == 2.5 and pd.isna(row["xtb_homo"])
    assert row["describe_xtb_origin"] == "no_provenance"


@pytest.mark.parametrize(
    ("upgrade", "problem"),
    [
        (
            lambda values, stored: stored["stored_extra"]["levels"],
            "cannot be converted (KeyError: 'stored_extra')",
        ),
        (lambda values, stored: None, "upgrade_stored did not return the values"),
        (lambda values, stored: {"xtb_gap": "wide"}, "after upgrade_stored: xtb_gap is not a number"),
    ],
)
def test_an_upgrade_that_fails_costs_one_row(project, upgrade, problem):
    cfg, work, table, plans = project()
    _run(cfg, work, table, plans)
    _, _, _, no_tools = project(available=NONE)
    modules = {"xtb": _method(2, compatible=(1,), upgrade_stored=upgrade)}
    result, _ = _run(cfg, work, table, no_tools, modules=modules, installed=NOT_INSTALLED)
    row = result.table.loc[_ids(table)["good"]]
    assert row["describe_xtb_status"] == "failed" and problem in row["describe_xtb_skip_reason"]
    assert pd.isna(row["xtb_gap"])


def test_a_module_can_name_columns_that_a_result_may_leave_empty(project):
    cfg, work, table, plans = project()
    optional = {"xtb_homo": "Float64", "xtb_lumo": "Float64"}  # as OPTIONAL_COLUMNS of a module
    modules = {"xtb": _method(1, OPTIONAL_COLUMNS=optional)}
    some = {"xtb_gap": 0.4, "xtb_unpaired_electrons": 2}
    result, _ = _run(cfg, work, table, plans, xt=Fake({**some, "xtb_homo": None}), modules=modules)
    good = _ids(table)["good"]
    row = result.table.loc[good]
    assert row["describe_xtb_status"] == "ok" and row["xtb_gap"] == 0.4
    assert pd.isna(row["xtb_homo"]) and pd.isna(row["xtb_lumo"])  # not computed stays missing
    # the record says that the value was looked for and left empty; a required one is never null
    assert _record(work, good)["values"] == {**some, "xtb_homo": None, "xtb_lumo": None}
    again, xt = _run(cfg, work, table, plans, modules=modules)
    assert xt.calls == [] and again.table.loc[good, "describe_xtb_status"] == "ok"
    pd.testing.assert_frame_equal(again.table, result.table)
    # a stored result that lacks the optional keys altogether is valid as well
    _edit(work, good, lambda r: [r["values"].pop(c) for c in optional], resign=True)
    lacking, xt = _run(cfg, work, table, plans, modules=modules)
    assert xt.calls == [] and lacking.table.loc[good, "describe_xtb_status"] == "ok"
    # an optional value that is there is checked like any other
    _edit(work, good, lambda r: r["values"].update(xtb_homo="low"), resign=True)
    _, _, _, no_tools = project(available=NONE)
    wrong, _ = _run(cfg, work, table, no_tools, modules=modules, installed=NOT_INSTALLED)
    assert "xtb_homo is not a number" in wrong.table.loc[good, "describe_xtb_skip_reason"]
    # "no result for" names required columns only
    _run(cfg, work, table, plans, modules=modules)  # repairs the record that was just damaged
    incomplete, _ = _run(
        cfg, work, table, plans, xt=Fake({"xtb_homo": -6.0}), modules=modules, force=True, only=("xtb",)
    )
    assert incomplete.table.loc[good, "describe_xtb_skip_reason"] == (
        "no result for xtb_gap, xtb_unpaired_electrons"
    )
    assert _record(work, good)["values"] == {"xtb_homo": -6.0}  # a failure keeps what was produced
    # without the declaration every column is required, as before: the record is then not a result
    _run(cfg, work, table, plans, xt=Fake(some), modules=modules, force=True, only=("xtb",))
    strict, xt = _run(cfg, work, table, no_tools, installed=NOT_INSTALLED)
    assert xt.calls == [] and strict.table.loc[good, "describe_xtb_status"] == "failed"
    assert "no value for xtb_homo, xtb_lumo" in strict.table.loc[good, "describe_xtb_skip_reason"]


def test_the_value_columns_of_a_substage_include_its_optional_columns():
    for name, module in describe.stage.MODULES.items():
        optional = getattr(module, "OPTIONAL_COLUMNS", {})
        assert set(module.COLUMNS) | set(optional) <= set(describe.VALUE_COLUMNS[name]), name
        assert describe.stage.COMPUTED_COLUMNS[name] == {**module.COLUMNS, **optional}
        method = reuse.method_of(name, module, describe.stage.COMPUTED_COLUMNS[name])
        assert method.required == tuple(module.COLUMNS)  # COLUMNS is what an ok result must hold
    assert set(relax.DERIVED) <= set(describe.VALUE_COLUMNS["relax"])


def test_the_method_of_a_substage_is_read_from_its_module():
    method = reuse.method_of("xtb", xtb, xtb.COLUMNS)
    assert method.algorithm_version == xtb.ALGORITHM_VERSION and method.types == xtb.COLUMNS
    assert set(method.required) <= set(xtb.COLUMNS)
    for name, module in describe.stage.MODULES.items():
        assert isinstance(module.ALGORITHM_VERSION, int) and module.ALGORITHM_VERSION >= 1, name
    bare = reuse.method_of("xtb", SimpleNamespace(ALGORITHM_VERSION=4), {"a": "Float64", "b": "string"})
    assert (bare.compatible, bare.upgrade, bare.required) == ((), None, ("a", "b"))
    some = SimpleNamespace(ALGORITHM_VERSION=4, OPTIONAL_COLUMNS={"b": "string"})
    assert reuse.method_of("xtb", some, {"a": "Float64", "b": "string"}).required == ("a",)


# ------------------------------------------------- what is installed here
def test_the_models_of_chgnet_are_identified_without_importing_it(tmp_path, monkeypatch):
    package = tmp_path / "site" / "chgnet"
    (package / "pretrained" / "0.3.0").mkdir(parents=True)
    (package / "pretrained" / "0.2.0").mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('chgnet must not be imported')\n", "utf-8")
    new = package / "pretrained" / "0.3.0" / "chgnet_0.3.0_e29.pth.tar"
    new.write_bytes(b"weights of 0.3.0")
    (package / "pretrained" / "0.2.0" / "chgnet_0.2.0_e30.pth.tar").write_bytes(b"weights of 0.2.0")
    monkeypatch.syspath_prepend(str(package.parent))
    models = relax.installed_models()
    assert [m["version"] for m in models] == ["0.2.0", "0.3.0"]
    assert models[1] == {
        "name": "CHGNet",
        "version": "0.3.0",
        "file": "0.3.0/chgnet_0.3.0_e29.pth.tar",
        "checksum": sha256_file(new),
        "checksum_of": "checkpoint file",
    }
    assert relax.model_identity("CHGNet 0.3.0") == models[1]
    assert relax.model_identity("CHGNet 0.9.0") == {"name": "CHGNet", "version": "0.9.0", "checksum": None}
    assert relax.model_identity("stand-in 1.0") is None and relax.model_identity(None) is None
    # the installed backend carries the models only where a relaxation can be asked for
    on = parse_config(
        {
            "project": "t",
            "generate": {"source": "cifs", "cif_dir": "x"},
            "describe": {"relax": {"enabled": True}},
        }
    )
    off = parse_config({"project": "t", "generate": {"source": "cifs", "cif_dir": "x"}})
    assert provenance.installed_backends(on)["relax"]["models"] == models
    assert provenance.installed_backends(off)["relax"]["models"] is None
    # replacing the weights under the same name changes the identity
    new.write_bytes(b"other weights")
    assert relax.model_identity("CHGNet 0.3.0")["checksum"] != models[1]["checksum"]


def test_the_installed_backends_follow_the_config(monkeypatch):
    monkeypatch.setattr(provenance, "_has_module", lambda module: module in ("pyzeo", "tblite"))
    monkeypatch.setattr(provenance, "dist_version", lambda dist: {"pyzeo": "0.2.0", "tblite": "0.8.0"}[dist])
    base = {"project": "t", "generate": {"source": "cifs", "cif_dir": "x"}}
    assert provenance.installed_backends(parse_config(base)) == {
        "relax": None,
        "geometry": {"name": "pyzeo", "version": "0.2.0"},
        "xtb": {"name": "tblite", "version": "0.8.0"},
    }
    binary = parse_config({**base, "describe": {"geometry": {"tool": "zeopp"}}})
    monkeypatch.setattr(provenance.shutil, "which", lambda name: None)
    assert provenance.installed_backends(binary)["geometry"] is None
    monkeypatch.setattr(provenance.shutil, "which", lambda name: f"/opt/zeo/{name}")
    assert provenance.installed_backends(binary)["geometry"] == {"name": "zeopp", "version": None}


def test_the_environment_of_a_calculation(monkeypatch):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    assert provenance.environment()["threads"] is None  # not known, so not a number
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    info = provenance.environment()
    assert info["threads"] == {"OMP_NUM_THREADS": "3"} and info["cpus_available"] >= 1
    assert provenance.dist_version("a-distribution-that-does-not-exist") is None
    assert provenance.backend_label({"name": "zeopp", "version": None}) == "zeopp"
    assert provenance.backend_label(None) is None and provenance.backend_label({"version": "1"}) is None
    assert provenance.model_label({"name": "CHGNet", "version": "0.3.0"}) == "CHGNet 0.3.0"
    assert provenance.summarise([]) == {} and provenance.summary_warnings("xtb", {}) == []
