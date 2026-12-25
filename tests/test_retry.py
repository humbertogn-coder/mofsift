"""Failures in the describe stage: category, history of attempts, retry and its limits.

Stand-in backends; ``tests/test_failures.py`` has the rules that assign a category.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from conftest import MOLECULE_QC, methane, write_cif
from mofsift import describe, generate, qc
from mofsift.config import parse_config
from mofsift.describe import FAILURE_CATEGORIES, Retry, cache, relax
from mofsift.describe import xtb as xtb_module
from mofsift.describe.isolate import WorkerError
from mofsift.io.structures import StructureError, read_structure
from mofsift.io.tables import sha256_file
from mofsift.plan import plan_stages

ALL = {"pyzeo": True, "tblite": True, "chgnet": True, "pormake": True}
NONE = {"pyzeo": False, "tblite": False, "chgnet": False, "pormake": True}
INSTALLED = {
    "relax": None,
    "geometry": {"name": "pyzeo", "version": "0.2.0"},
    "xtb": {"name": "tblite", "version": "0.8.0"},
}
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
TIMEOUT = WorkerError("stopped after 1 min (time limit)", {"xtb_gap": 2.5}, "timeout")
CRASH = WorkerError("the calculation stopped (exit code 1): Unable to add edge")


class Backend:
    """Returns ``values``; structures with as many atoms as a key of ``errors`` raise that error."""

    def __init__(self, values=XTB, errors=None):
        self.values, self.errors, self.calls = values, dict(errors or {}), []

    def __call__(self, cif, options, timeout):
        self.calls.append(cif.stem)
        error = self.errors.get(len(read_structure(cif)))
        if error is not None:
            raise error
        return dict(self.values)


@pytest.fixture
def project(tmp_path, cif_dir):
    """good (5 atoms) and big (8 atoms) pass qc; clash and two_pieces do not."""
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


def _run(cfg, work, table, plans, xt=None, geo=None, **kwargs):
    # a stand-in method of xTB (algorithm version 1, its four required columns), as in test_store
    kwargs.setdefault(
        "modules", {"xtb": SimpleNamespace(ALGORITHM_VERSION=1, COLUMNS=dict(xtb_module.COLUMNS))}
    )
    xt = xt if xt is not None else Backend()
    geo = geo if geo is not None else Backend(GEO)
    backends = {"geometry": geo, "xtb": xt, **kwargs.pop("backends", {})}
    result = describe.run(table, cfg, work, plans=plans, backends=backends, installed=INSTALLED, **kwargs)
    return result, xt


def _ids(table):
    return {name: record_id for record_id, name in table["name"].items()}


def _record(work, record_id, substage="xtb"):
    return json.loads(cache.cache_path(work, substage, record_id).read_text(encoding="utf-8"))


# ----------------------------------------------------------- the category
@pytest.mark.parametrize("category", FAILURE_CATEGORIES)
def test_every_category_reaches_the_table_and_the_record(project, category):
    cfg, work, table, plans = project()
    error = WorkerError(f"a failure of the kind {category}", {"xtb_gap": 1.0}, category)
    result, _ = _run(cfg, work, table, plans, xt=Backend(errors={5: error}))
    t = result.table.set_index("name")
    assert t.loc["good", "describe_xtb_status"] == "failed"
    assert (
        t.loc["good", "describe_xtb_skip_reason"] == f"a failure of the kind {category}"
    )  # the reason stays
    assert t.loc["good", "describe_xtb_failure_category"] == category
    assert t.loc["good", "xtb_gap"] == 1.0  # what was produced before the failure, as before
    assert t.loc["big", "describe_xtb_status"] == "ok"
    assert pd.isna(t.loc["big", "describe_xtb_failure_category"])
    assert pd.isna(t.loc["clash", "describe_xtb_failure_category"])  # skipped is not failed
    record = _record(work, _ids(table)["good"])
    assert (record["status"], record["failure_category"]) == ("failed", category)
    assert record["reason"] == f"a failure of the kind {category}"
    assert result.reports["xtb"].categories == {category: 1}
    assert result.reports["geometry"].categories == {}


def test_failures_of_the_stage_itself_have_a_category(project):
    cfg, work, table, plans = project()
    ids = _ids(table)
    # a backend that returns too little, and one that cannot read the structure it is given
    result, _ = _run(
        cfg,
        work,
        table,
        plans,
        xt=Backend({"xtb_gap": 1.0}),
        geo=Backend(errors={5: StructureError("the file has no unit cell")}),
    )
    t = result.table.set_index("name")
    assert t.loc["good", "describe_xtb_skip_reason"].startswith("no result for xtb_homo")
    assert t.loc["good", "describe_xtb_failure_category"] == "backend_failure"
    assert t.loc["good", "describe_geometry_skip_reason"] == (
        "cannot read the structure: the file has no unit cell"
    )
    assert t.loc["good", "describe_geometry_failure_category"] == "invalid_structure"
    assert _record(work, ids["good"], "geometry")["failure_category"] == "invalid_structure"
    # a structure file that has gone: nothing is stored for it, and it is said every time
    (work / table.loc[ids["big"], "cif_path"]).unlink()
    seen = []
    result, _ = _run(cfg, work, table, plans, progress=lambda *a: seen.append(a))
    t = result.table.set_index("name")
    assert t.loc["big", "describe_xtb_skip_reason"] == "structure file not found"
    assert t.loc["big", "describe_xtb_failure_category"] == "invalid_structure"
    assert pd.isna(t.loc["big", "describe_xtb_origin"])
    assert ("xtb", 1, 4, "big", "failed", "structure file not found") in seen
    assert t.loc["big", "describe_composition_status"] == "ok"  # the formula is in the table


def test_a_composition_that_cannot_be_read_is_an_invalid_structure(tmp_path):
    cfg = parse_config({"project": "t", "generate": {"source": "cifs", "cif_dir": "x"}})
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "broken.cif").write_text("data_x\n", encoding="utf-8")
    table = pd.DataFrame(
        {"cif_path": ["mine/broken.cif", pd.NA], "formula": [pd.NA, "C6H6"]},
        index=pd.Index(["x1", "x2"], name="id"),
    )
    plans = {p.stage: p for p in plan_stages(cfg, NONE)}
    result = describe.run(table, cfg, tmp_path, plans=plans, installed=INSTALLED)
    t = result.table
    assert t.loc["x1", "describe_composition_status"] == "failed"
    assert t.loc["x1", "describe_composition_failure_category"] == "invalid_structure"
    assert pd.isna(t.loc["x2", "describe_composition_failure_category"])
    assert result.reports["composition"].categories == {"invalid_structure": 1}


# ------------------------------------------------------------- the history
def test_the_attempts_are_kept_also_after_a_success(project):
    cfg, work, table, plans = project()
    good = _ids(table)["good"]
    _run(cfg, work, table, plans, xt=Backend(errors={5: TIMEOUT}))
    first = _record(work, good)
    assert first["failure_category"] == "timeout" and "history" not in first
    _run(cfg, work, table, plans, xt=Backend(errors={5: CRASH}), retry=Retry(failed=True))
    second = _record(work, good)
    assert second["failure_category"] == "backend_failure" and len(second["history"]) == 1
    assert second["computed_because"] == "retry of a failure (timeout)"
    result, xt = _run(cfg, work, table, plans, retry=Retry(failed=True))
    assert xt.calls == [good] and result.table.loc[good, "describe_xtb_status"] == "ok"
    record = _record(work, good)
    assert record["status"] == "ok" and record["computed_because"] == "retry of a failure (backend_failure)"
    one, two = record["history"]
    assert (one["status"], one["failure_category"], one["reason"]) == (
        "failed",
        "timeout",
        "stopped after 1 min (time limit)",
    )
    assert (two["status"], two["failure_category"]) == ("failed", "backend_failure")
    assert two["reason"] == "the calculation stopped (exit code 1): Unable to add edge"
    for entry in (one, two):  # time, key of the settings, duration
        assert entry["key"] == record["key"] and entry["finished_utc"] == entry["finished_utc"].upper()
        assert entry["seconds"] >= 0 and entry["algorithm_version"] == 1
        assert entry["time_limit_seconds"] is None
    assert one["replaced_because"] == "retry of a failure (timeout)"
    assert one["finished_utc"] == first["provenance"]["finished_utc"]
    # a forced calculation and a change of the settings add to the history, they do not empty it
    _run(cfg, work, table, plans, force=True, only=("xtb",))
    assert [e["status"] for e in _record(work, good)["history"]] == ["failed", "failed", "ok"]
    cfg2, _, _, plans2 = project(xtb={"method": "GFN2-xTB"})
    _run(cfg2, work, table, plans2)
    history = _record(work, good)["history"]
    assert (
        len(history) == 4 and history[-1]["replaced_because"] == "the settings or the structure file changed"
    )
    assert history[-1]["key"] != _record(work, good)["key"]


# ----------------------------------------------------------------- retries
def test_retry_failed_computes_failures_again_and_nothing_else(project):
    cfg, work, table, plans = project()
    ids = _ids(table)
    first, _ = _run(cfg, work, table, plans, xt=Backend(errors={5: TIMEOUT}))
    ok_before = cache.cache_path(work, "xtb", ids["big"]).read_bytes()
    # without the option a stored failure stays a failure
    again, xt = _run(cfg, work, table, plans)
    assert xt.calls == [] and again.table.loc[ids["good"], "describe_xtb_status"] == "failed"
    pd.testing.assert_frame_equal(again.table, first.table)
    result, xt = _run(cfg, work, table, plans, retry=Retry(failed=True))
    assert xt.calls == [ids["good"]]  # the successful result of the other structure is not touched
    assert cache.cache_path(work, "xtb", ids["big"]).read_bytes() == ok_before
    rep = result.reports["xtb"]
    assert rep.reuse == {"new": 0, "recomputed": 0, "retried": 1, "forced": 0, "compatible": 1, "archived": 0}
    assert (rep.computed, rep.from_cache) == (1, 1) and rep.categories == {}
    assert result.table.loc[ids["good"], "describe_xtb_status"] == "ok"
    assert pd.isna(result.table.loc[ids["good"], "describe_xtb_failure_category"])
    # nothing has failed any more: the option does nothing
    quiet, xt = _run(cfg, work, table, plans, retry=Retry(failed=True))
    assert xt.calls == [] and quiet.reports["xtb"].reuse["retried"] == 0


def test_retry_reason_selects_by_category(project):
    cfg, work, table, plans = project()
    ids = _ids(table)
    _run(cfg, work, table, plans, xt=Backend(errors={5: TIMEOUT, 8: CRASH}))
    _, xt = _run(cfg, work, table, plans, retry=Retry(categories=("memory_error", "unknown")))
    assert xt.calls == []
    result, xt = _run(cfg, work, table, plans, retry=Retry(categories=("timeout",)))
    assert xt.calls == [ids["good"]]
    t = result.table.set_index("name")
    assert t.loc["good", "describe_xtb_status"] == "ok" and t.loc["big", "describe_xtb_status"] == "failed"
    assert t.loc["big", "describe_xtb_failure_category"] == "backend_failure"
    _, xt = _run(cfg, work, table, plans, retry=Retry(categories=("timeout", "backend_failure")))
    assert xt.calls == [ids["big"]]
    assert not Retry() and Retry(failed=True) and Retry(categories=("timeout",))
    assert Retry(failed=True).asks_for("unknown") and not Retry(categories=("timeout",)).asks_for("unknown")


def test_retries_respect_only_blocks_and_missing_tools(project):
    cfg, work, table, plans = project(only_qc_passed=False)  # four structures are described
    ids = _ids(table)
    failing = {5: TIMEOUT, 6: TIMEOUT, 8: TIMEOUT, 10: TIMEOUT}
    _run(cfg, work, table, plans, xt=Backend(errors=failing), geo=Backend(GEO, errors={5: CRASH}))
    retry = Retry(failed=True)
    # --only: the failures of the sub-stages that are not named stay
    result, xt = _run(cfg, work, table, plans, retry=retry, only=("geometry",))
    assert xt.calls == [] and result.reports["geometry"].reuse["retried"] == 1
    assert (result.table["describe_xtb_status"] == "failed").all()
    assert (result.table["describe_geometry_status"] == "ok").all()
    # --block: only the rows of the block
    order = list(table.index)
    result, xt = _run(cfg, work, table, plans, retry=retry, block=(1, 2))
    assert sorted(xt.calls) == sorted([order[0], order[2]])
    assert list(result.table["describe_xtb_status"]) == ["ok", "failed", "ok", "failed"]
    # without the tool nothing can be retried, and nothing is lost
    _, _, _, no_tools = project(available=NONE, only_qc_passed=False)
    result, xt = _run(cfg, work, table, no_tools, retry=retry)
    assert xt.calls == [] and list(result.table["describe_xtb_status"]) == ["ok", "failed", "ok", "failed"]
    assert result.reports["xtb"].not_run_because.startswith("tblite is not installed")
    assert ids["good"] in order


def test_the_limit_of_attempts(project):
    cfg, work, table, plans = project()  # describe.retry.max_attempts is 3
    good = _ids(table)["good"]
    retry = Retry(failed=True)
    calls = 0
    for _ in range(5):
        result, xt = _run(cfg, work, table, plans, xt=Backend(errors={5: CRASH}), retry=retry)
        calls += xt.calls.count(good)
    assert calls == 3  # the first attempt and two retries; then the failure is left alone
    assert result.table.loc[good, "describe_xtb_status"] == "failed"
    assert result.reports["xtb"].reuse["retried"] == 0
    assert result.reports["xtb"].reuse_details == {
        "not retried: describe.retry.max_attempts (3) is reached": 1
    }
    assert cache.failed_attempts(_record(work, good), {_record(work, good)["key"]}) == 3
    # a larger limit in the config allows more; --force does not ask
    more, _, _, plans_more = project(retry={"max_attempts": 4})
    _, xt = _run(more, work, table, plans_more, xt=Backend(errors={5: CRASH}), retry=retry)
    assert xt.calls == [good]
    _, xt = _run(more, work, table, plans_more, xt=Backend(errors={5: CRASH}), retry=retry)
    assert xt.calls == []
    _, xt = _run(more, work, table, plans_more, xt=Backend(errors={5: CRASH}), force=True, only=("xtb",))
    assert good in xt.calls and len(_record(work, good)["history"]) == 4
    # with a limit of one the retry options never compute
    one, _, _, plans_one = project(retry={"max_attempts": 1})
    _, xt = _run(one, work, table, plans_one, retry=retry)
    assert xt.calls == []
    # other settings are another calculation: its attempts are counted anew
    other, _, _, plans_other = project(xtb={"method": "GFN2-xTB"})
    for _ in range(4):
        _, xt = _run(other, work, table, plans_other, xt=Backend(errors={5: CRASH}), retry=retry)
    assert cache.failed_attempts(_record(work, good), {_record(work, good)["key"]}) == 3


def test_a_failure_stored_by_an_earlier_version_is_classified_and_can_be_retried(project):
    cfg, work, table, plans = project()
    ids = _ids(table)
    xt_cfg = cfg.describe.xtb
    options = describe.stage.xtb.settings(
        xt_cfg.method, xt_cfg.periodic, xt_cfg.spin, xt_cfg.electronic_temperature, xt_cfg.max_iterations
    )
    reasons = {
        "good": "stopped after 1 min (time limit)",
        "big": "xTB failed: SCF not converged in 500 cycles",
    }
    for name, reason in reasons.items():
        structure = sha256_file(work / table.loc[ids[name], "cif_path"])
        early = {
            "key": cache.cache_key("xtb", options, structure),
            "status": "failed",
            "values": {},
            "settings": options,
            "seconds": 60.0,
            "reason": reason,
        }
        path = cache.cache_path(work, "xtb", ids[name])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(early), encoding="utf-8")
    result, xt = _run(cfg, work, table, plans)
    t = result.table.set_index("name")
    assert xt.calls == []
    assert t.loc["good", "describe_xtb_failure_category"] == "timeout"
    assert t.loc["big", "describe_xtb_failure_category"] == "electronic_nonconvergence"
    assert t.loc["good", "describe_xtb_skip_reason"] == reasons["good"]
    assert (t.loc[["good", "big"], "describe_xtb_origin"] == "no_provenance").all()
    # the limit that stopped it was not recorded then, so a longer one does not start it by itself
    longer, _, _, plans_longer = project(xtb={"timeout_minutes": 600})
    _, xt = _run(longer, work, table, plans_longer)
    assert xt.calls == []
    result, xt = _run(cfg, work, table, plans, retry=Retry(categories=("timeout",)))
    assert xt.calls == [ids["good"]] and result.table.loc[ids["good"], "describe_xtb_status"] == "ok"
    record = _record(work, ids["good"])
    assert record["history"] == [
        {
            "status": "failed",
            "key": cache.cache_key("xtb", options, sha256_file(work / table.loc[ids["good"], "cif_path"])),
            "finished_utc": None,
            "seconds": 60.0,
            "algorithm_version": None,
            "backend": None,
            "failure_category": "timeout",
            "reason": reasons["good"],
            "replaced_because": "retry of a failure (timeout)",
        }
    ]
    # the attempts of the early record count towards the limit
    one, _, _, plans_one = project(retry={"max_attempts": 1})
    _, xt = _run(one, work, table, plans_one, retry=Retry(failed=True))
    assert xt.calls == []


# ----------------------------------------- retried without being asked
def test_a_time_limit_failure_is_taken_up_again_when_the_limit_is_raised(project):
    short, work, table, plans = project(xtb={"timeout_minutes": 1})
    good = _ids(table)["good"]
    _run(short, work, table, plans, xt=Backend(errors={5: TIMEOUT}))
    assert _record(work, good)["time_limit_seconds"] == 60
    for minutes in (1, 0.5):  # the same limit, or a shorter one: the failure stands
        same, _, _, plans_same = project(xtb={"timeout_minutes": minutes})
        _, xt = _run(same, work, table, plans_same)
        assert xt.calls == []
    longer, _, _, plans_longer = project(xtb={"timeout_minutes": 30})
    result, xt = _run(longer, work, table, plans_longer)
    assert xt.calls == [good] and result.reports["xtb"].reuse["retried"] == 1
    record = _record(work, good)
    assert record["status"] == "ok" and record["time_limit_seconds"] == 1800
    assert record["computed_because"] == "the time limit was raised (it was 1 min)"
    assert record["history"][0]["time_limit_seconds"] == 60
    # no limit at all is the longest one
    _run(short, work, table, plans, xt=Backend(errors={5: TIMEOUT}), force=True, only=("xtb",))
    unlimited, _, _, plans_unlimited = project()
    _, xt = _run(unlimited, work, table, plans_unlimited)
    assert xt.calls == [good]
    # other failures are not affected by the time limit
    _run(short, work, table, plans, xt=Backend(errors={5: CRASH}), force=True, only=("xtb",))
    _, xt = _run(longer, work, table, plans_longer)
    assert xt.calls == []


def test_an_interrupted_attempt_is_recorded_and_taken_up_again(project):
    cfg, work, table, plans = project()
    good = _ids(table)["good"]
    with pytest.raises(KeyboardInterrupt):  # Ctrl-C while the calculation of the first structure runs
        _run(cfg, work, table, plans, xt=Backend(errors={5: KeyboardInterrupt()}))
    record = _record(work, good)
    assert (record["status"], record["failure_category"]) == ("failed", "interrupted")
    assert record["reason"] == "interrupted while the calculation was running" and record["values"] == {}
    # where nothing can be computed the row says what happened
    _, _, _, no_tools = project(available=NONE)
    shown, _ = _run(cfg, work, table, no_tools)
    assert shown.table.loc[good, "describe_xtb_failure_category"] == "interrupted"
    # the next ordinary call goes on with it, as an interrupted run always did
    result, xt = _run(cfg, work, table, plans)
    assert good in xt.calls and (result.table["describe_xtb_status"] != "failed").all()
    record = _record(work, good)
    assert record["computed_because"] == "the earlier attempt was interrupted"
    assert record["history"][0]["failure_category"] == "interrupted"
    # interruptions do not use up the attempts
    one, _, _, plans_one = project(retry={"max_attempts": 1})
    interrupted = WorkerError("the calculation stopped (killed by signal SIGTERM)")
    for _ in range(3):
        _, xt = _run(
            one, work, table, plans_one, xt=Backend(errors={5: interrupted}), force=True, only=("xtb",)
        )
    _, xt = _run(one, work, table, plans_one)
    assert xt.calls == [good]


# --------------------------------------------- the two fixes of the audit
def test_max_atoms_counts_the_atoms_when_the_table_does_not(project):
    cfg, work, table, plans = project(xtb={"max_atoms": 7})
    ids = _ids(table)
    bare = table.drop(columns=["n_atoms", "formula"])  # as a user's own table at the qc stage
    result, xt = _run(cfg, work, bare, plans)
    t = result.table.set_index("name")
    assert xt.calls == [ids["good"]]
    assert t.loc["big", "describe_xtb_skip_reason"] == "8 atoms; describe.xtb.max_atoms is 7"
    assert t.loc["good", "describe_xtb_status"] == "ok"
    # a structure that cannot be counted is a failure with its category, not a silent pass
    (work / bare.loc[ids["good"], "cif_path"]).write_text("data_x\n", encoding="utf-8")
    result, xt = _run(cfg, work, bare, plans)
    t = result.table.set_index("name")
    assert xt.calls == [] and t.loc["good", "describe_xtb_status"] == "failed"
    assert t.loc["good", "describe_xtb_skip_reason"].startswith("cannot read the structure: ")
    assert t.loc["good", "describe_xtb_failure_category"] == "invalid_structure"
    (work / bare.loc[ids["good"], "cif_path"]).unlink()
    result, _ = _run(cfg, work, bare, plans)
    assert result.table.loc[ids["good"], "describe_xtb_skip_reason"] == "structure file not found"


class Swelling:
    """Stands in for CHGNet: changes the cell volume by a given percentage."""

    def __init__(self, percent, shear=0.0):
        self.percent, self.shear = percent, shear

    def __call__(self, cif, options, timeout, *, target):
        start = read_structure(cif)
        atoms = start.copy()
        cellpar = atoms.cell.cellpar()
        cellpar[:3] *= (1 + self.percent / 100) ** (1 / 3)
        cellpar[3] -= self.shear
        atoms.set_cell(cellpar, scale_atoms=False)
        write_cif(target, atoms)
        volume_change, angle_change = relax.cell_change(start, read_structure(target))
        return {
            "relax_model": "stand-in 1.0",
            "relax_converged": True,
            "relax_n_steps": 3,
            "relax_fmax_initial": 1.0,
            "relax_fmax_final": 0.01,
            "relax_energy_change": -0.1,
            "relax_volume": round(float(atoms.cell.volume), 3),
            "relax_density": round(relax.density(atoms), 5),
            "relax_volume_change": round(volume_change, 2),  # as the worker stores it
            "relax_max_angle_change": round(angle_change, 2),
        }


@pytest.mark.parametrize(
    ("percent", "shear", "passes", "reason"),
    [
        (20.004, 0.0, False, "volume changed by +20.004 % (limit 20 %)"),
        (-20.004, 0.0, False, "volume changed by -20.004 % (limit 20 %)"),
        (19.996, 0.0, True, None),
        (0.0, 10.004, False, "a cell angle changed by 10.004 degrees (limit 10)"),
        (0.0, 9.996, True, None),
    ],
)
def test_the_limits_of_the_relaxation_are_not_compared_after_rounding(
    project, percent, shear, passes, reason
):
    cfg, work, table, plans = project(relax={"enabled": True})
    result, _ = _run(cfg, work, table, plans, backends={"relax": Swelling(percent, shear)})
    row = result.table.set_index("name").loc["good"]
    # the table keeps the value rounded to 0.01, as before; the limit is applied to the exact one
    if shear:
        assert row["relax_max_angle_change"] == round(shear, 2)
    else:
        assert row["relax_volume_change"] == round(percent, 2)
    assert row["relax_pass"] == passes
    assert (pd.isna(row["relax_reasons"]) and reason is None) or row["relax_reasons"] == reason
    assert row["descriptor_structure"] == ("relaxed" if passes else "generated")
