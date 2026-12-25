"""Campaigns: rounds, labels, the journal, replay, retraining. Synthetic tables throughout."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

import mofsift.cli as cli
from mofsift.campaign import Campaign, CampaignError
from mofsift.campaign.core import LABEL_COLUMNS, labels_from_file
from mofsift.campaign.report import build_report, report_text
from mofsift.io.tables import read_table, write_table

runner = CliRunner()
SELECT = {
    "enabled": True,
    "strategy": "greedy",
    "column": "xtb_gap",
    "direction": "minimise",
    "batch_size": 2,
}


def _pool(n=8):
    gaps = [0.1 * (i + 1) for i in range(n)]  # r0 has the smallest value, r1 the next ...
    return pd.DataFrame(
        {
            "topology": pd.array(["pcu", "cds"] * (n // 2), dtype="string"),
            "xtb_gap": pd.array(gaps, dtype="Float64"),
            "filter_pass": pd.array([True] * n, dtype="boolean"),
        },
        index=pd.Index([f"r{i}" for i in range(n)], name="id"),
    )


def _write_config(path, select=None, **sections):
    data = {"project": "c", "generate": {"source": "cifs", "cif_dir": "cifs"}, "select": select or SELECT}
    path.write_text(yaml.safe_dump({**data, **sections}), encoding="utf-8")


@pytest.fixture
def config(tmp_path):
    _write_config(tmp_path / "run.yaml")
    write_table(_pool(), tmp_path / "work" / "05_filter.csv")
    return tmp_path / "run.yaml"


def _new(config, **options):
    return Campaign.create(config.parent / "camp", config, name="test", **options)


def _labels(rows):
    """``{id: value, or a text for an excluded record}``, each at a cost of 10."""
    table = pd.DataFrame(
        {
            "outcome": ["excluded" if isinstance(v, str) else "accepted" for v in rows.values()],
            "value": [None if isinstance(v, str) else v for v in rows.values()],
            "category": ["timeout" if isinstance(v, str) else None for v in rows.values()],
            "reason": [v if isinstance(v, str) else None for v in rows.values()],
            "source": "test",
            "cost": 10.0,
            "round": None,
        },
        index=pd.Index(list(rows), name="id"),
    )
    return table.astype(LABEL_COLUMNS)


def _run(*args, code=0):
    res = runner.invoke(cli.app, ["campaign", *map(str, args)])
    assert res.exit_code == code, res.output
    return res.output


# ------------------------------------------------------------------ rounds
def test_a_round_freezes_what_it_saw_and_later_rounds_never_choose_a_record_again(config):
    campaign = _new(config)
    first = campaign.select()
    assert first.batch == ["r0", "r1"] and first.snapshot["n_pool"] == 8
    with pytest.raises(CampaignError, match=r"2 chosen record\(s\) have no outcome yet \(r0, r1\)"):
        campaign.select()
    campaign.ingest(_labels({"r0": 0.4, "r1": "wall time"}))
    second = campaign.select()
    assert second.batch == ["r2", "r3"] and second.snapshot["n_pool"] == 6
    assert second.snapshot["labels_file"] == "labels/0001.csv" and second.snapshot["n_labels_accepted"] == 1
    # an excluded record had its calculation: it is not offered again
    assert "r1" not in read_table(second.folder / "pool.csv").index
    assert len(read_table(first.folder / "selection.csv")) == 8  # no row is removed from the record
    # the work folder can change afterwards; the rounds do not
    write_table(_pool(2), config.parent / "work" / "05_filter.csv")
    assert Campaign(campaign.folder).problems() == []


def test_replay_chooses_the_same_batches_after_the_config_and_the_table_changed(config):
    campaign = _new(config)
    campaign.select()
    campaign.ingest(_labels({"r0": 0.4, "r1": 0.6}))
    campaign.select()
    _write_config(config, {**SELECT, "direction": "maximise"})
    write_table(_pool(4), config.parent / "work" / "05_filter.csv")
    assert campaign.replay() == [(1, True, ""), (2, True, "")]
    assert "round 2: identical" in _run("replay", campaign.folder)


def test_random_selection_is_replayed_from_its_seed(config):
    _write_config(config, {"enabled": True, "strategy": "random", "batch_size": 3}, seed=7)
    campaign = _new(config)
    first = campaign.select()
    campaign.ingest(_labels(dict.fromkeys(first.batch, 1.0)))
    second = campaign.select()
    # the seed of a round derives from that of the config: the same seed would draw the same ranks
    # again from the shrinking pool
    assert first.snapshot["seed"] != second.snapshot["seed"]
    assert campaign.replay() == [(1, True, ""), (2, True, "")]
    table = read_table(second.folder / "selection.csv")
    assert set(table["select_batch"].dropna()) == {"round-2"}


def test_the_acquisition_rule_counts_the_labels_of_the_campaign(config):
    pool = _pool()
    pool["prediction"] = pd.array([1.0] * 8, dtype="Float64")
    pool["prediction_sigma_tree"] = pd.array([0.0] * 8, dtype="Float64")
    pool["prediction_ood"] = pd.array([False] * 8, dtype="boolean")
    write_table(pool, config.parent / "work" / "05_filter.csv")
    rule = {"enabled": True, "strategy": "mofal_acquisition", "batch_size": 4}
    _write_config(config, rule)
    campaign = _new(config)
    assert campaign.select().batch == ["r0", "r1", "r2", "r3"]  # all equal: the record ID decides
    # three accepted pcu/cds labels: pcu 2 (r0, r2), cds 1 (r1); r3 failed and does not count
    campaign.ingest(_labels({"r0": 0.4, "r1": 0.5, "r2": 0.6, "r3": "collapse"}))
    second = campaign.select()
    assert second.snapshot["labels_per_group"] == {"cds": 1, "pcu": 2}
    # score = 1 - 0.3 / max(1, N): cds 0.70 before pcu 0.85
    assert second.batch == ["r5", "r7", "r4", "r6"]
    assert campaign.replay()[1] == (2, True, "")
    _write_config(config, {**rule, "acquisition": {"labels_per_group": {"pcu": 1}}})
    campaign.ingest(_labels({r: 1.0 for r in second.batch}))
    with pytest.raises(CampaignError, match="counted from the labels of the campaign"):
        campaign.select()


def test_a_pool_older_than_the_config_is_refused(tmp_path):
    """The filter table and the config that is frozen next to it must belong together."""
    from conftest import MOLECULE_QC, methane, write_cif

    for i, cell in enumerate([10.0, 11.0, 12.0]):
        write_cif(tmp_path / "cifs" / f"m{i}.cif", methane(cell=cell))
    sections = {"qc": MOLECULE_QC, "describe": {"geometry": {"enabled": False}, "xtb": {"enabled": False}}}
    by_density = {**SELECT, "column": "density", "batch_size": 1}
    _write_config(tmp_path / "run.yaml", by_density, filter=["density > 0"], **sections)
    assert runner.invoke(cli.app, ["run", str(tmp_path / "run.yaml"), "-q"]).exit_code == 0
    campaign = _new(tmp_path / "run.yaml")
    _write_config(tmp_path / "run.yaml", by_density, filter=["density > 0.02"], **sections)
    with pytest.raises(CampaignError, match=r"out of date: 05_filter.csv was made before 'filter'"):
        campaign.select()
    assert runner.invoke(cli.app, ["filter", str(tmp_path / "run.yaml")]).exit_code == 0
    assert len(campaign.select().batch) == 1


# ------------------------------------------------------------------ labels
def test_outcomes_change_only_with_a_reason_and_the_earlier_file_stays(config):
    campaign = _new(config)
    campaign.select()
    assert campaign.ingest(_labels({"r0": 0.4})) == {"added": 1, "revised": 0, "unchanged": 0, "open": 1}
    assert campaign.ingest(_labels({"r0": 0.4}))["unchanged"] == 1
    without_cost = _labels({"r0": 0.4})
    without_cost["cost"] = pd.array([pd.NA], dtype="Float64")
    assert campaign.ingest(without_cost)["unchanged"] == 1  # a known cost is not erased
    with pytest.raises(CampaignError, match="differ from what was ingested before"):
        campaign.ingest(_labels({"r0": 0.7}))
    assert campaign.labels().loc["r0", "value"] == 0.4
    campaign.ingest(_labels({"r0": 0.7}), revise="lower magnetic solution found")
    assert campaign.labels().loc["r0", "value"] == 0.7
    assert read_table(campaign.folder / "labels" / "0001.csv").loc["r0", "value"] == 0.4
    assert campaign.journal()[-1]["details"]["reason"] == "lower magnetic solution found"
    with pytest.raises(CampaignError, match="not chosen by any round"):
        campaign.ingest(_labels({"r7": 0.4}))


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("id,outcome,value\nr0,accepted,0.4\n", "the unit must be eV"),
        ("id,outcome,value,unit\nr0,accepted,,eV\n", "accepted without a value"),
        ("id,outcome,value,unit\nr0,accepted,low,eV\n", "value is not a number"),
        ("id,outcome\nr0,excluded\n", "excluded without a reason"),
        ("id,outcome,value,reason\nr0,excluded,0,failed\n", "excluded, but it has a value"),
        ("id,outcome,reason\nr0,failed,x\n", "outcome is accepted or excluded"),
        ("id,outcome,reason,cost,cost_unit\nr0,excluded,x,5,hours\n", "cost_unit core-hours"),
        ("id,outcome,reason\nr0,excluded,x\nr0,excluded,x\n", "no id may occur twice"),
        ("id,gap\nr0,0.3\n", "the columns are id, outcome"),
    ],
)
def test_a_label_file_is_checked_before_anything_is_written(tmp_path, text, problem):
    path = tmp_path / "labels.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(CampaignError, match=problem):
        labels_from_file(path, "eV", "core-hours")


def test_labels_come_from_the_dft_tables_and_undecided_runs_stay_open(config):
    from mofsift.dft import results

    campaign = _new(config)
    campaign.select()
    rows = [
        {"id": "r0", "dft_label_accepted": True, "dft_label_gap": 0.31, "dft_label_run": "afm"},
        {"id": "r1", "dft_label_category": "undetermined"},
    ]
    rows[0]["dft_label_category"] = "accepted"
    rows.append({**rows[0], "id": "r7"})  # prepared outside the campaign
    results.write(
        results.frame(rows, results.LABEL_TYPES), config.parent / "work" / "dft" / results.LABELS_NAME
    )
    out = _run("ingest", campaign.folder)
    assert "1 outcome(s) added" in out and "no decision yet: r1" in out
    assert "not chosen by this campaign: r7" in out
    label = campaign.labels().loc["r0"]
    assert label["value"] == 0.31 and label["source"] == "dft parse, run afm"
    assert pd.isna(label["cost"])  # not known, so not zero
    assert campaign.open_records() == ["r1"]


# --------------------------------------------------------------- integrity
def test_a_changed_file_is_found_and_stops_the_campaign(config):
    campaign = _new(config)
    done = campaign.select()
    path = done.folder / "pool.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("0.1", "0.9", 1), encoding="utf-8")
    assert campaign.problems() == ["rounds/001/pool.csv changed after step 2 (select) wrote it"]
    assert "CHANGED: rounds/001/pool.csv" in _run("status", campaign.folder, code=1)
    with pytest.raises(CampaignError, match="the campaign folder was changed"):
        campaign.ingest(_labels({"r0": 0.4}))


def test_the_last_line_of_the_journal_is_protected_too(config):
    campaign = _new(config)
    campaign.select()
    campaign.ingest(_labels({"r0": 0.4}))
    path = campaign.folder / "journal.jsonl"
    whole = path.read_text(encoding="utf-8")
    lines = whole.splitlines(keepends=True)
    for text in ("".join(lines[:-1]), whole.replace('"added": 1', '"added": 9')):
        path.write_text(text, encoding="utf-8")
        assert campaign.problems() == ["journal.jsonl: its last line was changed or removed"]
        assert "CHANGED" in _run("status", campaign.folder, code=1)
    path.write_text(whole[:-20], encoding="utf-8")  # a step that was interrupted while writing
    assert "delete the incomplete line" in _run("status", campaign.folder, code=1)


def test_a_missing_file_is_reported_and_not_a_traceback(config):
    campaign = _new(config)
    done = campaign.select()
    campaign.ingest(_labels({"r0": 0.4}))
    for path in (campaign.folder / "labels" / "0001.csv", done.folder / "snapshot.json"):
        content = path.read_bytes()
        path.unlink()
        assert "is missing (written by step" in _run("status", campaign.folder, code=1)
        assert "the campaign folder was changed" in _run("report", campaign.folder, code=1)
        path.write_bytes(content)
    assert "every recorded file is unchanged" in _run("status", campaign.folder)


def test_a_reason_may_hold_any_character(config):
    campaign = _new(config)
    _run("stop", campaign.folder, "--reason", "done\u2028really\x85\nyes")
    assert campaign.reached() == ["stopped by the user: done\u2028really\x85\nyes"]
    assert campaign.problems() == []


def test_a_line_removed_from_the_journal_is_found(config):
    campaign = _new(config)
    campaign.select()
    campaign.ingest(_labels({"r0": 0.4}))
    path = campaign.folder / "journal.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text(lines[0] + lines[2], encoding="utf-8")
    assert "journal.jsonl: line 2 does not follow the line before it" in campaign.problems()


# -------------------------------------------------------------- stop rules
def test_stopping_rules_count_failed_calculations_and_can_be_passed_only_with_a_reason(config):
    campaign = _new(config, stop={"max_cost": 20})
    campaign.select()
    campaign.ingest(_labels({"r0": 0.4, "r1": "collapse"}))  # 10 each, one of them a failure
    assert campaign.reached() == ["max_cost: 20 of 20 core-hours (known costs)"]
    with pytest.raises(CampaignError, match="a stopping rule holds"):
        campaign.select()
    done = campaign.select(ignore_stop="extension granted")
    assert done.snapshot["stop_ignored"]["reason"] == "extension granted"


def test_the_user_can_stop_a_campaign_and_calculations_are_counted_with_the_failures(config):
    campaign = _new(config, stop={"max_calculations": 2})
    campaign.select()
    campaign.ingest(_labels({"r0": "collapse", "r1": "wall time"}))
    assert campaign.reached() == ["max_calculations: 2 of 2 records with an outcome"]
    _run("stop", campaign.folder, "--reason", "answer found")
    assert campaign.reached()[0] == "stopped by the user: answer found"
    assert "stopped by the user" in _run("select", campaign.folder, code=1)


def test_a_cost_limit_that_cannot_be_judged_is_said(config):
    campaign = _new(config, stop={"max_cost": 5})
    campaign.select()
    new = _labels({"r0": 0.4, "r1": 0.5})
    new["cost"] = pd.array([pd.NA, pd.NA], dtype="Float64")
    campaign.ingest(new)
    assert "max_cost cannot be judged: 2 of 2 outcome(s)" in _run("status", campaign.folder)


def test_hits_are_accepted_labels_that_meet_the_condition(config):
    campaign = _new(config, hit="value < 0.5", stop={"target_hits": 1})
    campaign.select()
    campaign.ingest(_labels({"r0": 0.8, "r1": "collapse"}))
    assert campaign.reached() == []
    campaign.ingest(_labels({"r0": 0.3}), revise="other spin state")
    assert campaign.reached() == ["target_hits: 1 of 1 (value < 0.5)"]


@pytest.mark.parametrize(
    ("options", "problem"),
    [
        ({"stop": {"target_hits": 2}}, "needs --hit"),
        ({"stop": {"max_cost": -1}}, "positive number: max_cost"),
        ({"hit": "gap < 0.5"}, 'the name "value"'),
        ({"hit": "value <"}, "--hit"),
    ],
)
def test_a_campaign_with_an_invalid_rule_is_not_created(config, options, problem):
    with pytest.raises(CampaignError, match=problem):
        _new(config, **options)
    assert not (config.parent / "camp").exists()


# ------------------------------------------------------- report and models
def test_the_report_counts_failures_in_the_cost_and_says_what_is_unknown(config):
    campaign = _new(config, hit="value < 0.5")
    campaign.select()
    new = _labels({"r0": 0.4, "r1": "collapse"})
    new.loc["r0", "cost"] = pd.NA
    campaign.ingest(new)
    report = build_report(campaign)
    total = report["total"]
    assert (total["accepted"], total["excluded"], total["hits"]) == (1, 1, 1)
    assert total["cost_known"] == total["cost_of_excluded"] == 10 and total["records_with_unknown_cost"] == 1
    assert total["excluded_by_category"] == {"timeout": 1}
    text = report_text(report)
    assert "10 core-hours (without 1 record(s) of unknown cost)" in text
    assert "not estimates for the pool" in text


def test_retraining_keeps_the_first_model_and_compares_on_unseen_labels_only(tmp_path):
    pytest.importorskip("sklearn")
    from predict_helpers import SMALL_MODEL, TARGET, synthetic_table

    labelled = synthetic_table(60, seed=3, unlabelled=0)
    truth = labelled[TARGET]
    pool = labelled.drop(columns=[TARGET])
    pool["filter_pass"] = pd.array([True] * 60, dtype="boolean")
    pool["xtb_gap"] = pd.array(range(60), dtype="Float64")
    write_table(pool, tmp_path / "work" / "05_filter.csv")
    base = synthetic_table(40, seed=9, unlabelled=0)
    base.index = pd.Index([f"base{i}" for i in range(40)], name="id")
    write_table(base, tmp_path / "base.csv")
    spec = tmp_path / "spec.yaml"
    content = {"table": "base.csv", "target": {"column": TARGET, "unit": "eV"}, "model": SMALL_MODEL}
    spec.write_text(yaml.safe_dump(content), encoding="utf-8")
    _write_config(tmp_path / "run.yaml", {**SELECT, "batch_size": 12})

    campaign = _new(tmp_path / "run.yaml")
    for number in (1, 2, 3):
        batch = campaign.select().batch
        if number < 3:
            assert f"model {number:03d}" in _run("update", campaign.folder, "--spec", spec)
        campaign.ingest(_labels({r: float(truth[r]) for r in batch}))
    first, second = (
        json.loads((campaign.folder / "models" / n / "model.json").read_text(encoding="utf-8"))
        for n in ("001", "002")
    )
    assert first["campaign_labels"] == {"training": [], "calibration": []}
    assert len(second["campaign_labels"]["training"]) == 12 and second["campaign_labels_not_used"] == []
    training = read_table(campaign.folder / "models" / "002" / "training_table.csv")
    assert len(training) == 52 and training.loc["s000", TARGET] == pytest.approx(truth["s000"])
    compared = build_report(campaign)["model_comparison"]
    # 36 labels are known; the 12 the second model was trained with are left out
    assert compared["frozen"] == "001" and compared["models"]["002"]["n"] == 24
    assert "model 002 minus frozen 001" in report_text(build_report(campaign))
    spec.write_text(yaml.safe_dump({**content, "output": "m"}), encoding="utf-8")
    assert "remove 'output'" in _run("update", campaign.folder, "--spec", spec, code=1)
    assert not (campaign.folder / "models" / "003").exists() and campaign.problems() == []


def _retraining(tmp_path, pool, truth, batches):
    """A campaign over ``pool`` with a model after round 0 and after round 1; returns its report."""
    from predict_helpers import SMALL_MODEL, TARGET, synthetic_table

    base = synthetic_table(40, seed=9, unlabelled=0)
    base.index = pd.Index([f"base{i}" for i in range(40)], name="id")
    write_table(base, tmp_path / "base.csv")
    content = {"table": "base.csv", "target": {"column": TARGET, "unit": "eV"}, "model": SMALL_MODEL}
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")
    _write_config(tmp_path / "run.yaml", {**SELECT, "batch_size": 12})
    campaign = None
    for number, rows in enumerate(batches):
        write_table(pool.loc[rows], tmp_path / "work" / "05_filter.csv")
        campaign = campaign or _new(tmp_path / "run.yaml")
        batch = campaign.select().batch
        if number < 2:
            _run("update", campaign.folder, "--spec", tmp_path / "spec.yaml")
        campaign.ingest(_labels({r: float(truth[r]) for r in batch}))
    return build_report(campaign)


def _labelled_pool(n):
    from predict_helpers import TARGET, synthetic_table

    table = synthetic_table(n, seed=3, unlabelled=0)
    table["filter_pass"] = pd.array([True] * n, dtype="boolean")
    table["xtb_gap"] = pd.array(range(n), dtype="Float64")
    return table.drop(columns=[TARGET]), table[TARGET]


def test_a_label_of_a_structure_seen_under_another_id_is_not_unseen(tmp_path):
    pytest.importorskip("sklearn")
    pool, truth = _labelled_pool(24)
    twins, same = pool.iloc[:12].copy(), truth.iloc[:12].copy()
    twins.index = same.index = pd.Index([f"twin{i:02d}" for i in range(12)], name="id")
    twins["xtb_gap"] += 100.0  # chosen in the third round, under other record IDs
    pool, truth = pd.concat([pool, twins]), pd.concat([truth, same])
    report = _retraining(tmp_path, pool, truth, [list(pool.index)] * 3)
    # 36 labels: 12 trained on, 12 with the same structures, 12 really unseen
    assert report["model_comparison"]["models"]["002"]["labels_unseen"] == 12


def test_records_that_were_not_in_the_pool_of_a_model_are_predicted_for_the_report(tmp_path):
    pytest.importorskip("sklearn")
    pool, truth = _labelled_pool(36)
    ids = list(pool.index)
    report = _retraining(tmp_path, pool, truth, [ids[:12], ids[:24], ids])
    found = report["model_comparison"]["models"]["002"]
    assert found["labels_unseen"] == found["n"] == 24 and found["labels_without_a_prediction"] == 0


def test_labels_whose_rows_lack_a_feature_are_not_counted_as_used(tmp_path):
    pytest.importorskip("sklearn")
    from predict_helpers import SMALL_MODEL, TARGET, synthetic_table

    pool, truth = _labelled_pool(24)
    pool["pld"] = pd.array([pd.NA] * 6 + [5.0] * 18, dtype="Float64")
    base = synthetic_table(40, seed=9, unlabelled=0)
    base.index = pd.Index([f"base{i}" for i in range(40)], name="id")
    write_table(base, tmp_path / "base.csv")
    write_table(pool, tmp_path / "work" / "05_filter.csv")
    content = {"table": "base.csv", "target": {"column": TARGET, "unit": "eV"}, "model": SMALL_MODEL}
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")
    _write_config(tmp_path / "run.yaml", {**SELECT, "batch_size": 6})
    campaign = _new(tmp_path / "run.yaml")
    campaign.ingest(_labels({r: float(truth[r]) for r in campaign.select().batch}))  # the six without pld
    out = _run("update", campaign.folder, "--spec", tmp_path / "spec.yaml", code=1)
    assert "none of the 6 accepted label(s) can be used" in out
    campaign.ingest(_labels({r: float(truth[r]) for r in campaign.select().batch}))
    out = _run("update", campaign.folder, "--spec", tmp_path / "spec.yaml")
    assert "6 label(s) of the campaign for training, 0 for calibration" in out
    assert "not used, a feature is missing: s000, s001" in out


# ----------------------------------------------------------------- command
def test_the_commands_and_their_exit_codes(config, tmp_path):
    folder = tmp_path / "c"
    _run("init", config, folder, "--hit", "value < 0.5", "--max-rounds", "1")
    assert "exists and is not empty" in _run("init", config, folder, code=1)
    assert "round 1: 2 of 8 chosen" in _run("select", folder)
    path = tmp_path / "labels.csv"
    path.write_text(
        "id,outcome,value,unit,reason,cost,cost_unit\n"
        "r0,accepted,0.2,eV,,100,core-hours\nr1,excluded,,,sheared,80,core-hours\n",
        encoding="utf-8",
    )
    assert "2 outcome(s) added" in _run("ingest", folder, "--labels", path)
    assert "max_rounds: 1 of 1 rounds" in _run("select", folder, code=1)
    assert "every recorded file is unchanged" in _run("status", folder)
    out = _run("report", folder, "--out", tmp_path / "report.json")
    assert "total: 2 chosen, 1 accepted, 1 hit(s), 1 excluded, 0 open; 180 core-hours" in out
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["total"]["cost_known"] == 180
    assert "no chosen record is waiting" in _run("prepare", folder, code=1)
    assert "is not a campaign folder" in _run("status", tmp_path, code=1)
    _write_config(config, {**SELECT, "strategy": "no_such_rule"})
    _run("select", folder, "--ignore-stop", "x", code=2)


def test_no_campaign_code_can_start_a_program():
    from pathlib import Path

    import mofsift.campaign as package

    for path in Path(package.__file__).parent.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not any(word in text for word in ("subprocess", "os.system", "sbatch", "Popen")), path.name
