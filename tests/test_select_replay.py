"""The replay of the historical batch selections (``benchmarks/mof45/replay_selection.py``).

The logic is tested on a **synthetic** archive written here: invented candidates, invented
predictions, and batches chosen by a transcription of the selection of the reference study
(``select_helpers``). Nothing in it is a result of the study. The replay of the real archive is
behind the marker ``reference`` and is compared with the committed result file.
"""

from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path

import pytest

from bench_helpers import ROOT, git, import_mof45, reference_checkout
from select_helpers import RULES, write_archive, write_csv

replay_selection = importlib.import_module("replay_selection")  # bench_helpers put its folder on the path

RESULT = ROOT / "docs" / "data" / replay_selection.RESULT_NAME


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def archive(tmp_path):
    root = tmp_path / "reference"
    return root, write_archive(root)


def test_the_synthetic_archive_is_replayed_exactly_and_the_source_is_not_touched(archive, tmp_path):
    root, batches = archive
    before = _files(root)
    result = replay_selection.replay(import_mof45.open_source(root, worktree=True))
    assert _files(root) == before
    assert result["reproduced"] is True and result["strategy"] == "mofal_acquisition"
    assert [found["archived_batch"] for found in result["iterations"]] == batches
    for found, rule in zip(result["iterations"], RULES, strict=True):
        for part in (found["from_ranking"], found["from_predictions"]):
            assert part["pool_identical"] and part["order_identical"] and part["batch_identical"]
            assert part["batch_if_different"] is None
            assert part["scores_identical"] == part["scores_compared"] == found["eligible_recorded"]
            assert part["score_max_abs_difference"] == 0.0
            assert part["archived_selection_rank_is_the_batch_order"]
        assert found["not_yet_computed"] == found["not_yet_computed_recorded"]
        assert found["from_predictions"]["eligible_rows"] == found["eligible_recorded"]
        assert found["forced"] == rule["forced"] and found["labels_per_net"] == rule["labels"]
        assert found["ties_in_archived_ranking"]["rows_sharing_a_score"] == 0
        assert found["labels_per_net_from_training_labels"] is None  # the file is not in this archive
        assert found["batch_rows_in_the_present_dft_table"] is None  # nor is a DFT table
    assert [found["already_computed"] for found in result["iterations"]] == [0, 6, 10]
    # the pool of the second iteration is smaller than what was not yet computed: the rules act
    second = result["iterations"][1]
    assert second["eligibility_conditions"] == 4 and second["eligible_recorded"] < second["not_yet_computed"]
    assert set(result["iterations"][0]["net_cap_that_reproduces"]) == {"2", "3", "4", "5", "none"}
    assert result["iterations"][0]["net_cap_that_reproduces"]["3"] is True
    assert "net_cap_that_reproduces" not in second

    out = tmp_path / "out"
    assert replay_selection.main(["--source", str(root), "--worktree", "--out", str(out)]) == 0
    assert (out / replay_selection.RESULT_NAME).read_text(encoding="utf-8") == import_mof45.to_json(result)
    assert _files(root) == before


def test_the_conditions_of_an_iteration_are_written_in_the_filter_language():
    rules = {
        "exclude_family": ["M3(CO2)6"],
        "exclude_combo": ["M2(CO2)4-paddlewheel:cds:Zn"],
        "max_atoms": 160,
    }
    assert replay_selection.eligibility(rules, ["a__b", "c__d"]) == [
        "id not in ['a__b', 'c__d']",
        "node_family not in ['M3(CO2)6']",
        "not (node_family == 'M2(CO2)4-paddlewheel' and topology == 'cds' and metal == 'Zn')",
        "n_atoms <= 160",
    ]
    assert replay_selection.eligibility({"max_atoms": None}, []) == []
    with pytest.raises(import_mof45.BenchmarkError, match="cannot write"):
        replay_selection.eligibility({"exclude_family": ["it's"]}, [])


def _edit(path: Path, change) -> None:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    change(rows)
    write_csv(path, list(rows[0]), rows)


def test_a_batch_that_differs_is_reported_and_the_command_fails(archive, capsys):
    root, batches = archive

    def swap(rows):
        rows[1]["name"], rows[2]["name"] = rows[2]["name"], rows[1]["name"]

    _edit(root / "data/al/iter1/selected_batch.csv", swap)
    result = replay_selection.replay(import_mof45.open_source(root, worktree=True))
    first, second, third = result["iterations"]
    assert first["reproduced"] and not second["reproduced"] and not result["reproduced"]
    assert second["from_ranking"]["batch_identical"] is False
    assert second["from_ranking"]["batch_if_different"] == batches[1]  # what the rule gives
    assert second["from_ranking"]["order_identical"] and second["from_ranking"]["pool_identical"]
    assert third["reproduced"]  # the same frameworks were computed, in whatever order
    assert replay_selection.main(["--source", str(root), "--worktree"]) == 1
    assert "NOT reproduced" in capsys.readouterr().err


def test_a_pool_or_a_score_that_differs_is_reported(archive):
    root, _ = archive

    def drop_last(rows):
        rows.pop()

    _edit(root / "data/al/iter2/acquisition_ranking.csv", drop_last)

    def move_score(rows):
        rows[0]["acquisition_score"] = repr(float(rows[0]["acquisition_score"]) + 0.25)

    _edit(root / "data/al/iter0/acquisition_ranking.csv", move_score)
    result = replay_selection.replay(import_mof45.open_source(root, worktree=True))
    first, _, third = result["iterations"]
    # the archived file is no longer sorted: its first row has a score that the rule does not give
    assert first["from_ranking"]["score_max_abs_difference"] == 0.25
    assert first["from_ranking"]["scores_identical"] == first["from_ranking"]["scores_compared"] - 1
    assert first["ties_in_archived_ranking"]["file_sorted_by_score"] is False
    assert third["from_predictions"]["pool_identical"] is False and not third["reproduced"]
    assert third["from_ranking"]["pool_identical"] is True  # that replay only knows the edited file


def test_tied_scores_in_an_archived_ranking_are_counted(archive):
    root, _ = archive

    def tie(rows):
        rows[5]["acquisition_score"] = rows[4]["acquisition_score"]

    _edit(root / "data/al/iter0/acquisition_ranking.csv", tie)
    result = replay_selection.replay(import_mof45.open_source(root, worktree=True))
    ties = result["iterations"][0]["ties_in_archived_ranking"]
    assert ties["rows_sharing_a_score"] == 1 and ties["smallest_difference_between_two_scores"] == 0.0


def test_numbers_of_the_archive_are_read_digit_for_digit(tmp_path):
    root = tmp_path / "tree"
    values = [0.1 + 0.2, 1e-17, 123456789.12345679, -0.2577718842445051]
    write_csv(root / "t.csv", ["name", "x", "flag", "text"], [
        {"name": f"n{i}", "x": v, "flag": i % 2 == 0, "text": "M3(CO2)6"} for i, v in enumerate(values)
    ])  # fmt: skip
    frame = replay_selection.read_frame(import_mof45.open_source(root, worktree=True), "t.csv")
    assert frame["x"].tolist() == values and str(frame["flag"].dtype) == "boolean"
    assert frame["text"].tolist() == ["M3(CO2)6"] * 4 and frame.index.name == "id"


def test_the_committed_result_says_what_the_documentation_says():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    assert result["reproduced"] is True and result["source"]["commit"] == import_mof45.DEFAULT_COMMIT
    assert [len(found["archived_batch"]) for found in result["iterations"]] == [11, 8, 8]
    assert [len(found["forced"]) for found in result["iterations"]] == [2, 1, 0]
    assert [found["from_predictions"]["eligible_rows"] for found in result["iterations"]] == [131, 42, 26]
    assert [found["not_yet_computed"] for found in result["iterations"]] == [131, 120, 112]
    for found in result["iterations"]:
        assert found["ties_in_archived_ranking"]["rows_sharing_a_score"] == 0
        assert found["from_ranking"]["score_max_abs_difference"] == 0.0
        assert found["from_predictions"]["score_max_abs_difference"] < 1e-15
        assert found["batch_rows_in_the_present_dft_table"] == found["batch_size"]
    assert result["iterations"][0]["net_cap_that_reproduces"] == {
        "2": False,
        "3": True,
        "4": True,
        "5": True,
        "none": True,
    }
    page = (ROOT / "docs" / "candidate-selection.md").read_text(encoding="utf-8")
    assert replay_selection.markdown_table(result) in page


@pytest.mark.reference
def test_the_replay_of_the_reference_reproduces_the_three_batches_and_the_committed_result(tmp_path):
    checkout = reference_checkout()
    assert replay_selection.main(["--source", str(checkout), "--out", str(tmp_path)]) == 0
    assert (tmp_path / replay_selection.RESULT_NAME).read_bytes() == RESULT.read_bytes()
    assert git(checkout, "status", "--short", "--ignored") == ""


@pytest.mark.reference
def test_the_replay_holds_at_the_head_of_the_reference_and_the_label_counts_agree():
    checkout = reference_checkout()
    result = replay_selection.replay(import_mof45.open_source(checkout, "HEAD"))
    assert result["reproduced"] is True
    for found in result["iterations"][1:]:  # training_labels.csv was added after tag v1.1
        assert found["labels_per_net_from_training_labels"] == found["labels_per_net"]
    assert git(checkout, "status", "--short", "--ignored") == ""
