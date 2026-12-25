"""The retrospective evaluation of archived surrogate predictions.

The script is ``benchmarks/mof45/surrogate_evaluation.py``.

The logic is tested on a **synthetic** archive written here: invented frameworks, gaps and
predictions with errors chosen so that every expected number can be worked out by hand. Nothing
in it is a result of the study. The page ``docs/uncertainty.md`` is compared with the committed
result file; the run on the real archive is behind the marker ``reference``.
"""

from __future__ import annotations

import json
import sys

import pytest

from bench_helpers import BENCH, ROOT, git, import_mof45, reference_checkout

if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import surrogate_evaluation as S

PAGE = ROOT / "docs" / "uncertainty.md"
RESULT = ROOT / "docs" / "data" / S.RESULT_NAME
N = 14
GAPS = [0.125 * (i + 1) for i in range(N)]  # 0.125 ... 1.75 eV: exact in binary, and so are the errors
NAMES = [f"net{i % 2}__{'Aa' if i % 2 == 0 else 'Bb'}-N{i}__L" for i in range(N)]


def _manifest():
    frameworks = [
        {
            "id": name,
            "split": "iteration_0",
            "metal": "Aa" if i % 2 == 0 else "Bb",
            "topology": f"net{i % 2}",
            "linker": "L",
            "label": {"accepted": True, "gap_eV": GAPS[i], "run_kind": "sibling" if i >= 12 else "primary"},
        }
        for i, name in enumerate(NAMES)
    ]
    frameworks.append(
        {
            "id": "net0__Aa-N99__L",
            "split": "iteration_0",
            "metal": "Aa",
            "topology": "net0",
            "linker": "L",
            "label": {"accepted": False, "gap_eV": None, "run_kind": None},
        }
    )
    return {
        "source": {"commit": "synthetic"},
        "attribution": {
            "title": "synthetic",
            "authors": ["nobody"],
            "citation_request": "none",
            "repository": "none",
            "licence_of_data": "none",
        },
        "frameworks": frameworks,
    }


def _write_archive(root, *, trained=((), (0, 1), (0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5)), half_error=(1,)):
    """Predictions of four models for 16 candidates, and the training labels of the models 1 to 3.

    Model 0 is 0.25 eV off on every label (too large on even rows, too small on odd rows). The
    models listed in ``half_error`` are 0.125 eV off on the labels they were not trained on; the
    others equal model 0. A model reproduces its training labels. The first 4 frameworks are
    flagged out of domain; the spread is 0.1875 eV for the first 7 labels and 0.375 eV for the rest.
    """
    for k in range(4):
        folder = root / "data" / "al" / f"iter{k}"
        folder.mkdir(parents=True)
        lines = ["name,mu,sigma_seed,sigma_tree,is_ood,ood_reasons,iteration"]
        for i, name in enumerate(NAMES):
            sign = 1 if i % 2 == 0 else -1
            error = 0.0 if i in trained[k] else (0.125 if k in half_error else 0.25)
            spread = 0.1875 if i < 7 else 0.375
            reason = "density<0.58" if i < 4 else ""
            lines.append(f"{name},{GAPS[i] + sign * error!r},0.01,{spread},{i < 4},{reason},{k}")
        lines += ["net0__Aa-N99__L,0.5,0.01,0.2,False,,0", "net1__Bb-N98__L,0.6,0.01,0.2,True,density<0.58,0"]
        (folder / "predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if k:
            rows = ["name,iteration,gap_eV", *(f"{NAMES[i]},0,{GAPS[i]}" for i in trained[k])]
            (folder / "training_labels.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


@pytest.fixture
def archive(tmp_path):
    return _write_archive(tmp_path / "reference")


def _analyse(root, **options):
    tree = import_mof45.open_source(root, None, worktree=True)
    return S.analyse(_manifest(), tree, n_resamples=200, **options)


# ------------------------------------------------------------- synthetic
def test_counts_and_the_labels_each_model_had_not_seen(archive):
    result = _analyse(archive)
    counts = result["counts"]
    assert counts["accepted_labels"] == 14 and counts["candidates_with_a_prediction"] == 16
    assert counts["labels_from_a_spin_sibling_run"] == 2 and counts["labels_by_metal"] == {"Aa": 7, "Bb": 7}
    assert counts["training_labels_per_model"] == {"iter0": 0, "iter1": 2, "iter2": 6, "iter3": 6}
    assert counts["labels_not_in_training_per_model"] == {"iter0": 14, "iter1": 12, "iter2": 8, "iter3": 8}
    assert counts["labels_flagged_out_of_domain"] == 4 and counts["applicability_flags_equal_in_all_models"]
    assert counts["labels_below_0.1_eV"] == 0
    assert [row["first_model_trained_on_it"] for row in result["labels"][:7]] == [1, 1, 2, 2, 2, 2, None]
    assert result["files"][0]["path"] == "data/al/iter0/predictions.csv" and len(result["files"]) == 7
    assert result["source"]["read_from"] == "working tree"


def test_errors_worked_out_by_hand(archive):
    models = _analyse(archive)["models"]
    first = models["iter0"]["not_in_training"]
    # every label is 0.25 eV off, seven too large and seven too small
    assert first["n"] == 14 and first["mae"] == {"value": 0.25, "ci_low": 0.25, "ci_high": 0.25}
    assert first["signed_error"]["value"] == 0.0 and first["rmse"]["value"] == 0.25
    second = models["iter1"]
    assert second["n_training_labels"] == 2 and second["not_in_training"]["n"] == 12
    assert second["not_in_training"]["mae"]["value"] == 0.125
    # on all 14 labels the retrained model reproduces two of them: (12 * 0.125 + 2 * 0) / 14
    assert second["all_labels"]["n_in_training_of_this_model"] == 2
    assert second["all_labels"]["mae"]["value"] == pytest.approx(1.5 / 14, abs=1e-4)
    # eight labels are fewer than ten: the statistic is refused, with its size
    assert models["iter2"]["not_in_training"] == {
        "n": 8,
        "n_without": 0,
        "refused": "n = 8 is below the minimum of 10 rows",
    }
    assert _analyse(archive, min_rows=8)["models"]["iter2"]["not_in_training"]["mae"]["value"] == 0.25


def test_frozen_against_retrained_on_the_same_rows(archive):
    result = _analyse(archive)
    block = result["frozen_against_retrained"]["iter1"]
    unseen = block["labels_neither_model_had_seen"]
    assert unseen["n"] == 12 and unseen["frozen_iter0"]["mae"]["value"] == 0.25
    assert unseen["retrained"]["mae"]["value"] == 0.125
    difference = unseen["absolute_error_retrained_minus_frozen"]
    assert difference["value"] == -0.125 and difference["interval_excludes_zero"] is True
    together = unseen["interval_for_all_comparisons_together"]
    assert together["comparisons"] == 3 and together["level"] == 0.9833 and together["interval_excludes_zero"]
    assert unseen["labels_on_which_the_retrained_model_is_closer"]["k"] == 12
    everything = block["all_labels"]
    assert everything["n"] == 14 and everything["n_in_training_of_the_retrained_model"] == 2
    assert "trained on 2 of these 14 labels" in everything["note"]
    # the other two retrained models leave fewer than ten unseen labels: nothing is computed, nothing claimed
    later = result["frozen_against_retrained"]["iter2"]["labels_neither_model_had_seen"]
    assert "refused" in later["absolute_error_retrained_minus_frozen"]
    assert later["interval_for_all_comparisons_together"] is None
    statement = next(s for s in result["statements"] if s.startswith("Retraining:"))
    assert (
        "of the 1 retrained model(s) differs from that of the frozen model by -0.125 to -0.125 eV"
        in statement
    )
    assert "at most 50 % of the error of the frozen model" in statement
    assert "closer to the label on 12 of 12 labels" in statement
    assert "For 1 of them the interval that allows for the 3 comparisons excludes zero" in statement


def test_no_claim_when_the_retrained_model_is_not_better(tmp_path):
    """The retrained models predict what the frozen model predicts: the result has to say so."""
    same = _write_archive(tmp_path / "same", half_error=())
    result = _analyse(same)
    difference = result["frozen_against_retrained"]["iter1"]["labels_neither_model_had_seen"]
    assert difference["absolute_error_retrained_minus_frozen"]["value"] == 0.0
    assert difference["absolute_error_retrained_minus_frozen"]["interval_excludes_zero"] is False
    statement = next(s for s in result["statements"] if s.startswith("Retraining:"))
    assert statement.endswith(
        "none excludes zero: these data do not show that retraining with the DFT labels improved the "
        "surrogate."
    )
    assert "no difference shown" in result["statements"][0]
    # on all labels the retrained model still looks better, because it reproduces what it was trained on
    everything = result["frozen_against_retrained"]["iter1"]["all_labels"]
    assert everything["absolute_error_retrained_minus_frozen"]["value"] < 0

    nothing = _analyse(same, min_rows=13)  # then no comparison at all can be computed
    assert any("say nothing on whether retraining helped" in s for s in nothing["statements"])


def test_spread_applicability_and_baselines(archive):
    models = _analyse(archive)["models"]
    spread = models["iter0"]["spread"]["sigma_tree"]
    # errors 0.25: beyond one spread of 0.1875 (7 labels), within one of 0.375 (7 labels), all within two
    assert [w["k"] for w in spread["within"]] == [7, 14] and spread["n"] == 14
    assert spread["spearman_spread_vs_absolute_error"]["value"] is None  # the errors are all equal
    assert models["iter0"]["spread"]["sigma_seed"]["within"][0]["k"] == 0
    domain = models["iter0"]["applicability"]
    assert domain["inside"]["n"] == 10 and domain["inside"]["mae"]["value"] == 0.25
    assert domain["outside"] == {"n": 4, "n_without": 0, "refused": "n = 4 is below the minimum of 10 rows"}
    assert domain["mae_outside_minus_inside"]["refused"] == "a group has fewer than 10 labels"
    assert (domain["n_flagged_among_all_candidates"], domain["n_candidates"]) == (5, 16)

    assert list(models["iter0"]["baselines"]) == ["mean_of_the_evaluated_labels"]  # nothing was known then
    known = models["iter1"]["baselines"]
    assert list(known) == [
        "mean_of_the_evaluated_labels",
        "mean_of_labels_known_then",
        "metal_mean_of_labels_known_then",
    ]
    # labels 0.125 and 0.25 were known: their mean 0.1875 against the gaps 0.375 ... 1.75 (mean 1.0625)
    assert known["mean_of_labels_known_then"]["baseline"]["mae"]["value"] == 0.875
    assert known["mean_of_labels_known_then"]["baseline"]["signed_error"]["value"] == -0.875
    # per metal: 0.125 for the even rows (mean gap 1.0), 0.25 for the odd rows (mean gap 1.125)
    assert known["metal_mean_of_labels_known_then"]["baseline"]["mae"]["value"] == 0.875
    difference = known["mean_of_labels_known_then"]["absolute_error_model_minus_baseline"]
    assert difference["value"] == 0.125 - 0.875 and difference["interval_excludes_zero"]
    low = models["iter0"]["low_gap"][0]
    # below 0.5 eV: labels 0.125, 0.25, 0.375, predicted 0.375, 0.0, 0.625; the label 0.5 is predicted 0.25
    assert (low["threshold"], low["n_positive"], low["tp"], low["fp"], low["fn"]) == (0.5, 3, 2, 1, 1)


def test_subsets_and_the_optional_pool_table(archive):
    result = _analyse(archive)
    subsets = result["subsets_of_the_frozen_model"]
    assert (
        subsets["label_from_the_primary_run"]["n"] == 12
        and "refused" in subsets["label_from_a_spin_sibling_run"]
    )
    assert subsets["gap_below_0.1_eV"]["n"] == 0 and subsets["gap_at_least_0.1_eV"]["n"] == 14
    assert {m: r["n"] for m, r in subsets["by_metal"].items()} == {"Aa": 7, "Bb": 7}
    assert result["pool_completion"] is None and "QMOF" in result["baseline_not_available"]

    folder = archive / "data" / "al" / "pool_completion"
    folder.mkdir()
    rows = ["name,qmof_metal_median", *(f"{NAMES[i]},{GAPS[i]}" for i in range(2, 14))]
    (folder / "predictions_before_dft.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pool = _analyse(archive)["pool_completion"]
    assert pool["n"] == 12 and pool["baseline"]["mae"]["value"] == 0.0
    assert pool["absolute_error_model_minus_baseline"]["value"] > 0  # this invented baseline is exact


def test_an_archive_that_contradicts_the_manifest_is_refused(tmp_path):
    root = _write_archive(tmp_path / "a")
    path = root / "data" / "al" / "iter1" / "training_labels.csv"
    path.write_text(f"name,iteration,gap_eV\n{NAMES[0]},0,0.9\n", encoding="utf-8")
    with pytest.raises(import_mof45.BenchmarkError, match="training label\\(s\\) differ from the manifest"):
        _analyse(root)
    path.write_text("name,iteration,gap_eV\nnet0__Aa-N99__L,0,0.5\n", encoding="utf-8")
    with pytest.raises(import_mof45.BenchmarkError, match="not accepted labels of the manifest"):
        _analyse(root)
    root = _write_archive(tmp_path / "b")
    path = root / "data" / "al" / "iter2" / "predictions.csv"
    path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[:5]) + "\n", encoding="utf-8")
    with pytest.raises(import_mof45.BenchmarkError, match="iteration 2: no archived prediction for"):
        _analyse(root)
    path.write_text("name,mu,sigma_seed,sigma_tree,is_ood\nx,1,0.1,0.1,maybe\n", encoding="utf-8")
    with pytest.raises(import_mof45.BenchmarkError, match="is_ood of x is 'maybe'"):
        _analyse(root)


def test_the_script_writes_the_result_and_prints_tables(archive, tmp_path, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(_manifest()), encoding="utf-8")
    args = [
        "--source",
        str(archive),
        "--worktree",
        "--manifest",
        str(manifest),
        "--out",
        str(tmp_path / "out"),
    ]
    assert S.main(args) == 0
    printed = capsys.readouterr().out
    assert (
        "commit read: None (working tree)" in printed
        and "| iteration 0 | 0 | 14 | 0.250 (0.250 to 0.250)" in printed
    )
    assert "Limits" in printed and "not a random sample of the candidates" in printed
    first = (tmp_path / "out" / S.RESULT_NAME).read_bytes()
    assert S.main([*args, "--markdown"]) == 0
    assert "<!-- table:retraining -->" in capsys.readouterr().out
    assert (tmp_path / "out" / S.RESULT_NAME).read_bytes() == first  # same input, same bytes
    assert S.main(["--source", str(tmp_path / "nowhere"), "--worktree"]) == 1
    assert "surrogate_evaluation:" in capsys.readouterr().err


# ---------------------------------------------------- the committed result
def test_the_page_shows_the_numbers_of_the_committed_result():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    page = PAGE.read_text(encoding="utf-8")
    for name, table in S.markdown_tables(result).items():
        assert f"<!-- table:{name} -->\n{table}\n" in page, f"docs/uncertainty.md: table {name}"
    flat = " ".join(page.split())
    for statement in result["statements"]:
        if statement.startswith(("Retraining:", "Applicability flag", "Spread,")):
            assert " ".join(statement.split()) in flat, statement
    counts = result["counts"]
    assert counts["accepted_labels"] == 36 and counts["labels_from_a_spin_sibling_run"] == 13
    assert counts["training_labels_per_model"] == {"iter0": 0, "iter1": 6, "iter2": 11, "iter3": 18}
    assert f"{counts['labels_from_a_spin_sibling_run']} of the {counts['accepted_labels']} gaps" in flat
    assert result["attribution"]["licence_of_data"] == "CC-BY-4.0"
    assert result["source"]["commit"] == S.DEFAULT_COMMIT and result["settings"]["min_rows"] == 10


@pytest.mark.reference
def test_the_analysis_of_the_reference_reproduces_the_committed_result(tmp_path):
    checkout = reference_checkout()
    assert S.main(["--source", str(checkout), "--out", str(tmp_path)]) == 0
    assert (tmp_path / S.RESULT_NAME).read_bytes() == RESULT.read_bytes()
    assert git(checkout, "status", "--short", "--ignored") == ""
