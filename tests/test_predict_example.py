"""The synthetic example of ``docs/machine-learning.md`` is run as it is written.

The tables come from ``examples/prediction/make_synthetic_table.py`` and are invented. The lines
that count rows must be on the page whatever the library versions; the lines with errors are
compared when scikit-learn is the version the page names.
"""

from __future__ import annotations

import re
import runpy
import shutil

import pytest
from typer.testing import CliRunner

pytest.importorskip("sklearn")

import mofsift.cli as cli
from docs_helpers import ROOT
from mofsift.predict.spec import parse_train_spec, read_spec_file

EXAMPLE = ROOT / "examples" / "prediction"
PAGE = ROOT / "docs" / "machine-learning.md"
runner = CliRunner()


def _lines(output: str) -> list[str]:
    return [re.sub(r"@[0-9a-f]{12}", "@CHECKSUM", line.rstrip()) for line in output.splitlines()]


def test_the_shipped_spec_is_valid():
    spec = parse_train_spec(read_spec_file(EXAMPLE / "train_spec.yaml"))
    assert spec.target.unit == "eV" and spec.calibration.fraction == 0.2 and spec.name == "synthetic_demo"


def test_the_worked_example_gives_what_the_page_shows(tmp_path, monkeypatch):
    import sklearn

    page = "\n".join(_lines(PAGE.read_text(encoding="utf-8")))
    version = re.search(r"made with scikit-learn (\d+\.\d+\.\d+)", page)
    assert version, "the page must say which scikit-learn version made its outputs"
    same_version = sklearn.__version__ == version.group(1)

    monkeypatch.chdir(tmp_path)
    module = runpy.run_path(str(EXAMPLE / "make_synthetic_table.py"))
    module["main"](".")
    shutil.copy(EXAMPLE / "train_spec.yaml", tmp_path)
    assert "SYNTHETIC" in (EXAMPLE / "make_synthetic_table.py").read_text(encoding="utf-8")

    def run(*args: str) -> list[str]:
        res = runner.invoke(cli.app, list(args))
        assert res.exit_code == 0, res.output
        return _lines(res.output)

    def shown(lines: list[str], start: str, *, exact: bool) -> None:
        line = next(line for line in lines if line.startswith(start))
        if exact:
            assert line in page, f"docs/machine-learning.md does not show: {line}"

    trained = run("train", "train_spec.yaml")
    for start in ("  table: 400", "  used: 288", "  note: 40", "  calibration: split_absolute on 72"):
        shown(trained, start, exact=True)
    shown(trained, "train: model synthetic_demo@CHECKSUM", exact=True)
    shown(trained, "  error on the calibration rows (n = 72)", exact=same_version)

    predicted = run(
        "predict", "--table", "synthetic_candidates.csv", "--model", "model_synthetic_demo", "--out", "p.csv"
    )
    shown(predicted, "predict: 60 row(s): 60 predicted, 0 not", exact=True)
    shown(
        predicted, "    applicability (mofal_range): 47 of 60", exact=True
    )  # the rule holds no random number
    shown(predicted, "    reliability:", exact=True)

    common = ("--target", "gap_synthetic", "--unit", "eV")
    evaluated = run(
        "evaluate",
        "--table",
        "synthetic_candidates.csv",
        *common,
        "--model",
        "model_synthetic_demo",
        "--threshold",
        "2.0",
        "--out",
        "evaluation.json",
    )
    for start in (
        "Overall      n = 60",
        "Interval coverage",
        "Inside the applicability",
        "Outside the applicability",
    ):
        shown(evaluated, start, exact=same_version)

    cells = [
        c.strip() for row in page.splitlines() if row.startswith("| `") for c in row.strip("|").split("|")
    ]
    for split in ("random", "logo:metal"):
        found = run(
            "evaluate",
            "--table",
            "synthetic_labelled.csv",
            *common,
            "--preset",
            "ridge",
            "--split",
            split,
            "--calibration-fraction",
            "0.2",
            "--group-column",
            "metal",
            "--out",
            f"cv_{split[:4]}.json",
        )
        overall = next(line for line in found if line.startswith("Overall      n = 360: MAE "))
        coverage = next(line for line in found if line.startswith("Interval coverage at nominal level 0.9: "))
        if same_version:
            assert overall.split("MAE ")[1].split(" eV")[0] in cells, split
            assert coverage.split("0.9: ")[1] in cells, split
        if split == "logo:metal":
            zinc = next(line for line in found if line.startswith("  Zn: n = "))
            assert (
                float(zinc.split("MAE ")[1].split(" ")[0]) > 1.5
            )  # the made-up zinc labels sit 2.2 eV higher
