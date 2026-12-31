"""Complete uses of the library, from one file to a choice for an expensive calculation.

They run on the example structures, and the website tells its readers the same results. The first tests
need the plain install; the others run Zeo++, xTB, PORMAKE or CHGNet for real and are skipped without them.
The numbers have the tolerance of what the reader sees: two decimals, and more room after a relaxation,
which ends at a force limit and not at a point.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

import mofsift as ms

HAS = {name: importlib.util.find_spec(name) is not None for name in ("pormake", "pyzeo", "tblite", "chgnet")}
REASON = "1 pair(s) closer than 0.7 A; 1 heavy-heavy or H-H pair(s) closer than 1 A"
WIDE = [
    "qc_pass == True",
    "pld >= 9.8",
]  # the threshold of an exercise, chosen because the choice changes at it


def need(*names: str):
    return pytest.mark.skipif(not all(HAS[n] for n in names), reason="needs " + ", ".join(names))


@pytest.fixture
def cifs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return ms.example_cifs("cifs")


def test_one_file_from_a_colleague(cifs):
    good = ms.screen(cifs / "zn4o_bdc.cif", workdir="work_good", descriptors=["composition"], progress=False)
    assert good.table["qc_pass"].tolist() == [True] and good.problems.empty
    bad = ms.screen(
        cifs / "damaged_zn4o_bdc.cif", workdir="work_bad", descriptors=["composition"], progress=False
    )
    assert bad.table["qc_pass"].tolist() == [False]
    assert bad.problems["reason"].tolist() == [REASON] and REASON in bad.summary()


def test_a_folder_with_subfolders_a_full_record_and_the_part_that_passed(cifs, tmp_path):
    (cifs / "second batch").mkdir()
    shutil.move(cifs / "zn4o_bpdc.cif", cifs / "second batch")
    run = ms.screen("cifs/", workdir="work", descriptors=["composition"], progress=False)
    run.table.to_csv("all.csv", index=False)
    run.excluded.to_csv("excluded.csv", index=False)
    run.export("selected/")
    left = pd.read_csv("excluded.csv")
    assert len(pd.read_csv("all.csv")) == 4
    assert left["name"].tolist() == ["damaged_zn4o_bdc"] and left["reason"].tolist() == [REASON]
    kept = pd.read_csv("selected/candidates.csv")
    assert len(kept) == 3 and not set(kept["id"]) & set(left["id"])
    assert {p.stem for p in (tmp_path / "selected/structures").glob("*.cif")} == set(kept["id"])


def test_the_notebook_runs_and_says_what_it_shows(tmp_path, monkeypatch, capsys):
    """Its code cells, one after the other, in an empty folder. It was saved after a run in Jupyter."""
    source = Path(__file__).resolve().parents[1] / "examples/notebooks/first_screening.ipynb"
    notebook = json.loads(source.read_text("utf-8"))
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    saved = json.dumps([cell.get("outputs") for cell in notebook["cells"]])
    assert "(4, 3)" in saved and REASON in saved and '"output_type": "error"' not in saved
    assert not re.search(r"/home/|/tmp/|C:\\\\Users", source.read_text("utf-8"))
    commits = set(re.findall(r"mofsift\.git@([0-9a-f]+)", source.read_text("utf-8")))
    assert len(commits) == 1 and len(commits.pop()) == 40  # one public commit, in full
    monkeypatch.chdir(tmp_path)
    space: dict = {}
    for cell in code:
        exec(cell, space)
    assert REASON in capsys.readouterr().out
    assert (len(space["run"].table), len(space["run"].selected)) == (4, 3)
    assert len(list((tmp_path / "results/structures").glob("*.cif"))) == 3


@pytest.mark.external
@need("pyzeo")
def test_channels_wide_enough(cifs):
    run = ms.screen("cifs/", workdir="work", descriptors=["zeo"], filters=WIDE, progress=False)
    assert dict(zip(run.selected["name"], run.selected["pld"], strict=True)) == pytest.approx(
        {"zn4o_bdc": 9.95, "zn4o_bpdc": 14.54}, abs=0.02
    )
    why = run.excluded.set_index("name")["not_satisfied"]
    assert why["zn4o_bdc_nh2"] == "pld >= 9.8"
    assert "missing: pld" in why["damaged_zn4o_bdc"]  # a missing value is named, and is not zero


@pytest.mark.external
@need("pyzeo", "tblite")
def test_pores_and_a_cheap_electronic_estimate(cifs):
    run = ms.screen("cifs/", workdir="work", descriptors=["zeo", "xtb"], progress=False)
    row = run.table.set_index("name")
    intact = ["zn4o_bdc", "zn4o_bdc_nh2", "zn4o_bpdc"]
    assert row.loc[intact, "xtb_gap_closed_shell"].astype(float).tolist() == pytest.approx(
        [2.86, 2.74, 2.18], abs=0.02
    )
    assert row.loc[intact, "xtb_reliability"].eq("ok").all()
    missing = row.loc["damaged_zn4o_bdc"]
    assert missing[["pld", "xtb_gap_closed_shell", "xtb_reliability"]].isna().all()
    assert set(run.problems["reason"]) == {REASON, "did not pass qc"}


@pytest.mark.external
@pytest.mark.relax
@need("chgnet", "pyzeo", "tblite")
def test_a_relaxation_changes_one_choice(cifs):
    chosen, rows = {}, {}
    for relax in (None, "chgnet"):
        run = ms.screen(
            "cifs/",
            workdir=f"work_{relax}",
            relax=relax,
            descriptors=["zeo", "xtb"],
            filters=WIDE,
            progress=False,
        )
        chosen[relax], rows[relax] = set(run.selected["name"]), run.table.set_index("name")
    assert chosen == {None: {"zn4o_bdc", "zn4o_bpdc"}, "chgnet": {"zn4o_bpdc"}}
    after = rows["chgnet"]
    intact = ["zn4o_bdc", "zn4o_bdc_nh2", "zn4o_bpdc"]
    assert after.loc[intact, "pld"].astype(float).tolist() == pytest.approx([9.56, 7.91, 13.75], abs=0.1)
    assert after.loc[intact, "xtb_gap_closed_shell"].astype(float).tolist() == pytest.approx(
        [3.37, 2.50, 2.92], abs=0.1
    )
    assert after.loc[intact, "descriptor_structure"].eq("relaxed").all()
    assert rows[None].loc[intact, "descriptor_structure"].eq("generated").all()
    assert after.loc["damaged_zn4o_bdc", "describe_relax_skip_reason"] == "did not pass qc"


@pytest.mark.external
@need("pormake")
def test_a_framework_from_a_net_a_node_and_a_linker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = ms.screen(
        {"topologies": ["pcu"], "nodes": ["N16"], "edges": ["E14"]},
        workdir="work",
        descriptors=["composition"],
        progress=False,
    )
    assert run.table[["name", "formula", "qc_pass"]].values.tolist() == [
        ["pcu__N16__E14", "C24H12O13Zn4", True]
    ]
    run.export("built/")
    assert len(pd.read_csv("built/candidates.csv")) == 1
