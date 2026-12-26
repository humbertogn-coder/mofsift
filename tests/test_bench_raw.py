"""The study of the raw VASP outputs (``benchmarks/mof45/raw_outputs.py``) and of the errors of CHGNet along
DFT relaxations (``potential_errors.py``): their measures, on made-up frames, and the committed results."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from bench_helpers import ROOT  # puts benchmarks/mof45 on the path

import potential_errors  # isort: skip
import raw_outputs  # isort: skip

DATA_DOCS = ROOT / "docs" / "data"


def frame(x=0.0, *, cell=10.0, energy=-5.0, fmax=0.04, step=0, run="iter0/a__Zn-N1__short-H/relax", **more):
    base = {
        "run": run,
        "parent": "a__Zn-N1__short-H",
        "step": step,
        "converged": True,
        "complete": True,
        "energy": energy,
        "fmax": fmax,
        "volume": cell**3,
        "moment": 0.0,
        "metals": 2,
        "coordinates": np.array([[x / cell, 0, 0], [0.5, 0.5, 0.5]]),
        "cell": np.eye(3) * cell,
    }
    return base | more


def test_near_copies_are_dropped_and_a_step_across_the_cell_face_is_not_a_move():
    assert len(raw_outputs.distinct([frame(0.0), frame(0.01), frame(0.02)])) == 1
    assert len(raw_outputs.distinct([frame(0.0), frame(10.0 - 0.01)])) == 1
    slow = [frame(0.03 * k) for k in range(8)]  # each a near copy of its neighbour, not of the first
    assert len(raw_outputs.distinct(slow)) == 3
    assert len(raw_outputs.distinct([frame(), frame(cell=10.1)])) == 2


def test_frames_are_counted_by_run_and_unconverged_steps_are_left_out():
    steps = [
        frame(0.0, energy=-4.9, fmax=2.0, step=0),
        frame(0.5, step=1, converged=False),
        frame(0.5, step=2, moment=3.0),
        frame(0.5, step=3),
    ]
    summary = raw_outputs.frame_summary(steps, {})
    assert (summary["ionic_steps"], summary["and_a_converged_electronic_step"]) == (4, 3)
    assert summary["distinct_geometries"] == 2 and summary["steps_away_from_the_end"] == 1
    assert summary["runs_whose_moment_changed"] == 1  # 3 Bohr magneton over 2 metals
    assert summary["by_family"] == {"a__Zn-N1": {"parents": 1, "steps": 3, "distinct": 2, "far": 1}}


def test_a_cause_is_called_verified_only_when_the_file_shows_it(tmp_path):
    (tmp_path / "OUTCAR").write_text(
        " number of electron     100.0000000 magnetization       5.0000000\n"
        " number of electron     100.0000000 magnetization       1.9997784\n",
        newline="\n",
    )
    stage = SimpleNamespace(folder=tmp_path, converged_electronic=True)
    result = SimpleNamespace(spec=SimpleNamespace(record_id="a", label="fm"), stages={"static": stage})
    items = [
        {"run": "a [fm]", "quantity": "total_magnetization", "archive": 1.9997784, "likely_cause": "?"},
        {"run": "a [fm]", "quantity": "total_magnetization", "archive": 1.5, "likely_cause": "?"},
    ]
    raw_outputs.explain(items, [result])
    assert items[0]["likely_cause"].startswith("verified") and items[0]["outcar"] == 1.9997784
    assert items[1]["likely_cause"] == "?"


def test_errors_of_a_potential_are_averaged_by_run_and_energies_are_differences():
    def step(energy, own, force, pressure):
        dft = {"energy": energy, "forces": np.zeros((2, 3)), "pressure": 1.0}
        model = {"energy": own, "forces": np.full((2, 3), force), "pressure": pressure}
        return {"parent": "a__Zn-N1__short-H", "dft": dft, "chgnet": model, "chgnet_d3": model}

    long = [step(-5.0, 90.0, 0.1, 3.0), step(-5.1, 89.9, 0.1, 3.0), step(-5.2, 89.9, 0.1, 5.0)]
    row = potential_errors.run_errors(long)
    # the constant offset of 95 eV does not count; both steps are 100 meV wrong against the last
    assert row["chgnet"]["energy_difference_mae"] == pytest.approx((100 + 100) / 2)
    assert row["chgnet"]["pressure_error_at_the_end"] == 4.0
    single = potential_errors.run_errors([step(-5.0, 1.0, 0.3, 1.0)])
    assert "energy_difference_mae" not in single["chgnet"]
    total = potential_errors.summary([row, single])
    assert total["chgnet"]["force_mae_eV_per_A"] == pytest.approx(0.2)  # two runs, not four steps
    assert total["runs_with_energy_differences"] == 1 and total["geometries"] == 4


def _committed(name):
    return json.loads((DATA_DOCS / name).read_text("utf-8"))


def test_the_committed_reading_of_the_raw_outputs_is_what_the_page_says():
    result = _committed("raw_outputs_mof45.json")
    page = (ROOT / "docs" / "dft.md").read_text("utf-8").split("## Validation against the raw outputs")[1]
    for name, count in result["files"].items():
        assert f"| `{name}` | {count['files']} | {count['read']} |" in page
        assert count["files"] - count["read"] == len(count["not_read"])
    labels = result["labels"]
    assert labels["decision"] == {"agree": 45, "disagree": 0, "undetermined": 0}
    assert labels["label_run"] == {"compared": 36, "agree": 36}
    assert labels["exclusion_class"] == {"compared": 9, "agree": 8}
    values = result["values_against_the_tables"]
    for label, name in (
        ("Final energy", "energy"),
        ("Gap", "gap"),
        ("Total magnetisation", "total_magnetization"),
        ("Direct or indirect gap", "gap_is_direct"),
        ("Structural check", "structure_check"),
    ):
        assert f"| {label} | {values[name]['compared']} | {values[name]['agree']} |" in page
    assert not any("not explained" in d["likely_cause"] for d in result["values_that_differ"])


def test_the_committed_errors_of_chgnet_are_what_the_page_says():
    result, frames = (
        _committed("potential_errors_mof45.json"),
        _committed("raw_outputs_mof45.json")["frames"],
    )
    page = (ROOT / "docs" / "relaxation-value.md").read_text("utf-8")
    table = page.split("<!-- table:potential -->\n")[1].splitlines()[2:6]
    names = (
        "force_mae_eV_per_A",
        "pressure_error_mean_kB",
        "pressure_error_at_the_dft_end_kB",
        "energy_difference_mae_meV_per_atom",
    )
    for line, name in zip(table, names, strict=True):
        cells = [c.strip() for c in line.strip("|").split("|")]
        for cell, model in zip(cells[1:], ("chgnet", "chgnet_d3"), strict=True):
            digits = len(cell.split(".")[1])
            assert float(cell) == pytest.approx(result["all"][model][name], abs=0.51 * 10**-digits), line
    assert all(r["chgnet"]["pressure_error_at_the_end"] > 0 for r in result["by_run"])
    assert len(result["by_run"]) == frames["runs"] == 42
    assert f"| {frames['distinct_geometries']} |" in page
    assert f"{frames['ionic_steps']:,}; with a converged electronic step" in page
    collapse = next(p for p in result["paths_with_a_large_change_of_volume"] if "Mn-N288" in p["run"])
    dft, own = (collapse[k]["energy_meV_per_atom"] for k in ("dft", "chgnet"))
    after = dft[2:]  # the second geometry is the trial step of the optimiser
    assert after == sorted(after, reverse=True) and after[0] < 0
    assert dft[-1] == pytest.approx(-13.3, abs=0.05) and own[-1] == pytest.approx(-0.5, abs=0.05)
    assert max(own[2:]) == pytest.approx(1.4, abs=0.05)
