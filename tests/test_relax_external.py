"""The pre-relaxation with the real CHGNet model. Skipped when chgnet is not installed.

One relaxation of MOF-5 takes about a minute on two cores; select these tests with
``pytest -m relax`` and leave them out with ``pytest -m "external and not relax"``.
"""

from __future__ import annotations

import importlib.util

import pytest

from conftest import methane, write_cif
from mofsift import describe, generate, qc
from mofsift.config import parse_config
from mofsift.describe import relax
from mofsift.describe.isolate import WorkerError
from mofsift.io.structures import read_structure
from mofsift.io.tables import sha256_file
from mofsift.plan import plan_stages

pytestmark = [
    pytest.mark.external,
    pytest.mark.relax,
    pytest.mark.skipif(importlib.util.find_spec("chgnet") is None, reason="needs chgnet"),
]
HAS = {name: importlib.util.find_spec(name) is not None for name in ("pormake", "pyzeo", "tblite")}


def test_the_worker_relaxes_a_small_structure_and_keeps_the_order_of_the_atoms(tmp_path):
    squeezed = methane()
    squeezed.positions[1] += [0.08, 0.08, 0.08]  # one C-H bond too long
    source = write_cif(tmp_path / "in.cif", squeezed)
    options = relax.settings("chgnet", 0.05, 200, False)
    values = relax.compute_chgnet(source, options, None, target=tmp_path / "out" / "a.cif")
    assert set(values) == set(relax.COLUMNS)
    assert values["relax_model"].startswith("CHGNet ")
    assert values["relax_converged"] is True and 0 < values["relax_n_steps"] < 200
    assert values["relax_fmax_final"] < 0.05 < values["relax_fmax_initial"]
    assert values["relax_energy_change"] < 0
    # fixed cell: nothing about the cell changes
    assert values["relax_volume_change"] == 0 and values["relax_max_angle_change"] == 0
    assert values["relax_volume"] == pytest.approx(1000.0)
    relaxed = read_structure(tmp_path / "out" / "a.cif")
    assert relaxed.get_chemical_symbols() == squeezed.get_chemical_symbols()
    lengths = [relaxed.get_distance(0, i, mic=True) for i in range(1, 5)]
    assert max(lengths) - min(lengths) < 0.01 and 1.05 < lengths[0] < 1.15
    # the same input gives the same file
    relax.compute_chgnet(source, options, None, target=tmp_path / "out" / "b.cif")
    assert sha256_file(tmp_path / "out" / "a.cif") == sha256_file(tmp_path / "out" / "b.cif")
    # a run that is cut short says so and is not converged
    short = relax.compute_chgnet(
        source, relax.settings("chgnet", 0.0001, 2, False), None, target=tmp_path / "c.cif"
    )
    assert short["relax_converged"] is False and short["relax_n_steps"] == 2


def test_a_time_limit_stops_the_worker(tmp_path):
    source = write_cif(tmp_path / "in.cif", methane())
    with pytest.raises(WorkerError, match="time limit"):
        relax.compute_chgnet(
            source, relax.settings("chgnet", 1e-9, 100000, True), 0.5, target=tmp_path / "a.cif"
        )
    assert not (tmp_path / "a.cif").exists()


@pytest.mark.skipif(not HAS["pormake"], reason="needs PORMAKE")
def test_mof5_keeps_its_framework(tmp_path):
    cfg = parse_config(
        {
            "project": "t",
            "generate": {"source": "pormake", "topologies": ["pcu"], "nodes": ["N16"], "edges": ["E14"]},
            "describe": {"relax": {"enabled": True}},
        }
    )
    table = qc.run(generate.run(cfg, tmp_path).table, cfg, tmp_path)
    available = {"pormake": True, "chgnet": True, "pyzeo": HAS["pyzeo"], "tblite": HAS["tblite"]}
    plans = {p.stage: p for p in plan_stages(cfg, available)}
    result = describe.run(table, cfg, tmp_path, plans=plans)
    row = result.table.iloc[0]
    record_id = result.table.index[0]
    assert row["describe_relax_status"] == "ok", row["describe_relax_skip_reason"]
    assert row["relax_converged"] and row["relax_pass"] and row["descriptor_structure"] == "relaxed"
    assert row["relax_model"].startswith("CHGNet ")
    # Zn4O(BDC)3: the assembled cell (13.25 A) is a little too large and the junctions are strained
    assert row["relax_fmax_initial"] > 1.0 and row["relax_fmax_final"] < 0.05
    assert -10 < row["relax_volume_change"] < 0 and row["relax_max_angle_change"] < 1.0
    assert row["relax_energy_change"] < -0.05 and 50 < row["relax_n_steps"] < 1000
    assert row["relax_volume"] == pytest.approx(row["volume"] * (1 + row["relax_volume_change"] / 100), 1)
    assert row["relax_density"] > row["density"]
    relaxed = read_structure(relax.relaxed_path(tmp_path, record_id))
    assert len(relaxed) == 53 and relaxed.cell.volume == pytest.approx(row["relax_volume"], abs=0.01)
    if HAS["pyzeo"]:  # the pore of the relaxed cell is a little smaller than that of the built one
        assert row["describe_geometry_status"] == "ok" and 11.0 < row["lcd"] < 13.5
    if HAS["tblite"]:
        assert row["describe_xtb_status"] == "ok" and 2.0 < row["xtb_gap"] < 4.0
    again = describe.run(table, cfg, tmp_path, plans=plans)
    assert again.reports["relax"].computed == 0 and again.reports["relax"].from_cache == 1
    assert again.table.iloc[0]["relax_volume"] == row["relax_volume"]
