"""The select stage on tables built here: eligibility, missing values, order, reasons, cost.

The stage must not depend on the stage that writes predictions, so the tables of these tests
carry whatever columns a test names in its settings.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mofsift.config import parse_config
from mofsift.filters import FilterError
from mofsift.io.tables import read_table, write_table
from mofsift.select import COLUMNS, SelectConfig, SelectError, run, select_table
from mofsift.select.stage import DISABLED, direction_of, needed_columns
from mofsift.stages import StageContractError, check_contract


def _table(**columns) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    index = pd.Index([f"r{i}" for i in range(1, n + 1)], name="id")
    return pd.DataFrame(columns, index=index).convert_dtypes()


@pytest.fixture
def table() -> pd.DataFrame:
    """Eight rows: predictions, a spread, two group columns, a size, and the filter result."""
    return _table(
        prediction=[0.50, 0.20, None, 0.90, 0.20, 0.40, 0.30, 0.10],
        prediction_uncertainty=[0.10, 0.10, 0.10, 0.70, 0.30, None, 0.05, 0.10],
        metal=["Fe", "Fe", "Co", "Co", "Fe", "Zn", "Cu", "Zn"],
        topology=["pcu", "pcu", "cds", "cds", "cds", "pcu", "cds", "pcu"],
        n_atoms=[10, 20, 30, 40, 50, 60, 70, 80],
        filter_pass=pd.array([True, True, True, True, True, True, True, False], dtype="boolean"),
    )


def _settings(**values) -> SelectConfig:
    return SelectConfig(**{"enabled": True, "batch_size": 3, **values})


def _selected(result) -> list[str]:
    chosen = result.table[result.table["select_selected"]]
    return list(chosen.sort_values("select_batch_position").index)


# ----------------------------------------------------------------- contract
def test_the_stage_only_adds_its_columns_and_gives_every_row_a_status(table):
    result = select_table(table, _settings())
    out = result.table
    assert list(out.columns) == [*table.columns, *COLUMNS]
    assert out[list(table.columns)].equals(table) and out.index.equals(table.index)
    assert {str(out[c].dtype) for c in COLUMNS} <= {"string", "Float64", "Int64", "boolean"}
    assert out["select_status"].isin(["ok", "skipped"]).all()
    assert out["select_reason"].notna().all() and out["select_selected"].notna().all()
    assert (out["select_skip_reason"].notna() == (out["select_status"] == "skipped")).all()
    check_contract(table, out, "select")
    with pytest.raises(StageContractError):
        check_contract(table, out.drop(index="r1"), "select")
    with pytest.raises(ValueError, match="already has columns written by the select step"):
        select_table(out, _settings())


def test_disabled_means_nothing_is_decided(table):
    result = select_table(table, SelectConfig())
    out = result.table
    assert result.summary == {"enabled": False}
    assert (out["select_status"] == "skipped").all() and (out["select_skip_reason"] == DISABLED).all()
    # not selected is not the same as not decided: every select value stays empty
    assert out[[c for c in COLUMNS if c not in ("select_status", "select_skip_reason")]].isna().all().all()


def test_the_table_survives_the_work_file(table, tmp_path):
    out = select_table(table, _settings(cost={"source": "column", "column": "n_atoms", "unit": "s"})).table
    back = read_table(write_table(out, tmp_path / "06_select.csv"))
    pd.testing.assert_frame_equal(back[list(COLUMNS)], out[list(COLUMNS)].set_axis(back.index))


# -------------------------------------------------------- eligibility, values
def test_greedy_ranks_the_eligible_rows_that_have_a_value(table):
    result = select_table(table, _settings(strategy="greedy", column="prediction"))
    out = result.table
    # r8 has the lowest prediction but did not pass the filters; r3 has no prediction
    assert _selected(result) == ["r2", "r5", "r7"]
    assert out.loc["r8", "select_reason"] == "not eligible: did not pass the filters"
    assert out.loc["r3", "select_reason"] == "not ranked: missing value in prediction"
    assert pd.isna(out.loc["r3", "select_score"]) and pd.isna(out.loc["r3", "select_rank"])
    assert not out.loc["r3", "select_selected"] and out.loc["r3", "select_eligible"]
    assert not out.loc["r8", "select_eligible"] and out.loc["r8", "select_status"] == "skipped"
    assert out["select_rank"].dropna().sort_values().tolist() == [1, 2, 3, 4, 5, 6]
    assert out.loc["r2", "select_reason"] == "selected: rank 1 of 6"
    assert out.loc["r6", "select_reason"] == "not selected: the batch was full (3 of 3); rank 4 of 6"
    assert out.loc["r2", "select_score"] == 0.20 and out.loc["r2", "select_batch"] == "batch-1"
    assert pd.isna(out.loc["r6", "select_batch"]) and (out["select_strategy"] == "greedy").all()
    assert result.summary["eligible"] == 7 and result.summary["ranked"] == 6
    assert result.summary["missing_value"] == 1 and result.summary["not_eligible"] == 1
    assert result.summary["selected_ids"] == ["r2", "r5", "r7"] and result.warnings == []


def test_a_missing_value_is_never_ranked_as_zero(table):
    # with a zero in place of the missing prediction r3 would be the best row of a minimisation
    result = select_table(table, _settings(strategy="greedy", batch_size=7))
    assert "r3" not in _selected(result)
    assert len(_selected(result)) == 6 and not result.summary["complete"]
    assert "the batch has 6 of 7 rows" in result.warnings[0]
    # lcb needs the spread as well: r6 has a mean and no spread
    lcb = select_table(table, _settings(strategy="lcb")).table
    assert lcb.loc["r6", "select_reason"] == "not ranked: missing value in prediction_uncertainty"
    assert pd.isna(lcb.loc["r6", "select_score"])


def test_the_filters_need_not_decide_eligibility(table):
    result = select_table(table, _settings(require_filter_pass=False))
    assert _selected(result)[0] == "r8" and result.summary["eligible"] == 8
    # a table without filter_pass (no filters ran): every row is eligible
    assert select_table(table.drop(columns="filter_pass"), _settings()).summary["eligible"] == 8
    # filter_pass empty (no filters in the config) does not exclude a row either
    empty = table.assign(filter_pass=pd.array([pd.NA] * 8, dtype="boolean"))
    assert select_table(empty, _settings()).summary["eligible"] == 8


def test_eligibility_conditions_use_the_language_of_the_filters(table):
    conditions = ["n_atoms <= 50", "not (metal == 'Fe' and topology == 'pcu')", "prediction < 0.8"]
    result = select_table(table, _settings(eligible=conditions))
    out = result.table
    assert out["select_eligible"].tolist() == [False, False, False, False, True, False, False, False]
    assert (
        out.loc["r1", "select_reason"] == "not eligible: not (metal == 'Fe' and topology == 'pcu') is false"
    )
    assert out.loc["r3", "select_reason"] == "not eligible: prediction < 0.8 [missing: prediction]"
    assert out.loc["r6", "select_reason"] == "not eligible: n_atoms <= 50 is false"
    # every condition a row fails is named
    assert out.loc["r8", "select_reason"] == (
        "not eligible: did not pass the filters; n_atoms <= 50 is false"
    )
    assert _selected(result) == ["r5"]
    with pytest.raises(FilterError, match="no column 'n_atom'"):
        select_table(table, _settings(eligible=["n_atom <= 50"]))


# ------------------------------------------------------------------- order
def test_ties_are_broken_by_the_tie_break_columns_and_then_by_the_record_id(table):
    # r2 and r5 share the prediction 0.20
    by_id = select_table(table, _settings(batch_size=1))
    assert _selected(by_id) == ["r2"] and by_id.summary["rows_sharing_a_score"] == 1
    assert by_id.summary["tie_break"] == ["id"]
    by_size = select_table(table.assign(size=-table["n_atoms"]), _settings(batch_size=1, tie_break=["size"]))
    assert _selected(by_size) == ["r5"]  # the larger cell has the smaller value of the tie-break column
    assert by_size.summary["tie_break"] == ["size", "id"]


def test_the_result_does_not_depend_on_the_order_of_the_rows(table):
    settings = _settings(strategy="lcb", caps={"metal": 1}, kappa=1.0)
    straight = select_table(table, settings).table
    for seed in range(5):
        shuffled = table.sample(frac=1.0, random_state=seed)
        again = select_table(shuffled, settings).table.loc[table.index]
        pd.testing.assert_frame_equal(again[list(COLUMNS)], straight[list(COLUMNS)])


def test_direction_and_needed_columns_follow_the_strategy():
    assert direction_of(_settings(strategy="greedy", direction="maximise")) == "maximise"
    assert direction_of(_settings(strategy="lcb", direction="maximise")) == "minimise"  # fixed by the rule
    assert direction_of(_settings(strategy="ucb")) == "maximise"
    assert needed_columns(_settings(strategy="lcb")) == ["prediction", "prediction_uncertainty"]
    assert needed_columns(_settings(strategy="mofal_acquisition")) == ["prediction", "prediction_sigma_tree"]
    assert needed_columns(_settings(strategy="lcb", spread_column="s")) == ["prediction", "s"]
    assert needed_columns(_settings(strategy="random")) == []


def test_greedy_can_maximise_and_ucb_does(table):
    largest = select_table(table, _settings(strategy="greedy", direction="maximise", batch_size=2))
    assert _selected(largest) == ["r4", "r1"]
    ucb = select_table(table, _settings(strategy="ucb", batch_size=2))
    # mean + spread: r4 1.60, r1 0.60, r5 0.50
    assert _selected(ucb) == ["r4", "r1"] and ucb.table.loc["r4", "select_score"] == pytest.approx(1.6)


def test_lcb_scores_and_caps(table):
    result = select_table(table, _settings(strategy="lcb", caps={"metal": 1, "topology": 2}))
    out = result.table
    # mean - spread: r5 -0.10, r2 0.10, r4 0.20, r7 0.25, r1 0.40
    assert out.loc[["r5", "r2", "r4", "r7", "r1"], "select_score"].tolist() == pytest.approx(
        [-0.10, 0.10, 0.20, 0.25, 0.40]
    )
    # r5 (Fe, cds); r2: Fe full; r4 (Co, cds); r7: cds full; r1: Fe full
    assert _selected(result) == ["r5", "r4"] and not result.summary["complete"]
    assert out.loc["r2", "select_reason"] == "not selected: cap reached (metal = Fe: 1 of 1); rank 2 of 5"
    assert out.loc["r7", "select_reason"] == "not selected: cap reached (topology = cds: 2 of 2); rank 4 of 5"
    assert result.summary["caps"]["topology"] == {"cap": 2, "in_batch": {"cds": 2}}
    assert result.summary["passed_over"] == {"cap": 3, "budget": 0, "batch_full": 0}


def test_a_row_without_a_value_in_a_capped_column_is_not_ranked(table):
    holes = table.assign(metal=["Fe", None, "Co", "Co", "Fe", "Zn", "Cu", "Zn"]).convert_dtypes()
    out = select_table(holes, _settings(caps={"metal": 2})).table
    assert out.loc["r2", "select_reason"] == "not ranked: missing value in metal"


def test_random_is_reproducible_and_follows_the_seed(table):
    first = select_table(table, _settings(strategy="random"), seed=5)
    assert _selected(first) == _selected(select_table(table, _settings(strategy="random"), seed=5))
    assert first.summary["seed"] == 5 and first.summary["ranked"] == 7  # no column is needed
    others = {tuple(_selected(select_table(table, _settings(strategy="random"), seed=k))) for k in range(8)}
    assert len(others) > 1
    # select.seed overrides the seed at the top of the config
    cfg = parse_config(
        {
            "project": "t",
            "seed": 5,
            "generate": {"source": "cifs", "cif_dir": "x"},
            "select": {"enabled": True, "strategy": "random", "batch_size": 3},
        }
    )
    assert _selected(run(table, cfg)) == _selected(first)
    cfg.select.seed = 6
    assert run(table, cfg).summary["seed"] == 6


def test_maxmin_starts_at_the_centre_and_then_takes_the_farthest_row():
    line = _table(x=[0.0, 1.0, 2.0, 3.0, 10.0], y=[0.0, 0.0, 0.0, 0.0, 0.0], kind=list("aabbb"))
    result = select_table(line, _settings(strategy="maxmin", features=["x", "y"], standardisation="none"))
    out = result.table
    # centre x = 3.2: r4 (x = 3) first; farthest from it r5 (7); then r1 (3 from r4, 10 from r5)
    assert _selected(result) == ["r4", "r5", "r1"]
    assert pd.isna(out.loc["r4", "select_score"])  # nothing was chosen yet: no distance
    assert out.loc[["r5", "r1"], "select_score"].tolist() == [7.0, 3.0]
    assert out.loc[["r2", "r3"], "select_score"].tolist() == [1.0, 1.0]  # to the nearest row of the batch
    assert out["select_rank"].tolist() == [3, 4, 5, 1, 2]  # the batch in its order, then the rest by id
    # with a cap the farthest row that is still allowed is taken, and forced rows are the first reference
    capped = select_table(
        line, _settings(strategy="maxmin", features=["x", "y"], standardisation="none", caps={"kind": 1})
    )
    assert _selected(capped) == ["r4", "r1"]
    forced = select_table(
        line,
        _settings(
            strategy="maxmin", features=["x", "y"], standardisation="none", forced=["r1"], batch_size=2
        ),
    )
    assert _selected(forced) == ["r1", "r5"]
    # z-scores: the constant feature y contributes nothing
    scaled = select_table(line, _settings(strategy="maxmin", features=["x", "y"], batch_size=2)).table
    assert scaled.loc["r5", "select_score"] == pytest.approx(7.0 / np.std([0, 1, 2, 3, 10]))


def test_pareto_and_weighted_sum():
    points = _table(gap=[1.0, 2.0, 5.0, 3.0, 4.0], cost=[5.0, 2.0, 1.0, 3.0, 4.0])
    objectives = [{"column": "gap"}, {"column": "cost"}]
    pareto = select_table(points, _settings(strategy="pareto", objectives=objectives, batch_size=4))
    assert pareto.table["select_score"].tolist() == [1.0, 1.0, 1.0, 2.0, 3.0]  # the number of the front
    assert _selected(pareto) == ["r1", "r2", "r3", "r4"]  # within a front: by record ID
    assert pareto.summary["rows_sharing_a_score"] == 2
    weighted = select_table(
        points,
        _settings(
            strategy="weighted_sum",
            objectives=[{"column": "gap", "weight": 3.0}, {"column": "cost", "weight": 1.0}],
            batch_size=1,
        ),
    )
    # (3 * gap_scaled + cost_scaled) / 4 with both scaled to 0..1: r1 0.25, r2 0.25, r3 0.75, r4 0.5, r5 0.75
    assert weighted.table["select_score"].tolist() == pytest.approx([0.25, 0.25, 0.75, 0.5, 0.75])
    assert _selected(weighted) == ["r1"]  # the tie with r2 goes to the smaller record ID


# ------------------------------------------------------------------- forced
def test_forced_rows_are_taken_first_and_keep_their_rank(table):
    result = select_table(table, _settings(forced=["r4", "r1"], caps={"metal": 1}))
    out = result.table
    assert _selected(result) == ["r4", "r1", "r7"]  # r2 and r5 are Fe, like the forced r1
    assert out.loc["r4", "select_reason"] == "selected: forced (rank 6 of 6)"
    assert out.loc["r4", "select_batch_position"] == 1 and out.loc["r4", "select_rank"] == 6
    assert out.loc["r2", "select_reason"].startswith("not selected: cap reached (metal = Fe: 1 of 1)")
    assert result.summary["forced"] == 2


def test_a_forced_row_without_a_score_is_still_taken(table):
    result = select_table(table, _settings(forced=["r3"]))
    out = result.table
    assert _selected(result)[0] == "r3" and out.loc["r3", "select_reason"] == "selected: forced"
    assert pd.isna(out.loc["r3", "select_score"]) and out.loc["r3", "select_status"] == "ok"


def test_a_forced_row_that_is_not_eligible_stops_the_stage_unless_told_to_skip(table):
    with pytest.raises(SelectError, match="r8 is not eligible \\(did not pass the filters\\)"):
        select_table(table, _settings(forced=["r8"]))
    result = select_table(table, _settings(forced=["r8", "r1"], forced_not_eligible="skip"))
    assert _selected(result)[0] == "r1" and "r8" not in _selected(result)
    assert result.table.loc["r8", "select_reason"] == (
        "not selected: forced, but not eligible (did not pass the filters)"
    )
    assert result.summary["forced_left_out"] == ["r8"] and "r8" in result.warnings[0]
    with pytest.raises(SelectError, match="no row with the record ID nobody"):
        select_table(table, _settings(forced=["nobody"]))


# --------------------------------------------------------------------- cost
def test_cost_from_a_column_with_a_budget(table):
    costs = table.assign(core_h=[40.0, 70.0, 5.0, 10.0, 50.0, 5.0, None, 1.0])
    settings = _settings(
        batch_size=4, cost={"source": "column", "column": "core_h", "unit": "core_h", "budget": 100}
    )
    result = select_table(costs, settings)
    out = result.table
    # order: r2 (70), r5 (50: does not fit), r6 (5), r1 (40: does not fit), r4 (10); r7 has no cost
    assert _selected(result) == ["r2", "r6", "r4"]
    assert out.loc["r5", "select_reason"] == (
        "not selected: budget (cost 50 core_h, 30 of 100 core_h left); rank 2 of 5"
    )
    assert out.loc["r7", "select_reason"] == "not ranked: missing value in the cost"
    assert pd.isna(out.loc["r7", "select_cost"]) and out.loc["r2", "select_cost"] == 70.0
    assert (out["select_cost_unit"] == "core_h").all()
    assert result.summary["cost"] == {
        "unit": "core_h",
        "source": "column core_h",
        "batch_total": 85.0,
        "batch_rows_without_cost": 0,
        "budget": 100.0,
    }


def test_without_a_budget_a_missing_cost_does_not_exclude_a_row_and_is_reported(table):
    costs = table.assign(core_h=[40.0, None, 5.0, 10.0, 50.0, 5.0, 2.0, 1.0])
    result = select_table(costs, _settings(cost={"source": "column", "column": "core_h", "unit": "core_h"}))
    assert _selected(result) == ["r2", "r5", "r7"]
    assert result.summary["cost"]["batch_total"] == 52.0
    assert result.summary["cost"]["batch_rows_without_cost"] == 1
    assert "1 row(s) of the batch have no cost" in result.warnings[0]


def test_cost_from_a_power_law_with_coefficients_of_the_user(table):
    settings = _settings(cost={"source": "power_law", "coefficient": 0.5, "exponent": 2, "unit": "core_h"})
    result = select_table(table, settings)
    assert result.table["select_cost"].tolist() == [0.5 * n * n for n in range(10, 90, 10)]
    assert result.summary["cost"]["source"] == "0.5 * n_atoms ** 2 (coefficients of the config)"
    assert result.summary["cost"]["batch_total"] == 0.5 * (20**2 + 50**2 + 70**2)


def test_per_cost_ranks_by_benefit_per_unit_cost(table):
    data = _table(p_hit=[0.9, 0.5, 0.4, 0.2], core_h=[900.0, 100.0, 0.0, None])
    settings = _settings(
        strategy="per_cost",
        column="p_hit",
        batch_size=1,
        cost={"source": "column", "column": "core_h", "unit": "core_h"},
    )
    result = select_table(data, settings)
    assert _selected(result) == ["r2"]  # 0.005 per core-hour against 0.001
    assert result.table.loc[["r1", "r2"], "select_score"].tolist() == pytest.approx([0.001, 0.005])
    assert (
        result.table.loc["r3", "select_reason"]
        == "not ranked: missing value in the cost (it must be positive)"
    )
    assert (
        result.table.loc["r4", "select_reason"]
        == "not ranked: missing value in the cost (it must be positive)"
    )
    with pytest.raises(SelectError, match="never negative"):
        select_table(data.assign(p_hit=[0.9, -0.5, 0.4, 0.2]), settings)


# ------------------------------------------------------- the study's preset
def test_the_acquisition_preset_on_columns_named_in_the_config():
    pool = _table(
        mu=[0.50, 0.45, 0.60, 0.55, 0.40],
        sigma_tree=[0.30, 0.10, 0.50, 0.20, 0.10],
        is_ood=[False, False, True, False, None],
        topology=["pcu", "cds", "pcu", "dia", "cds"],
    )
    settings = _settings(
        strategy="mofal_acquisition",
        mean_column="mu",
        spread_column="sigma_tree",
        ood_column="is_ood",
        acquisition={"labels_per_group": {"pcu": 3, "cds": 1}},
        batch_size=2,
    )
    result = select_table(pool, settings)
    out = result.table
    # mu - sigma - 0.3 / max(1, N) + 0.5 * ood
    assert out.loc[["r1", "r2", "r3", "r4"], "select_score"].tolist() == pytest.approx(
        [0.50 - 0.30 - 0.10, 0.45 - 0.10 - 0.30, 0.60 - 0.50 - 0.10 + 0.50, 0.55 - 0.20 - 0.30]
    )
    assert _selected(result) == ["r2", "r4"]  # 0.05 and 0.05: the tie goes to the smaller record ID
    assert out.loc["r5", "select_reason"] == "not ranked: missing value in is_ood"
    assert result.summary["direction"] == "minimise"
    # the defaults of the preset are the columns of the prediction stage and the constants of the study
    default = SelectConfig(strategy="mofal_acquisition")
    assert (default.kappa, default.acquisition.alpha, default.acquisition.beta) == (1.0, 0.3, 0.5)
    assert default.spread() == "prediction_sigma_tree" and default.ood_column == "prediction_ood"
    assert SelectConfig(strategy="lcb").spread() == "prediction_uncertainty"


# ----------------------------------------------------------- failure modes
def test_a_named_column_that_is_absent_is_a_clear_error(table):
    with pytest.raises(
        SelectError, match=re.escape("select.strategy greedy: the table has no column 'predicton'")
    ):
        select_table(table, _settings(column="predicton"))
    with pytest.raises(SelectError, match="did you mean 'prediction'"):
        select_table(table, _settings(column="predicton"))
    with pytest.raises(
        SelectError, match=re.escape("select.strategy mofal_acquisition: the table has no column")
    ):
        select_table(table, _settings(strategy="mofal_acquisition"))
    with pytest.raises(SelectError, match=re.escape("select.caps: the table has no column 'substituent'")):
        select_table(table, _settings(caps={"substituent": 2}))
    with pytest.raises(SelectError, match=re.escape("select.tie_break")):
        select_table(table, _settings(tie_break=["nothing"]))
    with pytest.raises(SelectError, match=re.escape("select.cost.column: the table has no column 'core_h'")):
        select_table(table, _settings(cost={"source": "column", "column": "core_h", "unit": "core_h"}))
    with pytest.raises(SelectError, match="does not hold numbers"):
        select_table(table, _settings(column="metal"))
    flags = table.assign(prediction_sigma_tree=0.1, prediction_ood="no")
    with pytest.raises(SelectError, match="the out-of-domain flag must be true or false, not 'no'"):
        select_table(flags, _settings(strategy="mofal_acquisition"))
    with pytest.raises(SelectError, match="negative cost"):
        select_table(
            table.assign(c=-1.0), _settings(cost={"source": "column", "column": "c", "unit": "core_h"})
        )


def test_the_config_section_is_validated():
    def problem(**values) -> str:
        with pytest.raises(ValidationError) as caught:
            SelectConfig(**values)
        return str(caught.value)

    assert "needs batch_size" in problem(enabled=True)
    assert "do not fit in a batch of 1" in problem(batch_size=1, forced=["a", "b"])
    assert "needs two or more objectives" in problem(strategy="pareto", objectives=[{"column": "a"}])
    assert "needs objectives" in problem(strategy="weighted_sum")
    assert "needs features" in problem(strategy="maxmin")
    assert "needs a cost" in problem(strategy="per_cost")
    assert "budget needs a cost" in problem(cost={"budget": 10})
    assert "unit is required" in problem(cost={"source": "column", "column": "c"})
    assert "needs coefficient and exponent" in problem(cost={"source": "power_law", "unit": "core_h"})
    assert "needs column" in problem(cost={"source": "column", "unit": "core_h"})
    assert "a cap must be at least 1" in problem(caps={"metal": 0})
    assert "duplicate forced" in problem(forced=["a", "a"])
    assert "cannot parse filter" in problem(eligible=["n_atoms <"])
    assert "label counts cannot be negative" in problem(acquisition={"labels_per_group": {"pcu": -1}})
    assert "each objective column may appear once" in problem(objectives=[{"column": "a"}, {"column": "a"}])
    assert "Extra inputs are not permitted" in problem(batchsize=3)
    assert SelectConfig().enabled is False  # off by default
