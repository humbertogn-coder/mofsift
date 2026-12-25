"""``campaign update``: train a model with the labels of the campaign, next to the earlier ones.

No model is replaced. The first one trained stays in ``models/001`` and is the frozen model that
every later one is compared with, on labels neither was trained with (``campaign report``).
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from mofsift.campaign.core import ACCEPTED, Campaign, CampaignError, _dump, write_text
from mofsift.io.tables import read_table, write_table

INFO, POOL_PREDICTIONS, TRAINING_TABLE = "model.json", "pool_predictions.csv", "training_table.csv"


def pool(campaign: Campaign) -> pd.DataFrame:
    """Every candidate any round could choose from; the row of the latest round that held it."""
    tables = [read_table(r.folder / "pool.csv") for r in campaign.rounds()]
    if not tables:
        raise CampaignError("the campaign has no round yet; run 'mofsift campaign select' first")
    out = tables[-1]
    for table in reversed(tables[:-1]):
        out = pd.concat([out, table[~table.index.isin(out.index)]])
    return out.sort_index()


def update(campaign: Campaign, spec_file: str | Path) -> dict[str, Any]:
    """Train on the base table of the spec (if it names one) plus every accepted label."""
    from mofsift.predict import registry
    from mofsift.predict.dataset import DatasetError, build_dataset, read_table_file
    from mofsift.predict.features import FeatureError
    from mofsift.predict.inference import predict_table
    from mofsift.predict.spec import SpecError, parse_train_spec, read_spec_file
    from mofsift.predict.train import TrainError, train

    campaign.require_intact()
    number = sum(e["step"] == "update" for e in campaign.journal()) + 1
    folder = campaign.folder / "models" / f"{number:03d}"
    try:
        data = read_spec_file(spec_file)
        if "output" in data:
            raise CampaignError(f"{spec_file}: remove 'output'; the model goes into {folder}")
        base = data.get("table")
        spec = parse_train_spec(
            {**data, "table": str(folder / TRAINING_TABLE), "output": str(folder / "model")}, str(spec_file)
        )
        if spec.id_column != "id":
            raise CampaignError(f"{spec_file}: id_column must be 'id' in a campaign")
        unit = campaign.state["target"]["unit"]
        if spec.target.unit != unit:
            raise CampaignError(f"{spec_file}: the target is in {spec.target.unit}, the campaign in {unit}")
        labels = campaign.labels()
        accepted = labels[labels["outcome"] == ACCEPTED]
        candidates = pool(campaign)
        rows = candidates.loc[accepted.index].copy()
        if spec.target.column in rows.columns:
            raise CampaignError(f"{spec_file}: the pool already has a column {spec.target.column!r}")
        rows[spec.target.column] = accepted["value"]
        table = rows
        if base is not None:
            first = read_table_file(base)
            if spec.target.column not in first.columns:
                raise CampaignError(f"{base}: no column {spec.target.column!r}")
            twice = first.index.intersection(rows.index)
            if len(twice):
                raise CampaignError(f"{base} already holds {', '.join(map(str, twice[:5]))} of the campaign")
            table = pd.concat([first, rows])
        if folder.exists():  # left by an update that stopped before its journal line
            shutil.rmtree(folder)
        write_table(table, folder / TRAINING_TABLE)
        dataset = build_dataset(
            table,
            spec.target.column,
            spec.target.unit,
            feature_set=spec.feature_set,
            input_map=spec.input_map,
            group_columns=spec.group_columns,
            structure_columns=spec.structure_columns,
            source=folder / TRAINING_TABLE,
        )
        result = train(
            dataset,
            spec.model,
            name=spec.name,
            seed=spec.seed,
            calibration_fraction=spec.calibration.fraction,
            calibration_method=spec.calibration.method,
            calibration_group_columns=spec.calibration.group_columns,
            applicability=spec.applicability,
            n_jobs=spec.n_jobs,
        )
        used = {"training": set(result.training_ids), "calibration": set(result.calibration_ids)}
        mine = {what: sorted(ids & set(map(str, accepted.index))) for what, ids in used.items()}
        if len(accepted) and not any(mine.values()):
            raise CampaignError(
                f"none of the {len(accepted)} accepted label(s) can be used: a feature the model needs is "
                "missing in their rows"
            )
        card = registry.save_model(result, folder / "model")
    except CampaignError:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except (SpecError, DatasetError, FeatureError, TrainError, ValueError, OSError, ImportError) as err:
        shutil.rmtree(folder, ignore_errors=True)
        raise CampaignError(f"the model was not trained: {err}") from err
    outcome = predict_table(candidates, registry.load_model(folder / "model"), input_map=spec.input_map)
    write_table(outcome.columns, folder / POOL_PREDICTIONS)
    info = {
        "model": registry.model_label(card),
        "campaign_labels": mine,
        "campaign_labels_not_used": sorted(set(map(str, accepted.index)) - set().union(*mine.values())),
        "rows_used": sorted(used["training"] | used["calibration"]),
        "input_map": spec.input_map,
        "structure_columns": spec.structure_columns,
        "notes": result.notes,
        "base_table": None if base is None else {"name": Path(base).name, "n_rows": len(table) - len(rows)},
        "after_round": len(campaign.rounds()),
    }
    write_text(folder / INFO, _dump(info))
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    campaign.log("update", {"model": number, "n_campaign_labels": sum(map(len, mine.values()))}, files)
    return {**info, "number": number, "folder": folder / "model"}


def predictions(folder: Path, candidates: pd.DataFrame, info: Mapping[str, Any]) -> pd.Series:
    """Predictions of a stored model; those it was not asked for when it was trained are made now."""
    known = read_table(folder / POOL_PREDICTIONS)["prediction"]
    new = candidates[~candidates.index.isin(known.index)]
    if len(new):
        from mofsift.predict import registry
        from mofsift.predict.inference import predict_table

        found = predict_table(new, registry.load_model(folder / "model"), input_map=info["input_map"])
        known = pd.concat([known, found.columns["prediction"]])
    return known.reindex(candidates.index)


def seen(folder: Path, candidates: pd.DataFrame, info: Mapping[str, Any]) -> set[str]:
    """Candidates that hold the structure of a row the model was trained or calibrated with.

    One framework can have several record IDs. Rows count as one structure when they share a value of
    the identity columns of qc (as far as both tables have them) or every feature of the model.
    """
    from mofsift.predict import registry
    from mofsift.predict.dataset import identical_rows
    from mofsift.predict.features import compute_features
    from mofsift.predict.splits import STRUCTURE_COLUMNS, merge_groups

    used = read_table(folder / TRAINING_TABLE).loc[info["rows_used"]]
    columns = info["structure_columns"] or [c for c in STRUCTURE_COLUMNS if c in used and c in candidates]
    both = pd.concat([used, candidates])
    feature_set = registry.read_card(folder / "model")["feature_set"]["name"]
    features = compute_features(both.reset_index(drop=True), feature_set, info["input_map"]).values
    keys = [identical_rows(features).tolist(), *(both[c].astype(object).tolist() for c in columns)]
    groups = merge_groups(*keys)
    trained = set(groups[: len(used)])
    same = {str(i) for i, g in zip(candidates.index, groups[len(used) :], strict=True) if g in trained}
    return same | (set(info["rows_used"]) & set(map(str, candidates.index)))
