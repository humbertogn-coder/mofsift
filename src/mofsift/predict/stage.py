"""The predict stage: add the prediction columns of a trained model to the score table.

Off unless ``predict.enabled`` is true. Like every stage it only adds columns and writes a
status and a reason for every row. A row is ``ok`` when it was predicted, ``skipped`` when a
feature the model reads is missing (``failed`` with ``predict.on_missing_feature: fail``). A
model that cannot be loaded (missing folder, wrong checksum, another scikit-learn version,
scikit-learn not installed) stops the stage with a message; no table is written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from mofsift.config import Config
from mofsift.predict.columns import COLUMNS, STAGE
from mofsift.predict.inference import predict_table
from mofsift.predict.models import MissingDependencyError, ModelError
from mofsift.predict.registry import LoadedModel, load_model, read_card
from mofsift.stages import check_contract

__all__ = ["STAGE", "PredictResult", "PredictStageError", "model_folder", "model_warning", "run"]


class PredictStageError(RuntimeError):
    """The stage cannot run: it is disabled, or its model cannot be used."""


@dataclass
class PredictResult:
    table: pd.DataFrame
    details: dict[str, Any]
    notes: list[str] = field(default_factory=list)


def model_folder(cfg: Config, config_dir: str | Path) -> Path:
    """The model folder of the config; a relative path is taken from the folder of the config file."""
    if cfg.predict.model is None:
        raise PredictStageError("predict.model is not set")
    folder = Path(cfg.predict.model)
    return folder if folder.is_absolute() else Path(config_dir) / folder


def run(
    table: pd.DataFrame,
    cfg: Config,
    workdir: str | Path | None = None,
    *,
    config_dir: str | Path = ".",
    loaded: LoadedModel | None = None,
) -> PredictResult:
    """Add the prediction columns. ``loaded`` replaces reading the model folder (for tests)."""
    if not cfg.predict.enabled:
        raise PredictStageError("predict is disabled in the config (predict.enabled: false)")
    clash = [c for c in COLUMNS if c in table.columns]
    if clash:
        raise ValueError(
            f"the input table already has columns written by the predict stage: {', '.join(clash)}"
        )
    try:
        if loaded is None:
            loaded = load_model(
                model_folder(cfg, config_dir), on_version_mismatch=cfg.predict.on_version_mismatch
            )
        outcome = predict_table(
            table,
            loaded,
            on_missing_feature=cfg.predict.on_missing_feature,
            interval_level=cfg.predict.interval_level,
            applicability=cfg.predict.applicability,
        )
    except (ModelError, MissingDependencyError) as err:
        raise PredictStageError(str(err)) from err
    out = pd.concat([table, outcome.columns], axis=1)
    check_contract(table, out, STAGE)
    return PredictResult(out, outcome.details, outcome.notes)


def model_warning(cfg: Config, config_dir: str | Path, meta: dict[str, Any] | None) -> str | None:
    """Whether the model of the config is still the one that produced the predict table.

    Reads the model card only (no code of the model runs). Returns a sentence for the list of
    warnings of an export, or ``None``.
    """
    if not cfg.predict.enabled or meta is None:
        return None
    recorded = ((meta.get("details") or {}).get("model") or {}).get("estimator_sha256")
    if not recorded:
        return None
    try:
        current = read_card(model_folder(cfg, config_dir))["estimator"]["sha256"]
    except (ModelError, PredictStageError) as err:
        return f"the model of the predictions cannot be checked: {err}"
    if current != recorded:
        return (
            "04a_predict.csv was made with another model than the one predict.model names now "
            f"({recorded[:12]} then, {current[:12]} now); run 'mofsift predict' and the stages after it again"
        )
    return None
