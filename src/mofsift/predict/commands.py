"""What the commands ``train``, ``evaluate`` and the direct form of ``predict`` do.

:mod:`mofsift.cli` holds the options and prints; the work and its error messages are here. A
function returns the lines to print, or raises :class:`CommandError` with the exit code of the
command line: 2 for input that is invalid or does not exist (a spec, an option, a table), 1 for
work that cannot be done (scikit-learn missing, a model that cannot be loaded, too few rows).
None of these commands downloads anything.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from mofsift.io.tables import ID_COLUMN, write_table
from mofsift.predict import columns as C
from mofsift.predict.applicability import PRESETS as APPLICABILITY_PRESETS
from mofsift.predict.calibration import CalibrationError
from mofsift.predict.dataset import Dataset, DatasetError, build_dataset, read_table_file
from mofsift.predict.features import FeatureError, get_feature_set, get_input_map
from mofsift.predict.models import MODEL_PRESETS, MissingDependencyError, ModelError
from mofsift.predict.spec import SpecError, TrainSpec, parse_train_spec, read_spec_file

MODEL_WARNING = (
    "A model folder holds a joblib (pickle) file: loading it runs code. "
    "Use only models from a source you trust."
)


class CommandError(Exception):
    """A command cannot go on; ``code`` is its exit code."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _dataset(
    table_path: Path,
    target: str,
    unit: str,
    *,
    id_column: str,
    feature_set: str,
    input_map: str | Mapping[str, str],
    group_columns: Sequence[str],
    structure_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, Dataset]:
    try:
        get_feature_set(feature_set)
        get_input_map(input_map)
        table = read_table_file(table_path, id_column)
        dataset = build_dataset(
            table,
            target,
            unit,
            feature_set=feature_set,
            input_map=input_map,
            group_columns=group_columns,
            structure_columns=structure_columns,
            source=table_path,
        )
    except (DatasetError, FeatureError) as err:
        raise CommandError(str(err), 2) from err
    return table, dataset


# -------------------------------------------------------------------- train
def merged_spec(spec_file: Path | None, overrides: Mapping[str, Any]) -> TrainSpec:
    """The training spec of a file with the options of the command line laid over it."""
    try:
        data = read_spec_file(spec_file) if spec_file is not None else {}
    except SpecError as err:
        raise CommandError(str(err), 2) from err
    for key, value in overrides.items():
        if value is None or value == [] or value == ():
            continue
        if key in ("target_column", "target_unit"):
            target = dict(data.get("target") or {}) if isinstance(data.get("target"), dict) else {}
            target[key.removeprefix("target_")] = value
            data["target"] = target
        elif key in ("calibration_fraction", "calibration_method"):
            part = dict(data.get("calibration") or {}) if isinstance(data.get("calibration"), dict) else {}
            part[key.removeprefix("calibration_")] = value
            data["calibration"] = part
        else:
            data[key] = str(value) if isinstance(value, Path) else value
    missing = [
        option
        for key, option in (("table", "--table"), ("target", "--target and --unit"), ("output", "--out"))
        if key not in data
    ]
    if missing:
        raise CommandError(
            "train needs a table, a target with its unit and an output folder: give "
            f"{', '.join(missing)} or a spec file that names them",
            2,
        )
    try:
        return parse_train_spec(data, str(spec_file) if spec_file is not None else "options")
    except SpecError as err:
        raise CommandError(str(err), 2) from err


def train_command(spec_file: Path | None, overrides: Mapping[str, Any], *, force: bool = False) -> list[str]:
    """Train a model from a labelled table and write its folder."""
    from mofsift.predict import registry
    from mofsift.predict.train import TrainError, train

    spec = merged_spec(spec_file, overrides)
    unknown = [a for a in spec.applicability if a not in APPLICABILITY_PRESETS]
    if unknown:
        raise CommandError(
            f"unknown applicability rule {', '.join(unknown)}; "
            f"known: {', '.join(sorted(APPLICABILITY_PRESETS))}",
            2,
        )
    if isinstance(spec.model, str) and spec.model not in MODEL_PRESETS:
        raise CommandError(
            f"unknown model preset {spec.model!r}; known: {', '.join(sorted(MODEL_PRESETS))}", 2
        )
    out = Path(spec.output)
    if not force and any((out / name).exists() for name in (registry.ESTIMATOR_FILE, registry.CARD_FILE)):
        raise CommandError(f"{out} already holds a model; use --force to replace it", 1)
    _, dataset = _dataset(
        Path(spec.table),
        spec.target.column,
        spec.target.unit,
        id_column=spec.id_column,
        feature_set=spec.feature_set,
        input_map=spec.input_map,
        group_columns=spec.group_columns,
        structure_columns=spec.structure_columns,
    )
    try:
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
        card = registry.save_model(result, out, overwrite=force)
    except MissingDependencyError as err:
        raise CommandError(f"train cannot run: {err}", 1) from err
    except (TrainError, ModelError, CalibrationError) as err:
        raise CommandError(f"train cannot run: {err}", 1) from err

    data = card["training_data"]
    lines = [
        f"train: model {registry.model_label(card)} ({card['model']['kind']}, {card['feature_set']['name']}@"
        f"{card['feature_set']['version']}) for {card['target']['name']} in {card['target']['unit']}",
        f"  table: {data['n_rows']} row(s): {data['n_labelled']} labelled, {data['n_unlabelled']} not, "
        f"{data['n_incomplete_features']} with a missing feature",
        f"  used: {data['n_training']} for training, {data['n_calibration']} for calibration",
    ]
    lines += [f"  note: {note}" for note in result.notes]
    calibration = card["calibration"]
    if calibration is None:
        lines.append("  no calibration set: the model gives no interval (calibration.fraction is 0)")
    else:
        lines.append(
            f"  calibration: {calibration['method']} on {calibration['n']} row(s) kept apart from training"
        )
    held = card["training_metrics"]["calibration_holdout"]
    if held is not None:
        if "refused" in held:
            lines.append(f"  error on the calibration rows: not computed ({held['refused']})")
        else:
            mae = held["mae"]
            lines.append(
                f"  error on the calibration rows (n = {held['n']}): MAE {mae['value']:g} "
                f"[{mae['ci_low']:g}, {mae['ci_high']:g}] {card['target']['unit']}"
            )
    lines += [
        f"  applicability: {', '.join(r['preset'] for r in card['applicability']) or 'none'}",
        f"  model folder: {out}",
        f"  estimator sha256: {card['estimator']['sha256']}",
        f"  {MODEL_WARNING}",
    ]
    return lines


# ------------------------------------------------------------------ predict
def predict_command(
    table_path: Path,
    model_dir: Path,
    out: Path,
    *,
    id_column: str = ID_COLUMN,
    input_map: str = "mofsift",
    on_missing_feature: str = "skip",
    interval_level: float | None = 0.9,
    applicability: str = "auto",
    allow_version_mismatch: bool = False,
    force: bool = False,
) -> list[str]:
    """Apply a model to any table and write the table with the prediction columns added."""
    from mofsift.predict import registry
    from mofsift.predict.inference import ON_MISSING, predict_table

    if on_missing_feature not in ON_MISSING:
        raise CommandError(f"--on-missing-feature must be one of {', '.join(ON_MISSING)}", 2)
    if interval_level is not None and not 0 < interval_level < 1:
        raise CommandError("--interval-level must lie between 0 and 1", 2)
    if out.exists() and not force:
        raise CommandError(f"{out} already exists; use --force to overwrite it", 1)
    try:
        get_input_map(input_map)
        table = read_table_file(table_path, id_column)
    except (DatasetError, FeatureError) as err:
        raise CommandError(str(err), 2) from err
    clash = [c for c in C.COLUMNS if c in table.columns]
    if clash:
        raise CommandError(
            f"{table_path} already has prediction columns ({', '.join(clash[:3])}, ...); predict a table "
            "that has none",
            2,
        )
    try:
        loaded = registry.load_model(
            model_dir, on_version_mismatch="warn" if allow_version_mismatch else "error"
        )
        outcome = predict_table(
            table,
            loaded,
            on_missing_feature=on_missing_feature,
            interval_level=interval_level,
            applicability=applicability,
            input_map=input_map,
        )
    except (MissingDependencyError, ModelError) as err:
        raise CommandError(f"predict cannot run: {err}", 1) from err
    result = pd.concat([table, outcome.columns], axis=1)
    result.index.name = ID_COLUMN
    write_table(result, out)
    return [*prediction_lines(outcome.details, outcome.notes, len(result)), f"  table: {out}"]


def prediction_lines(details: Mapping[str, Any], notes: Sequence[str], n_rows: int) -> list[str]:
    """What a prediction run did, for the command line (the stage and the direct form share it)."""
    model, counts = details["model"], details["reliability"]
    lines = [
        f"predict: {n_rows} row(s): {details['predicted']} predicted, {n_rows - details['predicted']} not",
        f"    model {model['label']}: {model['target']} in {model['unit']}, {model['feature_set']}, "
        f"trained on {model['n_training']} row(s)",
    ]
    if details["applicability"]:
        lines.append(
            f"    applicability ({details['applicability']}): {details['out_of_domain']} of "
            f"{details['predicted']} predicted row(s) flagged out of domain; a flag, not a rejection"
        )
    else:
        lines.append("    applicability: not assessed")
    interval = details["interval"]
    if interval["method"]:
        lines.append(
            f"    interval: {interval['method']} at nominal level {interval['level']:g}; the level holds "
            "only for rows exchangeable with the calibration rows"
        )
    if details["imputed"]:
        lines.append(f"    {details['imputed']} row(s) predicted from imputed features")
    lines.append("    reliability: " + ", ".join(f"{n} {name}" for name, n in counts.items() if n))
    lines += [f"  note: {note}" for note in notes]
    return lines


# ----------------------------------------------------------------- evaluate
def evaluate_command(
    table_path: Path,
    target: str,
    unit: str,
    out: Path,
    *,
    model_dir: Path | None = None,
    preset: str | None = None,
    predictions: Path | None = None,
    split: str = "random",
    folds: int = 5,
    group_columns: Sequence[str] = (),
    thresholds: Sequence[float] = (),
    interval_level: float | None = 0.9,
    calibration_fraction: float = 0.0,
    applicability: str = "auto",
    min_rows: int = 10,
    seed: int = 0,
    id_column: str = ID_COLUMN,
    feature_set: str = "mofal_c",
    input_map: str = "mofsift",
    prediction_column: str = "prediction",
    allow_version_mismatch: bool = False,
    n_jobs: int = 1,
) -> list[str]:
    """Evaluate a model, a model preset on a split, or existing predictions; write JSON and text."""
    from mofsift.predict import evaluation as E

    chosen = [
        name
        for name, value in (("--model", model_dir), ("--preset", preset), ("--predictions", predictions))
        if value
    ]
    if len(chosen) != 1:
        raise CommandError("evaluate needs exactly one of --model, --preset and --predictions", 2)
    if min_rows < 2:
        raise CommandError("--min-rows must be at least 2", 2)
    if interval_level is not None and not 0 < interval_level < 1:
        raise CommandError("--interval-level must lie between 0 and 1", 2)
    try:
        if predictions is not None:
            try:
                labels = read_table_file(table_path, id_column)
                found = read_table_file(predictions, id_column)
            except DatasetError as err:
                raise CommandError(str(err), 2) from err
            report = E.evaluate_predictions(
                labels,
                found,
                target=target,
                unit=unit,
                prediction_column=prediction_column,
                group_columns=group_columns,
                thresholds=thresholds,
                interval_level=interval_level,
                min_rows=min_rows,
                seed=seed,
            )
        elif model_dir is not None:
            from mofsift.predict import registry

            loaded = registry.load_model(
                model_dir, on_version_mismatch="warn" if allow_version_mismatch else "error"
            )
            _, dataset = _dataset(
                table_path,
                target,
                unit,
                id_column=id_column,
                feature_set=loaded.card["feature_set"]["name"],
                input_map=input_map,
                group_columns=group_columns,
            )
            report = E.evaluate_model(
                loaded,
                dataset,
                thresholds=thresholds,
                interval_level=interval_level,
                applicability=applicability,
                min_rows=min_rows,
                seed=seed,
            )
        else:
            assert preset is not None
            if preset not in MODEL_PRESETS:
                raise CommandError(
                    f"unknown model preset {preset!r}; known: {', '.join(sorted(MODEL_PRESETS))}", 2
                )
            if applicability not in ("auto", "none", *APPLICABILITY_PRESETS):
                raise CommandError(f"unknown applicability rule {applicability!r}", 2)
            _, dataset = _dataset(
                table_path,
                target,
                unit,
                id_column=id_column,
                feature_set=feature_set,
                input_map=input_map,
                group_columns=group_columns,
            )
            rule = {"auto": "mofal_range", "none": None}.get(applicability, applicability)
            report = E.cross_validate(
                dataset,
                preset,
                split=split,
                folds=folds,
                seed=seed,
                thresholds=thresholds,
                calibration_fraction=calibration_fraction,
                interval_level=interval_level,
                applicability=rule,
                n_jobs=n_jobs,
                min_rows=min_rows,
            )
    except MissingDependencyError as err:
        raise CommandError(f"evaluate cannot run: {err}", 1) from err
    except (DatasetError, E.EvaluationError) as err:
        raise CommandError(str(err), 2) from err
    except (ModelError, CalibrationError) as err:
        raise CommandError(f"evaluate cannot run: {err}", 1) from err
    summary = E.summary_text(report)
    _write_text(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    text_path = out.with_suffix(".txt")
    _write_text(text_path, summary)
    return [*summary.rstrip("\n").split("\n"), "", f"  report: {out}", f"  summary: {text_path}"]
