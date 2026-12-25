"""Run stages from a config file: resolve folders, read and write the working tables.

Each stage reads the table of the stage before it and writes its own, so a run can be
stopped and resumed at any stage. Next to each table a small ``.meta.json`` records what
produced it (version, config hash, tool versions, counts). The export reads these records
to say in the manifest what produced the bundle, and to warn when a table is older than
the table or the config it depends on.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pandas as pd

from mofsift import __version__, describe, export, filtering, generate, qc, score
from mofsift import select as selection
from mofsift.config import Config, export_dir, load_config, resolve_path
from mofsift.describe.provenance import reported_tools
from mofsift.describe.relax import RELAXED, relaxed_path
from mofsift.describe.xtb import table_notices as xtb_table_notices
from mofsift.filters import FilterError
from mofsift.io.tables import TableError, read_table, sha256_file, stage_table_path, write_table
from mofsift.plan import plan_stages
from mofsift.predict import stage as predict_stage
from mofsift.select.stage import SelectError
from mofsift.stages import status_counts

IMPLEMENTED = ("generate", "qc", "describe", "score", "filter", "export")
"""Stages that this version can run, in order."""
TABLE_STAGES = ("generate", "qc", "describe", "score", "filter")
"""The stages that always write a working table, in order: each one reads the table before it."""
RUN_LOG = "run.log"
_STAGE_SECTIONS: dict[str, str] = {
    "generate": "'seed' or 'generate'",
    "qc": "'qc'",
    "describe": "'describe' (or tools.zeopp)",
    "score": "'score'",
    "predict": "'predict'",
    "filter": "'filter'",
    "select": "'select'",
}
"""The part of the config each stage reads, as it is named in a warning."""


def table_stages(cfg: Config) -> tuple[str, ...]:
    """The stages that write a working table under ``cfg``, in order.

    ``predict`` stands between score and filter, and ``select`` after filter, when they are on.
    """
    stages = list(TABLE_STAGES)
    if cfg.predict.enabled:
        stages.insert(stages.index(score.STAGE) + 1, predict_stage.STAGE)
    if cfg.select.enabled:
        stages.append(selection.STAGE)
    return tuple(stages)


class RunnerError(RuntimeError):
    """A stage cannot run (for example its input table does not exist yet)."""


class InvalidFilterError(RunnerError):
    """A filter of the config cannot be applied to the table (unknown column, wrong type)."""


class InvalidSelectionError(RunnerError):
    """The select section names a column or a row the table does not have."""


def stage_config_hash(cfg: Config, stage: str) -> str:
    """SHA-256 of the part of the config that ``stage`` reads.

    Changing a filter does not make the descriptors out of date; this hash says which
    tables a change of the config does affect.
    """
    dump = cfg.model_dump(mode="json")
    if stage == "generate":
        part = {"seed": dump["seed"], "generate": dump["generate"]}
    elif stage == "describe":
        part = {"describe": dump["describe"], "tools.zeopp": dump["tools"]["zeopp"]}
    else:
        part = {stage: dump[stage]}
    text = json.dumps(part, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Run:
    """A config file together with the folders it refers to."""

    config_path: Path
    cfg: Config
    config_dir: Path
    workdir: Path

    @classmethod
    def load(cls, config_path: str | Path) -> Run:
        config_path = Path(config_path)
        cfg = load_config(config_path)
        return cls(
            config_path=config_path,
            cfg=cfg,
            config_dir=config_path.resolve().parent,
            workdir=resolve_path(config_path, cfg.workdir),
        )


@dataclass
class StageOutcome:
    stage: str
    table: pd.DataFrame
    path: Path
    counts: dict[str, int]
    notes: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    written: bool = True  # False when a call computed a block only and left the table alone


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _write_meta(run: Run, outcome: StageOutcome, tools: dict[str, str | None]) -> Path:
    path = outcome.path.with_suffix(".meta.json")
    payload = {
        "stage": outcome.stage,
        "mofsift_version": __version__,
        "project": run.cfg.project,
        "config_hash": run.cfg.config_hash(),
        "stage_config_hash": stage_config_hash(run.cfg, outcome.stage),
        "table": outcome.path.name,
        "table_sha256": sha256_file(outcome.path),
        "n_rows": len(outcome.table),
        "status_counts": outcome.counts,
        "details": outcome.details,
        "notes": outcome.notes,
        "tools": tools,
        "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def log_event(run: Run, message: str) -> None:
    """Append one line to ``<workdir>/run.log``: what ran, what was skipped and why."""
    run.workdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(run.workdir / RUN_LOG, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{stamp} {message}\n")


def _counts_text(counts: dict[str, int]) -> str:
    return f"{counts['ok']} ok, {counts['skipped']} skipped, {counts['failed']} failed"


def relax_summary_text(summary: dict[str, int]) -> str:
    """One line on what the relaxations gave, for the log and the command line."""
    text = f"{summary['passed']} passed the relaxation checks, {summary['not_passed']} did not"
    if summary["not_converged"]:
        text += f"; {summary['not_converged']} did not converge"
    return text


def run_generate(
    run: Run, *, force: bool = False, progress: generate.stage.Progress | None = None, adapter: Any = None
) -> StageOutcome:
    """Create the candidate table and the structure files."""
    result = generate.run(
        run.cfg, run.workdir, run.config_dir, force=force, adapter=adapter, progress=progress
    )
    path = write_table(result.table, stage_table_path(run.workdir, generate.STAGE))
    outcome = StageOutcome(
        stage=generate.STAGE,
        table=result.table,
        path=path,
        counts=status_counts(result.table, generate.STAGE),
        notes=result.notes,
        details={"source": run.cfg.generate.source, "reused": result.reused, "linkers": result.linkers},
    )
    _write_meta(run, outcome, {**result.tools, "ase": _version("ase")})
    log_event(run, f"generate: {len(result.table)} rows, {_counts_text(outcome.counts)}")
    for note in result.notes:
        log_event(run, f"generate: note: {note}")
    return outcome


def run_qc(run: Run) -> StageOutcome:
    """Check the structures listed in the generate table."""
    source = stage_table_path(run.workdir, generate.STAGE)
    if not source.exists():
        raise RunnerError(
            f"{source} does not exist; run 'mofsift generate {run.config_path}' first "
            "(or 'mofsift run' for all stages)"
        )
    try:
        table = read_table(source)
    except TableError as err:
        raise RunnerError(str(err)) from err
    try:
        checked = qc.run(table, run.cfg, run.workdir)
    except ValueError as err:  # the table cannot be used as input (for example no cif_path column)
        raise RunnerError(f"{source}: {err}") from err
    path = write_table(checked, stage_table_path(run.workdir, qc.STAGE))
    passed = checked["qc_pass"]  # nullable boolean: missing where the checks did not run
    tools = {"ase": _version("ase")}
    if run.cfg.qc.duplicates.enabled:  # the comparison of structures is pymatgen's
        tools["pymatgen"] = _version("pymatgen")
    outcome = StageOutcome(
        stage=qc.STAGE,
        table=checked,
        path=path,
        counts=status_counts(checked, qc.STAGE),
        details={
            "passed": int(passed.sum()),
            "rejected": int((~passed).sum()),
            "input_sha256": sha256_file(source),
            "dimensionality": {
                str(k): int(v) for k, v in checked["qc_dimensionality"].value_counts().sort_index().items()
            },
            "duplicate_rows": int(checked["duplicate_of"].notna().sum()),
        },
    )
    _write_meta(run, outcome, tools)
    log_event(
        run,
        f"qc: {len(checked)} rows, {_counts_text(outcome.counts)}; "
        f"{outcome.details['passed']} passed, {outcome.details['rejected']} rejected",
    )
    return outcome


def run_describe(
    run: Run,
    available: dict[str, bool],
    *,
    only: tuple[str, ...] = describe.SUBSTAGES,
    block: tuple[int, int] | None = None,
    force: bool = False,
    progress: Any = None,
    backends: Any = None,
    retry: describe.Retry | None = None,
) -> StageOutcome:
    """Add the descriptors to the qc table.

    ``available`` says which tools are installed (by tool name, as in ``mofsift doctor``).
    With ``block`` only that part of the table is computed and stored per structure; the
    table itself is written by a later call without ``block``. ``retry`` computes stored
    failures again (``--retry-failed``, ``--retry-reason``).
    """
    source = stage_table_path(run.workdir, qc.STAGE)
    if not source.exists():
        raise RunnerError(
            f"{source} does not exist; run 'mofsift qc {run.config_path}' first "
            "(or 'mofsift run' for all stages)"
        )
    plans = {p.stage: p for p in plan_stages(run.cfg, available)}
    blocked = [p for name, p in plans.items() if name.startswith("describe.") and p.action == "error"]
    if blocked:
        raise RunnerError("; ".join(f"{p.stage} cannot run: {p.reason}" for p in blocked))
    try:
        table = read_table(source)
        result = describe.run(
            table,
            run.cfg,
            run.workdir,
            plans=plans,
            only=only,
            block=block,
            force=force,
            progress=progress,
            backends=backends,
            retry=retry,
            config_dir=run.config_dir,
        )
    except (TableError, ValueError) as err:
        raise RunnerError(f"{source}: {err}") from err

    path = stage_table_path(run.workdir, describe.STAGE)
    reports = {
        name: {
            "status_counts": rep.counts,
            "computed": rep.computed,
            "from_cache": rep.from_cache,
            "reasons": rep.reasons,
            "not_run_because": rep.not_run_because,
            **({"summary": rep.summary} if rep.summary else {}),
            **({"failure_categories": rep.categories} if rep.categories else {}),
            # what this call did with the stored results, and what produced the values of the table
            **({"reuse": rep.reuse, "reuse_details": rep.reuse_details} if name in describe.STORED else {}),
            **({"provenance": rep.provenance} if rep.provenance else {}),
        }
        for name, rep in result.reports.items()
    }
    provenance_warnings = [w for rep in result.reports.values() for w in rep.warnings]
    warnings = [
        f"describe.{name} did not run: {rep.not_run_because}"
        for name, rep in result.reports.items()
        if name != "composition"
        and rep.not_run_because
        and rep.not_run_because != "disabled in the config"
        and rep.counts["ok"] == 0
    ]
    outcome = StageOutcome(
        stage=describe.STAGE,
        table=result.table,
        path=path,
        counts=result.reports["composition"].counts,
        details={
            "substages": reports,
            "only": list(only),
            "block": f"{block[0]}/{block[1]}" if block else None,
            "retry": {"failed": retry.failed, "categories": list(retry.categories)} if retry else None,
            "provenance_warnings": provenance_warnings,
            "input_sha256": sha256_file(source),
        },
        warnings=[*warnings, *provenance_warnings],
        written=block is None,
    )
    if block is None:  # what a reader of the assembled table must know about open-shell rows
        outcome.notes = xtb_table_notices(result.table)
    scope = f" (block {block[0]}/{block[1]})" if block else ""
    for name, rep in result.reports.items():
        extra = f"; computed {rep.computed}, reused {rep.from_cache}" if name != "composition" else ""
        log_event(run, f"describe.{name}{scope}: {_counts_text(rep.counts)}{extra}")
        if rep.summary:
            log_event(run, f"describe.{name}{scope}:   {relax_summary_text(rep.summary)}")
        for line in reuse_lines(reports[name]):
            log_event(run, f"describe.{name}{scope}:   {line}")
        for reason, n in rep.reasons.items():
            log_event(run, f"describe.{name}{scope}:   {n} x {reason}")
    for warning in provenance_warnings:
        log_event(run, f"describe{scope}: warning: {warning}")
    for note in outcome.notes:
        log_event(run, f"describe: note: {note}")
    if block is None:
        write_table(result.table, path)
        # The stage itself reads structures with ASE and takes electronegativities from pymatgen
        # each time it runs. The slow sub-stages are reported from their stored records: the
        # tools that computed the values, which need not be installed on this machine.
        tools: dict[str, str | None] = {"ase": _version("ase")}
        if run.cfg.describe.composition:
            tools["pymatgen"] = _version("pymatgen")
        tools.update(reported_tools({name: rep.provenance for name, rep in result.reports.items()}))
        _write_meta(run, outcome, tools)
    return outcome


def reuse_lines(report: dict[str, Any]) -> list[str]:
    """What a describe call did with stored results, for the log and the command line.

    Empty for the ordinary case (first calculations, results reused unchanged), so that the
    output of a plain run stays as short as it was.
    """
    did = report.get("reuse") or {}
    details = report.get("reuse_details") or {}
    lines = []
    if did.get("archived"):
        lines.append(f"{did['archived']} archived result(s) reused with their original provenance")
    if did.get("recomputed"):
        lines.append(f"{did['recomputed']} computed again after a method change")
    if did.get("retried"):
        lines.append(f"{did['retried']} failure(s) computed again")
    if did.get("forced"):
        lines.append(f"{did['forced']} computed again because of --force")
    lines += [f"  {n} x {text}" for text, n in details.items()]
    categories = report.get("failure_categories") or {}
    if categories:
        lines.append("failures by category: " + ", ".join(f"{n} {c}" for c, n in categories.items()))
    return lines


def run_score(run: Run) -> StageOutcome:
    """Add the synthetic-accessibility components to the describe table."""
    source = stage_table_path(run.workdir, describe.STAGE)
    if not source.exists():
        raise RunnerError(
            f"{source} does not exist; run 'mofsift describe {run.config_path}' first "
            "(or 'mofsift run' for all stages)"
        )
    try:
        result = score.run(read_table(source), run.cfg, run.workdir)
    except (TableError, ValueError) as err:
        raise RunnerError(f"{source}: {err}") from err
    path = write_table(result.table, stage_table_path(run.workdir, score.STAGE))
    outcome = StageOutcome(
        stage=score.STAGE,
        table=result.table,
        path=path,
        counts=status_counts(result.table, score.STAGE),
        details={
            "rows_with_a_value": result.available,
            "reference": result.reference,
            "aggregate": dict(run.cfg.score.aggregate.weights) if run.cfg.score.aggregate.enabled else None,
            "input_sha256": sha256_file(source),
        },
    )
    _write_meta(run, outcome, {"rdkit": _version("rdkit")})
    available = ", ".join(f"{name} {n}" for name, n in result.available.items())
    log_event(
        run,
        f"score: {len(result.table)} rows, {_counts_text(outcome.counts)}; rows with a value: {available}",
    )
    return outcome


def run_predict(run: Run, *, loaded: Any = None) -> StageOutcome:
    """Add the predictions of the model of the config to the score table (``predict.enabled``)."""
    source = stage_table_path(run.workdir, score.STAGE)
    if not run.cfg.predict.enabled:
        raise RunnerError(
            "predict is disabled in the config; set predict.enabled: true and predict.model to use it"
        )
    if not source.exists():
        raise RunnerError(
            f"{source} does not exist; run 'mofsift score {run.config_path}' first "
            "(or 'mofsift run' for all stages)"
        )
    try:
        result = predict_stage.run(
            read_table(source), run.cfg, run.workdir, config_dir=run.config_dir, loaded=loaded
        )
    except predict_stage.PredictStageError as err:
        raise RunnerError(str(err)) from err
    except (TableError, ValueError) as err:
        raise RunnerError(f"{source}: {err}") from err
    path = write_table(result.table, stage_table_path(run.workdir, predict_stage.STAGE))
    outcome = StageOutcome(
        stage=predict_stage.STAGE,
        table=result.table,
        path=path,
        counts=status_counts(result.table, predict_stage.STAGE),
        notes=result.notes,
        details={**result.details, "input_sha256": sha256_file(source)},
    )
    libraries = result.details["model"]["libraries"]  # what wrote the model, and what applied it
    tools = {"scikit-learn": _version("scikit-learn"), "numpy": _version("numpy")}
    outcome.details["model"]["applied_with"] = dict(tools)
    _write_meta(run, outcome, tools if libraries.get("scikit-learn") else {})
    model = result.details["model"]
    log_event(
        run,
        f"predict: {len(result.table)} rows, {_counts_text(outcome.counts)}; model {model['label']} "
        f"({model['target']}, {model['unit']}); {result.details['out_of_domain']} out of domain",
    )
    for note in result.notes:
        log_event(run, f"predict: note: {note}")
    return outcome


def run_filter(run: Run) -> StageOutcome:
    """Mark the rows that satisfy the filters of the config. No row is removed.

    The filters read the predict table when ``predict.enabled`` is true (so that they can use
    the prediction columns) and the score table otherwise.
    """
    before = predict_stage.STAGE if run.cfg.predict.enabled else score.STAGE
    source = stage_table_path(run.workdir, before)
    if not source.exists():
        raise RunnerError(
            f"{source} does not exist; run 'mofsift {before} {run.config_path}' first "
            "(or 'mofsift run' for all stages)"
        )
    try:
        result = filtering.run(read_table(source), run.cfg, run.workdir)
    except FilterError as err:
        raise InvalidFilterError(str(err)) from err
    except (TableError, ValueError) as err:
        raise RunnerError(f"{source}: {err}") from err
    path = write_table(result.table, stage_table_path(run.workdir, filtering.STAGE))
    outcome = StageOutcome(
        stage=filtering.STAGE,
        table=result.table,
        path=path,
        counts=status_counts(result.table, filtering.STAGE),
        details={
            "filters": [r.as_dict() for r in result.reports],
            "selected": result.n_selected,
            "rejected": len(result.table) - result.n_selected,
            "input_sha256": sha256_file(source),
        },
    )
    _write_meta(run, outcome, {})
    if result.reports:
        log_event(
            run,
            f"filter: {len(result.table)} rows; {result.n_selected} satisfy every filter, "
            f"{len(result.table) - result.n_selected} do not",
        )
        for report in result.reports:
            log_event(
                run,
                f"filter:   {report.expression}: {report.passed} true, {report.rejected} false, "
                f"{report.undecided} undecided (missing value)",
            )
    else:
        log_event(run, f"filter: no filters in the config; all {len(result.table)} rows are kept")
    return outcome


def selection_lines(details: dict[str, Any]) -> list[str]:
    """What a selection did, for the log and the command line."""
    if not details.get("enabled"):
        return []
    passed = details["passed_over"]
    lines = [
        f"strategy {details['strategy']} ({details['direction']}); {details['eligible']} eligible, "
        f"{details['ranked']} ranked, {details['forced']} forced",
        f"passed over: {passed['cap']} by a cap, {passed['budget']} by the budget; "
        f"{passed['batch_full']} left when the batch was full",
    ]
    if details["not_eligible"] or details["missing_value"]:
        lines.append(
            f"not considered: {details['not_eligible']} not eligible, {details['missing_value']} "
            "with a missing value"
        )
    if details["rows_sharing_a_score"]:
        lines.append(
            f"{details['rows_sharing_a_score']} row(s) share a score with another row; their order "
            f"is decided by {', '.join(details['tie_break'])}"
        )
    cost = details.get("cost")
    if cost:
        total = "none known" if cost["batch_total"] is None else f"{cost['batch_total']:.6g} {cost['unit']}"
        budget = f" (budget {cost['budget']:.6g} {cost['unit']})" if cost["budget"] is not None else ""
        lines.append(f"cost of the batch: {total}{budget}; from {cost['source']}")
    return lines


def run_select(run: Run) -> StageOutcome:
    """Choose a batch among the eligible rows of the filter table. No row is removed."""
    source = stage_table_path(run.workdir, filtering.STAGE)
    if not source.exists():
        raise RunnerError(
            f"{source} does not exist; run 'mofsift filter {run.config_path}' first "
            "(or 'mofsift run' for all stages)"
        )
    try:
        result = selection.run(read_table(source), run.cfg, run.workdir)
    except FilterError as err:
        raise InvalidFilterError(f"select.eligible: {err}") from err
    except SelectError as err:
        raise InvalidSelectionError(str(err)) from err
    except (TableError, ValueError) as err:
        raise RunnerError(f"{source}: {err}") from err
    path = write_table(result.table, stage_table_path(run.workdir, selection.STAGE))
    outcome = StageOutcome(
        stage=selection.STAGE,
        table=result.table,
        path=path,
        counts=status_counts(result.table, selection.STAGE),
        details={**result.summary, "input_sha256": sha256_file(source)},
        warnings=result.warnings,
    )
    _write_meta(run, outcome, {})
    if result.summary.get("enabled"):
        log_event(
            run,
            f"select: {len(result.table)} rows; {result.summary['selected']} of "
            f"{result.summary['batch_size']} selected for {result.summary['batch']}",
        )
        for line in selection_lines(result.summary):
            log_event(run, f"select:   {line}")
        for warning in result.warnings:
            log_event(run, f"select: warning: {warning}")
    else:
        log_event(run, f"select: disabled in the config; no row of {len(result.table)} was chosen")
    return outcome


@dataclass
class ExportOutcome:
    out_dir: Path
    manifest: dict[str, Any]
    n_enumerated: int
    n_selected: int
    n_structures: int
    warnings: list[str] = field(default_factory=list)


def read_stage_metas(run: Run) -> dict[str, dict[str, Any]]:
    """The ``.meta.json`` record of every table stage that has one."""
    metas: dict[str, dict[str, Any]] = {}
    for stage in table_stages(run.cfg):
        path = stage_table_path(run.workdir, stage).with_suffix(".meta.json")
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict):
            metas[stage] = meta
    return metas


def chain_warnings(run: Run, metas: dict[str, dict[str, Any]]) -> list[str]:
    """What is out of step in the work folder: a table older than its input or than the config."""
    warnings: list[str] = []
    previous: Path | None = None
    for stage in table_stages(run.cfg):
        table = stage_table_path(run.workdir, stage)
        meta = metas.get(stage)
        if not table.exists():
            warnings.append(f"{table.name} is not in the work folder")
        elif meta is None:
            warnings.append(f"{table.name} has no .meta.json; what produced it is not recorded")
        else:
            if meta.get("table_sha256") != sha256_file(table):
                warnings.append(f"{table.name} was changed after 'mofsift {stage}' wrote it")
            recorded = meta.get("stage_config_hash")
            if recorded is not None and recorded != stage_config_hash(run.cfg, stage):
                warnings.append(
                    f"{table.name} was made before {_STAGE_SECTIONS[stage]} in the config was "
                    f"changed; run 'mofsift {stage}' and the stages after it again"
                )
            used = (meta.get("details") or {}).get("input_sha256")
            if previous is not None and previous.exists() and used and used != sha256_file(previous):
                warnings.append(
                    f"{table.name} was made from an older {previous.name}; run 'mofsift {stage}' "
                    "and the stages after it again"
                )
        previous = table
    changed_model = predict_stage.model_warning(run.cfg, run.config_dir, metas.get(predict_stage.STAGE))
    return [*warnings, changed_model] if changed_model else warnings


def _stays_inside(relative: str) -> bool:
    """True for a relative path without ``..``: a ``cif_path`` that cannot leave the work folder."""
    posix, windows = PurePosixPath(relative.replace("\\", "/")), PureWindowsPath(relative)
    return not (posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts)


def run_export(run: Run, out_dir: str | Path | None = None, *, force: bool = False) -> ExportOutcome:
    """Write the rows that passed the filters as a bundle (table, records, structures, manifest)."""
    # with the selection enabled the bundle carries its columns; the exported rows are the same
    last = selection.STAGE if run.cfg.select.enabled else filtering.STAGE
    source = stage_table_path(run.workdir, last)
    if not source.exists():
        raise RunnerError(
            f"{source} does not exist; run 'mofsift {last} {run.config_path}' first "
            "(or 'mofsift run' for all stages)"
        )
    try:
        table = read_table(source)
    except TableError as err:
        raise RunnerError(str(err)) from err
    cfg = run.cfg
    target = Path(out_dir) if out_dir is not None else export_dir(run.config_path, cfg)
    metas = read_stage_metas(run)
    warnings = chain_warnings(run, metas)
    # what the describe stage found out about the origin of its values (several tool versions,
    # archived results, results without provenance) belongs to the bundle as well
    recorded = (metas.get(describe.STAGE, {}).get("details") or {}).get("provenance_warnings")
    warnings += [str(w) for w in recorded] if isinstance(recorded, list) else []
    chosen = table[filtering.selected(table)]

    # The bundle carries the structure the descriptors were computed on.
    structure_files: dict[str, Path] = {}
    if "cif_path" in chosen.columns:
        for record_id, relative in chosen["cif_path"].dropna().items():
            if not _stays_inside(str(relative)):
                raise RunnerError(f"{source}: cif_path of {record_id} is not a path inside the work folder")
            structure_files[str(record_id)] = run.workdir / str(relative)
    if "descriptor_structure" in chosen.columns:
        on_relaxed = chosen["descriptor_structure"].eq(RELAXED).fillna(False).to_numpy(dtype=bool)
        for record_id in chosen.index[on_relaxed]:
            structure_files[str(record_id)] = relaxed_path(run.workdir, str(record_id))

    # the filters that were applied to the table, which a changed config no longer tells
    reports = (metas.get(filtering.STAGE, {}).get("details") or {}).get("filters")
    if not isinstance(reports, list):
        reports = []
    tools: dict[str, str | None] = {}
    for meta in metas.values():
        tools.update({k: v for k, v in (meta.get("tools") or {}).items() if v})
    reference = (metas.get(score.STAGE, {}).get("details") or {}).get("reference")
    third_party = []
    if reference and any(str(c).startswith("precedent_") for c in chosen.columns):
        third_party.append(
            {
                "used_for": "precedent_* columns (counts computed by mofsift, not the original data)",
                "source": reference.get("source"),
                "licence": reference.get("licence"),
                "cite": reference.get("cite"),
            }
        )
    try:
        result = export.write_bundle(
            chosen,
            target,
            project=cfg.project,
            structure_files=structure_files,
            table_format=cfg.export.table_format,
            viewer_bundle=cfg.export.viewer_bundle,
            include_cifs=cfg.export.include_cifs,
            enumerated=len(table),
            config=cfg.model_dump(mode="json"),
            config_hash=cfg.config_hash(),
            filters=reports,
            stages=[metas[s] for s in table_stages(cfg) if s in metas],
            tools=tools,
            third_party=third_party,
            warnings=warnings,
            force=force,
        )
    except export.BundleError as err:
        raise RunnerError(str(err)) from err
    log_event(
        run,
        f"export: {result.n_records} of {len(table)} rows, {result.n_structures} structure file(s) "
        f"-> {result.out_dir}",
    )
    for warning in result.warnings:
        log_event(run, f"export: warning: {warning}")
    return ExportOutcome(
        result.out_dir, result.manifest, len(table), result.n_records, result.n_structures, result.warnings
    )
