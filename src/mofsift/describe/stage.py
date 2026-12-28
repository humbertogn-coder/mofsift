"""The describe stage: composition, pre-relaxation, pore geometry and xTB descriptors.

Four sub-stages, each with its own status columns:

* ``describe.composition``  from the formula; no optional tool;
* ``describe.relax``        relaxation with an interatomic potential (CHGNet by default, a MACE
                            model or a calculator of the user); off by default;
* ``describe.geometry``     Zeo++ (pyzeo or the ``network`` binary);
* ``describe.xtb``          periodic GFN-xTB (tblite).

Relaxation, geometry and xTB are slow, so every result is stored per structure (see
``cache``) and reused. That is also how a cluster is used: jobs compute blocks of the table
(``block=(i, n)``) and write only those files; a later call assembles the table from them,
and that call does not need the tools to be installed.

A stored result carries what produced it (algorithm version, backend and its version,
environment, time). When it is read again it is validated and compared with the present
method; ``reuse`` describes what is then done with it, and the columns
``describe_<sub-stage>_origin`` and ``describe_<sub-stage>_backend`` say for every row
where its values come from. A failed calculation is stored with its reason and a failure
category (``failures``), and the attempts made for a structure are kept in the record.

Geometry and xTB read the relaxed structure of a row when the relaxation gave one that
passed its checks, and the structure as built otherwise. The column
``descriptor_structure`` says which, for every row.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from mofsift.chem import count_symbols, parse_formula
from mofsift.config import Config
from mofsift.describe import (
    cache,
    composition,
    failures,
    geometry,
    provenance,
    relax,
    relax_backends,
    reuse,
    xtb,
)
from mofsift.describe.isolate import WorkerError
from mofsift.io.structures import StructureError, read_structure
from mofsift.io.tables import register_columns, sha256_file
from mofsift.plan import StagePlan
from mofsift.qc.stage import building_block_bonds
from mofsift.stages import (
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED,
    check_contract,
    status_columns,
)

STAGE = "describe"
SUBSTAGES = ("composition", "relax", "geometry", "xtb")
STORED = ("relax", "geometry", "xtb")
"""The sub-stages whose results are stored per structure."""
MODULES = {"relax": relax, "geometry": geometry, "xtb": xtb}
"""Where a stored sub-stage declares its method: ``ALGORITHM_VERSION`` and, optionally,
``COMPATIBLE_ALGORITHM_VERSIONS``, ``upgrade_stored``, ``OPTIONAL_COLUMNS`` and
``record_provenance`` (see ``reuse.method_of``)."""
COMPUTED_COLUMNS = {
    name: {**module.COLUMNS, **getattr(module, "OPTIONAL_COLUMNS", {})} for name, module in MODULES.items()
}
"""The columns one calculation returns, per stored sub-stage: ``COLUMNS`` of its module, which a
successful result must hold, and ``OPTIONAL_COLUMNS``, which it may leave empty."""


def declared_columns(name: str, module: Any) -> dict[str, str]:
    """The columns one calculation returns, as ``module`` declares them for the sub-stage ``name``.

    A module handed to :func:`run` in place of the one in ``MODULES`` may state its own
    ``COLUMNS`` and ``OPTIONAL_COLUMNS``; one that states none computes those of the sub-stage.
    """
    if not hasattr(module, "COLUMNS"):
        return COMPUTED_COLUMNS[name]
    return {**module.COLUMNS, **getattr(module, "OPTIONAL_COLUMNS", {})}


VALUE_COLUMNS = {
    "composition": composition.COLUMNS,
    "relax": {**COMPUTED_COLUMNS["relax"], **relax.DERIVED, **relax.RECORDED, **relax.REPORTED},
    "geometry": COMPUTED_COLUMNS["geometry"],
    "xtb": COMPUTED_COLUMNS["xtb"],
}
"""Every value column of the table, per sub-stage."""


def failure_category_column(name: str) -> str:
    """Column with the failure category of a sub-stage (one of ``failures.CATEGORIES``)."""
    return f"describe_{name}_failure_category"


def origin_column(name: str) -> str:
    """Column that says how the stored result of a row relates to the present method."""
    return f"describe_{name}_origin"


def backend_column(name: str) -> str:
    """Column with the backend, and its version, that produced the stored result of a row."""
    return f"describe_{name}_backend"


def record_columns(name: str) -> dict[str, str]:
    """The columns a sub-stage writes after its status columns, with their types."""
    columns = {failure_category_column(name): "string"}
    if name in STORED:
        columns.update({origin_column(name): "string", backend_column(name): "string"})
    return columns


for _name, _columns in VALUE_COLUMNS.items():
    _s, _r = status_columns(f"describe.{_name}")
    register_columns({**_columns, _s: "string", _r: "string", **record_columns(_name)})

Backend = Callable[..., dict[str, Any]]
"""Called with (structure file, settings, time limit in seconds); the relaxation also gets
``target``, the file to write the relaxed structure to. It returns the values of the columns;
a column of ``OPTIONAL_COLUMNS`` may be None or absent, any other must have a value.
The result may hold two more keys, which are stored with the record and never written to a
table: ``stored_extra`` (a JSON mapping the sub-stage wants to keep, for ``upgrade_stored``)
and ``provenance`` (a mapping with what the backend knows about itself: ``backend`` as
``{"name": ..., "version": ...}``, ``model``, anything else). A failure is a ``WorkerError``."""
Progress = Callable[[str, int, int, str, str, str | None], None]
"""Called per structure with (sub-stage, position, total, name, status, detail)."""

NEW, RECOMPUTED, RETRIED, FORCED = "new", "recomputed", "retried", "forced"
NOT_PRESENT_METHOD = "the stored result was not made by the present method: "
"""Start of ``computed_because`` in a record that replaced a result after a method change."""
REUSE_KINDS = (NEW, RECOMPUTED, RETRIED, FORCED, reuse.COMPATIBLE, provenance.ARCHIVED)
"""What a call did per structure of a stored sub-stage: four kinds of calculation (a first
one, one after a method change, a retry of a failure, one forced) and two kinds of reuse."""


@dataclass(frozen=True)
class Retry:
    """The stored failures a call computes again: all of them, or those of some categories."""

    failed: bool = False
    categories: tuple[str, ...] = ()

    def asks_for(self, category: str | None) -> bool:
        return self.failed or category in self.categories

    def __bool__(self) -> bool:
        return self.failed or bool(self.categories)


@dataclass
class SubstageReport:
    name: str
    counts: dict[str, int]
    computed: int = 0
    from_cache: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    not_run_because: str | None = None  # set when the tool is missing or the sub-stage is disabled
    summary: dict[str, int] = field(default_factory=dict)  # counts worth a line of their own
    categories: dict[str, int] = field(default_factory=dict)  # failed rows per failure category
    reuse: dict[str, int] = field(default_factory=dict)  # this call, by REUSE_KINDS
    reuse_details: dict[str, int] = field(default_factory=dict)  # why: archived, recomputed, not retried
    provenance: dict[str, Any] = field(default_factory=dict)  # what produced the values of the table
    warnings: list[str] = field(default_factory=list)  # several versions, archived or early results


@dataclass
class _Choice:
    """Which structure pore geometry and xTB read, as decided by the relaxation."""

    relaxed: dict[str, Path] = field(default_factory=dict)  # rows that use the relaxed structure
    waiting: Set[str] = frozenset()  # rows whose relaxation is still to be computed
    rejected: Set[str] = frozenset()  # rows with relax_pass false


@dataclass
class DescribeResult:
    table: pd.DataFrame
    reports: dict[str, SubstageReport]


def parse_only(value: str | None) -> tuple[str, ...]:
    """``"geometry,xtb"`` -> ("geometry", "xtb"). None or empty means every sub-stage."""
    if value is None or not value.strip():
        return SUBSTAGES
    names = tuple(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    unknown = [n for n in names if n not in SUBSTAGES]
    if unknown:
        raise ValueError(f"unknown sub-stage(s): {', '.join(unknown)}; choose from {', '.join(SUBSTAGES)}")
    return names


def parse_block(value: str | None) -> tuple[int, int] | None:
    """``"3/20"`` -> (3, 20): the third of twenty blocks."""
    if value is None:
        return None
    try:
        index, total = (int(part) for part in value.split("/"))
    except ValueError:
        raise ValueError(f"block must look like 3/20, got {value!r}") from None
    if total < 1 or not 1 <= index <= total:
        raise ValueError(f"block {value}: the first number must be between 1 and the second")
    return index, total


def default_backends(cfg: Config, config_dir: str | Path | None = None) -> dict[str, Backend]:
    """The backend of each stored sub-stage as the config asks for it.

    ``config_dir`` is the folder of the config file, against which ``describe.relax.model_path``
    is resolved (default: the current folder).
    """
    geo = cfg.describe.geometry
    if geo.tool == "zeopp":
        executable = str(cfg.tools.zeopp) if cfg.tools.zeopp is not None else "network"
        geometry_backend: Backend = partial(geometry.compute_zeopp, executable=executable)
    else:
        geometry_backend = geometry.compute_pyzeo
    rlx = cfg.describe.relax
    if rlx.backend == relax_backends.CHGNET:
        relax_backend: Backend = relax.compute_chgnet
    else:
        relax_backend = partial(relax.compute, spec=relax_backends.spec_of(rlx, config_dir))
    return {
        "relax": relax_backend,
        "geometry": geometry.with_fallback(geometry_backend),
        "xtb": xtb.compute_tblite,
    }


def _value(row: pd.Series, column: str) -> Any:
    value = row.get(column, pd.NA)
    return None if pd.isna(value) else value


def _has_structure(row: pd.Series) -> bool:
    return _value(row, "cif_path") is not None and _value(row, "generate_status") in (None, STATUS_OK)


def _attach(table: pd.DataFrame, rows: list[dict[str, Any]], name: str) -> pd.DataFrame:
    s_col, r_col = status_columns(f"describe.{name}")
    types = {**VALUE_COLUMNS[name], s_col: "string", r_col: "string", **record_columns(name)}
    clash = [c for c in types if c in table.columns]
    if clash:
        raise ValueError(f"the input table already has columns written by describe: {', '.join(clash)}")
    added = pd.DataFrame(rows, columns=list(types), index=table.index).astype(types)
    out = pd.concat([table, added], axis=1)
    check_contract(table, out, f"describe.{name}")
    return out


def _empty_row(name: str) -> dict[str, Any]:
    s_col, r_col = status_columns(f"describe.{name}")
    return dict.fromkeys([*VALUE_COLUMNS[name], s_col, r_col, *record_columns(name)], pd.NA)


def _report(name: str, rows: list[dict[str, Any]]) -> SubstageReport:
    s_col, r_col = status_columns(f"describe.{name}")
    c_col = failure_category_column(name)
    counts = {s: sum(r[s_col] == s for r in rows) for s in (STATUS_OK, STATUS_SKIPPED, STATUS_FAILED)}
    reasons: dict[str, int] = {}
    categories: dict[str, int] = {}
    for r in rows:
        if r[s_col] != STATUS_OK:
            reasons[r[r_col]] = reasons.get(r[r_col], 0) + 1
        if r[s_col] == STATUS_FAILED:
            categories[r[c_col]] = categories.get(r[c_col], 0) + 1
    ordered = {c: categories[c] for c in failures.CATEGORIES if c in categories}
    return SubstageReport(name, counts, reasons=dict(sorted(reasons.items())), categories=ordered)


# ------------------------------------------------------------- composition
def _composition(
    table: pd.DataFrame, workdir: Path, enabled: bool
) -> tuple[list[dict[str, Any]], SubstageReport]:
    s_col, r_col = status_columns("describe.composition")
    c_col = failure_category_column("composition")
    rows = []
    for _, row in table.iterrows():
        out = _empty_row("composition")
        formula = _value(row, "formula")
        try:
            if not enabled:
                raise LookupError("disabled in the config")
            if formula is not None:
                counts = parse_formula(formula)
            elif _has_structure(row):
                counts = count_symbols(read_structure(workdir / row["cif_path"]).get_chemical_symbols())
            else:
                raise LookupError("no structure")
            values = composition.composition_features(counts)
            out.update({k: (pd.NA if v is None else v) for k, v in values.items()})
            out[s_col] = STATUS_OK
        except LookupError as err:
            out[s_col], out[r_col] = STATUS_SKIPPED, str(err)
        except (ValueError, StructureError) as err:
            # A formula or a structure file that cannot be read: the input is what is wrong.
            out[s_col], out[r_col] = STATUS_FAILED, f"cannot read the composition: {err}"
            out[c_col] = failures.INVALID_STRUCTURE
        rows.append(out)
    report = _report("composition", rows)
    if not enabled:
        report.not_run_because = "disabled in the config"
    return rows, report


# -------------------------------------------------- relax / geometry / xtb
def _artifact_is_there(stored: dict[str, Any], artifact: Path) -> bool:
    """True when the file a stored result goes with is still the one that was written."""
    if stored["status"] != STATUS_OK:
        return True  # a failed calculation leaves no file
    try:
        return stored.get("artifact_sha256") == sha256_file(artifact)
    except OSError:
        return False


def _n_atoms(row: pd.Series, workdir: Path, counted: dict[str, int | StructureError]) -> int:
    """Atoms of the structure of ``row``: from the table, else counted in the structure file.

    Raises ``StructureError`` when the table does not say and the file cannot be read.
    ``counted`` keeps the answers of one call, so that a file is read once.
    """
    n_atoms = _value(row, "n_atoms")
    if n_atoms is not None:
        return int(n_atoms)
    relative = str(row["cif_path"])
    if relative not in counted:
        try:
            counted[relative] = len(read_structure(workdir / relative))
        except StructureError as err:
            counted[relative] = err
    answer = counted[relative]
    if isinstance(answer, StructureError):
        raise answer
    return answer


def _storable(value: Any) -> bool:
    """True for a mapping that can be written as JSON."""
    if not isinstance(value, dict):
        return False
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


def _calculate(
    backend: Backend,
    cif: Path,
    options: dict[str, Any],
    timeout: float | None,
    target: Path | None,
    method: reuse.Method,
    columns: Mapping[str, str],
) -> dict[str, Any]:
    """Call the backend once and return the outcome as fields of a record.

    Never raises for a failed calculation: the failure, its category and the values that
    were produced before it are the outcome. ``declared`` in the outcome is what the backend
    said about itself (see ``Backend``); the caller moves it into the provenance.
    """
    produced: dict[str, Any] = {}
    out: dict[str, Any] = {}
    try:
        if target is None:
            result = backend(cif, options, timeout)
        else:
            result = backend(cif, options, timeout, target=target)
        if not isinstance(result, dict):
            raise WorkerError("the backend returned no values", category=failures.BACKEND_FAILURE)
        produced = dict(result)
        if "stored_extra" in produced and not _storable(produced["stored_extra"]):
            raise WorkerError(
                "the backend returned a stored_extra that is not a JSON mapping",
                produced,
                failures.BACKEND_FAILURE,
            )
        invalid = cache.value_problems(produced, columns)
        if invalid:
            raise WorkerError(
                f"the backend returned an invalid value: {'; '.join(invalid)}",
                produced,
                failures.BACKEND_FAILURE,
            )
        missing = [c for c in method.required if c in columns and produced.get(c) is None]
        if target is not None and not missing and not target.is_file():
            raise WorkerError("no structure file was written", produced, failures.BACKEND_FAILURE)
        if missing:
            raise WorkerError(f"no result for {', '.join(missing)}", produced, failures.BACKEND_FAILURE)
        out["status"] = STATUS_OK
        if target is not None:
            out["artifact_sha256"] = sha256_file(target)
    except WorkerError as err:
        produced = {**produced, **err.partial}
        out.update(status=STATUS_FAILED, reason=err.reason, failure_category=err.category)
    except StructureError as err:  # a backend that reads the file itself, without a worker
        out.update(
            status=STATUS_FAILED,
            reason=f"cannot read the structure: {err}",
            failure_category=failures.INVALID_STRUCTURE,
        )
    declared, extra = produced.pop("provenance", None), produced.pop("stored_extra", None)
    out["declared"] = declared if _storable(declared) else {}
    if _storable(extra):
        out["stored_extra"] = extra
    # Only values of the right type and finite numbers are kept, also from a failure.
    out["values"] = {
        c: produced[c]
        for c in columns
        if produced.get(c) is not None and not cache.value_problems({c: produced[c]}, columns)
    }
    if out["status"] == STATUS_OK:
        # An optional column that was not computed is stored as null: the record then says
        # that the present algorithm looked for the value and left it empty.
        out["values"] = {c: out["values"].get(c) for c in columns}
    return out


@dataclass
class _Stored:
    """One stored sub-stage over a table: everything that is the same for every row.

    ``method`` is the present method of the sub-stage and ``installed`` its backend on this
    machine (None: not installed). ``own_backend`` is false for a backend that the caller
    supplied: its calculations are then not put down to the installed tool. ``retry`` names
    the stored failures to compute again.
    """

    name: str
    cfg: Config
    workdir: Path
    options: dict[str, Any]
    timeout: float | None
    plan: StagePlan
    selected: bool
    block: tuple[int, int] | None
    force: bool
    backend: Backend
    method: reuse.Method
    columns: Mapping[str, str]
    installed: Mapping[str, Any] | None = None
    own_backend: bool = True
    retry: Retry = field(default_factory=Retry)
    artifact: Callable[[str], Path] | None = None
    did: dict[str, int] = field(default_factory=lambda: dict.fromkeys(REUSE_KINDS, 0))
    details: dict[str, int] = field(default_factory=dict)
    used: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    """(origin, record) of every row that shows a stored result."""

    def note(self, text: str) -> None:
        self.details[text] = self.details.get(text, 0) + 1

    def wanted(self, position: int) -> bool:
        """True when this call may compute the structure at ``position`` of the table."""
        in_block = self.block is None or position % self.block[1] == self.block[0] - 1
        return self.selected and in_block and self.plan.action == "run"

    def why_not_computed(self) -> str:
        if self.plan.action != "run":
            return self.plan.reason or "not available"
        return "not requested in this call" if not self.selected else "outside the block of this call"

    def look(
        self, path: Path, structure: str, target: Path | None
    ) -> tuple[reuse.Found, dict[str, Any], str]:
        """The stored result, its values for the table, and why a calculation would be new."""
        found = reuse.look(
            path,
            options=self.options,
            structure_sha256=structure,
            method=self.method,
            installed=self.installed,
            policy=self.cfg.describe.reuse,
        )
        if found.state == reuse.OTHER:
            return found, {}, "the settings or the structure file changed"
        if found.state != reuse.USABLE:
            return found, {}, "first calculation"
        assert found.record is not None
        if target is not None and not _artifact_is_there(found.record, target):
            reason = "the structure file written with the stored result is missing or was changed"
            return reuse.Found(reuse.OTHER, record=found.record), {}, reason
        try:
            return found, reuse.table_values(found, self.method, self.columns), ""
        except cache.RecordError as err:
            return reuse.Found(reuse.DAMAGED, record=found.record, problem=str(err)), {}, ""

    def decide(
        self, found: reuse.Found, wanted: bool, key: str, structure: str, because: str
    ) -> tuple[str | None, str, str | None]:
        """(kind of calculation to make now or None, why, why a stored result is not shown or None)."""
        if self.force and wanted:
            return FORCED, "forced (--force)", None
        if found.state in (reuse.ABSENT, reuse.OTHER):
            return (NEW if wanted else None), because, None
        if found.state == reuse.DAMAGED:
            return (NEW if wanted else None), f"the stored result was not valid ({found.problem})", None
        if found.state == reuse.UNREADABLE_VERSION:
            return (RECOMPUTED if wanted else None), f"{NOT_PRESENT_METHOD}{found.problem}", found.problem
        difference = found.changed or found.not_compared
        if found.policy != reuse.KEEP and wanted:
            return RECOMPUTED, f"{NOT_PRESENT_METHOD}{difference}", None
        if found.policy == reuse.REJECT:
            setting = " and ".join(f"describe.reuse.{k}" for k in found.policy_keys)
            return None, "", f"the stored result is not used: {difference} ({setting}: reject)"
        record = found.record
        assert record is not None
        if record["status"] != STATUS_FAILED or not wanted:
            return None, "", None
        # A stored failure. Two kinds are taken up again without being asked: an attempt that
        # was interrupted, and one that was stopped by a time limit shorter than the present one.
        category = cache.failure_category(record)
        limit = record.get("time_limit_seconds")
        if category == failures.INTERRUPTED:
            return RETRIED, "the earlier attempt was interrupted", None
        raised = isinstance(limit, (int, float)) and (self.timeout is None or self.timeout > limit)
        if category == failures.TIMEOUT and raised:
            return RETRIED, f"the time limit was raised (it was {limit / 60:g} min)", None
        if self.retry.asks_for(category):
            keys = {key}
            if self.method.algorithm_version == cache.LEGACY_ALGORITHM_VERSION:
                keys.add(cache.cache_key(self.name, self.options, structure))
            attempts = cache.failed_attempts(record, keys, uncounted=(failures.INTERRUPTED,))
            max_attempts = self.cfg.describe.retry.max_attempts
            if attempts < max_attempts:
                return RETRIED, f"retry of a failure ({category})", None
            self.note(f"not retried: describe.retry.max_attempts ({max_attempts}) is reached")
        return None, "", None

    def compute(
        self,
        cif: Path,
        path: Path,
        target: Path | None,
        key: str,
        structure: str,
        because: str,
        previous: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Make the calculation, store its record with the history of ``previous``, and return it."""
        started_utc, started = provenance.utc_now(), time.monotonic()
        earlier = cache.history(previous)
        if previous is not None:
            earlier.append(cache.attempt(previous, replaced_because=because))

        def store(outcome: dict[str, Any]) -> dict[str, Any]:
            declared = outcome.pop("declared", {})
            if self.own_backend and self.method.provenance is not None and outcome["status"] == STATUS_OK:
                # what the module of the sub-stage knows about its own backend (the model, ...)
                declared = {**self.method.provenance(dict(outcome["values"])), **declared}
            maker = declared.get("backend")
            if not isinstance(maker, dict) and self.own_backend and self.installed is not None:
                maker = {"name": self.installed.get("name"), "version": self.installed.get("version")}
            record = {
                "record_version": cache.RECORD_VERSION,
                "substage": self.name,
                "key": key,
                "settings": self.options,
                "structure_sha256": structure,
                "time_limit_seconds": self.timeout,
                "computed_because": because,
                **outcome,
                "seconds": round(time.monotonic() - started, 1),
                "provenance": {
                    **{k: v for k, v in declared.items() if v is not None},
                    "algorithm_version": self.method.algorithm_version,
                    "backend": maker if isinstance(maker, dict) else None,
                    "libraries": provenance.libraries(self.name),
                    **provenance.environment(),
                    "started_utc": started_utc,
                    "finished_utc": provenance.utc_now(),
                },
            }
            if earlier:
                record["history"] = earlier
            return cache.write_record(path, record)

        try:
            outcome = _calculate(
                self.backend, cif, self.options, self.timeout, target, self.method, self.columns
            )
        except KeyboardInterrupt:
            # Keep a trace of the attempt, then stop as asked. The next call that may compute
            # takes the structure up again.
            store(
                {
                    "status": STATUS_FAILED,
                    "values": {},
                    "reason": "interrupted while the calculation was running",
                    "failure_category": failures.INTERRUPTED,
                }
            )
            raise
        return store(outcome)


def _slow_substage(
    name: str,
    table: pd.DataFrame,
    cfg: Config,
    workdir: Path,
    *,
    options: dict[str, Any],
    timeout: float | None,
    plan: StagePlan,
    selected: bool,
    block: tuple[int, int] | None,
    force: bool,
    backend: Backend,
    max_atoms: int | None,
    progress: Progress | None,
    method: reuse.Method,
    installed: Mapping[str, Any] | None = None,
    own_backend: bool = True,
    retry: Retry | None = None,
    counted: dict[str, int | StructureError] | None = None,
    columns: Mapping[str, str] | None = None,
    artifact: Callable[[str], Path] | None = None,
    choice: _Choice | None = None,
    recorded: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], SubstageReport, set[str]]:
    """One slow sub-stage over the table: reuse what is stored, compute what this call may.

    ``columns`` are the values one calculation returns (default: those of ``method``). With
    ``artifact`` the calculation also writes a file per record, and a stored result counts only
    while that file is unchanged. ``choice`` says which structure to read. ``recorded`` gives
    columns that are read from the stored record itself (its provenance). ``method``,
    ``installed``, ``own_backend`` and ``retry`` are described with ``_Stored``; ``counted``
    shares the atom counts read from structure files within a call.

    The third value returned is the set of records that have a structure and no result yet
    because this call was not asked to compute them.
    """
    s_col, r_col = status_columns(f"describe.{name}")
    c_col, o_col, b_col = failure_category_column(name), origin_column(name), backend_column(name)
    choice = choice or _Choice()
    counted = counted if counted is not None else {}
    call = _Stored(
        name=name,
        cfg=cfg,
        workdir=workdir,
        options=options,
        timeout=timeout,
        plan=plan,
        selected=selected,
        block=block,
        force=force,
        backend=backend,
        method=method,
        columns=dict(method.types) if columns is None else columns,
        installed=installed,
        own_backend=own_backend,
        retry=retry or Retry(),
        artifact=artifact,
    )
    disabled = plan.action == "skip" and plan.reason == "disabled in the config"
    has_qc = "qc_pass" in table.columns
    rows: list[dict[str, Any]] = []
    pending: set[str] = set()
    total = len(table)
    for position, (record_id, row) in enumerate(table.iterrows()):
        out = _empty_row(name)
        rows.append(out)
        label = _value(row, "name") or str(record_id)
        rid = str(record_id)

        # ---- rows that are not looked at
        skipped: str | None = None
        failed: tuple[str, str] | None = None  # (reason, category) of a row that fails before a calculation
        if disabled:
            skipped = "disabled in the config"
        elif not _has_structure(row):
            skipped = "no structure"
        elif cfg.describe.only_qc_passed and has_qc and _value(row, "qc_pass") is not True:
            skipped = "did not pass qc" if _value(row, "qc_pass") is False else "qc did not run"
        elif rid in choice.waiting:
            skipped = "the relaxation of this structure has not run yet"
        elif cfg.describe.only_relax_passed and rid in choice.rejected:
            skipped = "did not pass the relaxation checks"
        elif max_atoms is not None:
            # The table of a user who entered at qc need not have n_atoms: the atoms are counted then.
            try:
                n_atoms = _n_atoms(row, workdir, counted)
                if n_atoms > max_atoms:
                    skipped = f"{n_atoms} atoms; describe.{name}.max_atoms is {max_atoms}"
            except StructureError as err:
                there = (workdir / row["cif_path"]).is_file()
                failed = (
                    f"cannot read the structure: {err}" if there else "structure file not found",
                    failures.INVALID_STRUCTURE,
                )

        found: reuse.Found | None = None
        kind: str | None = None
        values: dict[str, Any] = {}
        if skipped is None and failed is None:
            cif = choice.relaxed.get(rid, workdir / row["cif_path"])
            path = cache.cache_path(workdir, name, rid)
            target = artifact(rid) if artifact is not None else None
            try:
                structure = sha256_file(cif)
            except OSError:
                failed = ("structure file not found", failures.INVALID_STRUCTURE)
        if skipped is None and failed is None:
            key = cache.cache_key(name, options, structure, method.algorithm_version)
            found, values, because = call.look(path, structure, target)
            kind, because, unused = call.decide(found, call.wanted(position), key, structure, because)
            if kind is not None:
                if kind == RECOMPUTED:
                    call.note(f"recomputed: {because.removeprefix(NOT_PRESENT_METHOD)}")
                record = call.compute(cif, path, target, key, structure, because, found.record)
                found = reuse.Found(reuse.USABLE, record=record, kind=kind, origin=provenance.CURRENT)
                values = {c: v for c, v in record["values"].items() if v is not None}
                call.did[kind] += 1
            elif found.state == reuse.DAMAGED:
                failed = (f"the stored result cannot be used: {found.problem}", failures.UNKNOWN)
                if plan.action == "run":
                    pending.add(rid)  # a later call that may compute will make it again
            elif found.state != reuse.USABLE or unused is not None:
                if plan.action == "run":
                    pending.add(rid)
                skipped = call.why_not_computed()
                if unused is not None:
                    call.note(f"not used: {unused}")
                    skipped = f"{unused}; not computed again: {skipped}"
            else:
                assert found.kind is not None
                call.did[found.kind] += 1
                if found.kind == provenance.ARCHIVED:
                    call.note(f"archived: {found.changed}")
                if found.not_compared:
                    call.note(f"reused without comparing the backend: {found.not_compared}")

        # ---- the row
        if skipped is not None:
            out[s_col], out[r_col] = STATUS_SKIPPED, skipped
            continue
        if failed is not None:
            out[s_col], out[r_col], out[c_col] = STATUS_FAILED, *failed
            if progress is not None:
                progress(name, position + 1, total, label, STATUS_FAILED, failed[0])
            continue
        assert found is not None and found.record is not None and found.origin is not None
        record = found.record
        out.update(values)
        out[s_col] = record["status"]
        if record["status"] != STATUS_OK:
            out[r_col] = record.get("reason") or "failed"
            out[c_col] = cache.failure_category(record)
        out[o_col] = found.origin
        info = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
        out[b_col] = provenance.backend_label(info.get("backend")) or pd.NA
        if recorded is not None:
            out.update(recorded(record))
        call.used.append((found.origin, record))
        if progress is not None:
            if kind is not None:
                detail = f"{record['seconds']:g} s" if "seconds" in record else None
            elif found.kind == provenance.ARCHIVED:
                detail = f"archived result: {found.changed}"
            else:
                detail = "from an earlier run"
            if record["status"] != STATUS_OK:
                detail = out[r_col]
            progress(name, position + 1, total, label, record["status"], detail)

    report = _report(name, rows)
    did = call.did
    report.computed = did[NEW] + did[RECOMPUTED] + did[RETRIED] + did[FORCED]
    report.from_cache = did[reuse.COMPATIBLE] + did[provenance.ARCHIVED]
    report.reuse = dict(did)
    report.reuse_details = dict(sorted(call.details.items()))
    report.provenance = provenance.summarise(call.used)
    report.warnings = provenance.summary_warnings(name, report.provenance)
    if plan.action != "run":
        report.not_run_because = plan.reason
    return rows, report, pending


def _relax_reasons(cfg: Config, workdir: Path, rid: str, row: pd.Series) -> list[str]:
    """Why a relaxed structure does not have ``relax_pass`` (see ``relax.assess``).

    The answer depends on the limits and on the qc settings of the config, so it is not part
    of the stored relaxation. It is stored on its own, and worked out again only when one of
    them, one of the two structures or the bond list has changed.

    The change of the cell is worked out here from the two structure files. The columns
    ``relax_volume_change`` and ``relax_max_angle_change`` hold it rounded to 0.01, and a
    limit must not be compared with a rounded number: 20.004 % is beyond a limit of 20 %.
    """
    settings = cfg.describe.relax
    relaxed = relax.relaxed_path(workdir, rid)
    built = workdir / row["cif_path"]
    bond_file = built.with_suffix(".build.json")
    try:
        inputs = {
            "check_version": relax.CHECK_VERSION,
            "built": sha256_file(built),
            "max_volume_change": settings.max_volume_change,
            "max_angle_change_allowed": settings.max_angle_change,
            "qc": cfg.qc.model_dump(mode="json"),
            "bonds": sha256_file(bond_file) if bond_file.is_file() else None,
        }
        path = cache.cache_path(workdir, "relax_check", rid)
        key = cache.cache_key("relax_check", inputs, sha256_file(relaxed))
        stored = cache.load(path, key)
        reasons = stored["values"].get("reasons") if stored is not None else None
        if not isinstance(reasons, list) or not all(isinstance(reason, str) for reason in reasons):
            after = read_structure(relaxed)
            try:
                before = read_structure(built)
            except StructureError as err:
                return [f"the structure as built cannot be read: {err}"]
            volume_change, angle_change = relax.cell_change(before, after)
            reasons = relax.assess(
                volume_change,
                angle_change,
                after,
                max_volume_change=settings.max_volume_change,
                max_angle_change_allowed=settings.max_angle_change,
                qc=cfg.qc,
                bonds=building_block_bonds(workdir, row["cif_path"]),
            )
            cache.store(path, key, STATUS_OK, {"reasons": reasons})
        return list(reasons)
    except (OSError, StructureError, ValueError) as err:
        return [f"the relaxed structure cannot be read: {err}"]


def _bond_network(cfg: Config, workdir: Path, rid: str, row: pd.Series) -> dict[str, int | None]:
    """What changed in the bond network of a relaxed row: the metals affected, bonds gone, bonds new
    (``relax.metal_coordination_change``, ``relax.bond_changes``).

    Stored on its own like the reasons of ``relax_pass``, and worked out again when one of the
    two structures or ``qc.bond_factor`` has changed. The metal count is None when the structure
    holds no metal atom, and all three are None when one of the two files cannot be read, which is
    named in ``relax_reasons``.
    """
    names = ("n_changed", "n_broken", "n_formed")
    relaxed = relax.relaxed_path(workdir, rid)
    built = workdir / row["cif_path"]
    try:
        inputs = {"version": 2, "built": sha256_file(built), "bond_factor": cfg.qc.bond_factor}
        path = cache.cache_path(workdir, "relax_coordination", rid)
        key = cache.cache_key("relax_coordination", inputs, sha256_file(relaxed))
        stored = cache.load(path, key)
        if stored is not None and all(name in stored["values"] for name in names):
            values = {name: stored["values"][name] for name in names}
            if all(v is None or type(v) is int for v in values.values()):
                return values
        before, after = read_structure(built), read_structure(relaxed)
        broken, formed = relax.bond_changes(before, after, cfg.qc.bond_factor)
        changed = relax.metal_coordination_change(before, after, cfg.qc.bond_factor)
        values = {"n_changed": changed, "n_broken": broken, "n_formed": formed}
        cache.store(path, key, STATUS_OK, values)
        return values
    except (OSError, StructureError, ValueError):
        return dict.fromkeys(names)


def _relax(
    table: pd.DataFrame, cfg: Config, workdir: Path, **kwargs: Any
) -> tuple[list[dict[str, Any]], SubstageReport, _Choice]:
    """The relaxation, and from it the structure that pore geometry and xTB read."""
    settings = cfg.describe.relax
    s_col, _ = status_columns("describe.relax")
    rows, report, pending = _slow_substage(
        "relax",
        table,
        cfg,
        workdir,
        columns=COMPUTED_COLUMNS["relax"],
        artifact=partial(relax.relaxed_path, workdir),
        max_atoms=settings.max_atoms,
        recorded=relax.recorded_columns,
        **kwargs,
    )
    choice = _Choice(waiting=frozenset(pending) if settings.use_for_descriptors else frozenset())
    rejected: set[str] = set()
    for (record_id, row), out in zip(table.iterrows(), rows, strict=True):
        rid = str(record_id)
        if out[s_col] == STATUS_OK:
            path = relax.relaxed_path(workdir, rid)
            reasons = _relax_reasons(cfg, workdir, rid, row)
            out["relax_pass"] = not reasons
            out["relax_reasons"] = "; ".join(reasons) if reasons else pd.NA
            network = _bond_network(cfg, workdir, rid, row)
            for column, name in (
                ("relax_n_metal_coordination_changed", "n_changed"),
                ("relax_n_bonds_broken", "n_broken"),
                ("relax_n_bonds_formed", "n_formed"),
            ):
                out[column] = pd.NA if network[name] is None else network[name]
            out["relax_cell_mode"] = relax.CELL_VARIABLE if settings.relax_cell else relax.CELL_FIXED
            notices = relax.warnings_of(out, settings.max_steps)
            out["relax_warnings"] = "; ".join(notices) if notices else pd.NA
            if reasons:
                rejected.add(rid)
            elif settings.use_for_descriptors:
                choice.relaxed[rid] = path
        if _has_structure(row):
            out["descriptor_structure"] = relax.RELAXED if rid in choice.relaxed else relax.GENERATED
    choice.rejected = frozenset(rejected)
    ok = [out for out in rows if out[s_col] == STATUS_OK]
    if ok:
        report.summary = {
            "passed": sum(out["relax_pass"] is True for out in ok),
            "not_passed": len(rejected),
            "not_converged": sum(out["relax_converged"] is False for out in ok),
        }
    return rows, report, choice


def run(
    table: pd.DataFrame,
    cfg: Config,
    workdir: str | Path,
    *,
    plans: Mapping[str, StagePlan],
    only: tuple[str, ...] = SUBSTAGES,
    block: tuple[int, int] | None = None,
    force: bool = False,
    backends: Mapping[str, Backend] | None = None,
    progress: Progress | None = None,
    retry: Retry | None = None,
    installed: Mapping[str, Mapping[str, Any] | None] | None = None,
    modules: Mapping[str, Any] | None = None,
    config_dir: str | Path | None = None,
) -> DescribeResult:
    """Add the descriptor columns.

    ``plans`` says, per sub-stage (``describe.geometry`` ...), whether its tool is available.
    ``only`` limits what is computed in this call; results already stored are used either
    way. ``block=(i, n)`` computes every n-th structure starting at the i-th. ``force``
    recomputes what this call is asked to compute; ``retry`` recomputes stored failures only
    (all of them, or those of some categories), within ``describe.retry.max_attempts``.

    ``installed`` replaces, per sub-stage, what ``provenance.installed_backends`` finds on
    this machine (None: the backend is not installed), and ``modules`` the module that
    declares the method of a sub-stage (``MODULES``). Both exist for tests and for callers
    that bring their own backend. ``config_dir`` is the folder of the config file, against
    which a path written in the config is resolved (default: the current folder).
    """
    workdir = Path(workdir)
    if "cif_path" not in table.columns and "formula" not in table.columns:
        raise ValueError("the describe stage needs a 'cif_path' or a 'formula' column")
    supplied = set(backends or {})
    backends = {**default_backends(cfg, config_dir), **(backends or {})}
    modules = {**MODULES, **(modules or {})}
    found = provenance.installed_backends(cfg)
    desc = cfg.describe
    if found["relax"] is not None and desc.relax.backend != relax_backends.CHGNET:
        # the model file the config names, as it is on this machine, for the comparison with
        # the model a stored relaxation names
        spec = relax_backends.spec_of(desc.relax, config_dir)
        found["relax"] = {**found["relax"], "models": relax_backends.configured_models(spec)}
    installed = {**found, **(installed or {})}
    reports: dict[str, SubstageReport] = {}
    counted: dict[str, int | StructureError] = {}

    def common(name: str) -> dict[str, Any]:
        return {
            "plan": plans[f"describe.{name}"],
            "selected": name in only,
            "block": block,
            "force": force,
            "backend": backends[name],
            "progress": progress,
            "method": reuse.method_of(name, modules[name], declared_columns(name, modules[name])),
            "installed": installed[name],
            "own_backend": name not in supplied,
            "retry": retry,
            "counted": counted,
        }

    rows, reports["composition"] = _composition(table, workdir, desc.composition)
    out = _attach(table, rows, "composition")

    rlx = desc.relax
    rows, reports["relax"], choice = _relax(
        out,
        cfg,
        workdir,
        options=relax.settings_of(rlx),
        timeout=rlx.timeout_minutes * 60 if rlx.timeout_minutes else None,
        **common("relax"),
    )
    out = _attach(out, rows, "relax")

    geo, xt = desc.geometry, desc.xtb
    slow = (
        (
            "geometry",
            geometry.settings(geo.probe_radius, geo.high_accuracy, geo.fallback),
            geo.timeout_minutes,
            None,
        ),
        (
            "xtb",
            xtb.settings(
                xt.method,
                xt.periodic,
                xt.spin,
                xt.electronic_temperature,
                xt.max_iterations,
                xt.orbital_character,
            ),
            xt.timeout_minutes,
            xt.max_atoms,
        ),
    )
    for name, options, minutes, max_atoms in slow:
        rows, reports[name], _ = _slow_substage(
            name,
            out,
            cfg,
            workdir,
            options=options,
            timeout=minutes * 60 if minutes else None,
            max_atoms=max_atoms,
            choice=choice,
            **common(name),
        )
        out = _attach(out, rows, name)
    return DescribeResult(out, reports)
