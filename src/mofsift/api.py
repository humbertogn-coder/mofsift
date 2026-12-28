"""The Python interface: a folder of CIF files, a config file or a set of building blocks in, a table out.

    import mofsift as ms

    run = ms.screen("cifs/", workdir="work", descriptors=["composition"])
    print(run.table[["id", "formula", "qc_pass"]])
    run.export("results/")

There is one pipeline. ``screen`` turns its arguments into the same validated config a YAML file
gives, writes that config into the work folder (``screen.yaml``), and calls the stage functions of
``mofsift.runner`` that the command line calls. So ``mofsift run work/screen.yaml`` repeats a call
of ``screen``: same record IDs, same tables, same stored results.

Nothing here imports an optional tool. A tool is looked for when a run asks for it, and one that
was asked for by name and is missing stops the run before anything is computed
(:class:`MissingToolError`), with the command that installs it and the way to go on without it.
"""

from __future__ import annotations

import difflib
import io
import os
import re
import sys
from collections.abc import Iterable, Mapping
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd
import yaml

from mofsift import __version__, runner
from mofsift.columns import COLUMN_INFO, ID_DESCRIPTION
from mofsift.config import Config, ConfigError, parse_config
from mofsift.describe import STORED, SUBSTAGES, Retry
from mofsift.describe.cache import cache_path, read_record
from mofsift.describe.relax import GENERATED, RELAXED, relaxed_path
from mofsift.generate import GenerateError
from mofsift.io.structures import read_structure
from mofsift.io.tables import ID_COLUMN, read_table, stage_table_path
from mofsift.plan import StagePlan, plan_stages
from mofsift.runner import ExportOutcome, RunnerError, StageOutcome
from mofsift.stages import STATUS_OK, status_columns
from mofsift.tools import available_tools

if TYPE_CHECKING:  # pragma: no cover
    from ase import Atoms

DESCRIPTORS = {"composition": "composition", "zeo": "geometry", "geometry": "geometry", "xtb": "xtb"}
"""Names accepted in ``descriptors``, and the sub-stage each one stands for."""
RELAX_BACKENDS = ("chgnet", "mace")
CONFIG_NAME = "screen.yaml"
"""The config that ``screen`` and ``load`` write into the work folder."""
_HEADER = "# Written by mofsift.screen. To change it by hand, copy it: the next call replaces this file.\n"
DEFAULT_FILTERS = ("qc_pass == True",)
DATA = "mofsift.data"


class MissingToolError(RunnerError):
    """A program or package that the run asks for by name is not installed."""


def example_cifs(target: str | Path = "cifs") -> Path:
    """Copy the four example structures of the package into ``target`` and return that folder.

    Files of the same name are replaced; anything else in the folder is left alone.
    """
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for item in (resources.files(DATA) / "example_cifs").iterdir():
        if item.name.endswith(".cif"):
            (target / item.name).write_bytes(item.read_bytes())
    return target


def example_expected() -> pd.DataFrame:
    """What the example structures give: the values this version was checked against.

    The columns up to ``qc_dimensionality`` need the core install. The others need pyzeo, tblite
    and chgnet and can differ in the last digits; ``expected.csv`` in the package names the
    versions in its first lines.
    """
    source = resources.files(DATA) / "example_cifs" / "expected.csv"
    return pd.read_csv(io.StringIO(source.read_text(encoding="utf-8")), comment="#")


# ------------------------------------------------------------ from arguments to a config
def _project_name(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_.-")
    return slug or "screening"


def _written_path(path: str | Path, workdir: Path) -> str:
    """``path`` as the config in ``workdir`` names it: relative when the two share a drive."""
    absolute = Path(path).expanduser().resolve()
    try:
        return Path(os.path.relpath(absolute, workdir)).as_posix()
    except ValueError:  # another drive on Windows
        return absolute.as_posix()


def _choose(names: str | Iterable[str], known: Mapping[str, str], what: str) -> set[str]:
    chosen = set()
    for name in [names] if isinstance(names, str) else names:
        if name not in known:
            close = difflib.get_close_matches(str(name), list(known), n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            raise ConfigError(f"unknown {what} {name!r}{hint} (choose from {', '.join(sorted(known))})")
        chosen.add(known[name])
    return chosen


def _relax_section(relax: Any, workdir: Path, on_missing: str) -> dict[str, Any]:
    if isinstance(relax, str):
        if ":" in relax:  # module:function of a calculator of the user
            relax = {"backend": "calculator", "calculator": relax}
        elif relax in RELAX_BACKENDS:
            relax = {"backend": relax}
        else:
            raise ConfigError(
                f"unknown relax {relax!r}: use 'chgnet', 'mace', 'package.module:function' (a function "
                "that returns an ASE calculator), or a mapping with the keys of describe.relax"
            )
    if not isinstance(relax, Mapping):
        raise ConfigError(f"relax must be a name or a mapping, got {type(relax).__name__}")
    section = {"enabled": True, "on_missing": on_missing, **relax}
    if section.get("model_path"):
        section["model_path"] = _written_path(section["model_path"], workdir)
    return section


def _merged(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        both = isinstance(value, Mapping) and isinstance(out.get(key), dict)
        out[key] = _merged(out[key], value) if both else value
    return out


def _generate_section(source: Any, workdir: Path) -> tuple[dict[str, Any], str]:
    """(the generate section, a name for the project) of a folder, a CIF file or a mapping."""
    if isinstance(source, Mapping):
        section = {"source": "pormake", **source}
        for key in ("building_block_dir", "cif_dir"):
            if section.get(key):
                section[key] = _written_path(section[key], workdir)
        linkers = section.get("linkers")
        if isinstance(linkers, Mapping) and linkers.get("smiles_file"):
            smiles_file = _written_path(linkers["smiles_file"], workdir)
            section["linkers"] = {**linkers, "smiles_file": smiles_file}
        return section, "assembled"
    if not isinstance(source, (str, os.PathLike)):
        raise ConfigError(
            "the source must be a folder with CIF files, one CIF file, a config file (.yaml), or a mapping "
            f"with the keys of the generate section; got {type(source).__name__}"
        )
    path = Path(source).expanduser()
    if not path.exists():
        raise ConfigError(f"{path} does not exist")
    if path.is_file() and path.suffix.lower() != ".cif":
        raise ConfigError(f"{path} is neither a folder, nor a .cif file, nor a .yaml config")
    name = path.stem if path.is_file() else path.resolve().name
    return {"source": "cifs", "cif_dir": _written_path(path, workdir)}, name


def _is_config_file(source: Any) -> bool:
    return isinstance(source, (str, os.PathLike)) and Path(source).suffix.lower() in (".yaml", ".yml")


def load(
    source: str | Path | Mapping[str, Any],
    *,
    workdir: str | Path | None = None,
    descriptors: str | Iterable[str] | None = None,
    relax: str | Mapping[str, Any] | None = None,
    filters: str | Iterable[str] | None = None,
    exclude_deformed: bool = False,
    on_missing: Literal["error", "skip"] = "error",
    project: str | None = None,
    settings: Mapping[str, Any] | None = None,
) -> Screening:
    """Prepare a screening without running it. The arguments are those of :func:`screen`."""
    options = {
        "workdir": workdir,
        "descriptors": descriptors,
        "relax": relax,
        "filters": filters,
        "project": project,
        "settings": settings,
    }
    if _is_config_file(source):
        given = [name for name, value in options.items() if value is not None]
        given += ["exclude_deformed"] if exclude_deformed else []
        given += ["on_missing"] if on_missing != "error" else []
        if given:
            raise ConfigError(
                f"{source} is a complete config; write {', '.join(given)} there and not in the call"
            )
        return Screening(runner.Run.load(source))
    if on_missing not in ("error", "skip"):
        raise ConfigError(f"on_missing must be 'error' or 'skip', got {on_missing!r}")

    folder = Path(workdir if workdir is not None else "work").expanduser().resolve()
    generate, name = _generate_section(source, folder)
    chosen = _choose(("composition",) if descriptors is None else descriptors, DESCRIPTORS, "descriptor")
    describe: dict[str, Any] = {
        sub: {"enabled": True, "on_missing": on_missing} if sub in chosen else {"enabled": False}
        for sub in ("geometry", "xtb")
    }
    if relax:
        describe["relax"] = _relax_section(relax, folder, on_missing)
        describe["only_relax_passed"] = bool(exclude_deformed)
    if isinstance(filters, str):
        filters = [filters]
    data: dict[str, Any] = {
        "project": project if project is not None else _project_name(name),
        "workdir": ".",
        "generate": generate,
        "describe": describe,
        "filter": list(DEFAULT_FILTERS if filters is None else filters),
    }
    if relax and exclude_deformed:
        data["filter"].append("relax_pass == True")
    data = _merged(data, settings or {})
    if data["workdir"] != ".":
        raise ConfigError("settings: give the work folder as workdir=, not in settings")
    cfg = parse_config(data, source="the arguments of the screening")

    path = folder / CONFIG_NAME
    if path.exists() and not path.read_text(encoding="utf-8").startswith(_HEADER):
        raise ConfigError(f"{path} was not written by mofsift.screen; move it or choose another workdir")
    folder.mkdir(parents=True, exist_ok=True)
    text = _HEADER + yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return Screening(runner.Run(config_path=path, cfg=cfg, config_dir=folder, workdir=folder))


def screen(
    source: str | Path | Mapping[str, Any],
    *,
    workdir: str | Path | None = None,
    descriptors: str | Iterable[str] | None = None,
    relax: str | Mapping[str, Any] | None = None,
    filters: str | Iterable[str] | None = None,
    exclude_deformed: bool = False,
    on_missing: Literal["error", "skip"] = "error",
    project: str | None = None,
    settings: Mapping[str, Any] | None = None,
    progress: bool = True,
) -> Screening:
    """Check, describe, score and filter a set of structures.

    source
        A folder with CIF files (searched recursively), one CIF file, a config file (``.yaml``,
        with everything else written in it), or a mapping with the keys of the ``generate``
        section to assemble structures with PORMAKE, for example
        ``{"topologies": ["pcu"], "nodes": ["N16"], "edges": ["E14"]}``.
    workdir
        Folder for tables, structures and stored results (default ``work``). A second call with
        the same folder reuses every stored result whose settings did not change.
    descriptors
        ``"composition"`` (always computed), ``"zeo"`` (pore geometry, Zeo++) and ``"xtb"``
        (GFN-xTB electronic proxies). Default: composition only.
    relax
        Relax each structure first: ``"chgnet"``, ``"module:function"`` (your ASE calculator) or a
        mapping with the keys of ``describe.relax``, such as
        ``{"backend": "mace", "model_path": "my.model"}``. Default: no relaxation.
    filters
        Expressions over the columns; a row is *selected* when all are true. Default:
        ``qc_pass == True``. No row is ever removed from ``table``.
    exclude_deformed
        With ``relax``: False (default) keeps a structure that changed too much, with a warning,
        and computes its descriptors on the structure as given; True computes none for it and
        does not select it.
    on_missing
        What to do when a tool asked for here is not installed: ``"error"`` (default) or
        ``"skip"`` (its columns stay empty and the table says why).
    settings
        Any other key of the config, nested as in the YAML file; it wins over the arguments.
    progress
        One line on standard error for each relaxation, pore or xTB calculation.
    """
    prepared = load(
        source,
        workdir=workdir,
        descriptors=descriptors,
        relax=relax,
        filters=filters,
        exclude_deformed=exclude_deformed,
        on_missing=on_missing,
        project=project,
        settings=settings,
    )
    return prepared.run(progress=progress)


# ------------------------------------------------------------------------------ the result
def _show(substage: str, pos: int, total: int, name: str, status: str, detail: str | None) -> None:
    print(
        f"  {substage} [{pos}/{total}] {name}: {status}" + (f" ({detail})" if detail else ""), file=sys.stderr
    )


def _text(value: Any) -> str | None:
    return None if value is None or pd.isna(value) or not str(value) else str(value)


class Screening:
    """A config with its work folder, and the tables of the stages that have run.

    ``run`` runs every stage. ``generate``, ``qc``, ``relax``, ``describe``, ``score``,
    ``predict``, ``filter`` and ``select`` run one stage on the table of the stage before it and
    return the new table; the files are those of the command line.
    """

    def __init__(self, run: runner.Run):
        self._run = run
        self._last: str | None = None
        self.outcomes: dict[str, StageOutcome] = {}
        """What each stage of this session reported (counts, notes, warnings, details)."""

    def __repr__(self) -> str:
        return f"<Screening {self.config.project!r} in {self.workdir}>"

    # ---- what it is
    @property
    def config(self) -> Config:
        """The validated config, defaults included."""
        return self._run.cfg

    @property
    def config_path(self) -> Path:
        """The YAML file that repeats this run: ``mofsift run <config_path>``."""
        return self._run.config_path

    @property
    def workdir(self) -> Path:
        return self._run.workdir

    # ---- running
    def _available(self) -> dict[str, bool]:
        return available_tools(self.config)

    def plan(self) -> list[StagePlan]:
        """What each stage would do on this machine: run, skip or error, with the reason."""
        return plan_stages(self.config, self._available())

    def _check(self, stages: Iterable[str] | None = None) -> None:
        for plan in self.plan():
            if plan.action != "error" or (stages is not None and plan.stage not in stages):
                continue
            if plan.stage == "filter":
                raise ConfigError(f"{self.config_path}: filter: {plan.reason}")
            advice = ""
            if plan.stage.startswith("describe."):
                advice = (
                    "\nTo go on without it, leave it out of the call, or use on_missing='skip': its columns "
                    "then stay empty and the table says why (in a config file: on_missing: skip)."
                )
            raise MissingToolError(f"{plan.stage} cannot run: {plan.reason}{advice}")

    def run(self, *, force: bool = False, progress: bool = True) -> Screening:
        """Run every stage in order and return this object. Stored results are reused.

        ``force`` builds the structures again and computes every descriptor again.
        """
        self._check()
        for stage in runner.table_stages(self.config):
            if stage == "generate":
                self.generate(force=force)
            elif stage == "describe":
                self.describe(force=force, progress=progress)
            else:
                getattr(self, stage)()
        return self

    def _done(self, outcome: StageOutcome) -> pd.DataFrame:
        self.outcomes[outcome.stage] = outcome
        self._last = outcome.stage
        return self.table

    def generate(self, *, force: bool = False) -> pd.DataFrame:
        """Read the CIF files, or assemble the structures: one row per structure."""
        self._check(("generate",))
        return self._done(runner.run_generate(self._run, force=force))

    def qc(self) -> pd.DataFrame:
        """The structural checks: ``qc_pass`` and the reasons."""
        return self._done(runner.run_qc(self._run))

    def relax(self, *, force: bool = False, progress: bool = True) -> pd.DataFrame:
        """The relaxation alone. The structures as given are kept next to the relaxed ones."""
        return self.describe(only=("composition", "relax"), force=force, progress=progress)

    def describe(
        self,
        only: Iterable[str] | None = None,
        *,
        force: bool = False,
        retry_failed: bool = False,
        progress: bool = True,
    ) -> pd.DataFrame:
        """The descriptors; ``only`` limits what is computed now, stored results are used either way."""
        names = {**DESCRIPTORS, "relax": "relax"}
        chosen = tuple(s for s in SUBSTAGES if only is None or s in _choose(only, names, "descriptor"))
        self._check([f"describe.{name}" for name in SUBSTAGES])
        outcome = runner.run_describe(
            self._run,
            self._available(),
            only=chosen,
            force=force,
            progress=_show if progress else None,
            retry=Retry(failed=True) if retry_failed else None,
        )
        return self._done(outcome)

    def score(self) -> pd.DataFrame:
        """The synthetic-accessibility components (none of them is a probability)."""
        return self._done(runner.run_score(self._run))

    def predict(self) -> pd.DataFrame:
        """The predictions of ``predict.model``; needs ``predict.enabled: true`` in the config."""
        self._check(("predict",))
        return self._done(runner.run_predict(self._run))

    def filter(self) -> pd.DataFrame:
        """Mark the rows that satisfy every filter. No row is removed."""
        self._check(("filter",))
        return self._done(runner.run_filter(self._run))

    def select(self) -> pd.DataFrame:
        """Choose a batch among the rows that passed the filters (``select.enabled: true``)."""
        return self._done(runner.run_select(self._run))

    def export(self, out_dir: str | Path | None = None, *, force: bool = False) -> ExportOutcome:
        """Write the selected rows as a bundle: table, records, structure files and manifest."""
        self._check(("export",))
        return runner.run_export(self._run, Path(out_dir) if out_dir is not None else None, force=force)

    # ---- reading
    def _stage(self) -> str:
        """The stage whose table is shown: the last one of this session, else the last on disk."""
        if self._last is not None:
            return self._last
        for stage in reversed(runner.table_stages(self.config)):
            if stage_table_path(self.workdir, stage).exists():
                return stage
        raise RunnerError(f"nothing has run in {self.workdir} yet: call run(), or generate() first")

    @property
    def table(self) -> pd.DataFrame:
        """Every structure, one row each, whatever happened to it; ``id`` is the first column."""
        return read_table(stage_table_path(self.workdir, self._stage())).reset_index()

    @property
    def selected(self) -> pd.DataFrame:
        """The rows that satisfy every filter: what ``export`` writes."""
        table = self.table
        if "filter_pass" not in table.columns:
            raise RunnerError("the filters have not been applied yet: call run() or filter()")
        return table if not self.config.filter else table[table["filter_pass"].fillna(False).astype(bool)]

    @property
    def excluded(self) -> pd.DataFrame:
        """The rows that are not selected, each with the filters it missed and the reason behind them."""
        table = self.table
        left = table[~table[ID_COLUMN].isin(self.selected[ID_COLUMN])]
        rows = []
        for _, row in left.iterrows():
            why = [_text(row.get(c)) for c in ("generate_skip_reason", "qc_reasons", "relax_reasons")]
            why += [
                f"{stage}: {_text(row.get(reason))}"
                for stage, reason in ((s, status_columns(f"describe.{s}")[1]) for s in ("geometry", "xtb"))
                if _text(row.get("qc_reasons")) is None and self._was_wanted(stage) and _text(row.get(reason))
            ]
            rows.append(
                {
                    ID_COLUMN: row[ID_COLUMN],
                    "name": row["name"],
                    "not_satisfied": _text(row.get("filter_rejected_by")),
                    "reason": "; ".join(w for w in why if w) or None,
                }
            )
        return pd.DataFrame(rows, columns=[ID_COLUMN, "name", "not_satisfied", "reason"], dtype="string")

    def _was_wanted(self, substage: str) -> bool:
        return getattr(self.config.describe, substage).enabled is not False

    @property
    def problems(self) -> pd.DataFrame:
        """What went wrong or needs a look, one line per structure and stage.

        ``status`` is ``skipped`` or ``failed`` as in the tables, ``rejected`` for a structure
        that did not pass the structural checks, and ``warning`` for a relaxation whose result
        should be looked at. A stage that the config switches off is not a problem.
        """
        rows: list[dict[str, Any]] = []
        stages = ["generate", "qc", "describe.composition"]
        stages += [f"describe.{s}" for s in ("relax", "geometry", "xtb") if self._was_wanted(s)]
        for _, row in self.table.iterrows():

            def add(stage: str, status: str, reason: Any, category: Any = None, row: Any = row) -> None:
                rows.append(
                    {
                        ID_COLUMN: row[ID_COLUMN],
                        "name": row["name"],
                        "stage": stage,
                        "status": status,
                        "category": _text(category),
                        "reason": _text(reason),
                    }
                )

            for stage in stages:
                s_col, r_col = status_columns(stage)
                status = _text(row.get(s_col))
                if status not in (None, STATUS_OK):
                    add(stage, status, row.get(r_col), row.get(f"{stage.replace('.', '_')}_failure_category"))
            if _text(row.get("qc_reasons")):
                add("qc", "rejected", row["qc_reasons"])
            if _text(row.get("relax_warnings")):
                add("describe.relax", "warning", row["relax_warnings"])
        return pd.DataFrame(
            rows, columns=[ID_COLUMN, "name", "stage", "status", "category", "reason"], dtype="string"
        )

    @property
    def columns(self) -> pd.DataFrame:
        """What each column of ``table`` is: the stage that writes it, its unit, its meaning."""
        rows = [{"column": ID_COLUMN, "stage": "generate", "unit": None, "description": ID_DESCRIPTION}]
        for name in self.table.columns[1:]:
            info = COLUMN_INFO[name]
            rows.append(
                {"column": name, "stage": info.group, "unit": info.unit, "description": info.description}
            )
        return pd.DataFrame(rows, dtype="string")

    @property
    def versions(self) -> dict[str, str | None]:
        """The versions of mofsift and of the tools that produced the tables of the work folder."""
        found: dict[str, str | None] = {"mofsift": __version__}
        for meta in runner.read_stage_metas(self._run).values():
            found.update({k: v for k, v in (meta.get("tools") or {}).items() if v})
        return found

    @property
    def warnings(self) -> list[str]:
        """What a reader of the tables must know: warnings of the stages, tables out of date."""
        found = [w for outcome in self.outcomes.values() for w in outcome.warnings]
        if self._last in (None, "filter", "select"):
            found += runner.chain_warnings(self._run, runner.read_stage_metas(self._run))
        return list(dict.fromkeys(found))

    def record(self, record_id: str, stage: str) -> dict[str, Any]:
        """The stored record of one calculation: ``stage`` is ``relax``, ``zeo`` or ``xtb``.

        Settings, program and model with versions and checksums, device, times, and the values or
        the failure with its category. This is what a value of the table rests on.
        """
        names = {k: v for k, v in {**DESCRIPTORS, "relax": "relax"}.items() if v != "composition"}
        (substage,) = _choose(stage, names, "stage")
        found = read_record(cache_path(self.workdir, substage, record_id))
        if found is None:
            raise RunnerError(f"{record_id}: no {substage} calculation is stored in {self.workdir}")
        return found

    @property
    def timings(self) -> pd.DataFrame:
        """Seconds of every stored calculation of the structures in the table."""
        rows = []
        for row in self.table.itertuples():
            for substage in STORED:
                found = read_record(cache_path(self.workdir, substage, row.id))
                if found is not None:
                    rows.append((row.id, row.name, substage, found["status"], found.get("seconds")))
        return pd.DataFrame(rows, columns=[ID_COLUMN, "name", "stage", "status", "seconds"])

    def structure(self, record_id: str, which: str = "descriptor") -> Atoms:
        """One structure as an ``ase.Atoms`` object.

        ``which``: ``"initial"`` (as given or assembled), ``"relaxed"``, or ``"descriptor"`` (the
        one that pore geometry and xTB read, named by the column ``descriptor_structure``).
        """
        return read_structure(self.structure_path(record_id, which))

    def structure_path(self, record_id: str, which: str = "descriptor") -> Path:
        """The CIF file behind :meth:`structure`."""
        if which not in ("initial", "relaxed", "descriptor"):
            raise ValueError(f"which must be 'initial', 'relaxed' or 'descriptor', got {which!r}")
        table = self.table.set_index(ID_COLUMN)
        if record_id not in table.index:
            raise KeyError(f"no structure with the id {record_id!r}")
        row = table.loc[record_id]
        if which == "descriptor":
            which = {RELAXED: "relaxed", GENERATED: "initial"}.get(
                _text(row.get("descriptor_structure")) or GENERATED, "initial"
            )
        if which == "relaxed":
            if _text(row.get(status_columns("describe.relax")[0])) != STATUS_OK:
                raise RunnerError(f"{record_id} has no relaxed structure")
            return relaxed_path(self.workdir, record_id)
        relative = _text(row.get("cif_path"))
        if relative is None:
            raise RunnerError(f"{record_id} has no structure: {_text(row.get('generate_skip_reason'))}")
        return self.workdir / relative

    def summary(self) -> str:
        """The run in a few lines: what ran, what was left out and why, what to be careful about."""
        table = self.table
        lines = [f"mofsift {__version__}, project {self.config.project}: {len(table)} structure(s)"]

        def count(column: str) -> str:
            values = table[column].value_counts()
            return ", ".join(f"{values[k]} {k}" for k in ("ok", "skipped", "failed") if values.get(k))

        shown = [("read" if self.config.generate.source == "cifs" else "assembled", "generate_status")]
        shown += [
            (label, f"describe_{sub}_status")
            for label, sub in (("relaxed", "relax"), ("pore geometry", "geometry"), ("xTB", "xtb"))
        ]
        for label, column in shown:
            if column not in table.columns:
                continue
            sub = column.removeprefix("describe_").removesuffix("_status")
            if column != "generate_status" and not self._was_wanted(sub):
                lines.append(f"  {label + ':':<19}not asked for")
                continue
            lines.append(f"  {label + ':':<19}{count(column)}")
            if column == "generate_status" and "qc_pass" in table.columns:
                passed = int(table["qc_pass"].fillna(False).sum())
                rejected = int((~table["qc_pass"].fillna(True)).sum())
                lines.append(f"  {'structural checks:':<19}{passed} passed, {rejected} did not")
        asked = [name for name in ("geometry", "xtb") if self._was_wanted(name)]
        if asked and "descriptor_structure" in table.columns:
            done = [
                table[status_columns(f"describe.{name}")[0]].eq(STATUS_OK).fillna(False) for name in asked
            ]
            used = table.loc[pd.concat(done, axis=1).any(axis=1), "descriptor_structure"].value_counts()
            text = ", ".join(f"{used[k]} {k}" for k in (RELAXED, GENERATED) if used.get(k))
            lines.append(f"  {'geometry used:':<19}{text or 'none'}")
        if "filter_pass" in table.columns:
            wanted = " and ".join(self.config.filter) or "no filter"
            lines.append(f"  {'selected:':<19}{len(self.selected)} of {len(table)} ({wanted})")
            for row in self.excluded.itertuples():
                lines.append(f"    left out: {row.name}: {_text(row.reason) or row.not_satisfied}")
        flagged = self.problems
        for row in flagged[flagged["status"].isin(["warning", "failed"])].itertuples():
            if row.stage != "generate":  # a file that cannot be read is among those left out
                lines.append(f"  {row.status}: {row.name}: {row.stage}: {row.reason}")
        lines += [f"  WARNING: {warning}" for warning in self.warnings]
        lines.append(f"  full table: {stage_table_path(self.workdir, self._stage())}")
        lines.append("Passing the checks does not make a structure stable or synthesisable.")
        return "\n".join(lines)


__all__ = [
    "ConfigError",
    "GenerateError",
    "MissingToolError",
    "RunnerError",
    "Screening",
    "example_cifs",
    "example_expected",
    "load",
    "screen",
]
