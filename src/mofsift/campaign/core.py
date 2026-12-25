"""The folder of a campaign: rounds, labels, models, and a journal that is only appended to.

Layout::

    campaign.json              name, config, target, cost unit, stopping rules
    journal.jsonl              one line per step; each line holds the SHA-256 of the line before
    journal.head.json          number and SHA-256 of the last line
    rounds/001/                what one selection saw and chose; never changed afterwards
        snapshot.json          checksums, seed, versions, labels known, stopping rules at that time
        config.yaml            the config file as it was
        pool.csv               the candidates that could be chosen (the filter table, minus earlier batches)
        selection.csv          the select table of this round: every candidate, chosen or not, with reasons
    labels/0001.csv            every outcome known after an ingest; the highest number is current
    models/001/                a model trained by ``update``, with its predictions for the pool

A file listed in the journal is checked against its checksum by ``status``, ``report`` and
``replay``. The journal shows accidental changes and edits by hand; it is not a signature and does
not protect against somebody who rewrites the whole folder.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from mofsift import __version__
from mofsift.config import Config, load_config, resolve_path
from mofsift.filters import FilterError, evaluate, validate_expression
from mofsift.io.tables import TableError, read_table, sha256_file, stage_table_path, write_table

SCHEMA_VERSION = "1.0.0"
STATE, JOURNAL, HEAD = "campaign.json", "journal.jsonl", "journal.head.json"
ACCEPTED, EXCLUDED = "accepted", "excluded"
LABEL_COLUMNS = {
    "outcome": "string",
    "value": "Float64",
    "category": "string",
    "reason": "string",
    "source": "string",
    "cost": "Float64",
    "round": "Int64",
}
"""Columns of a labels file. ``value`` is in the unit of the campaign's target and exists only for an
accepted outcome; ``cost`` is in its cost unit and empty when it is not known; ``round`` is the round
that chose the record."""


class CampaignError(RuntimeError):
    """A step cannot be done; nothing was written."""


@dataclass(frozen=True)
class Round:
    number: int
    folder: Path
    snapshot: dict[str, Any]

    @property
    def batch(self) -> list[str]:
        return list(self.snapshot["batch"])


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dump(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_text(path: Path, text: str) -> Path:
    """Write a file atomically with LF line ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def _hash(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def _relative(path: Path, start: Path) -> str:
    """``path`` relative to ``start``; absolute when there is no relative one (another Windows drive)."""
    try:
        return Path(os.path.relpath(path.resolve(), start.resolve())).as_posix()
    except ValueError:
        return path.resolve().as_posix()


class Campaign:
    """An existing campaign folder."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        path = self.folder / STATE
        if not path.is_file():
            raise CampaignError(
                f"{self.folder} is not a campaign folder (no {STATE}); see 'mofsift campaign init'"
            )
        try:
            self.state: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as err:
            raise CampaignError(f"{path} is not valid JSON ({err})") from err
        major = str(self.state.get("schema_version", "")).split(".")[0]
        if major != SCHEMA_VERSION.split(".")[0]:
            raise CampaignError(
                f"{path} has schema_version {self.state.get('schema_version')!r}; this version of mofsift "
                f"reads {SCHEMA_VERSION}"
            )

    # ------------------------------------------------------------- creation
    @classmethod
    def create(
        cls,
        folder: str | Path,
        config: str | Path,
        *,
        name: str,
        target: str = "gap",
        unit: str = "eV",
        cost_unit: str = "core-hours",
        hit: str | None = None,
        stop: Mapping[str, float | int | None] | None = None,
    ) -> Campaign:
        folder, config = Path(folder), Path(config)
        if folder.exists() and any(folder.iterdir()):
            raise CampaignError(f"{folder} exists and is not empty; a campaign starts in a new folder")
        load_config(config)
        rules = {k: v for k, v in (stop or {}).items() if v is not None}
        unknown = set(rules) - {"max_rounds", "max_calculations", "max_labels", "max_cost", "target_hits"}
        if unknown:
            raise CampaignError(f"unknown stopping rule {', '.join(sorted(unknown))}")
        bad = [k for k, v in rules.items() if not (math.isfinite(v) and v > 0)]
        if bad:
            raise CampaignError(f"a stopping rule must be a positive number: {', '.join(sorted(bad))}")
        if hit is not None:
            try:
                names = validate_expression(hit)
            except FilterError as err:
                raise CampaignError(f"--hit: {err}") from err
            if names != {"value"}:
                raise CampaignError('--hit is a condition on the label, written with the name "value"')
        if "target_hits" in rules and hit is None:
            raise CampaignError("a stopping rule on hits needs --hit, which says what a hit is")
        state = {
            "schema_version": SCHEMA_VERSION,
            "name": name,
            "config": _relative(config, folder),
            "target": {"name": target, "unit": unit},
            "cost_unit": cost_unit,
            "hit": hit,
            "stop": rules,
            "created_utc": _now(),
            "created_by": f"mofsift {__version__}",
        }
        write_text(folder / STATE, _dump(state))
        campaign = cls(folder)
        campaign.log("init", {}, [folder / STATE])
        return campaign

    # -------------------------------------------------------------- journal
    def _lines(self) -> list[str]:
        path = self.folder / JOURNAL
        if not path.exists():
            return []
        text = path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            raise CampaignError(
                f"{path}: the last line is incomplete (a step was interrupted while it was written). That "
                "step does not count; delete the incomplete line to go on"
            )
        return text.split("\n")[:-1]

    def journal(self) -> list[dict[str, Any]]:
        try:
            return [json.loads(line) for line in self._lines()]
        except ValueError as err:
            raise CampaignError(f"{self.folder / JOURNAL} holds a line that is not JSON ({err})") from err

    def log(self, step: str, details: Mapping[str, Any], files: Sequence[Path]) -> None:
        """Append one line: the step, the checksums of the files it wrote, the hash of the line before."""
        lines = self._lines()
        entry = {
            "n": len(lines) + 1,
            "time_utc": _now(),
            "step": step,
            "mofsift": __version__,
            "details": dict(details),
            "files": {f.relative_to(self.folder).as_posix(): sha256_file(f) for f in files},
            "previous": _hash(lines[-1]) if lines else None,
        }
        line = json.dumps(entry, sort_keys=True)  # ASCII: no character that some reader takes for a line end
        with (self.folder / JOURNAL).open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
        write_text(self.folder / HEAD, _dump({"n": len(lines) + 1, "sha256": _hash(line)}))

    def problems(self) -> list[str]:
        """What no longer agrees with the journal; empty when nothing changed."""
        if not (self.folder / JOURNAL).exists():
            return [f"{JOURNAL} is missing"]
        found: list[str] = []
        lines = self._lines()
        before: str | None = None
        for i, (line, entry) in enumerate(zip(lines, self.journal(), strict=True), start=1):
            if entry.get("previous") != before or entry.get("n") != i:
                found.append(f"{JOURNAL}: line {i} does not follow the line before it")
            before = _hash(line)
            for name, checksum in entry["files"].items():
                file = self.folder / name
                if not file.is_file():
                    found.append(f"{name} is missing (written by step {i}, {entry['step']})")
                elif sha256_file(file) != checksum:
                    found.append(f"{name} changed after step {i} ({entry['step']}) wrote it")
        try:
            head = json.loads((self.folder / HEAD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return [*found, f"{HEAD} is missing or not readable"]
        n = head.get("n")
        # a step interrupted between its two writes leaves the head one line behind, which is harmless
        if n not in (len(lines), len(lines) - 1) or n < 1 or head.get("sha256") != _hash(lines[n - 1]):
            found.append(f"{JOURNAL}: its last line was changed or removed")
        return found

    def require_intact(self) -> None:
        found = self.problems()
        if found:
            raise CampaignError("the campaign folder was changed: " + "; ".join(found))

    # ---------------------------------------------------------------- state
    @property
    def config_path(self) -> Path:
        return (self.folder / self.state["config"]).resolve()

    def config(self) -> tuple[Config, Path]:
        cfg = load_config(self.config_path)
        if cfg.dft.job.template is not None:
            cfg.dft.job.template = resolve_path(self.config_path, cfg.dft.job.template)
        return cfg, resolve_path(self.config_path, cfg.workdir)

    def rounds(self) -> list[Round]:
        done = [e["details"]["round"] for e in self.journal() if e["step"] == "select"]
        out = []
        for number in done:
            folder = self.folder / "rounds" / f"{number:03d}"
            snapshot = json.loads((folder / "snapshot.json").read_text(encoding="utf-8"))
            out.append(Round(number, folder, snapshot))
        return out

    def _label_files(self) -> list[Path]:
        return [self.folder / name for e in self.journal() if e["step"] == "ingest" for name in e["files"]]

    def labels(self) -> pd.DataFrame:
        """Every outcome known now, indexed by record ID."""
        files = self._label_files()
        return read_labels(files[-1]) if files else empty_labels()

    def chosen(self) -> dict[str, int]:
        """Record ID -> round that chose it."""
        return {record: r.number for r in self.rounds() for record in r.batch}

    def open_records(self) -> list[str]:
        """Chosen records without an outcome yet."""
        known = set(self.labels().index)
        return [record for record in self.chosen() if record not in known]

    def hits(self, labels: pd.DataFrame) -> int | None:
        if self.state["hit"] is None:
            return None
        accepted = labels[labels["outcome"] == ACCEPTED]
        return int((evaluate(self.state["hit"], accepted) == True).sum()) if len(accepted) else 0  # noqa: E712

    def reached(self) -> list[str]:
        """The stopping rules that hold now, in words; the first may be the decision of the user."""
        rules, labels = self.state["stop"], self.labels()
        accepted = int((labels["outcome"] == ACCEPTED).sum())
        cost = float(labels["cost"].sum(min_count=1)) if labels["cost"].notna().any() else 0.0
        stopped = [e["details"]["reason"] for e in self.journal() if e["step"] == "stop"]
        out = [f"stopped by the user: {stopped[-1]}"] if stopped else []
        n_rounds = len(self.rounds())
        if n_rounds >= rules.get("max_rounds", math.inf):
            out.append(f"max_rounds: {n_rounds} of {rules['max_rounds']:g} rounds")
        if len(labels) >= rules.get("max_calculations", math.inf):
            out.append(
                f"max_calculations: {len(labels)} of {rules['max_calculations']:g} records with an outcome"
            )
        if accepted >= rules.get("max_labels", math.inf):
            out.append(f"max_labels: {accepted} of {rules['max_labels']:g} accepted labels")
        if cost >= rules.get("max_cost", math.inf):
            out.append(f"max_cost: {cost:g} of {rules['max_cost']:g} {self.state['cost_unit']} (known costs)")
        if "target_hits" in rules and (self.hits(labels) or 0) >= rules["target_hits"]:
            out.append(f"target_hits: {self.hits(labels)} of {rules['target_hits']:g} ({self.state['hit']})")
        return out

    def cost_warning(self) -> str | None:
        """Said when a cost limit is set and outcomes without a cost make it blind."""
        labels = self.labels()
        unknown = int(labels["cost"].isna().sum())
        if "max_cost" not in self.state["stop"] or not unknown:
            return None
        return (
            f"max_cost cannot be judged: {unknown} of {len(labels)} outcome(s) have no known cost "
            "(give them with 'ingest --labels')"
        )

    # --------------------------------------------------------------- select
    def _select(
        self, pool: pd.DataFrame, cfg: Config, labels: pd.DataFrame, number: int
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """The select table of ``pool``; the label counts of the acquisition rule come from ``labels``."""
        from mofsift.select.stage import select_table

        sel = cfg.select.model_copy(update={"batch": f"round-{number}"})
        counts: dict[str, int] = {}
        if sel.strategy == "mofal_acquisition":
            if sel.acquisition.labels_per_group:
                raise CampaignError(
                    "select.acquisition.labels_per_group is counted from the labels of the campaign; "
                    "remove it from the config"
                )
            counts = self._label_counts(labels, sel.acquisition.group_column)
            acquisition = sel.acquisition.model_copy(update={"labels_per_group": counts})
            sel = sel.model_copy(update={"acquisition": acquisition})
        # one seed for all rounds would draw the same ranks again from the shrinking pool
        base = cfg.seed if sel.seed is None else sel.seed
        seed = int.from_bytes(hashlib.sha256(f"{base}:{number}".encode()).digest()[:4], "big")
        try:
            result = select_table(pool, sel, seed=seed)
        except (FilterError, ValueError) as err:
            raise CampaignError(f"the selection cannot be made: {err}") from err
        return result.table, {"seed": seed, "labels_per_group": counts, "warnings": result.warnings}

    def _label_counts(self, labels: pd.DataFrame, column: str) -> dict[str, int]:
        """Accepted labels per value of ``column``, read from the pools the records were chosen from."""
        counts: dict[str, int] = {}
        accepted = labels[labels["outcome"] == ACCEPTED]
        pools = {r.number: read_table(r.folder / "pool.csv") for r in self.rounds()}
        for record, number in accepted["round"].items():
            value = pools[int(number)].loc[record, column]
            if not pd.isna(value):
                counts[str(value)] = counts.get(str(value), 0) + 1
        return dict(sorted(counts.items()))

    def select(self, *, allow_open: bool = False, ignore_stop: str | None = None) -> Round:
        """Choose the next batch from the filter table of the work folder and freeze what was seen."""
        self.require_intact()
        reached = self.reached()
        if reached and not ignore_stop:
            raise CampaignError(
                "a stopping rule holds ("
                + "; ".join(reached)
                + "); to go on, give the reason with --ignore-stop"
            )
        waiting = self.open_records()
        if waiting and not allow_open:
            raise CampaignError(
                f"{len(waiting)} chosen record(s) have no outcome yet ({', '.join(waiting[:5])}"
                + ("..." if len(waiting) > 5 else "")
                + "); ingest them first, or use --allow-open"
            )
        cfg, workdir = self.config()
        if not cfg.select.enabled:
            raise CampaignError("select.enabled is false in the config; a campaign needs the select section")
        source = stage_table_path(workdir, "filter")
        try:
            table = read_table(source)
        except TableError as err:
            raise CampaignError(f"{err}; run the stages up to 'mofsift filter' first") from err
        stale, unrecorded = _out_of_step(self.config_path)
        if stale:
            raise CampaignError("the filter table is out of date: " + "; ".join(stale))
        earlier = self.chosen()
        gone = [r for r in cfg.select.forced if r in earlier]
        if gone:
            raise CampaignError(f"select.forced names records chosen in an earlier round: {', '.join(gone)}")
        pool = table[[record not in earlier for record in table.index]]
        labels = self.labels()
        selection, used = self._select(pool, cfg, labels, len(self.rounds()) + 1)
        order = selection[selection["select_selected"] == True].sort_values("select_batch_position")  # noqa: E712
        batch = [str(i) for i in order.index]
        if not batch:
            raise CampaignError("no record could be chosen: the select table would hold an empty batch")

        number = len(self.rounds()) + 1
        folder = self.folder / "rounds" / f"{number:03d}"
        if folder.exists():  # left by a run that stopped before its journal line
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        shutil.copyfile(self.config_path, folder / "config.yaml")
        write_table(pool, folder / "pool.csv")
        write_table(selection, folder / "selection.csv")
        files = self._label_files()
        snapshot = {
            "schema_version": SCHEMA_VERSION,
            "round": number,
            "created_utc": _now(),
            "mofsift_version": __version__,
            "pandas_version": pd.__version__,
            "seed": used["seed"],
            "strategy": cfg.select.strategy,
            "labels_per_group": used["labels_per_group"],
            "labels_file": files[-1].relative_to(self.folder).as_posix() if files else None,
            "n_labels_accepted": int((labels["outcome"] == ACCEPTED).sum()),
            "source_table_sha256": sha256_file(source),
            "n_pool": len(pool),
            "n_chosen_before": len(earlier),
            "models": _models_named(pool),
            "batch": batch,
            "warnings": [*used["warnings"], *unrecorded],
            "stop_ignored": {"rules": reached, "reason": ignore_stop} if reached else None,
            "open_records": waiting,
        }
        write_text(folder / "snapshot.json", _dump(snapshot))
        self.log(
            "select",
            {"round": number, "batch": batch},
            [folder / n for n in ("config.yaml", "pool.csv", "selection.csv", "snapshot.json")],
        )
        return Round(number, folder, snapshot)

    # --------------------------------------------------------------- ingest
    def ingest(self, new: pd.DataFrame, *, revise: str | None = None) -> dict[str, int]:
        """Add outcomes. A known outcome changes only with ``revise``, whose text goes into the journal."""
        self.require_intact()
        chosen, known = self.chosen(), self.labels()
        outside = [r for r in new.index if r not in chosen]
        if outside:
            raise CampaignError(f"not chosen by any round of this campaign: {', '.join(outside[:10])}")
        merged = known.copy()
        added, same, changed = 0, 0, []
        for record, row in new.iterrows():
            values = {**row.to_dict(), "round": chosen[record]}
            if record in known.index and pd.isna(values["cost"]):
                values["cost"] = known.loc[record, "cost"]  # a source without costs does not erase one
            if record not in known.index:
                added += 1
            elif all(_same(values[c], known.loc[record, c]) for c in LABEL_COLUMNS if c != "source"):
                same += 1
                continue
            else:
                changed.append(str(record))
            for column in LABEL_COLUMNS:
                merged.loc[record, column] = values[column]
        if changed and not revise:
            raise CampaignError(
                f"{len(changed)} outcome(s) differ from what was ingested before ({', '.join(changed[:5])}); "
                "to replace them, give the reason with --revise"
            )
        if added or changed:
            path = self.folder / "labels" / f"{len(self._label_files()) + 1:04d}.csv"
            write_table(merged.astype(LABEL_COLUMNS).sort_index(), path)
            details = {"added": added, "revised": changed, "reason": revise if changed else None}
            self.log("ingest", details, [path])
        return {"added": added, "revised": len(changed), "unchanged": same, "open": len(self.open_records())}

    # --------------------------------------------------------------- replay
    def replay(self) -> list[tuple[int, bool, str]]:
        """Choose every batch again from its snapshot; ``(round, identical, what differs)``."""
        self.require_intact()
        out = []
        for r in self.rounds():
            cfg = load_config(r.folder / "config.yaml")
            name = r.snapshot["labels_file"]
            labels = read_labels(self.folder / name) if name else empty_labels()
            table, _ = self._select(read_table(r.folder / "pool.csv"), cfg, labels, r.number)
            again = write_table(table, self.folder / f".replay-{os.getpid()}.csv")
            try:
                identical = again.read_bytes() == (r.folder / "selection.csv").read_bytes()
            finally:
                again.unlink()
            note = (
                ""
                if identical
                else f"selected with mofsift {r.snapshot['mofsift_version']}, now {__version__}"
            )
            out.append((r.number, identical, note))
        return out


def _out_of_step(config: Path) -> tuple[list[str], list[str]]:
    """Tables up to the filter that do not belong to the config or to each other, and unrecorded ones."""
    from mofsift.runner import Run, chain_warnings, read_stage_metas

    run = Run.load(config)
    found = [w for w in chain_warnings(run, read_stage_metas(run)) if not w.startswith("06_select.csv")]
    unrecorded = [w for w in found if "is not recorded" in w or "is not in the work folder" in w]
    return [w for w in found if w not in unrecorded], unrecorded


def _models_named(pool: pd.DataFrame) -> list[str]:
    if "prediction_model" not in pool.columns:
        return []
    return sorted(str(m) for m in pool["prediction_model"].dropna().unique())


def _same(a: Any, b: Any) -> bool:
    if pd.isna(a) or pd.isna(b):
        return bool(pd.isna(a) and pd.isna(b))
    return bool(a == b)


# ------------------------------------------------------------------- labels
def empty_labels() -> pd.DataFrame:
    table = pd.DataFrame({c: pd.Series(dtype=t) for c, t in LABEL_COLUMNS.items()})
    table.index = pd.Index([], dtype="string", name="id")
    return table


def read_labels(path: Path) -> pd.DataFrame:
    return read_table(path).astype(LABEL_COLUMNS)


def labels_from_file(path: str | Path, unit: str, cost_unit: str) -> pd.DataFrame:
    """Outcomes written by the user: ``id,outcome,value,unit,category,reason,cost,cost_unit``.

    ``unit`` is required for an accepted row and ``cost_unit`` for a row with a cost, and both must
    be those of the campaign: nothing is converted.
    """
    path = Path(path)
    try:
        raw = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""])
    except (OSError, ValueError) as err:
        raise CampaignError(f"{path}: cannot be read ({err})") from err
    allowed = ["id", "outcome", "value", "unit", "category", "reason", "cost", "cost_unit"]
    unknown = [c for c in raw.columns if c not in allowed]
    if unknown or not {"id", "outcome"} <= set(raw.columns):
        raise CampaignError(f"{path}: the columns are id, outcome and any of {', '.join(allowed[2:])}")
    raw = raw.reindex(columns=allowed)
    if raw["id"].isna().any() or raw["id"].duplicated().any():
        raise CampaignError(f"{path}: every row needs an id, and no id may occur twice")
    problems = []
    for name in ("value", "cost"):
        number = pd.to_numeric(raw[name], errors="coerce").astype("Float64")
        wrong = raw[name].notna() & (number.isna() | ~number.fillna(0).abs().lt(math.inf))
        problems += [f"{i}: {name} is not a number" for i in raw["id"][wrong]]
        raw[name] = number
    for row in raw.itertuples():
        if row.outcome not in (ACCEPTED, EXCLUDED):
            problems.append(f"{row.id}: outcome is {ACCEPTED} or {EXCLUDED}")
        elif row.outcome == ACCEPTED and pd.isna(row.value):
            problems.append(f"{row.id}: accepted without a value")
        elif row.outcome == ACCEPTED and (pd.isna(row.unit) or row.unit != unit):
            problems.append(f"{row.id}: the unit must be {unit}")
        elif row.outcome == EXCLUDED and not pd.isna(row.value):
            problems.append(f"{row.id}: excluded, but it has a value")
        elif row.outcome == EXCLUDED and pd.isna(row.reason):
            problems.append(f"{row.id}: excluded without a reason")
        if not pd.isna(row.cost) and (row.cost < 0 or pd.isna(row.cost_unit) or row.cost_unit != cost_unit):
            problems.append(f"{row.id}: a cost is not negative and has the cost_unit {cost_unit}")
    if problems:
        raise CampaignError(f"{path}: " + "; ".join(problems[:10]))
    out = raw.set_index("id")
    out["source"] = path.name
    out["round"] = pd.NA
    return out[list(LABEL_COLUMNS)].astype(LABEL_COLUMNS)


def labels_from_dft(workdir: Path, out_dir: str, unit: str) -> tuple[pd.DataFrame, list[str]]:
    """Outcomes from ``labels.csv`` of ``mofsift dft parse``; the second value: records still undecided.

    The cost stays empty: the elapsed time in the DFT tables covers the final stage of a run only.
    """
    from mofsift.dft import results

    path = workdir / out_dir / results.LABELS_NAME
    if not path.is_file():
        raise CampaignError(f"{path} does not exist; run 'mofsift dft parse' first, or give --labels")
    if unit != "eV":
        raise CampaignError(f"the DFT tables hold gaps in eV; the target of this campaign is in {unit}")
    table = results.read(path, results.LABEL_TYPES).set_index("id")
    category = table["dft_label_category"]
    undecided = category.isin(["undetermined", "not_run"]) | category.isna()
    # an accepted row without a gap (tables written before that was ruled out) decides nothing
    undecided |= table["dft_label_accepted"].fillna(False).astype(bool) & table["dft_label_gap"].isna()
    done = table[~undecided]
    accepted = done["dft_label_accepted"].fillna(False).astype(bool)
    out = pd.DataFrame(index=done.index.astype("string"))
    out["outcome"] = [ACCEPTED if a else EXCLUDED for a in accepted]
    out["value"] = done["dft_label_gap"].where(accepted)
    out["category"], out["reason"] = done["dft_label_category"], done["dft_label_reasons"]
    out["source"] = [f"dft parse, run {r}" if not pd.isna(r) else "dft parse" for r in done["dft_label_run"]]
    out["cost"], out["round"] = pd.NA, pd.NA
    out.index.name = "id"
    return out.astype(LABEL_COLUMNS), [str(i) for i in table.index[undecided]]
