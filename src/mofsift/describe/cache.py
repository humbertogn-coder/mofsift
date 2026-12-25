"""Per-structure result files, so that slow calculations are never repeated.

Each relaxation, geometry or xTB result is stored in ``<workdir>/describe/<substage>/<id>.json``.
Because the files are independent, blocks of a table can be computed by separate jobs on a
cluster and assembled later, on any machine, without the tool.

The record (``record_version`` 2)::

    {
     "record_version": 2,
     "substage": "xtb",
     "key": "<sha256>",                  what the result belongs to (see below)
     "status": "ok",                     or "failed"
     "values": {"xtb_gap": 2.8584, ...}, the columns of the table
     "settings": {...},                  the settings of the calculation
     "structure_sha256": "<sha256>",     the structure file that was read
     "seconds": 1.4,
     "time_limit_seconds": null,
     "computed_because": "first calculation",
     "provenance": {
       "algorithm_version": 1,
       "backend": {"name": "tblite", "version": "0.8.0"},
       "libraries": {"ase": "3.30.0", "numpy": "2.5.5"},
       "mofsift_version": "0.1.0", "python": "3.12.3", "platform": "Linux-...",
       "machine": "x86_64", "threads": {"OMP_NUM_THREADS": "1"}, "cpus_available": 2,
       "started_utc": "2026-12-24T10:35:01Z", "finished_utc": "2026-12-24T10:35:02Z"
     },
     "history": [...],                   earlier attempts for this structure, oldest first
     "record_sha256": "<sha256>"         checksum of all the other fields
    }

A failed record also has ``reason`` and ``failure_category``; a relaxation has
``artifact_sha256`` (the relaxed structure file) and ``provenance.model``; a backend may add
``stored_extra`` (values that are kept with the record and never written to a table).

``record_sha256`` makes a change of the file visible: a record that was edited or damaged
after it was written no longer agrees with it and is not used. It is a guard against
accidents, not against intent: whoever edits a record can also write a new checksum.

The key is the SHA-256 of the sub-stage, the settings, the SHA-256 of the structure file
and the algorithm version of the sub-stage: everything that is known without the tool.
Versions of mofsift before the provenance was recorded wrote
``{key, status, values, settings, seconds}`` with a key without the algorithm version. Such
a record is still found (``key_matches``) and is treated as a result of algorithm version 1
whose provenance is not known.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from mofsift.describe.failures import CATEGORIES, UNKNOWN, classify_text

CACHE_DIR = "describe"
RECORD_VERSION = 2
LEGACY_ALGORITHM_VERSION = 1
"""The algorithm version of the records that were written before versions were recorded."""
STATUSES = ("ok", "failed")


class RecordError(ValueError):
    """A stored record cannot be used: it cannot be read, is malformed or holds invalid values."""


def cache_path(workdir: Path, substage: str, record_id: str) -> Path:
    return Path(workdir) / CACHE_DIR / substage / f"{record_id}.json"


def cache_key(
    substage: str, settings: dict[str, Any], structure_sha256: str, algorithm_version: int | None = None
) -> str:
    """The key of a stored result. Without ``algorithm_version`` it is the key of the early records."""
    content: dict[str, Any] = {"substage": substage, "settings": settings, "structure": structure_sha256}
    if algorithm_version is not None:
        content["algorithm_version"] = int(algorithm_version)
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------ plain records
def load(path: Path, key: str) -> dict[str, Any] | None:
    """The stored result when it exists and has this key; None otherwise, also for a broken file.

    The plain form, without provenance and validation. The slow sub-stages use
    :func:`read_record`; this one serves the derived results that are cheap to make again.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("key") != key or data.get("status") not in STATUSES:
        return None
    return data


def store(path: Path, key: str, status: str, values: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """Write a record atomically and return it."""
    return write_record(path, {"key": key, "status": status, "values": values, **extra})


def record_checksum(record: Mapping[str, Any]) -> str:
    """SHA-256 of the content of ``record``, its own ``record_sha256`` left out."""
    content = {k: v for k, v in record.items() if k != "record_sha256"}
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_record(path: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Write ``record`` to ``path`` through a temporary file, so that a reader never sees half of it.

    A record of a sub-stage (one with ``record_version``) gets its ``record_sha256``.
    """
    path = Path(path)
    if "record_version" in record:
        record = {**record, "record_sha256": record_checksum(record)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(record, fh, sort_keys=True, indent=1, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)
    return record


# ------------------------------------------------------- records of sub-stages
def read_record(path: Path) -> dict[str, Any] | None:
    """The record in ``path``; None when there is no file.

    Raises :class:`RecordError` when the file is there and is not a record: text that is not
    JSON (NaN and Infinity included), or JSON without a key, a status and values.
    """
    path = Path(path)

    def constant(name: str) -> Any:
        raise ValueError(f"non-standard JSON constant {name}")

    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as err:
        raise RecordError(f"the file cannot be read ({err})") from err
    try:
        data = json.loads(text, parse_constant=constant)
    except ValueError as err:
        raise RecordError(f"the file is not valid JSON ({err})") from err
    if not isinstance(data, dict):
        raise RecordError("the file does not hold a record")
    if not isinstance(data.get("key"), str):
        raise RecordError("the record has no key")
    if data.get("status") not in STATUSES:
        raise RecordError(f"the record has the status {data.get('status')!r}, not ok or failed")
    if not isinstance(data.get("values"), dict):
        raise RecordError("the record has no values")
    return data


def has_provenance(record: Mapping[str, Any]) -> bool:
    """False for a record written before the provenance was recorded."""
    return "record_version" in record or "provenance" in record


def algorithm_version(record: Mapping[str, Any]) -> int:
    """The algorithm version that made ``record``; that of the early records when it tells none."""
    info = record.get("provenance")
    version = info.get("algorithm_version") if isinstance(info, Mapping) else None
    if isinstance(version, int) and not isinstance(version, bool):
        return version
    return LEGACY_ALGORITHM_VERSION


def key_matches(record: Mapping[str, Any], substage: str, settings: dict[str, Any], sha256: str) -> bool:
    """True when ``record`` was made with these settings from this structure file.

    The key is worked out again with the algorithm version the record itself names, so an
    archived result of an older algorithm is found, and a record whose settings or version
    were edited by hand is not.
    """
    if has_provenance(record):
        expected = cache_key(substage, settings, sha256, algorithm_version=algorithm_version(record))
    else:
        expected = cache_key(substage, settings, sha256)
    return record.get("key") == expected


def _value_problem(column: str, value: Any, dtype: str) -> str | None:
    """Why ``value`` cannot be a value of a column of type ``dtype``; None when it can."""
    if dtype == "boolean":
        return None if isinstance(value, bool) else f"{column} is not true or false"
    if dtype == "string":
        return None if isinstance(value, str) else f"{column} is not text"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{column} is not a number"
    if not math.isfinite(value):
        return f"{column} is not a finite number"
    if dtype == "Int64" and not isinstance(value, int):
        return f"{column} is not a whole number"
    return None


def value_problems(values: Mapping[str, Any], types: Mapping[str, str]) -> list[str]:
    """The values that do not have the type of their column. Unknown names and nulls are passed over."""
    problems = []
    for column, dtype in types.items():
        if values.get(column) is not None:
            problem = _value_problem(column, values[column], dtype)
            if problem:
                problems.append(problem)
    return problems


def check_record(
    record: Mapping[str, Any],
    substage: str,
    types: Mapping[str, str],
    required: Iterable[str] = (),
) -> None:
    """Raise :class:`RecordError` unless ``record`` is a well-formed result of ``substage``.

    ``types`` gives the pandas dtype of every column of the sub-stage. ``required`` names the
    columns that a record with the status ``ok`` must hold: pass them for a result of the
    present algorithm version, and nothing for an archived one, whose algorithm may have
    known fewer columns.
    """
    problems: list[str] = []
    version = record.get("record_version")
    if has_provenance(record):
        if version != RECORD_VERSION:
            raise RecordError(
                f"the record has the format version {version!r}; this version of mofsift reads "
                f"{RECORD_VERSION} and the early format without a version"
            )
        info = record.get("provenance")
        if not isinstance(info, dict):
            problems.append("the provenance is missing")
        elif not isinstance(info.get("algorithm_version"), int) or isinstance(
            info.get("algorithm_version"), bool
        ):
            problems.append("the provenance names no algorithm version")
        if record.get("substage") != substage:
            problems.append(f"the record belongs to the sub-stage {record.get('substage')!r}")
        if not isinstance(record.get("settings"), dict):
            problems.append("the settings are missing")
        if not isinstance(record.get("structure_sha256"), str):
            problems.append("the checksum of the structure is missing")
        try:
            unchanged = record.get("record_sha256") == record_checksum(record)
        except (TypeError, ValueError):
            unchanged = False
        if not unchanged:
            problems.append("the record was changed after it was written (record_sha256 does not agree)")
    seconds = record.get("seconds")
    if seconds is not None and (
        isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds)
    ):
        problems.append("seconds is not a number")
    if "reason" in record and not isinstance(record["reason"], str):
        problems.append("the reason is not text")
    if record.get("failure_category") is not None and record["failure_category"] not in CATEGORIES:
        problems.append(f"unknown failure category {record['failure_category']!r}")
    if "history" in record and not (
        isinstance(record["history"], list) and all(isinstance(item, dict) for item in record["history"])
    ):
        problems.append("the history is not a list of attempts")
    if "stored_extra" in record and not isinstance(record["stored_extra"], dict):
        problems.append("stored_extra is not a mapping")
    values = record["values"]
    problems += value_problems(values, types)
    if record["status"] == "ok":
        missing = [column for column in required if values.get(column) is None]
        if missing:
            problems.append(f"no value for {', '.join(missing)} although the status is ok")
    if problems:
        raise RecordError("; ".join(problems))


def failure_category(record: Mapping[str, Any]) -> str | None:
    """The category of a failed record; worked out from the reason where an early record has none."""
    if record.get("status") != "failed":
        return None
    category = record.get("failure_category")
    return category if category in CATEGORIES else classify_text(record.get("reason"), UNKNOWN)


def attempt(record: Mapping[str, Any], replaced_because: str | None = None) -> dict[str, Any]:
    """One line of history for ``record``: what it was, without its values."""
    info = record.get("provenance")
    info = info if isinstance(info, Mapping) else {}
    entry: dict[str, Any] = {
        "status": record.get("status"),
        "key": record.get("key"),
        "finished_utc": info.get("finished_utc"),
        "seconds": record.get("seconds"),
        "algorithm_version": info.get("algorithm_version"),
        "backend": info.get("backend"),
    }
    if record.get("status") == "failed":
        entry["failure_category"] = failure_category(record)
        entry["reason"] = record.get("reason") or "failed"
    if "time_limit_seconds" in record:
        entry["time_limit_seconds"] = record["time_limit_seconds"]
    if replaced_because:
        entry["replaced_because"] = replaced_because
    return entry


def history(record: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The earlier attempts kept in ``record``, oldest first; empty for none or a malformed list."""
    items = record.get("history") if record is not None else None
    return [dict(item) for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def failed_attempts(record: Mapping[str, Any], keys: Iterable[str], uncounted: Iterable[str] = ()) -> int:
    """How often the calculation with one of ``keys`` has failed, the record itself included.

    Attempts whose category is in ``uncounted`` are left out (an interruption says nothing
    about the structure).
    """
    keys, uncounted = set(keys), set(uncounted)
    entries = [*history(record), attempt(record)]
    return sum(
        entry.get("status") == "failed"
        and entry.get("key") in keys
        and entry.get("failure_category") not in uncounted
        for entry in entries
    )
