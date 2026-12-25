"""What is done with a stored result: reuse it, reuse it as an archived result, or compute again.

A stored result is looked at in three steps.

1. Is it a record, and does it belong to the calculation that is asked for (same settings,
   same structure file)? A file that cannot be read, or a record with invalid values, is
   *damaged* and is never shown as a result. A record for other settings or another
   structure is not looked at further; the calculation is new.
2. How does it relate to the present method? The answer is one of

   ``compatible``
       made by the present algorithm version, and nothing that can be compared differs;
   ``archived``
       made by an older algorithm version that the sub-stage still reads, by another
       backend or backend version than the one installed here, with a model that the
       installed package no longer has, or by a version of mofsift that recorded no
       provenance. Its values are shown as they were stored, with their original
       provenance, and the table marks the row.
3. What does the policy of the config (``describe.reuse``) say about it? ``keep`` uses the
   archived result; ``recompute`` computes it again when this call can (the tool is
   installed and the sub-stage was asked for) and uses the archived result until then;
   ``reject`` never uses it.

The third case of the brief, *recomputed after a method change*, is the calculation that
follows from ``recompute`` or ``reject``: the new record names in ``computed_because`` what
had changed, and keeps a line about the result it replaced in its ``history``.

The table depends on the work folder, the config and the version of mofsift only. The
column ``describe_<sub-stage>_origin`` therefore tells what the record itself tells
(``current``, ``archived`` for an older algorithm version, ``no_provenance``); how the
recorded backend compares with the one installed on the machine that assembles the table
is reported per call, in the stage metadata and on the command line.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mofsift.config import ReuseConfig
from mofsift.describe import cache
from mofsift.describe.provenance import ARCHIVED, CURRENT, NO_PROVENANCE, backend_label, model_label

ABSENT = "absent"  # nothing stored
DAMAGED = "damaged"  # a file that is not a valid record
OTHER = "other"  # a record of other settings or of another structure file
UNREADABLE_VERSION = "unreadable_version"  # an algorithm version this sub-stage cannot read
USABLE = "usable"

COMPATIBLE = "compatible"
KEEP, RECOMPUTE, REJECT = "keep", "recompute", "reject"
_STRICTNESS = {KEEP: 0, RECOMPUTE: 1, REJECT: 2}


@dataclass(frozen=True)
class Method:
    """The present method of a sub-stage, as its module declares it."""

    name: str
    algorithm_version: int
    compatible: tuple[int, ...] = ()
    """Older algorithm versions whose stored results can still be read."""
    upgrade: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None
    """``upgrade_stored`` of the module: fills what can be derived from an older result."""
    types: Mapping[str, str] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    """Columns that a result with the status ``ok`` must hold."""
    provenance: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    """``record_provenance`` of the module: what it knows about the calculation behind some values."""


def method_of(name: str, module: Any, columns: Mapping[str, str]) -> Method:
    """The method that ``module`` declares for the sub-stage ``name``.

    ``columns`` are the columns one calculation returns, with their types. The module must
    have ``ALGORITHM_VERSION``. It may have ``COMPATIBLE_ALGORITHM_VERSIONS`` (older versions
    it still reads), ``upgrade_stored(values, stored)`` (see :func:`table_values`),
    ``OPTIONAL_COLUMNS`` (name -> dtype: columns that a successful result may leave empty;
    every other column is required) and ``record_provenance(values)`` (a mapping, for example
    the model, that is stored with a calculation of the module's own backend).
    """
    upgrade = getattr(module, "upgrade_stored", None)
    describe = getattr(module, "record_provenance", None)
    optional = set(getattr(module, "OPTIONAL_COLUMNS", ()))
    return Method(
        name=name,
        algorithm_version=int(module.ALGORITHM_VERSION),
        compatible=tuple(int(v) for v in getattr(module, "COMPATIBLE_ALGORITHM_VERSIONS", ())),
        upgrade=upgrade if callable(upgrade) else None,
        types=dict(columns),
        required=tuple(c for c in columns if c not in optional),
        provenance=describe if callable(describe) else None,
    )


@dataclass
class Found:
    """A stored result, and what may be done with it."""

    state: str
    record: dict[str, Any] | None = None
    problem: str | None = None  # why a record is damaged or cannot be read
    kind: str | None = None  # COMPATIBLE or ARCHIVED, for a usable record
    because: list[str] = field(default_factory=list)  # why it is archived
    policy: str = KEEP  # the strictest setting of describe.reuse that applies
    policy_keys: list[str] = field(default_factory=list)  # the settings that gave it
    origin: str | None = None  # value of the origin column
    not_compared: str | None = None  # why the backend could not be compared

    @property
    def changed(self) -> str:
        """The differences in one phrase, for ``computed_because`` and for messages."""
        return "; ".join(self.because)


def _model_installed(recorded: Mapping[str, Any], installed: Any) -> bool | None:
    """Whether the model a record names is among the installed ones; None when it cannot be told."""
    if not isinstance(installed, (list, tuple)):
        return None
    compared = False
    for model in installed:
        shared = [k for k in ("name", "version", "checksum") if recorded.get(k) and model.get(k)]
        if not shared:
            continue
        compared = True
        if all(recorded[k] == model[k] for k in shared):
            return True
    return False if compared else None


def look(
    path: Path,
    *,
    options: dict[str, Any],
    structure_sha256: str,
    method: Method,
    installed: Mapping[str, Any] | None,
    policy: ReuseConfig,
) -> Found:
    """Read the stored result of one structure and classify it (see the module docstring).

    ``installed`` describes the backend on this machine (``provenance.installed_backends``);
    None means that it is not installed.
    """
    try:
        record = cache.read_record(path)
    except cache.RecordError as err:
        return Found(DAMAGED, problem=str(err))
    if record is None:
        return Found(ABSENT)
    if not cache.key_matches(record, method.name, options, structure_sha256):
        return Found(OTHER, record=record)

    version = cache.algorithm_version(record)
    current = version == method.algorithm_version
    if not current and version not in method.compatible:
        return Found(
            UNREADABLE_VERSION,
            record=record,
            problem=f"the stored result was made by algorithm version {version} of describe.{method.name}, "
            f"which version {method.algorithm_version} cannot read",
        )
    try:
        cache.check_record(record, method.name, method.types, method.required if current else ())
    except cache.RecordError as err:
        return Found(DAMAGED, record=record, problem=str(err))

    found = Found(USABLE, record=record, kind=COMPATIBLE, origin=CURRENT)
    applies: list[tuple[str, str]] = []
    if not cache.has_provenance(record):
        found.origin = NO_PROVENANCE
        found.because.append("no provenance was recorded")
        applies.append(("no_provenance", policy.no_provenance))
    if not current:
        found.origin = found.origin if found.origin == NO_PROVENANCE else ARCHIVED
        found.because.append(f"algorithm version {version}, now {method.algorithm_version}")
        applies.append(("algorithm_changed", policy.algorithm_changed))

    info = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
    backend, model = info.get("backend"), info.get("model")
    if installed is None:
        found.not_compared = "the backend is not installed here"
        applies.append(("backend_missing", policy.backend_missing))
    elif isinstance(backend, dict):
        same_name = backend.get("name") == installed.get("name")
        known = backend.get("version") and installed.get("version")
        if not same_name or (known and backend["version"] != installed["version"]):
            found.because.append(f"made by {backend_label(backend)}, installed is {backend_label(installed)}")
            applies.append(("backend_changed", policy.backend_changed))
    replaced = installed is not None and isinstance(model, dict)
    if replaced and _model_installed(model, installed.get("models")) is False:
        found.because.append(f"the model {model_label(model)} is not the installed one")
        applies.append(("model_changed", policy.model_changed))

    if found.because:
        found.kind = ARCHIVED
    for key, setting in applies:
        if _STRICTNESS[setting] > _STRICTNESS[found.policy]:
            found.policy, found.policy_keys = setting, [key]
        elif setting == found.policy and setting != KEEP:
            found.policy_keys.append(key)
    return found


def table_values(found: Found, method: Method, columns: Mapping[str, str]) -> dict[str, Any]:
    """The values of a usable record as the table shows them.

    A result of an older algorithm version goes through ``upgrade_stored`` of the module,
    if there is one: it gets the stored values and the whole record and returns the values
    with whatever can be derived from them. Columns it does not return stay missing.
    Raises :class:`cache.RecordError` when that function fails or returns invalid values.
    """
    record = found.record
    assert record is not None
    values = dict(record["values"])
    older = cache.algorithm_version(record) != method.algorithm_version
    if older and method.upgrade is not None and record["status"] == "ok":
        try:
            values = method.upgrade(dict(values), dict(record))
        except Exception as err:  # the function is given old data; whatever it raises is one bad record
            raise cache.RecordError(
                f"the stored result of algorithm version {cache.algorithm_version(record)} cannot be "
                f"converted ({type(err).__name__}: {err})"
            ) from err
        if not isinstance(values, dict):
            raise cache.RecordError("upgrade_stored did not return the values")
        problems = cache.value_problems(values, method.types)
        if problems:
            raise cache.RecordError("after upgrade_stored: " + "; ".join(problems))
    return {c: values[c] for c in columns if values.get(c) is not None}
