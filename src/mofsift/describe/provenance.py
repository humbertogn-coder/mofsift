"""What produced a stored result: backend, versions, environment; and the summary of a table.

Two questions are answered here, without importing any optional tool:

* What is installed on this machine (``installed_backends``)? It is recorded with every
  calculation that this machine makes, and compared with the record when a stored result
  is read again, possibly on another machine.
* What produced the values of a table (``summarise``)? The answer is collected from the
  stored records the table was assembled from, never from the machine that assembles it.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from mofsift import __version__
from mofsift.config import Config

NOT_RECORDED = "not recorded"
"""Written in a summary where a stored record does not say what produced it."""

CURRENT, ARCHIVED, NO_PROVENANCE = "current", "archived", "no_provenance"
ORIGINS = (CURRENT, ARCHIVED, NO_PROVENANCE)
"""Values of the ``describe_<sub-stage>_origin`` columns (see ``reuse``)."""

LIBRARIES: dict[str, tuple[str, ...]] = {
    "relax": ("torch", "ase", "numpy"),
    "geometry": ("ase", "numpy"),
    "xtb": ("ase", "numpy"),
}
"""Distributions, besides the backend, whose version is recorded with a calculation."""
REPORTED_LIBRARIES = ("torch",)
"""Libraries listed among the tools of a table next to the backends."""
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def dist_version(distribution: str) -> str | None:
    """Version of an installed distribution, read from its metadata; None when it is absent."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _has_module(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def installed_backends(cfg: Config) -> dict[str, dict[str, Any] | None]:
    """The backend of each slow sub-stage as it is installed here; None when it is not installed.

    An entry holds ``name`` and ``version`` (None when the backend does not tell its
    version, as the Zeo++ binary), and for the relaxation ``models``: the pretrained models
    of the installed chgnet package with the checksum of their files, or, for another
    backend, the model file the config names (``relax_backends.installed``).
    """
    from mofsift.describe import relax, relax_backends

    found: dict[str, dict[str, Any] | None] = {"relax": None, "geometry": None, "xtb": None}
    if cfg.describe.relax.backend != relax_backends.CHGNET:
        # The package of the mace backend, or of the module of a user calculator. The model the
        # config names is added by the stage, which knows the folder of the config file.
        found["relax"] = relax_backends.installed(relax_backends.spec_of(cfg.describe.relax))
    elif _has_module("chgnet"):
        # The checkpoint files are read only when a relaxation can be asked for or compared.
        wanted = cfg.describe.relax.enabled is not False
        found["relax"] = {
            "name": "chgnet",
            "version": dist_version("chgnet"),
            "models": relax.installed_models() if wanted else None,
        }
    if cfg.describe.geometry.tool == "zeopp":
        executable = str(cfg.tools.zeopp) if cfg.tools.zeopp is not None else "network"
        if shutil.which(executable):
            found["geometry"] = {"name": "zeopp", "version": None}  # the binary has no version flag
    elif _has_module("pyzeo"):
        found["geometry"] = {"name": "pyzeo", "version": dist_version("pyzeo")}
    if _has_module("tblite"):
        found["xtb"] = {"name": "tblite", "version": dist_version("tblite")}
    return found


def environment() -> dict[str, Any]:
    """The machine and the interpreter that make a calculation, as far as it can affect a number."""
    threads = {name: os.environ[name] for name in _THREAD_VARIABLES if os.environ.get(name)}
    try:
        cpus: int | None = len(os.sched_getaffinity(0))
    except AttributeError:  # not on every platform
        cpus = os.cpu_count()
    return {
        "mofsift_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "threads": threads or None,  # None: no thread variable is set, the libraries choose
        "cpus_available": cpus,
    }


def libraries(substage: str) -> dict[str, str | None]:
    return {name: dist_version(name) for name in LIBRARIES.get(substage, ())}


def backend_label(backend: Any) -> str | None:
    """``{"name": "tblite", "version": "0.8.0"}`` -> ``tblite 0.8.0``; None when it is not recorded."""
    if not isinstance(backend, Mapping) or not isinstance(backend.get("name"), str):
        return None
    version = backend.get("version")
    return f"{backend['name']} {version}" if version else backend["name"]


def model_label(model: Any) -> str | None:
    """A model with its version and the start of its checksum, as it is written in a summary."""
    if not isinstance(model, Mapping) or not model.get("name"):
        return None
    text = " ".join(str(model[k]) for k in ("name", "version") if model.get(k))
    checksum = model.get("checksum")
    return f"{text} (sha256 {str(checksum)[:12]})" if checksum else text


def _count(counts: dict[str, int], label: str | None) -> None:
    label = label or NOT_RECORDED
    counts[label] = counts.get(label, 0) + 1


def summarise(used: Iterable[tuple[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """What produced the rows of one sub-stage: counts over the stored records the table used.

    ``used`` yields (origin, record) for every row whose values come from a stored record.
    The result is empty when there is none (a sub-stage that is disabled, or that never ran).
    ``backends``, ``models`` and the like count rows per readable label; ``tools`` holds the
    same per tool name, as ``{"tblite": {"0.8.0": 12}}``, for ``reported_tools``.
    """
    counts: dict[str, dict[str, int]] = {
        key: {} for key in ("origin", "backends", "algorithm_versions", "mofsift_versions", "models")
    }
    tools: dict[str, dict[str, int]] = {}
    times: list[str] = []
    n = 0
    for origin, record in used:
        n += 1
        info = record.get("provenance")
        info = info if isinstance(info, Mapping) else {}
        backend, version = info.get("backend"), info.get("algorithm_version")
        _count(counts["origin"], origin)
        _count(counts["backends"], backend_label(backend))
        _count(counts["algorithm_versions"], str(version) if isinstance(version, int) else None)
        made_with = info.get("mofsift_version")
        _count(counts["mofsift_versions"], made_with if isinstance(made_with, str) else None)
        if info.get("model") is not None:
            _count(counts["models"], model_label(info["model"]))
        if backend_label(backend) is not None:
            _count(tools.setdefault(backend["name"], {}), str(backend.get("version") or NOT_RECORDED))
        recorded = info.get("libraries")
        for name in REPORTED_LIBRARIES:
            if isinstance(recorded, Mapping) and recorded.get(name):
                _count(tools.setdefault(name, {}), str(recorded[name]))
        if isinstance(info.get("finished_utc"), str):
            times.append(info["finished_utc"])
    if not n:
        return {}
    out: dict[str, Any] = {"records": n}
    out.update({key: dict(sorted(found.items())) for key, found in counts.items() if found})
    if tools:
        out["tools"] = {name: dict(sorted(found.items())) for name, found in sorted(tools.items())}
    if times:
        out["computed_utc"] = {"first": min(times), "last": max(times)}
    return out


def _listing(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{label}: {n} row(s)" for label, n in counts.items())


def summary_warnings(substage: str, summary: Mapping[str, Any]) -> list[str]:
    """What a reader of the table must be told: several versions, archived results, no provenance."""
    if not summary:
        return []
    warnings = []
    name = f"describe.{substage}"
    backends = {k: v for k, v in summary["backends"].items() if k != NOT_RECORDED}
    if len(backends) > 1:
        warnings.append(
            f"{name}: the values come from {len(backends)} backends or backend versions "
            f"({_listing(backends)}); the column describe_{substage}_backend says which row"
        )
    models = summary.get("models", {})
    if len(models) > 1:
        warnings.append(f"{name}: the values come from {len(models)} models ({_listing(models)})")
    archived = summary["origin"].get(ARCHIVED, 0)
    if archived:
        versions = {k: v for k, v in summary["algorithm_versions"].items() if k != NOT_RECORDED}
        warnings.append(
            f"{name}: {archived} row(s) hold archived results of an older algorithm version "
            f"(algorithm versions in the table: {_listing(versions)}); the column "
            f"describe_{substage}_origin marks them"
        )
    legacy = summary["origin"].get(NO_PROVENANCE, 0)
    if legacy:
        warnings.append(
            f"{name}: {legacy} row(s) come from stored results without provenance (written by a "
            "version of mofsift that did not record it): which tool version produced them is not "
            f"known; the column describe_{substage}_origin marks them"
        )
    return warnings


def reported_tools(summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Tool name -> version(s) that produced the values, over all sub-stages, for a manifest.

    Several versions of one tool are joined by `` / ``, as a merge of bundles does. A version
    that a record does not tell is listed as ``not recorded``. A sub-stage without stored
    results (disabled, or never run) contributes nothing, and neither does a result whose
    record does not name its backend.
    """
    versions: dict[str, set[str]] = {}
    for summary in summaries.values():
        for name, counts in (summary.get("tools") or {}).items():
            versions.setdefault(name, set()).update(counts)
    return {name: " / ".join(sorted(found)) for name, found in sorted(versions.items())}
