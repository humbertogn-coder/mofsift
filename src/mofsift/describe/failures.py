"""Failure categories of the describe stage, and the rules that assign them.

Every failed calculation keeps its free-text reason and gets one category from a closed
vocabulary, so that failures can be counted, filtered and retried by kind
(``mofsift describe --retry-reason timeout``). The rules, in the order they are applied:

``timeout``
    The time limit of the config (``timeout_minutes``) stopped the calculation, or the
    process was ended by SIGXCPU (a CPU-time limit of the system).
``memory_error``
    The backend reported that memory could not be allocated (``MemoryError``,
    ``std::bad_alloc``, "Cannot allocate memory", "Unable to allocate"), or the process
    was ended by SIGKILL while mofsift itself went on. The second rule is an inference: on
    Linux that is usually the out-of-memory killer, but a ``kill -9`` by a person or a batch
    system looks the same from here.
``missing_dependency``
    The backend could not be imported or started (``ImportError``, a shared library that
    cannot be opened, an executable that cannot be run).
``invalid_structure``
    The structure file is missing, cannot be read or holds no periodic structure.
``electronic_nonconvergence``
    The self-consistent field calculation did not converge within its iteration limit.
``geometry_nonconvergence``
    A geometry optimisation ended without a usable structure: it diverged (positions or
    cell no longer finite) or the backend reported that it did not converge. A relaxation
    that only ran out of steps is not a failure in mofsift: its status is ``ok`` and
    ``relax_converged`` is false.
``backend_failure``
    The backend ran and reported an error, ended with a non-zero exit code or with a fatal
    signal (SIGSEGV, SIGABRT, ...), or returned fewer values than it must, and none of the
    rules above applies.
``interrupted``
    The calculation was stopped from outside before it ended: the process received SIGINT,
    SIGTERM, SIGHUP or SIGQUIT, or mofsift itself was interrupted (Ctrl-C) while it waited.
    Says nothing about the structure, so such a failure is computed again by the next call
    that may compute, without being asked.
``unknown``
    None of the rules applies: a process that ended with exit code 0 without a result, a
    reason written by another program that matches no pattern, or a stored record that
    cannot be read.

A category that a worker reports itself is used as it is. Everything else is classified
from how the process ended and, last, from the text of the reason; that is also how the
failures stored by earlier versions of mofsift (which recorded the reason only) get one.
"""

from __future__ import annotations

import re
import signal
from collections.abc import Iterable

from mofsift.io.structures import StructureError

TIMEOUT = "timeout"
MEMORY_ERROR = "memory_error"
MISSING_DEPENDENCY = "missing_dependency"
INVALID_STRUCTURE = "invalid_structure"
ELECTRONIC_NONCONVERGENCE = "electronic_nonconvergence"
GEOMETRY_NONCONVERGENCE = "geometry_nonconvergence"
BACKEND_FAILURE = "backend_failure"
INTERRUPTED = "interrupted"
UNKNOWN = "unknown"

CATEGORIES = (
    TIMEOUT,
    MEMORY_ERROR,
    MISSING_DEPENDENCY,
    INVALID_STRUCTURE,
    ELECTRONIC_NONCONVERGENCE,
    GEOMETRY_NONCONVERGENCE,
    BACKEND_FAILURE,
    INTERRUPTED,
    UNKNOWN,
)
"""The closed vocabulary, in the order of the documentation."""


def _signals(*names: str) -> frozenset[int]:
    """Signal numbers by name; a name the platform does not have (Windows) is left out."""
    return frozenset(int(getattr(signal, name)) for name in names if hasattr(signal, name))


_SIGNAL_CATEGORIES: tuple[tuple[frozenset[int], str], ...] = (
    (_signals("SIGKILL"), MEMORY_ERROR),
    (_signals("SIGXCPU"), TIMEOUT),
    (_signals("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT", "SIGUSR1", "SIGUSR2"), INTERRUPTED),
)

# The first pattern that matches decides. The order goes from the specific to the general:
# "the calculation stopped (exit code 1): MemoryError" is a memory error, not only a crash.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (TIMEOUT, re.compile(r"\(time limit\)|\btimed out\b|\bSIGXCPU\b")),
    (
        MEMORY_ERROR,
        re.compile(
            r"MemoryError|bad_alloc|[Oo]ut of memory|[Cc]annot allocate memory|Unable to allocate "
            r"\d|\bSIGKILL\b|\boom[-_ ]kill"
        ),
    ),
    (
        MISSING_DEPENDENCY,
        re.compile(
            r"cannot be imported|ModuleNotFoundError|ImportError|No module named|"
            r"cannot open shared object file|DLL load failed|\bcannot run \S"
        ),
    ),
    (
        INVALID_STRUCTURE,
        re.compile(
            r"StructureError|structure file not found|cannot read the structure|"
            r"the file contains no atoms|the file has no unit cell"
        ),
    ),
    (
        ELECTRONIC_NONCONVERGENCE,
        re.compile(
            r"(?i)\bscf\b[^.;]*\b(not|no|never|fail\w*)\b[^.;]*\bconverg|self-consistent[^.;]*converg"
        ),
    ),
    (
        GEOMETRY_NONCONVERGENCE,
        re.compile(
            r"(?i)no longer finite|\b(relaxation|optimi[sz]ation|optimi[sz]er)\b[^.;]*"
            r"\b(not|never|fail\w*)\b[^.;]*\bconverg"
        ),
    ),
    (INTERRUPTED, re.compile(r"\bSIG(INT|TERM|HUP|QUIT|USR1|USR2)\b|KeyboardInterrupt|\binterrupted\b")),
    (
        BACKEND_FAILURE,
        re.compile(
            r"the calculation stopped \((exit code [1-9-]|killed by signal)|did not finish|"
            r"\bfailed: |^no result for |no structure file was written"
        ),
    ),
)


def is_category(value: object) -> bool:
    return isinstance(value, str) and value in CATEGORIES


def classify_exception(error: BaseException) -> str | None:
    """The category that the type of a Python exception implies; None when the type says nothing."""
    if isinstance(error, MemoryError):
        return MEMORY_ERROR
    if isinstance(error, ImportError):
        return MISSING_DEPENDENCY
    if isinstance(error, StructureError):
        return INVALID_STRUCTURE
    if isinstance(error, KeyboardInterrupt):
        return INTERRUPTED
    if isinstance(error, TimeoutError):
        return TIMEOUT
    return None


def classify_signal(number: int) -> str:
    """The category of a process ended by signal ``number`` (see the module docstring for SIGKILL)."""
    for numbers, category in _SIGNAL_CATEGORIES:
        if number in numbers:
            return category
    return BACKEND_FAILURE


def classify_text(reason: str | None, default: str = UNKNOWN) -> str:
    """The category that the wording of a reason implies; ``default`` when no pattern matches."""
    for category, pattern in _TEXT_RULES:
        if reason and pattern.search(reason):
            return category
    return default


def classify_error(error: BaseException, default: str = BACKEND_FAILURE) -> str:
    """For the error-reporting path of a worker: by the type of ``error``, then by its message."""
    return classify_exception(error) or classify_text(f"{type(error).__name__}: {error}", default)


def classify_exit(returncode: int, output: str = "") -> str:
    """The category of a process that ended without reporting a result.

    ``output`` is what the process printed. A message about memory there outranks the way
    the process ended, because a failed allocation in compiled code usually ends in SIGABRT.
    """
    told = classify_text(output, default="")
    if told in (MEMORY_ERROR, MISSING_DEPENDENCY, INVALID_STRUCTURE):
        return told
    if returncode < 0:
        return classify_signal(-returncode)
    if returncode > 128 and classify_signal(returncode - 128) != BACKEND_FAILURE:
        return classify_signal(returncode - 128)  # a shell reports "killed by signal n" as 128 + n
    if returncode == 0:
        return UNKNOWN  # it ended as if all was well, and said nothing
    return told or BACKEND_FAILURE


def parse_categories(values: Iterable[str] | str | None) -> tuple[str, ...]:
    """``["timeout,memory_error", "unknown"]`` -> the three names, in the order given, once each.

    Raises ``ValueError`` for a name that is not a category.
    """
    if values is None:
        return ()
    if isinstance(values, str):
        values = [values]
    names = tuple(
        dict.fromkeys(part.strip() for value in values for part in value.split(",") if part.strip())
    )
    unknown = [name for name in names if name not in CATEGORIES]
    if unknown:
        raise ValueError(
            f"unknown failure categor{'y' if len(unknown) == 1 else 'ies'}: {', '.join(unknown)}; "
            f"choose from {', '.join(CATEGORIES)}"
        )
    return names
