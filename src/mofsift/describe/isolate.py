"""Run one calculation in a separate Python process.

Zeo++ can end the whole process on a structure it cannot handle, and a large xTB
calculation can be killed for lack of memory. Running each structure in its own process
means such a failure costs one row, with a recorded reason and category, not the run.

A worker is a module run as ``python -m <module> <input.json> <output.jsonl>``. It writes one
JSON object per line as results become available and a final ``{"done": true}``. Whatever was
written before a crash is still returned. A worker reports a failure it has understood as
``{"error": "<reason>", "category": "<category>"}`` (see :func:`failure`); the category is
optional and is otherwise worked out from the reason (``failures``).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from mofsift.describe import failures

_CONTROL_KEYS = ("done", "error", "category", "uncaught")
"""Keys of a worker line that steer the exchange and are never results."""


class WorkerError(RuntimeError):
    """The calculation did not finish.

    ``partial`` holds the results it produced before stopping and ``category`` what kind of
    failure it was (one of ``failures.CATEGORIES``). Without a category the wording of the
    reason decides, so a backend written elsewhere need not know the vocabulary.
    """

    def __init__(self, reason: str, partial: dict[str, Any] | None = None, category: str | None = None):
        super().__init__(reason)
        self.reason = reason
        self.partial = partial or {}
        self.category = category if failures.is_category(category) else failures.classify_text(reason)


_PROBLEM_RE = re.compile(r"(?i)\b(error|unable|cannot|could not|failed|exception|abort)")


def _last_line(*texts: str) -> str | None:
    """The line that best explains a crash: the last one that names a problem, else the last one."""
    lines = [" ".join(ln.split()) for text in texts for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return None
    telling = [ln for ln in lines if _PROBLEM_RE.search(ln)]
    return (telling[-1] if telling else lines[-1])[:200]


def _read_results(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """(results, control): the merged result lines, and the last value of each control key."""
    merged: dict[str, Any] = {}
    control: dict[str, Any] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue  # a line cut short by a crash
            if not isinstance(item, dict):
                continue
            control.update({k: item.pop(k) for k in _CONTROL_KEYS if k in item})
            merged.update(item)
    return merged, control


def run_worker(module: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
    """Run ``module`` on ``payload`` in a fresh process and return the merged results.

    Raises :class:`WorkerError`, with a failure category, when the process crashes, reports
    an error or runs longer than ``timeout`` seconds.
    """
    with tempfile.TemporaryDirectory(prefix="mofsift-worker-", ignore_cleanup_errors=True) as tmp:
        source, target = Path(tmp) / "input.json", Path(tmp) / "output.jsonl"
        source.write_text(json.dumps(payload), encoding="utf-8")
        # Unbuffered output: a worker that dies with os._exit or a signal still leaves
        # its last messages in the pipe, so the crash reason can be reported.
        env = {**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONUNBUFFERED": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-m", module, str(source), str(target)],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                cwd=tmp,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as err:
            partial, _ = _read_results(target)
            raise WorkerError(
                f"stopped after {timeout / 60:g} min (time limit)", partial, failures.TIMEOUT
            ) from err
        results, control = _read_results(target)
        reported = control.get("category") if failures.is_category(control.get("category")) else None
        error = control.get("error")
        if error:
            # The worker understood its failure. Its own category counts; without one the
            # wording decides, and a failure it reported is at least a failure of the backend.
            category = reported or failures.classify_text(str(error), failures.BACKEND_FAILURE)
            raise WorkerError(str(error), results, category)
        if proc.returncode != 0 or control.get("done") is not True:
            if proc.returncode < 0:
                try:
                    what = f"killed by signal {signal.Signals(-proc.returncode).name}"
                except ValueError:
                    what = f"killed by signal {-proc.returncode}"
            else:
                what = f"exit code {proc.returncode}"
            # The exception hook of worker_io names an exception that nothing caught, and its
            # category when the type tells one. Otherwise the output of the process explains
            # the crash, and the way the process ended, with that output, gives the category.
            uncaught = control.get("uncaught")
            detail = str(uncaught)[:200] if uncaught else _last_line(proc.stdout, proc.stderr)
            category = reported or failures.classify_exit(proc.returncode, f"{proc.stdout}\n{proc.stderr}")
            raise WorkerError(
                f"the calculation stopped ({what})" + (f": {detail}" if detail else ""), results, category
            )
        return results


def failure(message: str, category: str | None = None, error: BaseException | None = None) -> dict[str, Any]:
    """For worker modules: the line that reports a failure, ``emit(failure(...))``.

    Give the ``category`` when the worker knows it, or the ``error`` that was caught: its type
    and message are then classified (``MemoryError``, an SCF that did not converge, ...), and
    what matches no rule is a failure of the backend.
    """
    if category is None and error is not None:
        category = failures.classify_error(error)
    if category is None:
        category = failures.classify_text(message, failures.BACKEND_FAILURE)
    return {"error": message, "category": category}


def worker_io(argv: list[str]) -> tuple[dict[str, Any], Any]:
    """For worker modules: read the input and return (payload, emit).

    Also arranges that an exception which the worker does not catch is reported, with its
    category when the type tells one (an unreadable structure, an import that fails, no
    memory), before the process ends with the usual traceback.
    """
    payload = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    target = Path(argv[2])

    def emit(item: dict[str, Any]) -> None:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(item) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    previous = sys.excepthook

    def report_uncaught(kind: type[BaseException], error: BaseException, traceback: Any) -> None:
        text = " ".join(str(error).split())
        item = {"uncaught": f"{kind.__name__}: {text}" if text else kind.__name__}
        category = failures.classify_exception(error)
        if category is not None:
            item["category"] = category
        with contextlib.suppress(OSError):  # the traceback below still tells what happened
            emit(item)
        previous(kind, error, traceback)

    sys.excepthook = report_uncaught
    return payload, emit
