"""Failure categories: the rules, and every way a calculation can end, with stand-in workers."""

from __future__ import annotations

import os
import signal
import sys
import textwrap

import pytest

from conftest import methane, stopped_by_the_limit, write_cif
from mofsift.describe import FAILURE_CATEGORIES, failures, geometry, parse_categories
from mofsift.describe.isolate import WorkerError, failure, run_worker
from mofsift.io.structures import StructureError

posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")


def test_the_vocabulary_is_closed():
    assert FAILURE_CATEGORIES == (
        "timeout",
        "memory_error",
        "missing_dependency",
        "invalid_structure",
        "electronic_nonconvergence",
        "geometry_nonconvergence",
        "backend_failure",
        "interrupted",
        "unknown",
    )
    assert all(failures.is_category(c) for c in FAILURE_CATEGORIES)
    assert not failures.is_category("slow") and not failures.is_category(None)


# ------------------------------------------------------------------ the rules
@pytest.mark.parametrize(
    ("reason", "category"),
    [
        # the reasons that mofsift writes itself, also in records of earlier versions
        ("stopped after 1 min (time limit)", "timeout"),
        ("stopped after 30 min (time limit); no result with DEF, off either", "timeout"),
        ("the calculation stopped (killed by signal SIGKILL)", "memory_error"),
        ("the calculation stopped (exit code 1): MemoryError", "memory_error"),
        ("xTB failed: Unable to allocate 3.2 GiB for an array with shape (20000, 20000)", "memory_error"),
        (
            "the calculation stopped (killed by signal SIGABRT): terminate called: std::bad_alloc",
            "memory_error",
        ),
        ("tblite cannot be imported: libgomp.so.1: cannot open shared object file", "missing_dependency"),
        ("pyzeo cannot be imported: No module named 'pyzeo'", "missing_dependency"),
        ("cannot run /opt/zeo/network: No such file or directory", "missing_dependency"),
        ("structure file not found", "invalid_structure"),
        ("cannot read the structure: the file contains no atoms", "invalid_structure"),
        (
            "the calculation stopped (exit code 1): mofsift.io.structures.StructureError: x",
            "invalid_structure",
        ),
        ("xTB failed: SCF not converged in 500 cycles", "electronic_nonconvergence"),
        ("the relaxation failed: the structure is no longer finite", "geometry_nonconvergence"),
        ("the relaxation failed: the optimizer did not converge", "geometry_nonconvergence"),
        ("the calculation stopped (killed by signal SIGTERM)", "interrupted"),
        ("interrupted while the calculation was running", "interrupted"),
        ("the calculation stopped (exit code 1): Unable to add edge", "backend_failure"),
        ("the calculation stopped (killed by signal SIGSEGV)", "backend_failure"),
        ("Zeo++ did not finish (no result for sa, vol): Error: bad cell", "backend_failure"),
        ("xTB failed: No support for elements with Z >86.", "backend_failure"),
        ("the relaxation failed: no parameters for this element", "backend_failure"),
        ("no result for xtb_homo, xtb_lumo", "backend_failure"),
        ("no structure file was written", "backend_failure"),
        # nothing that a rule knows
        ("the calculation stopped (exit code 0)", "unknown"),
        ("stopped with OCC", "unknown"),
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_a_reason_is_classified_by_its_wording(reason, category):
    assert failures.classify_text(reason) == category


def test_an_exception_is_classified_by_its_type_then_by_its_message():
    assert failures.classify_exception(MemoryError()) == "memory_error"
    assert (
        failures.classify_exception(ModuleNotFoundError("No module named 'tblite'")) == "missing_dependency"
    )
    assert failures.classify_exception(StructureError("the file has no unit cell")) == "invalid_structure"
    assert failures.classify_exception(KeyboardInterrupt()) == "interrupted"
    assert failures.classify_exception(TimeoutError()) == "timeout"
    assert failures.classify_exception(RuntimeError("SCF not converged in 5 cycles")) is None
    # the path of a worker that caught the error of its backend
    assert (
        failures.classify_error(RuntimeError("SCF not converged in 5 cycles")) == "electronic_nonconvergence"
    )
    assert failures.classify_error(MemoryError("x")) == "memory_error"
    assert failures.classify_error(RuntimeError("no parameters")) == "backend_failure"
    assert failure("xTB failed: SCF not converged in 5 cycles") == {
        "error": "xTB failed: SCF not converged in 5 cycles",
        "category": "electronic_nonconvergence",
    }
    assert failure("it broke")["category"] == "backend_failure"
    assert failure("it broke", error=MemoryError())["category"] == "memory_error"
    assert failure("it broke", "timeout", error=MemoryError())["category"] == "timeout"


@posix
def test_the_end_of_a_process_is_classified():
    assert failures.classify_signal(signal.SIGKILL) == "memory_error"  # an inference: see the module
    assert failures.classify_signal(signal.SIGXCPU) == "timeout"
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        assert failures.classify_signal(number) == "interrupted"
    for number in (signal.SIGSEGV, signal.SIGABRT, signal.SIGFPE, signal.SIGBUS):
        assert failures.classify_signal(number) == "backend_failure"
    assert failures.classify_exit(-signal.SIGKILL) == "memory_error"
    assert failures.classify_exit(128 + signal.SIGKILL) == "memory_error"  # as a shell reports it
    assert failures.classify_exit(128 + signal.SIGTERM) == "interrupted"
    assert failures.classify_exit(-signal.SIGSEGV) == "backend_failure"
    # what the process printed about memory outranks the signal it then died of
    assert failures.classify_exit(-signal.SIGABRT, "terminate called\n  what():  std::bad_alloc") == (
        "memory_error"
    )


def test_an_exit_code_is_classified():
    assert failures.classify_exit(3, "Unable to add edge") == "backend_failure"
    assert failures.classify_exit(1, "ImportError: libtblite.so: cannot open shared object file") == (
        "missing_dependency"
    )
    assert failures.classify_exit(1, "SCF not converged in 20 cycles") == "electronic_nonconvergence"
    assert failures.classify_exit(0) == "unknown"


def test_categories_given_on_the_command_line():
    assert parse_categories(None) == () and parse_categories([]) == ()
    assert parse_categories("timeout") == ("timeout",)
    assert parse_categories(["timeout, memory_error", "unknown", "timeout"]) == (
        "timeout",
        "memory_error",
        "unknown",
    )
    with pytest.raises(
        ValueError, match=r"unknown failure category: slow; choose from timeout, memory_error"
    ):
        parse_categories(["timeout,slow"])
    with pytest.raises(ValueError, match="unknown failure categories: a, b"):
        parse_categories(["a", "b"])


def test_a_worker_error_has_a_category():
    assert WorkerError("stopped after 2 min (time limit)").category == "timeout"
    assert WorkerError("anything").category == "unknown"
    assert WorkerError("anything", category="backend_failure").category == "backend_failure"
    assert WorkerError("SCF not converged", category="not a category").category == "electronic_nonconvergence"


# ----------------------------------------------- every way a worker can end
@pytest.fixture
def worker(tmp_path, monkeypatch):
    """Write a worker module and make it importable by the child process."""

    def make(body: str) -> str:
        (tmp_path / "fake_worker.py").write_text(
            "import sys, os, time, signal\nfrom mofsift.describe.isolate import failure, worker_io\n"
            "payload, emit = worker_io(sys.argv)\n" + textwrap.dedent(body),
            encoding="utf-8",
        )
        return "fake_worker"

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]))
    return make


def _failure_of(module: str, **kwargs) -> WorkerError:
    with pytest.raises(WorkerError) as err:
        run_worker(module, {}, **kwargs)
    return err.value


def test_timeout(worker):
    err, limit = stopped_by_the_limit(worker('emit({"a": 1})\ntime.sleep(600)\n'))
    assert err.category == "timeout" and err.reason == f"stopped after {limit / 60:g} min (time limit)"
    assert err.partial == {"a": 1}


def test_memory_error_reported_by_python(worker):
    err = _failure_of(worker('emit({"a": 1})\nraise MemoryError\n'))
    assert err.category == "memory_error" and err.partial == {"a": 1}
    assert err.reason == "the calculation stopped (exit code 1): MemoryError"
    # caught by the worker and reported by it
    err = _failure_of(
        worker(
            """
            try:
                raise MemoryError("no room for the matrix")
            except Exception as error:
                emit(failure(f"xTB failed: {error}", error=error))
            """
        )
    )
    assert err.category == "memory_error" and err.reason == "xTB failed: no room for the matrix"


def test_memory_error_reported_by_compiled_code(worker):
    module = worker('print("terminate called after throwing an instance of std::bad_alloc")\nos._exit(134)\n')
    assert _failure_of(module).category == "memory_error"


@posix
def test_a_worker_killed_while_mofsift_goes_on_is_put_down_to_memory(worker):
    err = _failure_of(worker("os.kill(os.getpid(), signal.SIGKILL)\n"))
    assert (
        err.category == "memory_error" and err.reason == "the calculation stopped (killed by signal SIGKILL)"
    )


def test_missing_dependency(worker):
    err = _failure_of(worker("import a_module_that_does_not_exist\n"))
    assert err.category == "missing_dependency"
    assert err.reason.startswith("the calculation stopped (exit code 1): ModuleNotFoundError")
    err = _failure_of(
        worker('emit(failure("tblite cannot be imported: no libgomp", "missing_dependency"))\n')
    )
    assert err.category == "missing_dependency" and err.reason == "tblite cannot be imported: no libgomp"
    # a worker of an earlier version, or of someone else, that reports the text only
    err = _failure_of(worker('emit({"error": "pyzeo cannot be imported: No module named pyzeo"})\n'))
    assert err.category == "missing_dependency"


def test_invalid_structure(worker, tmp_path):
    broken = tmp_path / "broken.cif"
    broken.write_text("data_x\n", encoding="utf-8")
    body = f"from mofsift.io.structures import read_structure\nread_structure({str(broken)!r})\n"
    err = _failure_of(worker(body))
    assert err.category == "invalid_structure" and "StructureError" in err.reason
    err = _failure_of(worker(body.replace("broken.cif", "not_there.cif")))
    assert err.category == "invalid_structure" and "file not found: not_there.cif" in err.reason


def test_electronic_nonconvergence(worker):
    # the wording of tblite 0.8.0, as the xTB worker passes it on
    err = _failure_of(worker('emit({"error": "xTB failed: SCF not converged in 500 cycles"})\n'))
    assert err.category == "electronic_nonconvergence"


def test_geometry_nonconvergence(worker):
    reason = "the relaxation failed: the structure is no longer finite"
    err = _failure_of(worker(f'emit(failure("{reason}", "geometry_nonconvergence"))\n'))
    assert err.category == "geometry_nonconvergence" and err.reason == reason


def test_backend_failure(worker):
    err = _failure_of(worker('emit({"a": 1})\nprint("Unable to add edge")\nos._exit(3)\n'))
    assert err.category == "backend_failure" and err.partial == {"a": 1}
    assert _failure_of(worker('emit({"error": "xTB failed: no parameters"})\n')).category == "backend_failure"
    assert _failure_of(worker('raise RuntimeError("it broke")\n')).category == "backend_failure"


@posix
def test_a_crash_of_compiled_code_is_a_backend_failure(worker):
    err = _failure_of(worker("os.kill(os.getpid(), signal.SIGSEGV)\n"))
    assert err.category == "backend_failure" and "killed by signal SIGSEGV" in err.reason


@posix
def test_interrupted(worker):
    err = _failure_of(worker('emit({"a": 1})\nos.kill(os.getpid(), signal.SIGTERM)\n'))
    assert err.category == "interrupted" and err.partial == {"a": 1}
    assert err.reason == "the calculation stopped (killed by signal SIGTERM)"
    # A background job of a shell inherits "ignore SIGINT"; the worker is given the usual handler.
    ctrl_c = (
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "os.kill(os.getpid(), signal.SIGINT)\ntime.sleep(5)\n"
    )
    assert _failure_of(worker(ctrl_c)).category == "interrupted"


def test_unknown(worker):
    err = _failure_of(worker('emit({"a": 1})\n'))  # ended as if all was well, without a result
    assert err.category == "unknown" and err.reason == "the calculation stopped (exit code 0)"


def test_control_keys_never_reach_the_results(worker):
    module = worker('emit({"a": 1, "category": "timeout"})\nemit({"b": 2})\nemit({"done": True})\n')
    assert run_worker(module, {}) == {"a": 1, "b": 2}


# ------------------------------------------------------- the Zeo++ backends
def test_the_fallback_keeps_the_category_of_the_first_attempt():
    def compute(cif, options, timeout):
        if options["high_accuracy"] == "OCC":
            raise WorkerError("stopped after 1 min (time limit)", {"lcd": 1.0}, "timeout")
        raise WorkerError("the calculation stopped (exit code 1): Unable to add edge")

    with pytest.raises(WorkerError) as err:
        geometry.with_fallback(compute)(None, geometry.settings(1.86, "OCC", ["DEF"]), None)
    assert err.value.category == "timeout"
    assert err.value.reason == "stopped after 1 min (time limit); no result with DEF either"


@posix
def test_the_zeopp_binary_backend_classifies_its_failures(tmp_path):
    cif = write_cif(tmp_path / "s" / "m.cif", methane())

    def network(body: str) -> str:
        script = tmp_path / "network"
        script.write_text(f"#!{sys.executable}\nimport sys, time\n" + textwrap.dedent(body), encoding="utf-8")
        script.chmod(0o755)
        return str(script)

    options = geometry.settings(1.86, "OCC")
    with pytest.raises(WorkerError) as err:
        geometry.compute_zeopp(cif, options, executable=str(tmp_path / "nowhere"))
    assert err.value.category == "missing_dependency"
    with pytest.raises(WorkerError) as err:
        geometry.compute_zeopp(cif, options, executable=network("time.sleep(30)\n"), timeout=1.0)
    assert err.value.category == "timeout"
    with pytest.raises(WorkerError) as err:
        geometry.compute_zeopp(cif, options, executable=network('print("Error: bad cell")\nsys.exit(1)\n'))
    assert err.value.category == "backend_failure"
    with pytest.raises(WorkerError) as err:
        geometry.compute_zeopp(cif, options, executable=network('print("std::bad_alloc")\nsys.exit(1)\n'))
    assert err.value.category == "memory_error"
