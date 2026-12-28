"""Relaxation backends: how a named backend gives an ASE calculator, and what it records about itself.

The relaxation of mofsift is one procedure (``relax_worker``): read the structure, attach an
ASE calculator, optimise with FIRE, write the relaxed structure, report the same numbers.
A *backend* is only the source of the calculator:

``chgnet``
    A pretrained CHGNet model of the installed chgnet package, on the CPU. The default, and
    what mofsift did before backends existed. The models ship inside the package.
``mace``
    A MACE model through the ASE calculator of mace-torch. The model is a file the user
    names (``model_path``). A foundation model can be named instead (``model_name``), and is
    then fetched by mace-torch into its cache, only when the config says
    ``allow_model_download: true``.
``calculator``
    A calculator made by a function the user names as ``module:function``. The function is
    imported and called with the keyword arguments of the config, inside the worker process
    only. It is code the user chooses to run: mofsift does not inspect it.

Rule for model weights: nothing is downloaded unless the config allows it. A backend whose
model is not on the machine fails with a message that says how to provide it
(:class:`BackendError`, category ``missing_dependency``).

What a backend records (:class:`Loaded.provenance`, stored in the record of the calculation):
``relax_backend`` (one of :data:`BACKENDS`), ``backend`` (the package that computed, with its
version), ``model`` (name, version or file name, SHA-256 of the model file when there is
one), ``device`` and ``precision`` where they are settings, and for a user calculator its
import path, its arguments, the class of the object it returned and the checksum of the file
that defines it.

This module is imported by the main process for the parts that need no optional package
(:func:`spec_of`, :func:`configured_models`, :func:`package_of`); :func:`load` runs in the
worker and is the only place where chgnet, mace or a user module is imported.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ase.data import chemical_symbols

from mofsift.describe import failures
from mofsift.io.tables import sha256_file

CHGNET, MACE, CALCULATOR = "chgnet", "mace", "calculator"
BACKENDS = (CHGNET, MACE, CALCULATOR)
"""The names ``describe.relax.backend`` accepts."""

CHGNET_MAX_Z = 94
"""The atom reference energies of CHGNet end at plutonium (``chgnet.model.composition_model``)."""
MACE_DISTRIBUTION = "mace-torch"
MACE_MODEL_NAME = "MACE"
FACTORY_RE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")
"""``package.module:function``, the form of ``describe.relax.calculator``."""


class BackendError(RuntimeError):
    """A backend cannot give a calculator. ``category`` is one of ``failures.CATEGORIES``."""

    def __init__(self, reason: str, category: str = failures.BACKEND_FAILURE):
        super().__init__(reason)
        self.reason, self.category = reason, category


@dataclass
class Loaded:
    """A calculator, and what is recorded about where it came from."""

    calculator: Any
    relax_model: str
    """Value of the column ``relax_model``: the potential, with its version or file name."""
    provenance: dict[str, Any] = field(default_factory=dict)
    elements: frozenset[str] | None = None
    """Symbols of the elements the model has parameters for; None when the backend does not tell."""

    def missing_elements(self, symbols: Iterable[str]) -> list[str]:
        """The elements of a structure that the model does not know; empty when it does not tell."""
        return [] if self.elements is None else sorted(set(symbols) - self.elements)


def symbols_of(numbers: Iterable[Any]) -> frozenset[str] | None:
    """Element symbols of atomic numbers; None when they are not atomic numbers."""
    try:
        return frozenset(chemical_symbols[int(n)] for n in numbers) or None
    except (TypeError, ValueError, IndexError):
        return None


def capabilities(calculator: Any) -> dict[str, bool | None]:
    """Which quantities a calculator says it gives; None where it says nothing about itself."""
    named = getattr(calculator, "implemented_properties", None)
    if not isinstance(named, (list, tuple, set, frozenset)) or not named:
        return {"energy": None, "forces": None, "stress": None}
    return {name: name in named for name in ("energy", "forces", "stress")}


def _elements_of(calculator: Any) -> frozenset[str] | None:
    """The elements of a MACE calculator, or those a calculator of the user declares itself.

    A calculator can carry the attribute ``supported_elements`` (symbols); no other is read.
    """
    declared = getattr(calculator, "supported_elements", None)
    if isinstance(declared, (list, tuple, set, frozenset)):
        return frozenset(str(symbol) for symbol in declared) or None
    numbers = getattr(getattr(calculator, "z_table", None), "zs", None)
    return None if numbers is None else symbols_of(numbers)


# ------------------------------------------------- what the main process may know
def package_of(module: str) -> tuple[str, str | None]:
    """(distribution or top-level module, version) of the package that provides ``module``.

    Read from the metadata of the installed distributions; nothing is imported. A module that
    belongs to no distribution (a file on ``PYTHONPATH``) is named by its top-level module and
    has no version.
    """
    top = module.split(".", 1)[0]
    try:
        distributions = importlib.metadata.packages_distributions().get(top) or []
    except Exception:  # damaged metadata of some unrelated distribution
        distributions = []
    for name in sorted(distributions):
        try:
            return name, importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return top, None


def module_found(module: str) -> bool:
    """True when the top-level package of ``module`` can be found; nothing is imported."""
    try:
        return importlib.util.find_spec(module.split(".", 1)[0]) is not None
    except (ImportError, ValueError):
        return False


def model_file_identity(path: str | Path, name: str = MACE_MODEL_NAME) -> dict[str, Any] | None:
    """Identity of a model file: name, file name and SHA-256; None when the file cannot be read."""
    path = Path(path)
    try:
        checksum = sha256_file(path)
    except OSError:
        return None
    return {"name": name, "file": path.name, "checksum": checksum, "checksum_of": "model file"}


def resolve(path: str | Path, config_dir: str | Path | None) -> Path:
    """A path written in the config, resolved against the folder of the config file."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else Path(config_dir or ".").resolve() / path


def spec_of(relax_cfg: Any, config_dir: str | Path | None = None) -> dict[str, Any]:
    """What the worker needs to build the calculator of ``relax_cfg`` (a ``RelaxConfig``).

    Not part of the key of a stored result: the key holds the settings (``relax.settings_of``),
    and the model is compared through the provenance (``describe.reuse.model_changed``).
    """
    spec: dict[str, Any] = {"backend": relax_cfg.backend}
    if relax_cfg.backend == CHGNET:
        spec["model_version"] = relax_cfg.model_version
    elif relax_cfg.backend == MACE:
        spec.update(
            model_path=str(resolve(relax_cfg.model_path, config_dir)) if relax_cfg.model_path else None,
            model_name=relax_cfg.model_name,
            allow_model_download=bool(relax_cfg.allow_model_download),
            device=relax_cfg.device,
            precision=relax_cfg.precision,
        )
    else:
        spec.update(
            calculator=relax_cfg.calculator,
            calculator_kwargs=dict(relax_cfg.calculator_kwargs),
            model_path=str(resolve(relax_cfg.model_path, config_dir)) if relax_cfg.model_path else None,
        )
    return spec


def configured_models(spec: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The model the config names for a backend other than chgnet, as it is on this machine.

    Compared with the model a stored relaxation names (``reuse.look``). None when nothing can
    be compared: no model file is configured, or the file is not on this machine.
    """
    if spec.get("backend") == MACE and spec.get("model_name") and not spec.get("model_path"):
        return [{"name": MACE_MODEL_NAME, "version": spec["model_name"]}]
    if spec.get("model_path"):
        name = MACE_MODEL_NAME if spec.get("backend") == MACE else CALCULATOR
        found = model_file_identity(spec["model_path"], name)
        return [found] if found is not None else None
    return None


def installed(spec: dict[str, Any]) -> dict[str, Any] | None:
    """The backend of ``spec`` as it is installed here, for mace and calculator; None when it is not.

    The same shape as ``provenance.installed_backends`` gives for chgnet: ``name`` and
    ``version`` of the package, and ``models``.
    """
    if spec.get("backend") == MACE:
        if not module_found("mace"):
            return None
        name, version = MACE_DISTRIBUTION, _version(MACE_DISTRIBUTION)
    elif spec.get("backend") == CALCULATOR:
        module = str(spec.get("calculator") or "").split(":", 1)[0]
        if not module or not module_found(module):
            return None
        name, version = package_of(module)
    else:
        return None
    return {"name": name, "version": version, "models": configured_models(spec)}


def requirement(relax_cfg: Any, available: Mapping[str, bool]) -> tuple[str, bool, str]:
    """(tool, whether it is there, how to get it) for the backend of ``relax_cfg``.

    ``available`` says which tools are installed, by the names of ``mofsift doctor``. mace is
    not among the tools ``mofsift doctor`` lists, so it is looked up here unless ``available``
    names it; the module of a user calculator is always looked up here. Nothing is imported.
    """
    if relax_cfg.backend == MACE:
        found = available["mace"] if "mace" in available else module_found("mace")
        return "mace", bool(found), "pip install mace-torch, with a PyTorch it supports; docs/relax.md"
    if relax_cfg.backend == CALCULATOR:
        module = str(relax_cfg.calculator).split(":", 1)[0]
        hint = "it must be installed, or on PYTHONPATH, for the Python that runs mofsift"
        return f"the module {module} (describe.relax.calculator)", module_found(module), hint
    return "chgnet", bool(available.get("chgnet", False)), "pip install 'mofsift[relax]'"


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


# ----------------------------------------------------------- inside the worker
def load(spec: dict[str, Any]) -> Loaded:
    """The calculator of ``spec``. Imports the backend; call it in the worker process only.

    Raises :class:`BackendError` with a reason for the table and a failure category.
    """
    backend = spec.get("backend", CHGNET)
    if backend == CHGNET:
        return load_chgnet(spec.get("model_version"))
    if backend == MACE:
        return load_mace(
            model_path=spec.get("model_path"),
            model_name=spec.get("model_name"),
            allow_model_download=bool(spec.get("allow_model_download", False)),
            device=spec.get("device") or "cpu",
            precision=spec.get("precision") or "float64",
        )
    if backend == CALCULATOR:
        return load_calculator(
            str(spec.get("calculator") or ""),
            dict(spec.get("calculator_kwargs") or {}),
            model_path=spec.get("model_path"),
        )
    raise BackendError(f"unknown relaxation backend {backend!r}; choose from {', '.join(BACKENDS)}")


def load_chgnet(model_version: str | None = None) -> Loaded:
    """A pretrained CHGNet model of the installed package, on the CPU.

    Without ``model_version`` the package chooses its default model, as mofsift always did.
    The provenance of this backend is written by ``relax.record_provenance`` from the value of
    ``relax_model``, as before the backends existed; nothing is added here.
    """
    try:
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
    except ImportError as err:
        raise BackendError(f"chgnet cannot be imported: {err}", failures.MISSING_DEPENDENCY) from err
    if model_version is None:
        model = CHGNet.load(verbose=False, use_device="cpu")
    else:
        model = CHGNet.load(model_name=str(model_version), verbose=False, use_device="cpu")
    calculator = CHGNetCalculator(model=model, use_device="cpu")
    elements = symbols_of(range(1, CHGNET_MAX_Z + 1))
    return Loaded(calculator, f"CHGNet {model.version}", elements=elements)


def mace_model_file(model_path: str | None, model_name: str | None, allow_model_download: bool) -> Path:
    """The file of the MACE model to load. Downloads only when ``allow_model_download`` is true.

    ``model_path`` wins. A named foundation model without permission to download is refused
    here, whether or not a copy lies in the cache of mace-torch: which file a name stands for
    is decided by mace-torch, and a file the user names is unambiguous.
    """
    if model_path:
        file = Path(model_path)
        if not file.is_file():
            raise BackendError(
                f"the MACE model file {file} does not exist (describe.relax.model_path); copy the model "
                "to this machine or correct the path",
                failures.MISSING_DEPENDENCY,
            )
        return file
    if not model_name:
        raise BackendError(
            "the mace backend needs a model: set describe.relax.model_path to the file of a MACE model",
            failures.MISSING_DEPENDENCY,
        )
    if not allow_model_download:
        raise BackendError(
            f"the MACE model {model_name!r} is named, not given as a file, and mofsift does not download "
            "model weights unless the config allows it: download the model yourself and set "
            "describe.relax.model_path to the file, or set describe.relax.allow_model_download: true",
            failures.MISSING_DEPENDENCY,
        )
    try:
        from mace.calculators import foundations_models
    except Exception as err:  # see load_mace
        raise BackendError(_cannot_import_mace(err), failures.MISSING_DEPENDENCY) from err
    known = getattr(foundations_models, "mace_mp_urls", {})
    if model_name not in known:
        raise BackendError(
            f"mace-torch {_version(MACE_DISTRIBUTION)} knows no MACE-MP foundation model named "
            f"{model_name!r} (it knows: {', '.join(sorted(known)) or 'none'})"
        )
    try:
        return Path(foundations_models.download_mace_mp_checkpoint(model_name))
    except Exception as err:  # network errors come in many types
        text = " ".join(str(err).split())[:200] or type(err).__name__
        raise BackendError(
            f"the MACE model {model_name!r} could not be downloaded ({text}); download it yourself and "
            "set describe.relax.model_path to the file",
            failures.MISSING_DEPENDENCY,
        ) from err


def _cannot_import_mace(err: BaseException) -> str:
    text = " ".join(str(err).split())[:200]
    named = text if isinstance(err, ImportError) else f"{type(err).__name__}: {text}"
    return f"mace cannot be imported: {named} (mace-torch must be installed with a PyTorch it supports)"


def load_mace(
    model_path: str | None = None,
    model_name: str | None = None,
    allow_model_download: bool = False,
    device: str = "cpu",
    precision: str = "float64",
) -> Loaded:
    """A MACE model through ``mace.calculators.MACECalculator`` (see :func:`mace_model_file`)."""
    file = mace_model_file(model_path, model_name, allow_model_download)
    try:
        from mace.calculators import MACECalculator
    except Exception as err:
        # Not only ImportError: mace-torch 0.3.17 with PyTorch 2.16.0 stops on import with an
        # AttributeError (torch.jit.script). Either way the backend is not usable as installed.
        raise BackendError(_cannot_import_mace(err), failures.MISSING_DEPENDENCY) from err
    identity = model_file_identity(file) or {"name": MACE_MODEL_NAME, "file": file.name}
    if model_name and not model_path:
        identity["version"] = model_name
    try:
        calculator = MACECalculator(model_paths=str(file), device=device, default_dtype=precision)
    except Exception as err:  # a file that is not a MACE model, a device that is not there, ...
        text = " ".join(str(err).split())[:200] or type(err).__name__
        raise BackendError(f"the MACE model {file.name} could not be loaded: {text}") from err
    label = model_name if model_name and not model_path else file.name
    return Loaded(
        calculator,
        f"{MACE_MODEL_NAME} {label}",
        {
            "relax_backend": MACE,
            "backend": {"name": MACE_DISTRIBUTION, "version": _version(MACE_DISTRIBUTION)},
            "model": identity,
            "device": device,
            "precision": precision,
        },
        elements=_elements_of(calculator),
    )


def is_calculator(candidate: Any) -> bool:
    """True for an object ASE can use as a calculator: it answers for the energy and the forces."""
    return all(callable(getattr(candidate, name, None)) for name in ("get_potential_energy", "get_forces"))


def load_calculator(factory: str, kwargs: dict[str, Any], model_path: str | None = None) -> Loaded:
    """The calculator a user function returns: ``factory`` is ``module:function``.

    The function is called with ``kwargs``; with ``model_path`` it also gets the keyword
    ``model_path`` (the absolute path), and the checksum of that file is recorded as the model.
    """
    if not FACTORY_RE.match(factory):
        raise BackendError(
            f"describe.relax.calculator must look like package.module:function, got {factory!r}"
        )
    module_name, function_name = factory.split(":")
    if model_path and not Path(model_path).is_file():
        raise BackendError(
            f"the model file {model_path} does not exist (describe.relax.model_path)",
            failures.MISSING_DEPENDENCY,
        )
    try:
        module = importlib.import_module(module_name)
    except ImportError as err:
        raise BackendError(
            f"the calculator module {module_name} cannot be imported: {err} (it must be installed, or "
            "on PYTHONPATH, for the Python that runs mofsift)",
            failures.MISSING_DEPENDENCY,
        ) from err
    except Exception as err:  # the module ran and raised
        text = " ".join(str(err).split())[:200]
        raise BackendError(
            f"the calculator module {module_name} failed while it was imported: {type(err).__name__}: {text}"
        ) from err
    function = getattr(module, function_name, None)
    if not callable(function):
        raise BackendError(f"the module {module_name} has no function {function_name}")
    arguments = {**kwargs, **({"model_path": str(model_path)} if model_path else {})}
    try:
        calculator = function(**arguments)
    except Exception as err:  # code of the user
        text = " ".join(str(err).split())[:200]
        raise BackendError(f"the calculator factory {factory} raised {type(err).__name__}: {text}") from err
    if not is_calculator(calculator):
        raise BackendError(
            f"the calculator factory {factory} returned {type(calculator).__name__}, which is not an ASE "
            "calculator (it has no get_potential_energy and get_forces)"
        )
    kind = type(calculator)
    class_path = f"{kind.__module__}.{kind.__qualname__}"
    package, version = package_of(module_name)
    source = getattr(module, "__file__", None)
    described: dict[str, Any] = {
        "factory": factory,
        "kwargs": json.loads(json.dumps(kwargs)),
        "class": class_path,
        "class_package": dict(zip(("name", "version"), package_of(kind.__module__), strict=True)),
        "module_sha256": sha256_file(Path(source)) if source and Path(source).is_file() else None,
    }
    return Loaded(
        calculator,
        class_path,
        {
            "relax_backend": CALCULATOR,
            "backend": {"name": package, "version": version},
            "model": model_file_identity(model_path, CALCULATOR) if model_path else None,
            # the function chooses device and precision itself; null keeps the record from naming any
            "device": None,
            "precision": None,
            "calculator": described,
        },
        elements=_elements_of(calculator),
    )
