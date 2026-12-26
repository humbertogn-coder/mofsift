"""The relaxation behind one interface: backends, their provenance and the reuse of their results.

No model is needed here. The calculators are those of ASE (EMT, Lennard-Jones), handed to the
worker by the ``calculator`` backend, so every relaxation in this file is a real optimisation
with a known answer. The mace backend is tested against a stand-in package with the call
surface of mace-torch 0.3.17 (``mace.calculators.MACECalculator``,
``mace.calculators.foundations_models``): the real package could not be imported with the
PyTorch of the development machine, so no MACE model was ever loaded by these tests.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from conftest import write_cif
from mofsift import describe, generate, qc
from mofsift.config import ConfigError, RelaxConfig, parse_config
from mofsift.describe import cache, failures, provenance, relax, relax_backends
from mofsift.describe.isolate import WorkerError
from mofsift.io.structures import read_structure
from mofsift.io.tables import sha256_file
from mofsift.plan import plan_stages

EMT_FACTORY = "ase.calculators.emt:EMT"
LJ_FACTORY = "ase.calculators.lj:LennardJones"
TOOLS = {"pyzeo": False, "tblite": False, "chgnet": False}
STORED = Path(__file__).parent / "data" / "stored_f18e8aa"


def copper(a=3.75, rattle=0.05):
    """Four copper atoms in a cubic fcc cell that is too large for EMT, slightly disordered."""
    atoms = bulk("Cu", "fcc", a=a, cubic=True)
    atoms.positions += np.random.default_rng(1).normal(0.0, rattle, atoms.positions.shape)
    return atoms


def emt_lattice_constant():
    """The lattice constant at which fcc copper has its lowest EMT energy, from a scan of the energy."""
    from scipy.optimize import minimize_scalar

    def energy(a):
        atoms = bulk("Cu", "fcc", a=float(a), cubic=True)
        atoms.calc = EMT()
        return atoms.get_potential_energy()

    return float(minimize_scalar(energy, bounds=(3.4, 3.8), method="bounded", options={"xatol": 1e-6}).x)


def _relax_cfg(**keys):
    return RelaxConfig(enabled=True, **keys)


def _compute(tmp_path, atoms, name="in", **keys):
    cfg = _relax_cfg(**keys)
    source = write_cif(tmp_path / f"{name}.cif", atoms)
    target = tmp_path / "out" / f"{name}.cif"
    spec = relax_backends.spec_of(cfg, tmp_path)
    values = relax.compute(source, relax.settings_of(cfg), None, target=target, spec=spec)
    return values, target


# ------------------------------------------------------------- the settings
def test_the_default_backend_has_the_settings_it_always_had():
    default = RelaxConfig()
    assert default.backend == "chgnet" and default.model_version is None
    assert relax.settings_of(default) == relax.settings("chgnet", 0.05, 1500, True)
    # the settings and the key of a relaxation that mofsift stored at f18e8aa, before the backends
    stored = json.loads(next((STORED / "work" / "describe" / "relax").glob("*.json")).read_text("utf-8"))
    cfg = _relax_cfg(max_steps=200, relax_cell=False)
    assert relax.settings_of(cfg) == stored["settings"]
    assert stored["key"] == cache.cache_key(
        "relax", relax.settings_of(cfg), stored["structure_sha256"], relax.ALGORITHM_VERSION
    )
    assert relax.ALGORITHM_VERSION == 1 and stored["provenance"]["algorithm_version"] == 1


def test_every_other_choice_is_named_in_the_settings(tmp_path):
    pinned = relax.settings_of(_relax_cfg(model_version="0.2.0"))
    assert pinned == {**relax.settings("chgnet", 0.05, 1500, True), "model_version": "0.2.0"}
    model = tmp_path / "a.model"
    model.write_bytes(b"weights")
    mace = relax.settings_of(_relax_cfg(backend="mace", model_path=model, precision="float32"))
    assert mace == {
        "backend": "mace",
        "optimizer": "FIRE",
        "fmax": 0.05,
        "max_steps": 1500,
        "relax_cell": True,
        "device": "cpu",
        "precision": "float32",
    }
    # the model file is not a setting: it is identified by its checksum, in the provenance
    other = relax.settings_of(
        _relax_cfg(backend="mace", model_path=tmp_path / "b.model", precision="float32")
    )
    assert other == mace
    named = _relax_cfg(backend="mace", model_name="small", allow_model_download=True)
    assert (
        relax.settings_of(named)["model_name"] == "small" and "model_name" not in mace
    )  # a name is a setting
    own = _relax_cfg(backend="calculator", calculator=LJ_FACTORY, calculator_kwargs={"sigma": 3.4})
    assert relax.settings_of(own) == {
        "backend": "calculator",
        "calculator": LJ_FACTORY,
        "calculator_kwargs": {"sigma": 3.4},
        "optimizer": "FIRE",
        "fmax": 0.05,
        "max_steps": 1500,
        "relax_cell": True,
    }
    json.dumps(relax.settings_of(own))  # a key is made of JSON


def test_keys_that_a_backend_does_not_read_are_rejected(minimal_dict):
    def problem(**keys):
        minimal_dict["describe"] = {"relax": keys}
        with pytest.raises(ConfigError) as err:
            parse_config(minimal_dict)
        return str(err.value)

    assert "backend: chgnet does not read model_path" in problem(model_path="a.model")
    assert "backend: chgnet does not read calculator" in problem(calculator=EMT_FACTORY)
    assert "does not read device" in problem(device="cuda")
    assert "backend: mace does not read model_version" in problem(
        backend="mace", model_path="a.model", model_version="0.3.0"
    )
    assert "backend: mace needs model_path" in problem(backend="mace")
    assert "not both" in problem(
        backend="mace", model_path="a.model", model_name="small", allow_model_download=True
    )
    assert "backend: calculator needs calculator" in problem(backend="calculator")
    assert "does not read model_name" in problem(
        backend="calculator", calculator=EMT_FACTORY, model_name="small"
    )
    assert "describe.relax.calculator" in problem(backend="calculator", calculator="no_colon")
    assert "describe.relax.calculator_kwargs" in problem(
        backend="calculator", calculator=EMT_FACTORY, calculator_kwargs={"x": float("nan")}
    )
    assert "describe.relax.backend" in problem(backend="orb")
    assert "describe.relax.device" in problem(backend="mace", model_path="a.model", device="gpu")
    # what is accepted
    minimal_dict["describe"] = {"relax": {"backend": "mace", "model_path": "a.model", "device": "cuda:1"}}
    assert parse_config(minimal_dict).describe.relax.device == "cuda:1"
    minimal_dict["describe"] = {
        "relax": {"backend": "calculator", "calculator": "pkg.mod:make", "model_path": "m.json"}
    }
    assert parse_config(minimal_dict).describe.relax.calculator == "pkg.mod:make"


def test_no_model_is_downloaded_unless_the_config_allows_it(minimal_dict, tmp_path):
    # the config refuses a named model ...
    minimal_dict["describe"] = {"relax": {"backend": "mace", "model_name": "small"}}
    with pytest.raises(ConfigError, match="does not download model weights unless the config allows it"):
        parse_config(minimal_dict)
    minimal_dict["describe"]["relax"]["allow_model_download"] = True
    assert parse_config(minimal_dict).describe.relax.model_name == "small"
    # ... and so does the backend itself, before it imports anything
    with pytest.raises(relax_backends.BackendError) as err:
        relax_backends.mace_model_file(None, "small", False)
    assert err.value.category == failures.MISSING_DEPENDENCY
    assert (
        "describe.relax.model_path" in err.value.reason and "allow_model_download: true" in err.value.reason
    )
    with pytest.raises(relax_backends.BackendError, match="does not exist") as err:
        relax_backends.mace_model_file(str(tmp_path / "missing.model"), None, False)
    assert err.value.category == failures.MISSING_DEPENDENCY
    with pytest.raises(relax_backends.BackendError, match="needs a model"):
        relax_backends.mace_model_file(None, None, True)
    # through the worker the refusal is a failed row with a category, not a crash
    source = write_cif(tmp_path / "in.cif", copper())
    spec = {"backend": "mace", "model_name": "small", "allow_model_download": False}
    options = relax.settings("chgnet", 0.05, 5, False)
    with pytest.raises(WorkerError, match="does not download model weights") as failed:
        relax.compute(source, options, None, target=tmp_path / "out.cif", spec=spec)
    assert failed.value.category == failures.MISSING_DEPENDENCY and not (tmp_path / "out.cif").exists()


# --------------------------------------------- real optimisations, known answers
def test_a_user_calculator_relaxes_cell_and_atoms_to_the_minimum_of_its_potential(tmp_path):
    start = copper()
    values, target = _compute(
        tmp_path, start, backend="calculator", calculator=EMT_FACTORY, fmax=0.002, max_steps=500
    )
    info = values.pop("provenance")
    assert set(values) == set(relax.COLUMNS)
    assert values["relax_model"] == "ase.calculators.emt.EMT"
    assert values["relax_converged"] is True and 0 < values["relax_n_steps"] < 500
    assert values["relax_fmax_final"] < 0.002 < values["relax_fmax_initial"]
    assert values["relax_energy_change"] < 0
    # the cell ends at the lattice constant where the EMT energy of fcc copper is lowest
    a0 = emt_lattice_constant()
    assert 3.55 < a0 < 3.65
    relaxed = read_structure(target)
    assert relaxed.cell.volume == pytest.approx(a0**3, rel=2e-3)
    assert values["relax_volume"] == pytest.approx(a0**3, rel=2e-3)
    assert values["relax_volume_change"] == pytest.approx(100 * (a0**3 / 3.75**3 - 1), abs=0.2)
    assert values["relax_max_angle_change"] < 0.1
    assert relaxed.get_chemical_symbols() == start.get_chemical_symbols()
    # what the backend says about itself
    assert info["relax_backend"] == "calculator"
    assert info["backend"] == {"name": "ase", "version": provenance.dist_version("ase")}
    assert info["model"] is None and info["device"] is None
    spec = importlib.util.find_spec("ase.calculators.emt")
    assert info["calculator"] == {
        "factory": EMT_FACTORY,
        "kwargs": {},
        "class": "ase.calculators.emt.EMT",
        "class_package": {"name": "ase", "version": provenance.dist_version("ase")},
        "module_sha256": sha256_file(spec.origin),
    }
    # the same input gives the same file
    again, target_again = _compute(
        tmp_path, start, name="again", backend="calculator", calculator=EMT_FACTORY, fmax=0.002, max_steps=500
    )
    assert sha256_file(target_again) == sha256_file(target)
    assert {k: again[k] for k in relax.COLUMNS} == values


def test_the_keyword_arguments_reach_the_calculator(tmp_path):
    """Two argon atoms end at the minimum of the Lennard-Jones potential, 2^(1/6) sigma apart."""
    sigma, epsilon = 3.4, 0.0104
    dimer = Atoms("Ar2", positions=[[8.0, 10.0, 10.0], [12.2, 10.0, 10.0]], cell=[20.0] * 3, pbc=True)
    kwargs = {"sigma": sigma, "epsilon": epsilon, "rc": 9.0}
    values, target = _compute(
        tmp_path,
        dimer,
        backend="calculator",
        calculator=LJ_FACTORY,
        calculator_kwargs=kwargs,
        relax_cell=False,
        fmax=1e-4,
        max_steps=500,
    )
    assert values["relax_converged"] is True and values["relax_model"] == "ase.calculators.lj.LennardJones"
    assert values["provenance"]["calculator"]["kwargs"] == kwargs
    relaxed = read_structure(target)
    assert relaxed.get_distance(0, 1, mic=True) == pytest.approx(2 ** (1 / 6) * sigma, abs=2e-3)
    assert values["relax_volume_change"] == 0 and values["relax_max_angle_change"] == 0
    # with the default sigma of 1 the same atoms do not feel each other: nothing moves
    idle, _ = _compute(
        tmp_path, dimer, name="idle", backend="calculator", calculator=LJ_FACTORY, relax_cell=False
    )
    assert idle["relax_n_steps"] == 0 and idle["relax_fmax_initial"] == 0


def test_a_run_that_is_cut_short_says_so(tmp_path):
    values, _ = _compute(
        tmp_path, copper(), backend="calculator", calculator=EMT_FACTORY, fmax=1e-6, max_steps=2
    )
    assert values["relax_converged"] is False and values["relax_n_steps"] == 2


# ------------------------------------------------- a user factory that fails
FACTORIES = textwrap.dedent(
    """
    import json

    from ase.calculators.calculator import Calculator, all_changes
    from ase.calculators.lj import LennardJones


    def raises(**kwargs):
        raise RuntimeError("no licence\\nfor this potential")


    def not_a_calculator(**kwargs):
        return {"energy": 0.0}


    class ForcesOnly(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": 0.0, "forces": 0.0 * atoms.positions}


    def forces_only(**kwargs):
        return ForcesOnly()


    class NotFinite(ForcesOnly):
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["energy"] = float("nan")


    def not_finite(**kwargs):
        return NotFinite()


    def from_file(model_path, rc=9.0):
        with open(model_path, encoding="utf-8") as fh:
            parameters = json.load(fh)
        return LennardJones(sigma=parameters["sigma"], epsilon=parameters["epsilon"], rc=rc)
    """
)


@pytest.fixture
def factories(tmp_path, monkeypatch):
    """A module of calculator factories on the path of this process and of the workers it starts."""
    folder = tmp_path / "user_code"
    folder.mkdir()
    (folder / "relax_factories_for_test.py").write_text(FACTORIES, encoding="utf-8")
    (folder / "relax_broken_for_test.py").write_text("raise ValueError('bad parameter file')\n", "utf-8")
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv("PYTHONPATH", str(folder))
    yield "relax_factories_for_test"
    for name in ("relax_factories_for_test", "relax_broken_for_test"):
        sys.modules.pop(name, None)


def test_a_factory_that_cannot_be_used_is_a_failure_with_a_reason(factories):
    def failed(factory, **kwargs):
        with pytest.raises(relax_backends.BackendError) as err:
            relax_backends.load_calculator(factory, kwargs)
        return err.value

    missing = failed("no_such_package_for_test.sub:make")
    assert missing.category == failures.MISSING_DEPENDENCY
    assert "the calculator module no_such_package_for_test.sub cannot be imported" in missing.reason
    assert "PYTHONPATH" in missing.reason
    broken = failed("relax_broken_for_test:make")
    assert broken.category == failures.BACKEND_FAILURE
    assert "failed while it was imported: ValueError: bad parameter file" in broken.reason
    absent = failed(f"{factories}:no_such_function")
    assert absent.reason == f"the module {factories} has no function no_such_function"
    raised = failed(f"{factories}:raises")
    assert raised.reason == (
        f"the calculator factory {factories}:raises raised RuntimeError: no licence for this potential"
    )
    wrong = failed(f"{factories}:not_a_calculator")
    assert "returned dict, which is not an ASE calculator" in wrong.reason
    assert failed("not a factory").reason.startswith("describe.relax.calculator must look like")
    # a function that is called without an argument it needs raises its own TypeError
    assert (
        f"the calculator factory {factories}:from_file raised TypeError"
        in failed(f"{factories}:from_file").reason
    )
    assert relax_backends.is_calculator(EMT()) and not relax_backends.is_calculator(object())


def test_the_failures_of_a_factory_reach_the_table_through_the_worker(tmp_path, factories):
    source = write_cif(tmp_path / "in.cif", copper())

    def failed(factory, relax_cell=False):
        cfg = _relax_cfg(backend="calculator", calculator=factory, relax_cell=relax_cell, max_steps=5)
        with pytest.raises(WorkerError) as err:
            relax.compute(
                source,
                relax.settings_of(cfg),
                None,
                target=tmp_path / "out.cif",
                spec=relax_backends.spec_of(cfg),
            )
        assert not (tmp_path / "out.cif").exists()
        return err.value

    missing = failed("no_such_package_for_test:make")
    assert missing.category == failures.MISSING_DEPENDENCY and "cannot be imported" in missing.reason
    wrong = failed(f"{factories}:not_a_calculator")
    assert wrong.category == failures.BACKEND_FAILURE and "not an ASE calculator" in wrong.reason
    # a calculator without stress cannot relax a cell, and says so before the first step
    no_stress = failed(f"{factories}:forces_only", relax_cell=True)
    assert "gives no stress" in no_stress.reason and "relax_cell: false" in no_stress.reason
    assert no_stress.category == failures.BACKEND_FAILURE
    not_finite = failed(f"{factories}:not_finite")
    assert "not finite" in not_finite.reason and not_finite.category == failures.BACKEND_FAILURE


# ------------------------------------------------------------ the mace backend
FAKE_MACE = textwrap.dedent(
    """
    # stands in for mace.calculators of mace-torch: the names and arguments mofsift uses
    from ase.calculators.emt import EMT

    CALLS = []


    class MACECalculator(EMT):
        def __init__(self, model_paths=None, device="cpu", default_dtype="", **kwargs):
            with open(model_paths, "rb") as fh:
                if not fh.read().startswith(b"MACE"):
                    raise RuntimeError("not a MACE model")
            CALLS.append({"model_paths": model_paths, "device": device, "default_dtype": default_dtype})
            super().__init__()
    """
)
FAKE_FOUNDATIONS = textwrap.dedent(
    """
    import os

    DOWNLOADS = []
    mace_mp_urls = {"small": "https://example.invalid/small.model"}


    def download_mace_mp_checkpoint(model=None):
        DOWNLOADS.append(model)
        path = os.environ.get("FAKE_MACE_CACHE_FILE")
        if not path:
            raise OSError("no network in this test")
        return path
    """
)


@pytest.fixture
def fake_mace(tmp_path, monkeypatch):
    """A package named mace with the call surface of mace-torch 0.3.17; its calculator is EMT."""
    package = tmp_path / "site" / "mace" / "calculators"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("", "utf-8")
    (package / "__init__.py").write_text(FAKE_MACE, "utf-8")
    (package / "foundations_models.py").write_text(FAKE_FOUNDATIONS, "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "site"))
    for name in [n for n in sys.modules if n == "mace" or n.startswith("mace.")]:
        monkeypatch.delitem(sys.modules, name)
    yield
    for name in [n for n in sys.modules if n == "mace" or n.startswith("mace.")]:
        sys.modules.pop(name, None)


def test_the_mace_adapter_loads_the_file_it_is_given_and_records_its_checksum(tmp_path, fake_mace):
    model = tmp_path / "models" / "my-mace.model"
    model.parent.mkdir()
    model.write_bytes(b"MACE weights, version A")
    loaded = relax_backends.load_mace(model_path=str(model), device="cpu", precision="float32")
    import mace.calculators as fake
    from mace.calculators import foundations_models

    assert len(fake.CALLS) == 1
    assert fake.CALLS[0] == {"model_paths": str(model), "device": "cpu", "default_dtype": "float32"}
    assert foundations_models.DOWNLOADS == []  # a file was given: nothing is fetched
    assert loaded.relax_model == "MACE my-mace.model"
    assert loaded.provenance == {
        "relax_backend": "mace",
        "backend": {"name": "mace-torch", "version": provenance.dist_version("mace-torch")},
        "model": {
            "name": "MACE",
            "file": "my-mace.model",
            "checksum": sha256_file(model),
            "checksum_of": "model file",
        },
        "device": "cpu",
        "precision": "float32",
    }
    # a file that the package cannot load is a failure of the backend with the reason of the package
    (tmp_path / "models" / "other.model").write_bytes(b"something else")
    with pytest.raises(
        relax_backends.BackendError, match=r"other\.model could not be loaded: not a MACE model"
    ):
        relax_backends.load_mace(model_path=str(tmp_path / "models" / "other.model"))


def test_a_named_mace_model_is_fetched_only_with_permission(tmp_path, fake_mace, monkeypatch):
    from mace.calculators import foundations_models

    with pytest.raises(relax_backends.BackendError, match="allow_model_download: true"):
        relax_backends.load_mace(model_name="small", allow_model_download=False)
    assert foundations_models.DOWNLOADS == []
    with pytest.raises(relax_backends.BackendError, match="knows no MACE-MP foundation model named 'huge'"):
        relax_backends.load_mace(model_name="huge", allow_model_download=True)
    assert foundations_models.DOWNLOADS == []
    # allowed, and the download fails: the reason says what to do instead
    with pytest.raises(relax_backends.BackendError, match="could not be downloaded") as err:
        relax_backends.load_mace(model_name="small", allow_model_download=True)
    assert err.value.category == failures.MISSING_DEPENDENCY and "model_path" in err.value.reason
    # allowed, and mace-torch returns the file in its cache: its checksum is recorded with the name
    cached = tmp_path / "cache" / "small.model"
    cached.parent.mkdir()
    cached.write_bytes(b"MACE weights of the small model")
    monkeypatch.setenv("FAKE_MACE_CACHE_FILE", str(cached))
    loaded = relax_backends.load_mace(model_name="small", allow_model_download=True)
    assert foundations_models.DOWNLOADS == ["small", "small"]
    assert loaded.relax_model == "MACE small"
    assert loaded.provenance["model"] == {
        "name": "MACE",
        "file": "small.model",
        "checksum": sha256_file(cached),
        "checksum_of": "model file",
        "version": "small",
    }


def test_a_mace_that_cannot_be_imported_is_a_missing_dependency(tmp_path, monkeypatch):
    """mace-torch 0.3.17 with PyTorch 2.16.0 fails on import with an AttributeError, not an ImportError."""
    package = tmp_path / "site" / "mace" / "calculators"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("", "utf-8")
    (package / "__init__.py").write_text(
        "raise AttributeError(\"module 'torch.jit' has no attribute 'script'\")\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    for name in [n for n in sys.modules if n == "mace" or n.startswith("mace.")]:
        monkeypatch.delitem(sys.modules, name)
    model = tmp_path / "a.model"
    model.write_bytes(b"MACE")
    with pytest.raises(relax_backends.BackendError, match="mace cannot be imported: AttributeError") as err:
        relax_backends.load_mace(model_path=str(model))
    assert err.value.category == failures.MISSING_DEPENDENCY
    for name in [n for n in sys.modules if n == "mace" or n.startswith("mace.")]:
        sys.modules.pop(name, None)


@pytest.mark.skipif(importlib.util.find_spec("mace") is not None, reason="mace is installed")
def test_without_mace_the_backend_says_what_is_missing(tmp_path, minimal_dict):
    model = tmp_path / "a.model"
    model.write_bytes(b"MACE")
    with pytest.raises(relax_backends.BackendError, match="mace cannot be imported") as err:
        relax_backends.load_mace(model_path=str(model))
    assert err.value.category == failures.MISSING_DEPENDENCY
    minimal_dict["describe"] = {"relax": {"enabled": True, "backend": "mace", "model_path": str(model)}}
    cfg = parse_config(minimal_dict)
    plan = {p.stage: p for p in plan_stages(cfg, {"pormake": True, **TOOLS})}["describe.relax"]
    assert plan.action == "skip" and plan.reason.startswith("mace is not installed (pip install mace-torch")
    assert provenance.installed_backends(cfg)["relax"] is None
    minimal_dict["describe"]["relax"]["on_missing"] = "error"
    cfg = parse_config(minimal_dict)
    assert {p.stage: p for p in plan_stages(cfg, {"pormake": True})}["describe.relax"].action == "error"
    # a caller, or a test, may say that it is there
    assert {p.stage: p for p in plan_stages(cfg, {"pormake": True, "mace": True})}[
        "describe.relax"
    ].action == "run"


def test_what_is_installed_follows_the_backend(tmp_path, minimal_dict, fake_mace):
    model = tmp_path / "a.model"
    model.write_bytes(b"MACE weights")
    minimal_dict["describe"] = {"relax": {"enabled": True, "backend": "mace", "model_path": str(model)}}
    found = provenance.installed_backends(parse_config(minimal_dict))["relax"]
    identity = {
        "name": "MACE",
        "file": "a.model",
        "checksum": sha256_file(model),
        "checksum_of": "model file",
    }
    assert found == {
        "name": "mace-torch",
        "version": provenance.dist_version("mace-torch"),
        "models": [identity],
    }
    # a model file that is not on this machine cannot be compared, and is not called changed
    spec = {"backend": "mace", "model_path": str(tmp_path / "elsewhere.model")}
    assert relax_backends.configured_models(spec) is None
    assert relax_backends.configured_models({"backend": "mace", "model_name": "small"}) == [
        {"name": "MACE", "version": "small"}
    ]
    # a calculator of the user: the package of its module, found without importing it
    minimal_dict["describe"] = {
        "relax": {"enabled": True, "backend": "calculator", "calculator": EMT_FACTORY}
    }
    cfg = parse_config(minimal_dict)
    assert provenance.installed_backends(cfg)["relax"] == {
        "name": "ase",
        "version": provenance.dist_version("ase"),
        "models": None,
    }
    plans = {p.stage: p for p in plan_stages(cfg, {"pormake": True})}
    assert plans["describe.relax"].action == "run"
    minimal_dict["describe"]["relax"]["calculator"] = "no_such_package_for_test.sub:make"
    cfg = parse_config(minimal_dict)
    plan = {p.stage: p for p in plan_stages(cfg, {"pormake": True, "chgnet": True})}["describe.relax"]
    assert plan.action == "skip"
    assert plan.reason.startswith(
        "the module no_such_package_for_test.sub (describe.relax.calculator) is not"
    )
    assert "no_such_package_for_test" not in sys.modules
    assert provenance.installed_backends(cfg)["relax"] is None
    assert relax_backends.package_of("no_such_package_for_test.sub") == ("no_such_package_for_test", None)


# ------------------------------------------------ the stage: provenance and reuse
@pytest.fixture
def project(tmp_path):
    """One structure, fcc copper; the relaxation backend is set per test."""
    write_cif(tmp_path / "cifs" / "copper.cif", copper())

    def make(reuse=None, **relax_keys):
        data = {
            "project": "t",
            "generate": {"source": "cifs", "cif_dir": str(tmp_path / "cifs")},
            "describe": {
                "relax": {"enabled": True, "max_steps": 300, **relax_keys},
                "geometry": {"enabled": False},
                "xtb": {"enabled": False},
                **({"reuse": reuse} if reuse else {}),
            },
        }
        cfg = parse_config(data)
        work = tmp_path / "work"
        table = qc.run(generate.run(cfg, work).table, cfg, work)
        plans = {p.stage: p for p in plan_stages(cfg, TOOLS)}
        return cfg, work, table, plans

    return make


def _record(work, table):
    return json.loads(cache.cache_path(work, "relax", str(table.index[0])).read_text("utf-8"))


def test_the_stage_runs_a_user_calculator_and_records_what_it_was(project, tmp_path):
    cfg, work, table, plans = project(backend="calculator", calculator=EMT_FACTORY)
    assert plans["describe.relax"].action == "run"
    result = describe.run(table, cfg, work, plans=plans, config_dir=tmp_path)
    row = result.table.iloc[0]
    assert row["describe_relax_status"] == "ok", row["describe_relax_skip_reason"]
    assert row["relax_backend"] == "calculator" and row["relax_model"] == "ase.calculators.emt.EMT"
    assert row["describe_relax_backend"] == f"ase {provenance.dist_version('ase')}"
    assert row["describe_relax_origin"] == "current"
    assert result.table["relax_model_checksum"].isna().all()  # EMT has no model file
    assert (
        bool(row["relax_converged"]) and bool(row["relax_pass"]) and row["descriptor_structure"] == "relaxed"
    )
    assert -14.0 < row["relax_volume_change"] < -11.0
    # twelve neighbours before and after: no metal atom changed its coordination
    assert row["relax_n_metal_coordination_changed"] == 0
    record = _record(work, table)
    info = record["provenance"]
    assert record["settings"] == relax.settings_of(cfg.describe.relax)
    assert info["relax_backend"] == "calculator" and info["calculator"]["factory"] == EMT_FACTORY
    assert info["backend"] == {"name": "ase", "version": provenance.dist_version("ase")}
    assert "device" not in info and "model" not in info and "precision" not in info
    assert result.reports["relax"].reuse["new"] == 1

    # nothing is computed twice
    again = describe.run(table, cfg, work, plans=plans, config_dir=tmp_path)
    assert again.reports["relax"].computed == 0 and again.reports["relax"].reuse["compatible"] == 1
    assert again.table.equals(result.table)

    # another version of the package is a changed backend: kept by default, computed again on request
    older = {"relax": {"name": "ase", "version": "0.0.1", "models": None}}
    kept = describe.run(table, cfg, work, plans=plans, installed=older)
    assert kept.reports["relax"].computed == 0 and kept.reports["relax"].reuse["archived"] == 1
    assert "installed is ase 0.0.1" in next(iter(kept.reports["relax"].reuse_details))
    strict, _, _, strict_plans = project(
        backend="calculator", calculator=EMT_FACTORY, reuse={"backend_changed": "recompute"}
    )
    redone = describe.run(table, strict, work, plans=strict_plans, installed=older)
    assert redone.reports["relax"].reuse["recomputed"] == 1
    assert "made by ase" in _record(work, table)["computed_because"]

    # other arguments of the factory are other settings: a new calculation, whatever the policy
    changed, _, _, changed_plans = project(
        backend="calculator", calculator=EMT_FACTORY, calculator_kwargs={"asap_cutoff": True}
    )
    new = describe.run(table, changed, work, plans=changed_plans)
    assert new.reports["relax"].reuse["new"] == 1
    assert _record(work, table)["provenance"]["calculator"]["kwargs"] == {"asap_cutoff": True}
    assert _record(work, table)["computed_because"] == "the settings or the structure file changed"


def test_a_changed_model_file_is_told_from_a_changed_backend(project, tmp_path, factories):
    """The model of a calculator is a file: its checksum is recorded, shown and compared."""
    model = tmp_path / "models" / "lj.json"
    model.parent.mkdir()
    model.write_text(json.dumps({"sigma": 2.3, "epsilon": 0.4}), "utf-8")
    keys = {
        "backend": "calculator",
        "calculator": f"{factories}:from_file",
        "model_path": "models/lj.json",  # relative to the folder of the config file
        "relax_cell": False,
    }
    cfg, work, table, plans = project(**keys)
    first = describe.run(table, cfg, work, plans=plans, config_dir=tmp_path)
    row = first.table.iloc[0]
    assert row["describe_relax_status"] == "ok", row["describe_relax_skip_reason"]
    checksum_a = sha256_file(model)
    assert row["relax_model_checksum"] == checksum_a and row["relax_backend"] == "calculator"
    record = _record(work, table)
    assert record["provenance"]["model"] == {
        "name": "calculator",
        "file": "lj.json",
        "checksum": checksum_a,
        "checksum_of": "model file",
    }
    # the module is a file of the user, in no distribution: named, without a version, with its checksum
    assert record["provenance"]["backend"] == {"name": factories, "version": None}
    assert record["provenance"]["calculator"]["module_sha256"] == sha256_file(
        tmp_path / "user_code" / f"{factories}.py"
    )
    assert first.reports["relax"].provenance["models"] == {f"calculator (sha256 {checksum_a[:12]})": 1}
    same = describe.run(table, cfg, work, plans=plans, config_dir=tmp_path)
    assert same.reports["relax"].reuse["compatible"] == 1 and same.reports["relax"].computed == 0

    # other weights under the same name
    model.write_text(json.dumps({"sigma": 2.3, "epsilon": 0.5}), "utf-8")
    checksum_b = sha256_file(model)
    kept_cfg, _, _, kept_plans = project(**keys, reuse={"model_changed": "keep"})
    kept = describe.run(table, kept_cfg, work, plans=kept_plans, config_dir=tmp_path)
    assert kept.reports["relax"].reuse["archived"] == 1 and kept.reports["relax"].computed == 0
    assert kept.table.iloc[0]["relax_model_checksum"] == checksum_a  # the row still names what made it
    assert "is not the installed one" in next(iter(kept.reports["relax"].reuse_details))
    # the default policy computes it again and says why; a changed backend version would not have
    again = describe.run(table, cfg, work, plans=plans, config_dir=tmp_path)
    assert again.reports["relax"].reuse["recomputed"] == 1
    assert again.table.iloc[0]["relax_model_checksum"] == checksum_b
    because = _record(work, table)["computed_because"]
    assert f"the model calculator (sha256 {checksum_a[:12]}) is not the installed one" in because
    # a model file that is not there is a failed row that says so
    model.unlink()
    gone = describe.run(table, cfg, work, plans=plans, config_dir=tmp_path, force=True)
    row = gone.table.iloc[0]
    assert row["describe_relax_status"] == "failed" and "does not exist" in row["describe_relax_skip_reason"]
    assert row["describe_relax_failure_category"] == failures.MISSING_DEPENDENCY
    assert gone.table["relax_pass"].isna().all() and gone.table["relax_volume"].isna().all()


def test_the_stage_runs_the_mace_backend_through_the_same_worker(project, tmp_path, fake_mace):
    """With the stand-in package: the wiring of the adapter into the stage, not a MACE calculation."""
    model = tmp_path / "small.model"
    model.write_bytes(b"MACE weights A")
    keys = {"backend": "mace", "model_path": str(model), "precision": "float32"}
    cfg, work, table, _ = project(**keys)
    plans = {p.stage: p for p in plan_stages(cfg, TOOLS)}
    assert plans["describe.relax"].action == "run"  # the stand-in is found, without being imported
    result = describe.run(table, cfg, work, plans=plans)
    row = result.table.iloc[0]
    assert row["describe_relax_status"] == "ok", row["describe_relax_skip_reason"]
    assert row["relax_backend"] == "mace" and row["relax_model"] == "MACE small.model"
    assert row["relax_model_checksum"] == sha256_file(model)
    info = _record(work, table)["provenance"]
    assert info["device"] == "cpu" and info["precision"] == "float32"
    assert info["backend"]["name"] == "mace-torch" and info["model"]["file"] == "small.model"
    assert describe.run(table, cfg, work, plans=plans).reports["relax"].reuse["compatible"] == 1
    # the same model under another file name is the same model
    renamed = tmp_path / "renamed.model"
    renamed.write_bytes(model.read_bytes())
    moved, _, _, _ = project(**{**keys, "model_path": str(renamed)})
    assert describe.run(table, moved, work, plans=plans).reports["relax"].reuse["compatible"] == 1
    # other weights: the model changed, the backend did not
    model.write_bytes(b"MACE weights B")
    changed = describe.run(table, cfg, work, plans=plans)
    assert changed.reports["relax"].reuse["recomputed"] == 1
    assert "is not the installed one" in _record(work, table)["computed_because"]
    # another precision is another setting
    other, _, _, _ = project(**{**keys, "precision": "float64"})
    assert describe.run(table, other, work, plans=plans).reports["relax"].reuse["new"] == 1
    # switching the backend never reuses the result of another one
    emt, _, _, emt_plans = project(backend="calculator", calculator=EMT_FACTORY)
    switched = describe.run(table, emt, work, plans=emt_plans)
    assert (
        switched.reports["relax"].reuse["new"] == 1
        and switched.table.iloc[0]["relax_backend"] == "calculator"
    )


def test_a_missing_backend_is_a_skipped_row_with_a_reason(project):
    cfg, work, table, plans = project(backend="calculator", calculator="no_such_package_for_test:make")
    result = describe.run(table, cfg, work, plans=plans)
    row = result.table.iloc[0]
    assert row["describe_relax_status"] == "skipped"
    assert row["describe_relax_skip_reason"].startswith("the module no_such_package_for_test")
    assert result.table[[*relax.COLUMNS, *relax.RECORDED, *relax.REPORTED]].isna().all().all()
    assert row["descriptor_structure"] == "generated"


# ------------------------------------------------- columns read from the record
def test_the_recorded_columns_tell_what_the_record_tells():
    checksum = "ab" * 32
    chgnet = {
        "backend": {"name": "chgnet", "version": "0.4.2"},
        "model": {"name": "CHGNet", "checksum": checksum},
    }
    assert relax.recorded_columns({"provenance": chgnet}) == {
        "relax_backend": "chgnet",
        "relax_model_checksum": checksum,
    }
    named = {"relax_backend": "mace", "backend": {"name": "mace-torch"}, "model": {"checksum": None}}
    assert relax.recorded_columns({"provenance": named}) == {"relax_backend": "mace"}
    # a backend a caller supplied without naming it, an early record, a damaged field: nothing is made up
    assert relax.recorded_columns({"provenance": {"backend": {"name": "stand-in"}}}) == {}
    assert relax.recorded_columns({"provenance": {"relax_backend": "orb"}}) == {}
    assert relax.recorded_columns({}) == {} and relax.recorded_columns({"provenance": None}) == {}
    assert set(relax.RECORDED) | set(relax.REPORTED) <= set(describe.VALUE_COLUMNS["relax"])
    assert not set(relax.RECORDED) & set(relax.COLUMNS)


def test_metal_coordination_change_counts_metal_atoms_whose_neighbours_changed():
    """A copper atom with four oxygen atoms at 1.95 angstrom.

    The bond limit is 1.2 x (1.32 + 0.66) = 2.376 angstrom (covalent radii of ASE).
    """
    positions = [[5, 5, 5], [6.95, 5, 5], [3.05, 5, 5], [5, 6.95, 5], [5, 3.05, 5]]
    before = Atoms("CuO4", positions=positions, cell=[12.0] * 3, pbc=True)
    assert relax.metal_coordination_change(before, before, 1.2) == 0
    stretched = before.copy()
    stretched.positions[1] = [7.30, 5, 5]  # 2.30 angstrom: still bonded
    assert relax.metal_coordination_change(before, stretched, 1.2) == 0
    lost = before.copy()
    lost.positions[1] = [7.45, 5, 5]  # 2.45 angstrom: no longer bonded
    assert relax.metal_coordination_change(before, lost, 1.2) == 1
    # the count depends on the bond factor, which is why it is reported and not used
    assert relax.metal_coordination_change(before, lost, 1.3) == 0
    # two metal atoms, one of them changed; an oxygen atom that changed does not count
    two = before + Atoms("Cu", positions=[[10.5, 10.5, 10.5]])
    two_after = lost + Atoms("Cu", positions=[[10.5, 10.5, 10.5]])
    assert relax.metal_coordination_change(two, two_after, 1.2) == 1
    # without metal atoms the quantity does not exist
    methane = Atoms(
        "CH4",
        positions=[[5, 5, 5], [5.63, 5.63, 5.63], [4.37, 4.37, 5.63], [4.37, 5.63, 4.37], [5.63, 4.37, 4.37]],
        cell=[10.0] * 3,
        pbc=True,
    )
    assert relax.metal_coordination_change(methane, methane, 1.2) is None
    with pytest.raises(ValueError, match="same atoms in the same order"):
        relax.metal_coordination_change(before, two, 1.2)


def test_the_coordination_column_does_not_enter_relax_pass(project, monkeypatch):
    cfg, work, table, plans = project(backend="calculator", calculator=EMT_FACTORY)
    plain = describe.run(table, cfg, work, plans=plans).table
    assert plain.iloc[0]["relax_n_metal_coordination_changed"] == 0 and bool(plain.iloc[0]["relax_pass"])
    # had every metal atom changed its coordination, relax_pass and its reasons would be the same
    for stored in (work / "describe" / "relax_coordination").glob("*.json"):
        stored.unlink()
    monkeypatch.setattr(relax, "metal_coordination_change", lambda before, after, factor: 4)
    flagged = describe.run(table, cfg, work, plans=plans).table
    assert flagged.iloc[0]["relax_n_metal_coordination_changed"] == 4
    assert bool(flagged.iloc[0]["relax_pass"]) and flagged["relax_reasons"].isna().all()
    assert flagged.iloc[0]["descriptor_structure"] == "relaxed"
    others = [c for c in plain.columns if c != "relax_n_metal_coordination_changed"]
    assert flagged[others].equals(plain[others])
    # the stored number is used again while the two structures and the bond factor are unchanged
    monkeypatch.setattr(relax, "metal_coordination_change", lambda before, after, factor: 1 / 0)
    assert (
        describe.run(table, cfg, work, plans=plans).table.iloc[0]["relax_n_metal_coordination_changed"] == 4
    )


# --------------------------------------------------------- what an engine can do, and what changed
def test_an_engine_is_asked_what_it_can_do(tmp_path):
    assert relax_backends.capabilities(EMT()) == {"energy": True, "forces": True, "stress": True}
    assert relax_backends.capabilities(object()) == {"energy": None, "forces": None, "stress": None}
    assert relax_backends.symbols_of([1, 6, 30]) == {"H", "C", "Zn"}
    assert relax_backends.symbols_of(["x"]) is None and relax_backends.symbols_of([]) is None
    known = relax_backends.Loaded(None, "x", elements=frozenset({"C", "H"}))
    assert known.missing_elements(["C", "Zn", "H", "Zn"]) == ["Zn"]
    assert relax_backends.Loaded(None, "x").missing_elements(["Zn"]) == []  # it does not tell


ENGINES = """
from ase.calculators.emt import EMT

class Declared(EMT):
    supported_elements = ("H", "C", "O")

class NoForces(EMT):
    implemented_properties = ["energy"]

class SilentAboutStress:
    # says nothing about what it can do, and refuses when it is asked for the stress
    def _emt(self, atoms):
        copy = atoms.copy()
        copy.calc = EMT()
        return copy
    def get_potential_energy(self, atoms=None, force_consistent=False):
        return self._emt(atoms).get_potential_energy()
    def get_forces(self, atoms=None):
        return self._emt(atoms).get_forces()
    def get_stress(self, atoms=None):
        raise NotImplementedError
"""


def test_an_engine_that_cannot_do_the_job_says_which_job_it_can_do(tmp_path, monkeypatch):
    (tmp_path / "engines_of_mine.py").write_text(ENGINES, "utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]))

    def reason(name, **keys):
        with pytest.raises(WorkerError) as err:
            _compute(tmp_path, copper(), backend="calculator", calculator=f"engines_of_mine:{name}", **keys)
        assert err.value.category == failures.BACKEND_FAILURE
        return err.value.reason

    assert "does not know Cu" in reason("Declared")
    assert "gives no forces; no relaxation is possible" in reason("NoForces", relax_cell=False)
    assert "relax_cell: false to relax the atoms in the fixed cell" in reason("SilentAboutStress")
    # an element the potential does not know is not called a missing stress
    zinc = Atoms("Zn2", positions=[[0, 0, 0], [2, 2, 2]], cell=[4] * 3, pbc=True)
    with pytest.raises(WorkerError, match="No EMT-potential for Zn"):
        _compute(tmp_path, zinc, name="zinc", backend="calculator", calculator=EMT_FACTORY)


def test_bonds_are_followed_across_the_faces_of_the_cell():
    chain = Atoms("C4", positions=[[0.1 + 1.4 * i, 5, 5] for i in range(4)], cell=[5.6, 10, 10], pbc=True)
    assert relax.bond_changes(chain, chain, 1.2) == (0, 0)
    shifted = chain.copy()
    shifted.positions[:, 0] -= 0.3  # the first atom leaves the cell and comes back on the other side
    shifted.wrap()
    assert shifted.positions[0, 0] > 5 and relax.bond_changes(chain, shifted, 1.2) == (0, 0)
    broken = shifted.copy()
    broken.positions[0, 1] += 2.0
    assert relax.bond_changes(chain, broken, 1.2) == (2, 0)
    assert relax.bond_changes(broken, chain, 1.2) == (0, 2)
    with pytest.raises(ValueError, match="same order"):
        relax.bond_changes(chain, chain[:3], 1.2)


def test_the_warnings_keep_three_things_apart():
    good = {"relax_converged": True, "relax_pass": True, "relax_n_bonds_broken": 0, "relax_n_bonds_formed": 0}
    assert relax.warnings_of(good, 9) == [] == relax.warnings_of({}, 9)
    assert relax.warnings_of({**good, "relax_converged": False}, 9) == ["not converged within 9 steps"]
    deformed = {**good, "relax_pass": False, "relax_reasons": "volume changed by -30 % (limit 20 %)"}
    assert relax.warnings_of(deformed, 9) == ["deformed: volume changed by -30 % (limit 20 %)"]
    changed = {**good, "relax_n_bonds_broken": 3, "relax_n_metal_coordination_changed": 2}
    assert relax.warnings_of(changed, 9) == [
        "bond network changed: 3 bond(s) gone, 0 new (2 metal atom(s) affected)"
    ]
