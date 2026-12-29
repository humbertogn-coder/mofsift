from __future__ import annotations

import copy
import os
from types import SimpleNamespace

# On GitHub Typer forces coloured output, and colour codes split the option names that the tests look
# for in the help. The switch is read when Typer is imported, so it is set before anything else.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"
# The help is laid out for the width of the terminal, and a narrow one cuts names and sentences.
os.environ.pop("TERMINAL_WIDTH", None)
os.environ["COLUMNS"] = "200"

from pathlib import Path

import pytest
import yaml

from mofsift.templates import EXAMPLE_CONFIG

# The curated archive (scripts/build_deposit.py) holds no file of scripts/pending_permission.txt. The tests
# that compare the documentation and the benchmark with these files cannot run there.
_ROOT = Path(__file__).resolve().parents[1]
_PENDING = _ROOT / "scripts" / "pending_permission.txt"
collect_ignore: list[str] = []
if _PENDING.is_file():
    _paths = [line.split("#")[0].strip() for line in _PENDING.read_text("utf-8").splitlines()]
    if any(path and not (_ROOT / path).is_file() for path in _paths):
        collect_ignore = [
            p.name
            for p in Path(__file__).parent.glob("test_*.py")
            if p.name == "test_docs.py" or "bench_helpers import" in p.read_text("utf-8")
        ]


@pytest.fixture
def example_dict() -> dict:
    """The example config as a fresh, mutable mapping."""
    return copy.deepcopy(yaml.safe_load(EXAMPLE_CONFIG))


@pytest.fixture
def minimal_dict() -> dict:
    return {
        "project": "t",
        "generate": {"source": "pormake", "topologies": ["pcu"], "nodes": ["N16"], "edges": ["E14"]},
    }


# --------------------------------------------------------------- structures
def methane(center=(5.0, 5.0, 5.0), cell=10.0):
    """A methane molecule in a periodic box: the smallest structure that passes every check."""
    from ase import Atoms

    d = 0.63
    offsets = [(0, 0, 0), (d, d, d), (-d, -d, d), (-d, d, -d), (d, -d, -d)]
    positions = [[center[k] + o[k] for k in range(3)] for o in offsets]
    return Atoms("CH4", positions=positions, cell=[cell] * 3, pbc=True)


METHANE_BONDS = [[0, 1], [0, 2], [0, 3], [0, 4]]

MOLECULE_QC = {"require_single_framework": True, "dimensionality": {"accepted_dimensions": [0]}}
"""The ``qc`` settings of the tests whose stand-in structure is the methane above.

A molecule in a box is periodic in no direction, and the default config accepts sheets and
frameworks only (``qc.dimensionality.accepted_dimensions: [2, 3]``). The tests that use the
molecule to exercise the other checks, the stages and the command line therefore accept
dimension 0 explicitly, and keep the rule on fragments that was the default when they were
written (exactly one connected component). The default behaviour is tested on periodic
structures in ``test_dimensionality.py``.
"""


def write_cif(path, atoms):
    from ase.io import write

    path.parent.mkdir(parents=True, exist_ok=True)
    write(str(path), atoms, format="cif")
    return path


@pytest.fixture
def cif_dir(tmp_path):
    """A folder with three readable structures (one good, one with an overlap, one in two pieces)."""
    folder = tmp_path / "cifs"
    write_cif(folder / "good.cif", methane())
    clash = methane()
    clash.append("C")
    clash.positions[-1] = [5.3, 5.0, 5.0]
    write_cif(folder / "clash.cif", clash)
    two = methane() + methane(center=(2.0, 2.0, 2.0))
    write_cif(folder / "sub" / "two_pieces.cif", two)
    return folder


# ------------------------------------------------------------- fake PORMAKE
class FakeAdapter:
    """Stands in for the PORMAKE adapter: same interface, no PORMAKE.

    Topologies: ``one`` (one 4-c node type), ``two`` (3-c and 4-c node types).
    Blocks: nodes A4, B4 (4-c), T3 (3-c); edges L, M (2-c). ``B4`` cannot be built.
    """

    def __init__(self):
        from mofsift.generate.enumerate import BlockInfo, TopologyInfo

        self.topologies = {
            "one": TopologyInfo("one", node_cn=(4,), n_nodes=(1,), n_edges=(2,)),
            "two": TopologyInfo("two", node_cn=(3, 4), n_nodes=(4, 3), n_edges=(12,)),
        }
        self.blocks = {
            "A4": BlockInfo("A4", 4, {"C": 1}, metal=True),
            "B4": BlockInfo("B4", 4, {"C": 1}, metal=True),
            "T3": BlockInfo("T3", 3, {"C": 1}, metal=True),
            "L": BlockInfo("L", 2, {"H": 2}),
            "M": BlockInfo("M", 2, {"H": 2}),
        }
        self.built: list[str] = []
        self.registered: dict = {}

    def known_blocks(self):
        return sorted(self.blocks)

    def register_block(self, name, path, content_hash):
        self.registered[name] = (path, content_hash)

    def topology_info(self, name):
        from mofsift.generate.pormake_adapter import UnknownNameError

        if name not in self.topologies:
            raise UnknownNameError(f"unknown topology {name!r}")
        return self.topologies[name]

    def block_info(self, name):
        from mofsift.generate.pormake_adapter import UnknownNameError

        if name not in self.blocks:
            raise UnknownNameError(f"unknown building block {name!r}")
        return self.blocks[name]

    def build(self, combo):
        if "B4" in combo.nodes:
            raise RuntimeError("cannot place\nthe node")
        self.built.append(combo.record_id)
        atoms = methane()
        return SimpleNamespace(
            n_atoms=len(atoms),
            counts={"C": 1, "H": 4},
            formula="CH4",
            bonds=[list(b) for b in METHANE_BONDS],
            max_rmsd=0.0123456789,
            mean_rmsd=0.01,
            write_cif=lambda path: write_cif(path, atoms),
        )


@pytest.fixture
def fake_adapter():
    return FakeAdapter()


# ------------------------------------------------------------------ bundles
@pytest.fixture
def small_table(tmp_path):
    """Three rows with typed columns and a structure file for two of them.

    Returns ``(table, structure_files)`` as the export takes them.
    """
    import pandas as pd

    from mofsift import runner  # noqa: F401  (importing the stages registers the column types)
    from mofsift.io.tables import normalise

    table = pd.DataFrame(
        {
            "name": ["first", "second", "third"],
            "topology": ["pcu", "dia", pd.NA],
            "n_atoms": [5, 10, pd.NA],
            "cif_path": ["structures/a1.cif", "structures/b2.cif", pd.NA],
            "generate_status": ["ok", "ok", "failed"],
            "generate_skip_reason": [pd.NA, pd.NA, "cannot place the node"],
            "qc_pass": [True, False, pd.NA],
            "xtb_gap": [2.8622, 0.1, pd.NA],
            "describe_xtb_status": ["ok", "ok", "skipped"],
            "describe_xtb_skip_reason": [pd.NA, pd.NA, "no structure"],
        },
        index=pd.Index(["a1", "b2", "c3"], name="id"),
    )
    files = {
        "a1": write_cif(tmp_path / "src" / "a1.cif", methane()),
        "b2": write_cif(tmp_path / "src" / "b2.cif", methane(cell=12.0)),
    }
    return normalise(table), files


def stopped_by_the_limit(module: str, limits: tuple[float, ...] = (1.5, 15.0, 60.0)):
    """The error of a worker that writes a result and then runs past its time limit, and that limit.

    The limit covers the start of Python too, which took more than 1.5 s on a busy macOS runner. A worker
    stopped before it could write anything is therefore given more time. A result that is written and then
    lost is missing at every limit, so the longer limits do not hide it.
    """
    from mofsift.describe.isolate import WorkerError, run_worker

    for limit in limits:
        with pytest.raises(WorkerError, match="time limit") as err:
            run_worker(module, {}, timeout=limit)
        if err.value.partial:
            break
    return err.value, limit
