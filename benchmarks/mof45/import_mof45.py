#!/usr/bin/env python3
"""Import the MOF45 reference benchmark from a checkout of MOF_3D_Generator.

    python benchmarks/mof45/import_mof45.py --source /path/to/MOF_3D_Generator --out DIR

MOF45 (a provisional name) is the set of DFT calculations of the study "Active learning guided
screening of three-dimensional metal-organic frameworks" (C. H. Guerrero Navarro, M. Ghotbi,
P. B. Balbuena): 45 hypothetical frameworks computed with PBE-D3(BJ), of which 36 gave an accepted
band-gap label and 9 did not, plus 25 additional runs that test the sensitivity to the spin state.

The script reads one state of the reference repository and writes three files:

``manifest.json``
    Source commit, checksums of the tables read, licence and citation, the verified counts and one
    record per framework. It holds values of the tables that the source releases under CC BY 4.0,
    and paths with SHA-256 checksums of structure files. This file is committed to mofsift.
``frameworks.csv``
    The same frameworks as a flat table, one row each. Committed.
``geometry_changes.json``
    Volume and cell-angle changes computed from structure files. Some of these files are in folders
    that the licence file of the source does not name (``data/prerelaxed``, ``runs``), so this file
    is generated on request and is not committed.

How the source is read. By default the files of one commit are read from the git objects with
``git archive`` (default: tag v1.1, the released state the study cites). The working tree is then
neither read nor changed, and a checkout at another commit, or one with converted line endings,
gives the same bytes. With ``--worktree`` the checked-out files are read as they are; the checkout
must then be at ``--commit`` and the files read must be identical to that commit. Git is called
with ``GIT_OPTIONAL_LOCKS=0`` and only with commands that read.

What is verified. The script fails when the counts differ from the ones the benchmark is defined
by (45 primary frameworks, 36 accepted labels, 9 without a label, 25 spin-sensitivity runs, the
split 11 + 8 + 8 + 18), when a spin-sensitivity run has no primary framework, when the tables
disagree with each other, or when a failure class cannot be taken from what the source records.

Counting rule. A spin-sensitivity run (``<name>__afm``, ``__afm2``, ``__afmbs``) is a second
electronic solution of a primary framework at the same geometry. It is never an independent
observation. For 13 labels the accepted gap is the gap of such a run; the manifest names the run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0"
BENCHMARK_NAME = "MOF45"
REPOSITORY = "https://github.com/humbertogn-coder/MOF_3D_Generator"
DEFAULT_COMMIT = "5c27865be4b548d89ea48546e67f584bdf86c728"
"""Tag v1.1 of the reference repository."""
RAW_OUTPUTS_DOI = "10.5281/zenodo.25217915"

HERE = Path(__file__).resolve().parent
SCHEMA_FILE = HERE / "manifest.schema.json"
MANIFEST_NAME = "manifest.json"
TABLE_NAME = "frameworks.csv"
GEOMETRY_NAME = "geometry_changes.json"

RESULTS_TABLE = "data/dft/dft_results.csv"
POOL_RESULTS_TABLE = "data/dft/pool_completion_results.csv"
SPIN_TABLES = ("data/dft/spin_solutions.csv", "data/dft/pool_completion_spin_solutions.csv")
COMPUTE_LOGS = ("data/dft/compute_log.csv", "data/dft/pool_completion_compute_log.csv")
CATALOGUE = "data/catalogue/passed.csv"
EXCLUDED_TABLE = "results/final/table_excluded.csv"
POOL_RANKING = "data/al/iter2/acquisition_ranking.csv"
POOL_BATCH = "data/al/iter2/selected_batch.csv"
PRERELAX_LOG = "data/prerelaxed/prerelax_log.csv"
LICENCE_FILE = "LICENSE"
CITATION_FILE = "CITATION.cff"
README_FILE = "README.md"

NEEDED_PATHS = (
    "data/dft",
    "data/al",
    "data/catalogue/passed.csv",
    "data/catalogue/cifs",
    "data/prerelaxed",
    "results/final",
    "runs",
    "scripts/09_prerelax_chgnet.py",
    "requirements-prerelax.txt",
    LICENCE_FILE,
    CITATION_FILE,
    README_FILE,
)
"""What an import, or one of the analyses built on it, may read."""

NOT_NAMED = "not named in the licence file"
UNNAMED_DATA_FOLDERS = ("data/prerelaxed", "data/xtb", "data/pormake_audit", "runs")


@dataclass(frozen=True)
class Split:
    """One part of the original split: a selection iteration, or the completion of the pool."""

    name: str
    iteration: int  # value of the column `iteration` in the DFT tables
    batch_file: str
    run_folder: str
    table: str


SPLITS = (
    Split("iteration_0", 0, "data/al/iter0/selected_batch.csv", "runs/iter0", RESULTS_TABLE),
    Split("iteration_1", 1, "data/al/iter1/selected_batch.csv", "runs/iter1", RESULTS_TABLE),
    Split("iteration_2", 2, "data/al/iter2/selected_batch.csv", "runs/iter2", RESULTS_TABLE),
    Split(
        "pool_completion",
        3,
        "data/al/pool_completion/selected_batch.csv",
        "runs/pool_completion",
        POOL_RESULTS_TABLE,
    ),
)

RESULT_COLUMNS = (
    "name",
    "iteration",
    "label_ok",
    "label_reasons",
    "gap_eV",
    "vbm_eV",
    "cbm_eV",
    "is_direct",
    "energy_eV",
    "total_magnetization",
    "mag_sum_abs_metal",
    "relax_converged_ionic",
    "relax_converged_electronic",
    "relax_ionic_steps",
    "relax_stopped",
    "relax_fmax_final",
    "static_converged_electronic",
    "static_fmax",
    "final_qc_passed",
    "vol_change_pct",
    "max_angle_change_deg",
    "topology",
    "metal",
    "node_id",
    "node_family",
    "linker_label",
    "substituent",
    "spin_solution",
    "spin_solutions_dE_eV",
    "gap_fm_start_eV",
)
"""Columns a DFT table of the source must have for an import."""

EXPECTED: dict[str, Any] = {
    "primary_frameworks": 45,
    "accepted_labels": 36,
    "primary_without_label": 9,
    "spin_sensitivity_runs": 25,
    "labels_from_sibling_run": 13,
    "split_sizes": {"iteration_0": 11, "iteration_1": 8, "iteration_2": 8, "pool_completion": 18},
    "failure_classes": {"structural": 5, "electronic": 3, "walltime_or_budget": 1, "other": 0},
    "dft_started_from": {"as_assembled": 5, "prerelaxed": 40, "undetermined": 0},
}
"""The counts that define the benchmark. An import that finds other counts stops."""

STRUCTURAL, ELECTRONIC, WALLTIME, OTHER = "structural", "electronic", "walltime_or_budget", "other"
FAILURE_CLASSES = (STRUCTURAL, ELECTRONIC, WALLTIME, OTHER)
OUTCOME_CLASS = {
    "collapse/shear": STRUCTURAL,
    "SCF not converged (relaxation)": ELECTRONIC,
    "unstable relaxation": ELECTRONIC,
    "SCF not converged (static)": ELECTRONIC,
    "relaxation unfinished": WALLTIME,
}
"""Failure class of each outcome category of ``results/final/table_excluded.csv``.

The category is the one the authors recorded. Each class is also checked against a second record
of the source (see ``_failure``); a category that is not listed here gives the class ``other``.
"""

AS_ASSEMBLED, PRERELAXED, UNDETERMINED = "as_assembled", "prerelaxed", "undetermined"
_GEOMETRY_TOLERANCE = 1e-5  # angstrom, degree and fractional coordinate


class BenchmarkError(RuntimeError):
    """The source cannot be read, or it does not hold the data set the benchmark is defined by."""


# ----------------------------------------------------------------- source
def _git(source: Path, *args: str) -> bytes:
    """Output of a read-only git command in ``source``. Nothing in the repository is written.

    Files come out as they are stored in the commit. Without the two settings Git for Windows, whose
    default is ``core.autocrlf=true``, turns the line ends of text files in ``git archive`` into
    CRLF, and every checksum differs from the one of the same commit on another system.
    """
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        done = subprocess.run(
            ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-C", str(source), *args],
            check=True,
            capture_output=True,
            env=env,
            timeout=600,
        )
    except FileNotFoundError as err:
        raise BenchmarkError("git is not installed; it is needed to read a commit") from err
    except subprocess.CalledProcessError as err:
        message = err.stderr.decode("utf-8", errors="replace").strip()
        raise BenchmarkError(f"git {' '.join(args[:2])} failed in {source}: {message}") from err
    return done.stdout


def is_git_checkout(source: Path) -> bool:
    try:
        _git(source, "rev-parse", "--git-dir")
    except BenchmarkError:
        return False
    return True


def resolve_commit(source: Path, revision: str) -> str:
    """Full SHA of a tag, branch or abbreviated commit."""
    return _git(source, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()


class SourceTree:
    """Read-only view of the files of one state of the reference repository."""

    commit: str | None = None
    read_from: str = ""
    files_match_commit: bool | None = None

    def __init__(self) -> None:
        self.accessed: set[str] = set()

    def _read(self, path: str) -> bytes:
        raise NotImplementedError

    def exists(self, path: str) -> bool:
        raise NotImplementedError

    def list(self, prefix: str) -> list[str]:
        """Paths of the files under ``prefix`` (a folder), sorted."""
        raise NotImplementedError

    def read_bytes(self, path: str) -> bytes:
        if not self.exists(path):
            raise BenchmarkError(f"the source has no file {path}")
        self.accessed.add(path)
        return self._read(path)

    def read_text(self, path: str) -> str:
        return self.read_bytes(path).decode("utf-8-sig")

    def sha256(self, path: str) -> str:
        return hashlib.sha256(self.read_bytes(path)).hexdigest()

    def describe(self) -> dict[str, Any]:
        return {
            "repository": REPOSITORY,
            "commit": self.commit,
            "read_from": self.read_from,
            "files_match_commit": self.files_match_commit,
        }


class ArchiveTree(SourceTree):
    """The files of one commit, read from the git objects with ``git archive``."""

    read_from = "git archive"

    def __init__(self, source: Path, commit: str, paths: Sequence[str] = NEEDED_PATHS) -> None:
        super().__init__()
        self.commit = commit
        self.files_match_commit = True
        tracked = _git(source, "ls-tree", "-r", "--name-only", "-z", commit).decode().split("\0")
        wanted = [p for p in paths if any(t == p or t.startswith(p + "/") for t in tracked)]
        self._files: dict[str, bytes] = {}
        if wanted:
            blob = _git(source, "archive", "--format=tar", commit, "--", *wanted)
            with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
                for member in archive:
                    if member.isfile():
                        handle = archive.extractfile(member)
                        assert handle is not None
                        self._files[member.name] = handle.read()

    def _read(self, path: str) -> bytes:
        return self._files[path]

    def exists(self, path: str) -> bool:
        return path in self._files

    def list(self, prefix: str) -> list[str]:
        stem = prefix.rstrip("/") + "/"
        return sorted(p for p in self._files if p.startswith(stem))


class WorkTree(SourceTree):
    """The files of a folder as they are on disk."""

    read_from = "working tree"

    def __init__(self, source: Path, commit: str | None) -> None:
        super().__init__()
        self.root = source
        self.commit = commit

    def _path(self, path: str) -> Path:
        return self.root / path

    def _read(self, path: str) -> bytes:
        return self._path(path).read_bytes()

    def exists(self, path: str) -> bool:
        return self._path(path).is_file()

    def list(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        if not base.is_dir():
            return []
        found = (p.relative_to(self.root).as_posix() for p in base.rglob("*") if p.is_file())
        return sorted(p for p in found if not p.startswith(".git/"))

    def check_against_commit(self) -> None:
        """Set ``files_match_commit``: every file read is byte-identical to the blob of the commit."""
        if self.commit is None:
            self.files_match_commit = None
            return
        listing = _git(self.root, "ls-tree", "-r", "-z", self.commit).decode().split("\0")
        blobs = {}
        for entry in listing:
            if entry:
                meta, _, name = entry.partition("\t")
                blobs[name] = meta.split()[2]
        differing = []
        for path in sorted(self.accessed):
            data = self._read(path)
            expected = blobs.get(path)
            algorithm = hashlib.sha1 if expected is None or len(expected) == 40 else hashlib.sha256
            actual = algorithm(b"blob %d\0" % len(data) + data).hexdigest()
            if actual != expected:
                differing.append(path)
        if differing:
            shown = ", ".join(differing[:5]) + (" ..." if len(differing) > 5 else "")
            raise BenchmarkError(
                f"{len(differing)} file(s) of the working tree differ from commit {self.commit}: {shown}. "
                "Read the commit itself instead (omit --worktree). On Windows a checkout with converted line "
                "ends always differs."
            )
        self.files_match_commit = True


def open_source(
    source: str | Path, commit: str | None = DEFAULT_COMMIT, *, worktree: bool = False
) -> SourceTree:
    """Open the reference repository at ``source`` without changing it.

    Default: the files of ``commit`` (any revision name) from the git objects. With ``worktree``
    the files on disk are read; if the folder is a git checkout it must be at ``commit``.
    """
    root = Path(source)
    if not root.is_dir():
        raise BenchmarkError(f"{root} is not a folder")
    git = is_git_checkout(root)
    if not worktree:
        if not git:
            raise BenchmarkError(
                f"{root} is not a git checkout; pass --worktree to read its files as they are"
            )
        if commit is None:
            raise BenchmarkError("a commit is needed to read from the git objects")
        return ArchiveTree(root, resolve_commit(root, commit))
    if not git:
        return WorkTree(root, None)
    head = resolve_commit(root, "HEAD")
    if commit is not None and resolve_commit(root, commit) != head:
        raise BenchmarkError(
            f"the checkout is at {head}, not at {resolve_commit(root, commit)} ({commit}). "
            "Omit --worktree to read that commit from the git objects, or pass --commit HEAD."
        )
    return WorkTree(root, head)


# ----------------------------------------------------------------- tables
def read_rows(tree: SourceTree, path: str, required: Iterable[str] = ()) -> list[dict[str, str]]:
    """Rows of a CSV file of the source as text; numbers are parsed where they are used."""
    reader = csv.DictReader(io.StringIO(tree.read_text(path), newline=""))
    rows = [dict(row) for row in reader]
    missing = sorted(set(required) - set(reader.fieldnames or ()))
    if missing:
        raise BenchmarkError(f"{path}: missing column(s) {', '.join(missing)}")
    return rows


def as_text(value: str | None) -> str | None:
    value = (value or "").strip()
    return value or None


def as_number(value: str | None, digits: int) -> float | None:
    """A float rounded to ``digits`` decimals; an empty cell, NaN or infinity is missing."""
    text = as_text(value)
    if text is None:
        return None
    number = float(text)
    if not math.isfinite(number):
        return None
    number = round(number, digits)
    return 0.0 if number == 0 else number


def _rounded(value: float, digits: int) -> float:
    """A computed value rounded for output, without a negative zero."""
    number = round(float(value), digits)
    return 0.0 if number == 0 else number


def as_integer(value: str | None) -> int | None:
    number = as_number(value, 6)
    if number is None:
        return None
    if number != int(number):
        raise BenchmarkError(f"expected a whole number, found {value!r}")
    return int(number)


def as_boolean(value: str | None) -> bool | None:
    text = as_text(value)
    if text is None:
        return None
    if text not in ("True", "False"):
        raise BenchmarkError(f"expected True or False, found {value!r}")
    return text == "True"


def is_spin_run(name: str) -> bool:
    """The rule of the source (``scripts/08_parse_dft.py``): the last part of the name starts with afm."""
    return "__" in name and name.rsplit("__", 1)[1].startswith("afm")


def parent_of(name: str) -> str:
    return name.rsplit("__", 1)[0]


def _run_of(name: str, start: str) -> str:
    """Row of the DFT tables that holds the solution ``start`` of a framework.

    ``fm-start`` is the run of the framework itself; ``afmbs-start`` is the run ``<name>__afmbs``.
    """
    if not start.endswith("-start"):
        raise BenchmarkError(f"{name}: unknown spin start {start!r}")
    return name if start == "fm-start" else f"{name}__{start[: -len('-start')]}"


# --------------------------------------------------------------- geometry
def read_structure(tree: SourceTree, path: str):
    """A structure file of the source as ASE atoms (CIF, or VASP POSCAR for every other name)."""
    from ase.io import read

    text = tree.read_text(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read(io.StringIO(text), format="cif" if path.endswith(".cif") else "vasp")


def cell_change(initial, final) -> tuple[float, float]:
    """(volume change in percent, largest change of a cell angle in degrees) from ``initial`` to ``final``.

    ``100 * (V_final / V_initial - 1)`` and ``max(|alpha_f - alpha_i|, |beta_f - beta_i|,
    |gamma_f - gamma_i|)``, with the cells as stored: no reduction and no change of setting. These
    are the formulas of ``scripts/08_parse_dft.py`` of the source and of ``mofsift.describe.relax``.
    """
    volume = 100.0 * (float(final.cell.volume) / float(initial.cell.volume) - 1.0)
    angles = np.abs(np.asarray(final.cell.cellpar()[3:]) - np.asarray(initial.cell.cellpar()[3:]))
    return volume, float(angles.max())


def species_order(reference_symbols: Sequence[str], grouped_symbols: Sequence[str]) -> np.ndarray | None:
    """Index into the reference for every atom of a file that groups the same atoms by element.

    The POSCAR files of the source were written from the CIF with the atoms grouped by element and
    the order inside an element kept. ``None`` when the two files do not hold the same atoms.
    """
    first_seen = list(dict.fromkeys(grouped_symbols))
    if Counter(reference_symbols) != Counter(grouped_symbols):
        return None
    rank = {symbol: position for position, symbol in enumerate(first_seen)}
    order = np.argsort([rank[s] for s in reference_symbols], kind="stable")
    if [reference_symbols[i] for i in order] != list(grouped_symbols):
        return None
    return order


def same_geometry(reference, other, tolerance: float = _GEOMETRY_TOLERANCE) -> bool:
    """Same cell lengths and angles and same fractional coordinates, atom by atom."""
    order = species_order(reference.get_chemical_symbols(), other.get_chemical_symbols())
    if order is None:
        return False
    if np.abs(np.asarray(reference.cell.cellpar()) - np.asarray(other.cell.cellpar())).max() > tolerance:
        return False
    shift = other.get_scaled_positions(wrap=False) - reference.get_scaled_positions(wrap=False)[order]
    return bool(np.abs(shift - np.round(shift)).max() <= tolerance)


def _change_record(initial, final) -> dict[str, float]:
    volume, angle = cell_change(initial, final)
    return {"volume_change_pct": round(volume, 3), "max_angle_change_deg": round(angle, 3)}


# ------------------------------------------------------------------ build
@dataclass
class Benchmark:
    """What one import produces."""

    manifest: dict[str, Any]
    geometry: dict[str, Any]
    table: list[dict[str, Any]] = field(default_factory=list)

    @property
    def frameworks(self) -> list[dict[str, Any]]:
        return self.manifest["frameworks"]


def _licence_folders(tree: SourceTree) -> list[str]:
    """The data folders the licence file releases under CC BY 4.0, as it names them."""
    text = " ".join(tree.read_text(LICENCE_FILE).split())
    found = re.search(r"Data files produced in this work \(([^)]*)\).{0,200}?CC-BY-4\.0", text)
    if not found:
        raise BenchmarkError(
            f"{LICENCE_FILE}: the sentence that releases data folders under CC-BY-4.0 was not found; "
            "the licence boundary of the benchmark cannot be established"
        )
    return [part.strip() for part in found.group(1).split(",") if part.strip()]


def licence_of(path: str, cc_by_folders: Sequence[str]) -> str:
    """Licence class of a path of the source, from the text of its licence file."""
    if any(path == folder or path.startswith(folder.rstrip("/") + "/") for folder in cc_by_folders):
        return "CC-BY-4.0"
    if any(path.startswith(folder + "/") for folder in UNNAMED_DATA_FOLDERS):
        return NOT_NAMED
    return "MIT"


def _citation(tree: SourceTree) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(tree.read_text(CITATION_FILE))
    authors = [
        " ".join(part for part in (a.get("given-names"), a.get("family-names")) if part)
        for a in data.get("authors", [])
    ]
    return {"title": data.get("title"), "authors": authors, "request": data.get("message")}


def _file_reference(tree: SourceTree, path: str, cc_by: Sequence[str]) -> dict[str, Any]:
    return {"path": path, "sha256": tree.sha256(path), "licence": licence_of(path, cc_by)}


def _dft_rows(tree: SourceTree) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Rows of the DFT tables, as (primary frameworks, spin-sensitivity runs), keyed by name."""
    rows: dict[str, dict[str, str]] = {}
    for table in dict.fromkeys(split.table for split in SPLITS):
        for row in read_rows(tree, table, RESULT_COLUMNS):
            if row["name"] in rows:
                raise BenchmarkError(f"{row['name']} appears twice in the DFT tables")
            rows[row["name"]] = {**row, "_table": table}
    for name, row in rows.items():
        # two encodings of the same fact in the source: the suffix of the name, and the absence of
        # catalogue metadata (they are copied for catalogue names only)
        if is_spin_run(name) != (as_text(row["topology"]) is None):
            raise BenchmarkError(f"{name}: the name and the metadata disagree on whether this is a spin run")
    primary = {n: r for n, r in rows.items() if not is_spin_run(n)}
    spin_runs = {n: r for n, r in rows.items() if is_spin_run(n)}
    for name, row in spin_runs.items():
        parent = primary.get(parent_of(name))
        if parent is None or parent["_table"] != row["_table"]:
            raise BenchmarkError(f"spin-sensitivity run {name} has no primary framework in {row['_table']}")
        if as_boolean(row["label_ok"]):
            raise BenchmarkError(f"spin-sensitivity run {name} is marked as a label")
    return primary, spin_runs


def _split_members(tree: SourceTree, primary: Mapping[str, Mapping[str, str]]) -> dict[str, list[dict]]:
    """Frameworks of each part of the split, in the order of the original batch files."""
    members: dict[str, list[dict]] = {}
    for split in SPLITS:
        batch = read_rows(tree, split.batch_file, ("name",))
        names = [r["name"] for r in batch]
        in_table = {
            n
            for n, r in primary.items()
            if r["_table"] == split.table and int(r["iteration"]) == split.iteration
        }
        if set(names) != in_table or len(set(names)) != len(names):
            raise BenchmarkError(
                f"{split.batch_file} and {split.table} (iteration {split.iteration}) "
                "do not hold the same frameworks"
            )
        members[split.name] = [
            {"name": r["name"], "position": i, "rank": as_integer(r.get("selection_rank"))}
            for i, r in enumerate(batch, start=1)
        ]
    pool = {r["name"] for r in read_rows(tree, POOL_RANKING, ("name",))}
    selected = {r["name"] for r in read_rows(tree, POOL_BATCH, ("name",))}
    if {m["name"] for m in members["pool_completion"]} != pool - selected:
        raise BenchmarkError(f"the pool completion is not {POOL_RANKING} minus the batch of iteration 2")
    if sum(len(v) for v in members.values()) != len(primary):
        raise BenchmarkError("a primary framework belongs to no part of the split")
    return members


def _spin_solutions(
    tree: SourceTree, primary: Mapping[str, Any], spin_runs: Mapping[str, Mapping[str, str]]
) -> dict[str, list[dict[str, Any]]]:
    """Electronic solutions per framework, as the spin tables give them, checked against the DFT tables."""
    solutions: dict[str, list[dict[str, Any]]] = {}
    for table in SPIN_TABLES:
        for row in read_rows(tree, table, ("name", "start", "energy_eV", "gap_eV", "scf_converged")):
            if row["name"] not in primary:
                raise BenchmarkError(f"{table} names {row['name']}, which is not a primary framework")
            solutions.setdefault(row["name"], []).append(
                {
                    "start": row["start"],
                    "run_id": _run_of(row["name"], row["start"]),
                    "energy_eV": as_number(row["energy_eV"], 8),
                    "gap_eV": as_number(row["gap_eV"], 6),
                    "mag_sum_abs_metal_muB": as_number(row.get("mag_sum_abs_metal"), 6),
                    "total_magnetization_muB": as_number(row.get("total_magnetization"), 7),
                    "scf_converged": as_boolean(row["scf_converged"]),
                }
            )
    siblings = [s for found in solutions.values() for s in found if s["start"] != "fm-start"]
    if {s["run_id"] for s in siblings} != set(spin_runs) or len(siblings) != len(spin_runs):
        odd = sorted({s["run_id"] for s in siblings} ^ set(spin_runs))
        raise BenchmarkError(f"the spin tables and the DFT tables list different spin runs: {', '.join(odd)}")
    for solution in siblings:
        row = spin_runs[solution["run_id"]]
        same_gap = as_number(row["gap_eV"], 6) == solution["gap_eV"]
        if not same_gap or as_number(row["energy_eV"], 8) != solution["energy_eV"]:
            raise BenchmarkError(
                f"{solution['run_id']}: the spin table and the DFT table give different values"
            )
    return solutions


def _jobs(tree: SourceTree, primary: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Jobs of the compute logs per primary framework; a job of a spin-run folder goes to its framework."""
    jobs: dict[str, list[dict[str, Any]]] = {name: [] for name in primary}
    for log in COMPUTE_LOGS:
        for row in read_rows(tree, log, ("structure", "cluster", "wall_h", "core_h", "state")):
            spin_run = is_spin_run(row["structure"])
            owner = parent_of(row["structure"]) if spin_run else row["structure"]
            if owner not in jobs:
                raise BenchmarkError(f"{log}: job {row.get('job_id')} belongs to no primary framework")
            jobs[owner].append(
                {
                    "state": row["state"],
                    "cluster": row["cluster"],
                    "core_h": float(row["core_h"]),
                    "wall_h": float(row["wall_h"]),
                    "spin_run": spin_run,
                }
            )
    return jobs


def _cost(jobs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Cost of one framework: every job counts, whatever its end state."""
    if not jobs:
        return None
    return {
        "unit": "core-hours (cores x wall-clock hours, as in the compute logs)",
        "core_h": round(sum(j["core_h"] for j in jobs), 1),
        "wall_h": round(sum(j["wall_h"] for j in jobs), 2),
        "n_jobs": len(jobs),
        "jobs_by_state": dict(sorted(Counter(j["state"] for j in jobs).items())),
        "clusters": sorted({j["cluster"] for j in jobs}),
        "core_h_in_spin_run_folders": round(sum(j["core_h"] for j in jobs if j["spin_run"]), 1),
    }


def _label(name: str, row: Mapping[str, str], own: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The accepted gap of a framework and the run it comes from; all empty when there is no label."""
    accepted = bool(as_boolean(row["label_ok"]))
    spin_solution = as_text(row["spin_solution"])
    gap = as_number(row["gap_eV"], 6)
    run_id, run_kind = name, "primary"
    if accepted and gap is None:
        raise BenchmarkError(f"{name}: accepted label without a gap")
    if accepted and spin_solution not in (None, "fm-start"):
        # the label is the gap of a spin-sensitivity run: say which one, and check that it is
        run_id, run_kind = _run_of(name, spin_solution), "sibling"
        match = [s for s in own if s["run_id"] == run_id]
        if len(match) != 1 or match[0]["gap_eV"] != gap:
            raise BenchmarkError(f"{name}: the accepted gap is not the gap of the run {spin_solution}")

    def kept(value: Any) -> Any:
        return value if accepted else None

    return {
        "accepted": accepted,
        "gap_eV": kept(gap),
        "unit": "eV",
        "run_id": kept(run_id),
        "run_kind": kept(run_kind),
        "start": kept(spin_solution),
        "is_direct": kept(as_boolean(row["is_direct"])),
        "vbm_eV": kept(as_number(row["vbm_eV"], 6)),
        "cbm_eV": kept(as_number(row["cbm_eV"], 6)),
        "energy_eV": kept(as_number(row["energy_eV"], 8)),
        "total_magnetization_muB": kept(as_number(row["total_magnetization"], 7)),
        "mag_sum_abs_metal_muB": kept(as_number(row["mag_sum_abs_metal"], 6)),
        "reasons": as_text(row["label_reasons"]),
        "rejected_gap_eV": None if accepted else gap,
    }


def _spin_summary(name: str, row: Mapping[str, str], own: list[dict[str, Any]], label: Mapping) -> dict:
    """Mark the accepted solution, add energy differences, and summarise the solutions of a framework."""
    fm = next((s for s in own if s["start"] == "fm-start"), None)
    for solution in own:
        solution["accepted"] = bool(label["accepted"]) and solution["run_id"] == label["run_id"]
        comparable = fm is not None and fm["scf_converged"] and solution["scf_converged"]
        solution["energy_minus_fm_start_eV"] = (
            _rounded(solution["energy_eV"] - fm["energy_eV"], 6) if comparable else None
        )
    converged = [s["gap_eV"] for s in own if s["scf_converged"]]
    recorded = as_text(row.get("spin_solutions_gap_range_eV"))
    if recorded is not None:
        low, _, high = recorded.partition("-")
        if not converged or max(abs(float(low) - min(converged)), abs(float(high) - max(converged))) > 6e-4:
            raise BenchmarkError(f"{name}: gap range {recorded} is not the range of the spin table")
    return {
        "source_spin_solution": as_text(row["spin_solution"]),
        "n_solutions": len(own),
        "n_converged": len(converged),
        "unconverged_starts": [s["start"] for s in own if not s["scf_converged"]],
        "gap_min_eV": min(converged) if converged else None,
        "gap_max_eV": max(converged) if converged else None,
        "gap_range_eV": _rounded(max(converged) - min(converged), 6) if converged else None,
        "gap_fm_start_eV": as_number(row["gap_fm_start_eV"], 6),
        "energy_accepted_minus_fm_start_eV": as_number(row["spin_solutions_dE_eV"], 6),
    }


def _convergence(row: Mapping[str, str]) -> dict[str, Any]:
    return {
        "status": "accepted" if as_boolean(row["label_ok"]) else "no_label",
        "relaxation_converged_ionic": as_boolean(row["relax_converged_ionic"]),
        "relaxation_converged_electronic": as_boolean(row["relax_converged_electronic"]),
        "relaxation_stopped_by_hand": as_boolean(row["relax_stopped"]),
        "relaxation_ionic_steps": as_integer(row["relax_ionic_steps"]),
        "relaxation_fmax_final_eV_per_A": as_number(row["relax_fmax_final"], 3),
        "relaxation_scf_checked_by_static": as_boolean(row.get("relax_scf_checked_by_static")),
        "static_converged_electronic": as_boolean(row["static_converged_electronic"]),
        "static_fmax_eV_per_A": as_number(row["static_fmax"], 3),
        "final_structure_qc_passed": as_boolean(row["final_qc_passed"]),
    }


def _failure(
    row: Mapping[str, str], excluded: Mapping[str, Mapping[str, str]], jobs: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Failure class of a primary framework without a label, from two records of the source.

    The class follows from the outcome category the authors recorded (``OUTCOME_CLASS``). It is
    accepted only when a second record agrees: the reasons of the DFT table for a structural or an
    electronic failure, the end states of the jobs for a wall-time exclusion.
    """
    name, reasons = row["name"], as_text(row["label_reasons"]) or ""
    if name not in excluded:
        raise BenchmarkError(f"{name} has no accepted label and no row in {EXCLUDED_TABLE}")
    outcome = as_text(excluded[name].get("outcome"))
    kind = OUTCOME_CLASS.get(outcome or "", OTHER)
    lowered = reasons.lower()
    if kind == STRUCTURAL and not ("framework collapse" in lowered or "framework shear" in lowered):
        raise BenchmarkError(f"{name}: outcome {outcome!r}, but label_reasons name no collapse or shear")
    if kind == ELECTRONIC and not ("scf" in lowered or "unstable relaxation" in lowered):
        raise BenchmarkError(
            f"{name}: outcome {outcome!r}, but label_reasons name no SCF or stability failure"
        )
    if kind == WALLTIME:
        states = {job["state"] for job in jobs}
        if "relaxation not converged" not in lowered or states != {"TIMEOUT"}:
            raise BenchmarkError(
                f"{name}: outcome {outcome!r}, but the compute log does not show only jobs that "
                f"reached the wall time (states: {sorted(states)})"
            )
    return {
        "class": kind,
        "source_outcome": outcome,
        "reason": reasons or None,
        "cost_exclusion_noted": "excluded for cost" in lowered,
    }


def _start_class(tree: SourceTree, name: str, start_path: str, assembled) -> tuple[str, str | None]:
    """Which geometry a DFT relaxation started from, and how that was established."""
    prerelaxed_path = f"data/prerelaxed/{name}.vasp"
    has_prerelaxed = tree.exists(prerelaxed_path)
    if has_prerelaxed and tree.sha256(start_path) == tree.sha256(prerelaxed_path):
        return PRERELAXED, "the start file has the SHA-256 of the pre-relaxed file"
    start = read_structure(tree, start_path)
    if same_geometry(assembled, start):
        return AS_ASSEMBLED, "cell and fractional coordinates of the start file equal the as-assembled CIF"
    if has_prerelaxed and same_geometry(read_structure(tree, prerelaxed_path), start):
        return PRERELAXED, "cell and fractional coordinates of the start file equal the pre-relaxed file"
    return UNDETERMINED, None


def _geometry(
    tree: SourceTree, name: str, run: str, row: Mapping[str, str], cc_by: Sequence[str]
) -> dict[str, Any]:
    """References to the structure files of a framework: path, checksum and licence class, no content."""
    cif_path, prerelaxed_path = f"data/catalogue/cifs/{name}.cif", f"data/prerelaxed/{name}.vasp"
    start_path, final_path = f"{run}/relax/POSCAR", f"{run}/relax/CONTCAR"
    if not tree.exists(start_path):
        raise BenchmarkError(f"{name}: no DFT input {start_path}")
    assembled = read_structure(tree, cif_path)
    started_from, evidence = _start_class(tree, name, start_path, assembled)
    earlier = [
        {**_file_reference(tree, path, cc_by), "started_from": _start_class(tree, name, path, assembled)[0]}
        for path in tree.list(run)
        if re.fullmatch(re.escape(run) + r"/attempt\d+/relax/POSCAR", path)
    ]
    return {
        "as_assembled": _file_reference(tree, cif_path, cc_by),
        "prerelaxed": _file_reference(tree, prerelaxed_path, cc_by) if tree.exists(prerelaxed_path) else None,
        "dft_start": {
            **_file_reference(tree, start_path, cc_by),
            "started_from": started_from,
            "evidence": evidence,
        },
        "dft_earlier_attempts": earlier,
        "dft_final": _file_reference(tree, final_path, cc_by) if tree.exists(final_path) else None,
        "change_recorded_in_source": {
            "reference": "as-assembled CIF",
            "volume_change_pct": as_number(row["vol_change_pct"], 1),
            "max_angle_change_deg": as_number(row["max_angle_change_deg"], 1),
        },
    }


def _geometry_changes(
    tree: SourceTree, name: str, geometry: Mapping[str, Any], prerelax_log: Mapping[str, Mapping[str, str]]
) -> dict[str, Any]:
    """Volume and angle changes computed from the structure files, checked against the source tables."""
    assembled = read_structure(tree, geometry["as_assembled"]["path"])
    out: dict[str, Any] = {
        "id": name,
        "dft_started_from": geometry["dft_start"]["started_from"],
        "prerelaxed_vs_as_assembled": None,
        "dft_final_vs_as_assembled": None,
        "dft_final_vs_dft_start": None,
        "earlier_attempts": [],
    }
    if geometry["prerelaxed"] is not None:
        change = _change_record(assembled, read_structure(tree, geometry["prerelaxed"]["path"]))
        logged = as_number(prerelax_log.get(name, {}).get("vol_change_pct"), 2)
        if logged is None:
            raise BenchmarkError(f"{name}: pre-relaxed structure without a row in {PRERELAX_LOG}")
        if abs(logged - change["volume_change_pct"]) > 0.02:
            raise BenchmarkError(f"{name}: {PRERELAX_LOG} gives another volume change than the files")
        out["prerelaxed_vs_as_assembled"] = change
    if geometry["dft_final"] is not None:
        final = read_structure(tree, geometry["dft_final"]["path"])
        change = _change_record(assembled, final)
        noted = geometry["change_recorded_in_source"]
        for key in ("volume_change_pct", "max_angle_change_deg"):
            if noted[key] is not None and abs(noted[key] - change[key]) > 0.06:
                raise BenchmarkError(
                    f"{name}: {key} of the final structure is not the value of the DFT table"
                )
        out["dft_final_vs_as_assembled"] = change
        out["dft_final_vs_dft_start"] = _change_record(
            read_structure(tree, geometry["dft_start"]["path"]), final
        )
    for attempt in geometry["dft_earlier_attempts"]:
        last = attempt["path"][: -len("POSCAR")] + "CONTCAR"
        has_last = tree.exists(last)
        out["earlier_attempts"].append(
            {
                "start": attempt["path"],
                "started_from": attempt["started_from"],
                "final": last if has_last else None,
                "final_vs_as_assembled": (
                    _change_record(assembled, read_structure(tree, last)) if has_last else None
                ),
            }
        )
    return out


def _framework(
    name: str, split: Split, member: Mapping[str, Any], row: Mapping[str, str], meta: Mapping
) -> dict:
    """Identity and design of a framework, from the catalogue; checked against the DFT table."""
    design = f"{meta['topology']}__{meta['metal']}-{meta['node_id']}__{meta['linker_label']}"
    if design != name:
        raise BenchmarkError(f"{name}: the catalogue describes {design}")
    for column in ("topology", "metal", "node_id", "node_family", "linker_label", "substituent"):
        if row[column] != meta[column]:
            raise BenchmarkError(f"{name}: {column} differs between {row['_table']} and {CATALOGUE}")
    return {
        "id": name,
        "split": split.name,
        "iteration": split.iteration,
        "batch_position": member["position"],
        "selection_rank": member["rank"],
        "topology": meta["topology"],
        "metal": meta["metal"],
        "metal_oxidation_state_declared": as_integer(meta.get("metal_ox_state")),
        "open_shell_metal": as_boolean(meta.get("open_shell")),
        "node_block": meta["node_id"],
        "node_family": meta["node_family"],
        "linker": meta["linker_label"],
        "linker_block": meta["edge_id"],
        "linker_family": as_text(meta.get("linker_family")),
        "substituent": as_text(meta.get("substituent")),
        "n_rings": as_integer(meta.get("n_rings")),
        "formula": as_text(meta.get("formula")),
        "n_atoms": as_integer(meta.get("n_atoms")),
        "source_table": row["_table"],
    }


def _counts(frameworks: Sequence[Mapping[str, Any]], spin_runs: Iterable[str]) -> dict[str, Any]:
    accepted = [f for f in frameworks if f["label"]["accepted"]]
    failures = [f for f in frameworks if f["failure"] is not None]
    split_of = {f["id"]: f["split"] for f in frameworks}
    runs_by_split = Counter(split_of[parent_of(run)] for run in spin_runs)
    names = [split.name for split in SPLITS]
    return {
        "primary_frameworks": len(frameworks),
        "accepted_labels": len(accepted),
        "primary_without_label": len(failures),
        "spin_sensitivity_runs": sum(runs_by_split.values()),
        "labels_from_sibling_run": sum(f["label"]["run_kind"] == "sibling" for f in accepted),
        "split_sizes": {n: sum(f["split"] == n for f in frameworks) for n in names},
        "accepted_by_split": {n: sum(f["split"] == n for f in accepted) for n in names},
        "spin_runs_by_split": {n: runs_by_split.get(n, 0) for n in names},
        "frameworks_with_spin_runs": sum(f["spin"]["n_solutions"] > 1 for f in frameworks),
        "failure_classes": {k: sum(f["failure"]["class"] == k for f in failures) for k in FAILURE_CLASSES},
        "dft_started_from": {
            k: sum(f["geometry"]["dft_start"]["started_from"] == k for f in frameworks)
            for k in (AS_ASSEMBLED, PRERELAXED, UNDETERMINED)
        },
        "with_prerelaxed_structure": sum(f["geometry"]["prerelaxed"] is not None for f in frameworks),
        "with_final_dft_structure": sum(f["geometry"]["dft_final"] is not None for f in frameworks),
    }


def _check_counts(found: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    wrong = [
        f"{key}: found {found.get(key)!r}, expected {value!r}"
        for key, value in expected.items()
        if found.get(key) != value
    ]
    if wrong:
        raise BenchmarkError(
            "the source does not hold the data set the benchmark is defined by:\n  " + "\n  ".join(wrong)
        )


def _cost_totals(frameworks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def total(selection: Iterable[Mapping[str, Any]]) -> float:
        return round(float(sum(f["cost"]["core_h"] for f in selection if f["cost"] is not None)), 1)

    failures = [f for f in frameworks if f["failure"] is not None]
    return {
        "unit": "core-hours",
        "all_frameworks": total(frameworks),
        "frameworks_with_label": total(f for f in frameworks if f["label"]["accepted"]),
        "frameworks_without_label": total(failures),
        "by_split": {s.name: total(f for f in frameworks if f["split"] == s.name) for s in SPLITS},
        "by_failure_class": {
            k: total(f for f in failures if f["failure"]["class"] == k) for k in FAILURE_CLASSES
        },
    }


TABLE_FILES = tuple(
    sorted(
        {
            RESULTS_TABLE,
            POOL_RESULTS_TABLE,
            *SPIN_TABLES,
            *COMPUTE_LOGS,
            CATALOGUE,
            EXCLUDED_TABLE,
            POOL_RANKING,
            *(split.batch_file for split in SPLITS),
            PRERELAX_LOG,
            LICENCE_FILE,
            CITATION_FILE,
        }
    )
)
"""The files of the source whose content an import reads (structure files are listed per framework)."""

_CHANGES = (
    "Values were selected from the tables listed in `files`, renamed, rounded and joined per framework. "
    "Added: the failure class, the relation between a label and the run it comes from, energy differences "
    "between spin solutions, gap ranges, sums of core-hours, and which geometry a DFT relaxation started "
    "from. Files in folders that the licence file does not name are referenced by path and SHA-256 only."
)


def build(tree: SourceTree, expected: Mapping[str, Any] | None = None) -> Benchmark:
    """Read the source, verify it and assemble the manifest, the table and the geometry file.

    ``expected`` holds the counts the result must have (default: those of the benchmark). The
    import stops with ``BenchmarkError`` when a count differs or the tables contradict each other.
    """
    expected = EXPECTED if expected is None else expected
    cc_by = _licence_folders(tree)
    primary, spin_runs = _dft_rows(tree)
    members = _split_members(tree, primary)
    solutions = _spin_solutions(tree, primary, spin_runs)
    jobs = _jobs(tree, primary)
    catalogue = {
        r["name"]: r for r in read_rows(tree, CATALOGUE, ("name", "node_family", "node_id", "edge_id"))
    }
    excluded = {r["name"]: r for r in read_rows(tree, EXCLUDED_TABLE, ("name", "outcome"))}
    prerelax_log = {r["name"]: r for r in read_rows(tree, PRERELAX_LOG, ("name", "vol_change_pct"))}

    frameworks: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    for split in SPLITS:
        for member in members[split.name]:
            name = member["name"]
            row = primary[name]
            if name not in catalogue:
                raise BenchmarkError(f"{name} is not in {CATALOGUE}")
            record = _framework(name, split, member, row, catalogue[name])
            own = solutions.get(name, [])
            label = _label(name, row, own)
            spin = _spin_summary(name, row, own, label)
            geometry = _geometry(tree, name, f"{split.run_folder}/{name}", row, cc_by)
            failure = None if label["accepted"] else _failure(row, excluded, jobs[name])
            cost = _cost(jobs[name])
            if failure is not None and cost is not None:
                listed = as_number(excluded[name].get("core_h"), 1)
                if listed is not None and abs(listed - cost["core_h"]) > 0.05:
                    raise BenchmarkError(
                        f"{name}: {EXCLUDED_TABLE} gives {listed} core-h, the compute logs {cost['core_h']}"
                    )
            record.update(
                geometry=geometry,
                label=label,
                convergence=_convergence(row),
                magnetic_solutions=own,
                spin=spin,
                failure=failure,
                cost=cost,
            )
            frameworks.append(record)
            changes.append(_geometry_changes(tree, name, geometry, prerelax_log))

    counts = _counts(frameworks, spin_runs)
    _check_counts(counts, expected)
    citation = _citation(tree)
    readme = tree.read_text(README_FILE) if tree.exists(README_FILE) else ""
    files = [
        {**_file_reference(tree, path, cc_by), "bytes": len(tree.read_bytes(path))} for path in TABLE_FILES
    ]
    if isinstance(tree, WorkTree):
        tree.check_against_commit()  # after the last read: every file used is compared

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": {
            "name": BENCHMARK_NAME,
            "name_status": "provisional",
            "description": (
                "DFT (PBE-D3(BJ)) calculations of 45 hypothetical metal-organic frameworks, selected in "
                "three iterations and in the completion of the pool of the third; 36 accepted labels."
            ),
            "generated_by": "benchmarks/mof45/import_mof45.py",
        },
        "source": tree.describe(),
        "attribution": {
            "title": citation["title"],
            "authors": citation["authors"],
            "citation_request": citation["request"],
            "repository": REPOSITORY,
            "raw_outputs_doi": RAW_OUTPUTS_DOI if RAW_OUTPUTS_DOI in readme else None,
            "licence_of_data": "CC-BY-4.0",
            "folders_under_cc_by": cc_by,
            "licence_of_code": "MIT",
            "folders_not_named_in_licence_file": list(UNNAMED_DATA_FOLDERS),
            "changes": _CHANGES,
        },
        "counts": counts,
        "cost_totals": _cost_totals(frameworks),
        "files": files,
        "frameworks": frameworks,
    }
    compared = sum(
        c["dft_final_vs_as_assembled"] is not None
        and f["geometry"]["change_recorded_in_source"]["volume_change_pct"] is not None
        for c, f in zip(changes, frameworks, strict=True)
    )
    geometry_file = {
        "schema_version": SCHEMA_VERSION,
        "note": (
            "Generated by benchmarks/mof45/import_mof45.py; not committed to mofsift. The numbers are "
            "computed from structure files, some of them in folders that the licence file of the source "
            "does not name."
        ),
        "source": manifest["source"],
        "formula": {
            "volume_change_pct": "100 * (V_final / V_initial - 1)",
            "max_angle_change_deg": "max over alpha, beta, gamma of |angle_final - angle_initial|",
            "cells": "as stored in the files; no reduction, no change of setting",
        },
        "agreement_with_source_tables": {
            "n_final_structures_compared": compared,
            "largest_accepted_difference": "0.06 (the tables are rounded to one decimal)",
        },
        "frameworks": changes,
    }
    return Benchmark(manifest, geometry_file, flat_table(frameworks))


# ----------------------------------------------------------------- output
TABLE_COLUMNS = (
    "id",
    "split",
    "iteration",
    "batch_position",
    "topology",
    "metal",
    "open_shell_metal",
    "node_block",
    "node_family",
    "linker",
    "linker_block",
    "linker_family",
    "substituent",
    "n_rings",
    "formula",
    "n_atoms",
    "dft_started_from",
    "prerelaxed_structure",
    "final_dft_structure",
    "label_accepted",
    "gap_eV",
    "gap_run_id",
    "gap_run_kind",
    "n_magnetic_solutions",
    "n_magnetic_solutions_converged",
    "gap_min_eV",
    "gap_max_eV",
    "failure_class",
    "core_h",
    "n_jobs",
    "as_assembled_path",
    "as_assembled_sha256",
)


def flat_table(frameworks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One flat row per framework; a missing value is ``None`` (an empty cell in the CSV file)."""
    table = []
    for f in frameworks:
        geometry, label = f["geometry"], f["label"]
        table.append(
            {
                **{key: f[key] for key in TABLE_COLUMNS[:16]},
                "dft_started_from": geometry["dft_start"]["started_from"],
                "prerelaxed_structure": geometry["prerelaxed"] is not None,
                "final_dft_structure": geometry["dft_final"] is not None,
                "label_accepted": label["accepted"],
                "gap_eV": label["gap_eV"],
                "gap_run_id": label["run_id"],
                "gap_run_kind": label["run_kind"],
                "n_magnetic_solutions": f["spin"]["n_solutions"],
                "n_magnetic_solutions_converged": f["spin"]["n_converged"],
                "gap_min_eV": f["spin"]["gap_min_eV"],
                "gap_max_eV": f["spin"]["gap_max_eV"],
                "failure_class": f["failure"]["class"] if f["failure"] else None,
                "core_h": f["cost"]["core_h"] if f["cost"] else None,
                "n_jobs": f["cost"]["n_jobs"] if f["cost"] else None,
                "as_assembled_path": geometry["as_assembled"]["path"],
                "as_assembled_sha256": geometry["as_assembled"]["sha256"],
            }
        )
    return table


def to_json(data: Any) -> str:
    """The one way a file of the benchmark is serialised: the same data give the same bytes."""
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def to_csv(table: Sequence[Mapping[str, Any]], columns: Sequence[str] = TABLE_COLUMNS) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return "true" if value else "false"
        return repr(value) if isinstance(value, float) else str(value)

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in table:
        writer.writerow([cell(row[column]) for column in columns])
    return buffer.getvalue()


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    """Check a manifest against ``manifest.schema.json``."""
    import jsonschema

    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(manifest), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        where = "/".join(str(part) for part in first.path)
        raise BenchmarkError(
            f"the manifest does not follow its schema at {where or 'the top level'}: {first.message}"
        )


def load_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """The committed manifest (default) or another one, checked against the schema."""
    manifest = json.loads(Path(path or HERE / MANIFEST_NAME).read_text(encoding="utf-8"))
    validate_manifest(manifest)
    return manifest


def outputs(benchmark: Benchmark) -> dict[str, str]:
    """File name -> content of everything an import writes."""
    validate_manifest(benchmark.manifest)
    return {
        MANIFEST_NAME: to_json(benchmark.manifest),
        TABLE_NAME: to_csv(benchmark.table),
        GEOMETRY_NAME: to_json(benchmark.geometry),
    }


COMMITTED = (MANIFEST_NAME, TABLE_NAME)
"""The outputs that are committed to mofsift; the geometry file is not."""


def counts_table(manifest: Mapping[str, Any]) -> str:
    """The counts of a manifest as a Markdown table (quoted by the documentation, checked by a test)."""
    counts = manifest["counts"]
    names = {
        "iteration_0": "Iteration 0",
        "iteration_1": "Iteration 1",
        "iteration_2": "Iteration 2",
        "pool_completion": "Pool completion",
    }
    lines = [
        "| Part of the split | Primary frameworks | Accepted labels | Without a label | Spin runs |",
        "|---|---|---|---|---|",
    ]
    for key, title in names.items():
        size, accepted = counts["split_sizes"][key], counts["accepted_by_split"][key]
        lines.append(
            f"| {title} | {size} | {accepted} | {size - accepted} | {counts['spin_runs_by_split'][key]} |"
        )
    lines.append(
        f"| **Total** | **{counts['primary_frameworks']}** | **{counts['accepted_labels']}** | "
        f"**{counts['primary_without_label']}** | **{counts['spin_sensitivity_runs']}** |"
    )
    return "\n".join(lines)


def write_outputs(benchmark: Benchmark, out: str | Path) -> list[Path]:
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, content in outputs(benchmark).items():
        target = folder / name
        target.write_text(content, encoding="utf-8", newline="\n")
        written.append(target)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import the MOF45 benchmark from a checkout of MOF_3D_Generator."
    )
    parser.add_argument("--source", required=True, help="local checkout of the reference repository")
    parser.add_argument(
        "--commit",
        default=DEFAULT_COMMIT,
        help="commit, tag or branch to read (default: tag v1.1, %(default)s)",
    )
    parser.add_argument(
        "--worktree",
        action="store_true",
        help="read the checked-out files instead of the git objects; the checkout must be at --commit",
    )
    parser.add_argument(
        "--out", required=True, help="folder for manifest.json, frameworks.csv, geometry_changes.json"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; fail if manifest.json or frameworks.csv in --out differ from a new import",
    )
    args = parser.parse_args(argv)
    try:
        tree = open_source(args.source, args.commit, worktree=args.worktree)
        benchmark = build(tree)
        files = outputs(benchmark)
    except BenchmarkError as err:
        print(f"import_mof45: {err}", file=sys.stderr)
        return 1
    source, counts = benchmark.manifest["source"], benchmark.manifest["counts"]
    print(f"source: {args.source}")
    print(f"commit read: {source['commit']} ({source['read_from']})")
    print(
        f"verified: {counts['primary_frameworks']} primary frameworks, "
        f"{counts['accepted_labels']} accepted labels, {counts['primary_without_label']} without a label, "
        f"{counts['spin_sensitivity_runs']} spin-sensitivity runs "
        f"({counts['labels_from_sibling_run']} labels come from such a run)"
    )
    if args.check:
        stale = [
            name
            for name in COMMITTED
            if not (Path(args.out) / name).is_file()
            or (Path(args.out) / name).read_bytes() != files[name].encode("utf-8")
        ]
        if stale:
            print(f"import_mof45: differs from a new import: {', '.join(stale)}", file=sys.stderr)
            return 1
        print(f"{', '.join(COMMITTED)} in {args.out} are identical to a new import")
        return 0
    for path in write_outputs(benchmark, args.out):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
