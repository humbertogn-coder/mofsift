#!/usr/bin/env python3
"""Prepare the input of the electronic benchmark: structures, a mofsift config and the ID mapping.

    python benchmarks/mof45/prepare_xtb_benchmark.py --source /path/to/MOF_3D_Generator --out DIR

For each geometry asked for, the script writes a folder ``DIR/<geometry>/`` with

``cifs/<benchmark id>.cif``
    the structures of the 45 primary frameworks, read from one commit of the reference repository;
``mofsift.yaml``
    a config with ``generate.source: cifs`` that describes every structure with xTB and nothing
    else (no relaxation, no pore geometry, no filter by the structural checks);
``id_map.csv``
    record ID of mofsift, benchmark identifier and geometry of every structure, the join key of
    ``xtb_benchmark.py``.

Geometries:

``as_assembled``
    The CIF built by PORMAKE, byte for byte as in the source (``data/catalogue/cifs``, CC BY 4.0).
``prerelaxed_chgnet``
    The archived CHGNet structure (``data/prerelaxed``), converted from POSCAR to CIF with ASE. The
    licence file of the source does not name that folder: the converted files are working copies
    on the user's disk and must not be redistributed. One framework has no such structure.

Nothing is computed here, and nothing written here is committed to mofsift. The record ID of a
structure read from a file is a hash of the file, so the mapping is valid only for the files of
this folder; run the script again rather than editing them.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import import_mof45 as source

AS_ASSEMBLED, PRERELAXED = "as_assembled", "prerelaxed_chgnet"
GEOMETRIES = (AS_ASSEMBLED, PRERELAXED)
CONFIG_NAME, MAPPING_NAME, CIF_FOLDER = "mofsift.yaml", "id_map.csv", "cifs"
MAPPING_COLUMNS = ("record_id", "benchmark_id", "geometry", "source_path", "source_sha256")

_CONFIG = """\
# Electronic benchmark MOF45, geometry: {geometry}.
# Written by benchmarks/mof45/prepare_xtb_benchmark.py from commit {commit} of MOF_3D_Generator.
#   mofsift generate {config} && mofsift qc {config} && mofsift describe {config}
project: mof45_{geometry}
workdir: work
generate:
  source: cifs
  cif_dir: {cifs}
describe:
  only_qc_passed: false     # a benchmark describes every structure; qc_pass stays in the table
  relax:
    enabled: false          # the geometry is the one of the files
  geometry:
    enabled: false
  xtb:
    enabled: true
    on_missing: error
    method: {method}
    spin: {spin}
    max_atoms: {max_atoms}          # the largest structure of the benchmark, so that none is skipped
"""


def config_text(geometry: str, commit: str | None, *, method: str, spin: str, max_atoms: int) -> str:
    return _CONFIG.format(
        geometry=geometry,
        commit=commit or "unknown",
        config=CONFIG_NAME,
        cifs=CIF_FOLDER,
        method=method,
        spin=spin,
        max_atoms=max_atoms,
    )


def _as_cif(tree: source.SourceTree, path: str) -> bytes:
    """A POSCAR of the source as CIF text (ASE writer; cell and positions as in the file)."""
    from ase.io import write

    atoms = source.read_structure(tree, path)
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "structure.cif"
        write(str(target), atoms, format="cif")
        return target.read_bytes()


def prepare(
    tree: source.SourceTree,
    out: str | Path,
    geometries: Sequence[str] = (AS_ASSEMBLED,),
    *,
    method: str = "GFN1-xTB",
    spin: str = "high_spin",
    expected: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Write the folders and return the mapping rows per geometry."""
    import yaml

    from mofsift.config import parse_config
    from mofsift.ids import file_record_id

    frameworks = source.build(tree, expected).frameworks
    commit = tree.commit
    written: dict[str, list[dict[str, str]]] = {}
    for geometry in geometries:
        if geometry not in GEOMETRIES:
            raise source.BenchmarkError(f"unknown geometry {geometry!r}; choose from {', '.join(GEOMETRIES)}")
        folder = Path(out) / geometry
        (folder / CIF_FOLDER).mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str]] = []
        sizes: list[int] = []
        for framework in frameworks:
            key = "as_assembled" if geometry == AS_ASSEMBLED else "prerelaxed"
            reference = framework["geometry"][key]
            if reference is None:
                continue  # no archived structure of this geometry: the framework is absent, not replaced
            path = reference["path"]
            content = tree.read_bytes(path) if geometry == AS_ASSEMBLED else _as_cif(tree, path)
            (folder / CIF_FOLDER / f"{framework['id']}.cif").write_bytes(content)
            sizes.append(framework["n_atoms"] or 0)
            rows.append(
                {
                    "record_id": file_record_id(content),
                    "benchmark_id": framework["id"],
                    "geometry": geometry,
                    "source_path": path,
                    "source_sha256": reference["sha256"],
                }
            )
        if len({row["record_id"] for row in rows}) != len(rows):
            raise source.BenchmarkError(f"{geometry}: two frameworks have identical structure files")
        text = config_text(geometry, commit, method=method, spin=spin, max_atoms=max(sizes))
        parse_config(
            yaml.safe_load(text), source=f"{geometry}/{CONFIG_NAME}"
        )  # fail here, not on the cluster
        (folder / CONFIG_NAME).write_text(text, encoding="utf-8", newline="\n")
        (folder / MAPPING_NAME).write_text(
            source.to_csv(rows, MAPPING_COLUMNS), encoding="utf-8", newline="\n"
        )
        written[geometry] = rows
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the input of the electronic benchmark of MOF45.")
    parser.add_argument("--source", required=True, help="local checkout of the reference repository")
    parser.add_argument(
        "--commit", default=source.DEFAULT_COMMIT, help="commit, tag or branch to read (default: tag v1.1)"
    )
    parser.add_argument(
        "--worktree", action="store_true", help="read the checked-out files instead of the git objects"
    )
    parser.add_argument("--out", required=True, help="folder to write; one sub-folder per geometry")
    parser.add_argument("--geometry", nargs="+", choices=GEOMETRIES, default=[AS_ASSEMBLED])
    parser.add_argument("--method", choices=("GFN1-xTB", "GFN2-xTB"), default="GFN1-xTB")
    parser.add_argument("--spin", choices=("high_spin", "low_spin"), default="high_spin")
    args = parser.parse_args(argv)
    try:
        tree = source.open_source(args.source, args.commit, worktree=args.worktree)
        written = prepare(tree, args.out, args.geometry, method=args.method, spin=args.spin)
    except source.BenchmarkError as err:
        print(f"prepare_xtb_benchmark: {err}", file=sys.stderr)
        return 1
    print(f"commit read: {tree.commit} ({tree.read_from})")
    for geometry, rows in written.items():
        folder = Path(args.out) / geometry
        print(f"{geometry}: {len(rows)} structures in {folder / CIF_FOLDER}, {CONFIG_NAME}, {MAPPING_NAME}")
    steps = " && ".join(f"mofsift {stage} {CONFIG_NAME}" for stage in ("generate", "qc", "describe"))
    print(f"next, in each folder: {steps}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
