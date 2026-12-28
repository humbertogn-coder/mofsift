#!/usr/bin/env python3
"""What does a relaxation with an interatomic potential add on MOF45, and for which task?

    python benchmarks/mof45/relaxation_value.py prepare --source /path/to/MOF_3D_Generator --out DIR
    python benchmarks/mof45/relaxation_value.py run --out DIR                # hours on two cores
    python benchmarks/mof45/relaxation_value.py analyse --out DIR --write docs/data

``prepare`` writes the structures and the outcomes; ``run`` computes with ``mofsift.screen``, and
everything it computes is stored and reused; ``analyse`` reads the results and nothing else.

Protocol, fixed before any number was looked at: every potential starts from the same file, the
structure as assembled (``data/catalogue/cifs``); FIRE, 0.05 eV/angstrom, at most 1500 steps, atoms
and cell. The DFT geometry is used for the evaluation only and enters no relaxation of the main
comparison. The limits of ``relax_pass`` are the defaults of mofsift and were not fitted here.

The unit is the framework. The 25 further electronic solutions of the study belong to their parent
framework and are not observations of their own.

Two sources, two commits of the reference repository:

* the 45 frameworks, their labels and structures: the commit of the benchmark (tag v1.1);
* the volume of the geometry behind each of the 36 labels: ``results/checks/
  label_geometry_coordination.csv`` of a later commit.

The repository holds a final DFT structure for 18 of the labels. The other 18 are in the raw outputs of
the Zenodo record 10.5281/zenodo.25618593 (CC BY 4.0): ``prepare --raw`` reads them from there. Every
structure is compared with the volume of the table, and those in both places with each other, and must
agree. Without ``--raw`` what needs coordinates of the DFT geometry (bond lengths, displacements, pores)
is ``null`` for these 18.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import import_mof45 as source
import mof45_stats as stats
import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0"
LABEL_GEOMETRY = "results/checks/label_geometry_coordination.csv"
LABEL_GEOMETRY_COMMIT = "17fea4aeeb4bd99bb22f65ba12de76451fd9cbb5"
STRUCTURAL = "structural"
IN_REPOSITORY, IN_RECORD = "repository", "raw outputs"
"""Where the final DFT structure of a label is: the reference repository, or the record on Zenodo."""
LOWER_SOLUTIONS_EV = {
    "cds__Cu-N409__short-F4": 0.8855,
    "cds__Cu-N409__long-Nring2": 0.7880,
    "cds__Co-N317__long-Nring1": 0.6957,
}
"""Gap of the lowest solution of the study's magnetic controls (``data/dft/magnetic_controls.csv`` at
``LABEL_GEOMETRY_COMMIT``) where it lies below the label. Five frameworks were controlled, no others."""
BOND_FACTOR = 1.2
NODE_KEYS = ("topology", "metal", "node_block")
FEWEST_NODES = 5
PERTURBATIONS = 1
RATTLE_A, STRAIN = 0.10, 0.03
SEED = 20261226
COMMON = {"describe": {"only_qc_passed": False, "xtb": {"max_atoms": 304}}}
"""A benchmark describes every structure; 304 atoms is the largest one."""


# -------------------------------------------------------------------------------- prepare
def in_order_of(reference, other):
    """``other`` with its atoms in the order of ``reference`` (the study groups them by element)."""
    order = source.species_order(reference.get_chemical_symbols(), other.get_chemical_symbols())
    if order is None:
        raise source.BenchmarkError("the two structures do not hold the same atoms")
    back = np.empty(len(order), dtype=int)
    back[order] = np.arange(len(order))
    return other[back]


def perturbed(atoms, seed: int):
    """The structure with a random displacement of every atom and a random strain of the cell.

    A minimiser started from a symmetric structure can stay on a ridge; this takes it off.
    """
    rng = np.random.default_rng(seed)
    out = atoms.copy()
    strain = rng.uniform(-STRAIN, STRAIN, (3, 3))
    out.set_cell(out.cell.array @ (np.eye(3) + (strain + strain.T) / 2), scale_atoms=True)
    out.positions += rng.normal(0.0, RATTLE_A / np.sqrt(3), out.positions.shape)
    out.wrap()
    return out


def _write(atoms, path: Path) -> None:
    from ase.io import write

    path.parent.mkdir(parents=True, exist_ok=True)
    write(str(path), atoms, format="cif")


def label_geometry(raw: Path, name: str):
    """The geometry of a label in the raw outputs of the study: the input of its static run."""
    from ase.io import read

    for fold in ("iter0", "iter1", "iter2", "pool_completion"):
        path = raw / fold / name / "static" / "POSCAR"
        if path.is_file():
            return read(str(path), format="vasp")
    raise source.BenchmarkError(f"{name}: no static/POSCAR in {raw}")


def prepare(source_dir: str | Path, out: Path, raw: Path | None = None) -> dict[str, Any]:
    tree = source.open_source(source_dir, source.DEFAULT_COMMIT)
    frameworks = source.build(tree).frameworks
    later = source.ArchiveTree(Path(source_dir), LABEL_GEOMETRY_COMMIT, (LABEL_GEOMETRY,))
    volumes = {r["name"]: r for r in csv.DictReader(io.StringIO(later.read_text(LABEL_GEOMETRY)))}
    accepted = {f["id"] for f in frameworks if f["label"]["accepted"]}
    if set(volumes) != accepted:
        raise source.BenchmarkError(
            f"{LABEL_GEOMETRY} and the benchmark do not hold the same accepted labels"
        )

    facts: dict[str, Any] = {}
    ends: dict[str, Any] = {}  # the last DFT geometry, where the repository has one
    for framework in frameworks:
        name, geometry = framework["id"], framework["geometry"]
        path = geometry["as_assembled"]["path"]
        target = out / "cifs" / "as_assembled" / f"{name}.cif"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(tree.read_bytes(path))
        assembled = source.read_structure(tree, path)
        failure = (framework["failure"] or {}).get("class")
        fact = {
            "class": "accepted" if name in accepted else failure,
            "split": framework["split"],
            "topology": framework["topology"],
            "metal": framework["metal"],
            "node_block": framework["node_block"],
            "linker": framework["linker"],
            "n_atoms": framework["n_atoms"],
            "dft_started_from": geometry["dft_start"]["started_from"],
            "earlier_attempt_from_as_assembled": any(
                a["started_from"] == "as_assembled" for a in geometry["dft_earlier_attempts"]
            ),
            "core_h": framework["cost"]["core_h"] if framework["cost"] else None,
            "dft_gap_eV": framework["label"]["gap_eV"] if name in accepted else None,
            "volume_as_assembled": float(assembled.cell.volume),
            "dft_volume_change_pct": float(volumes[name]["volume_change_pct"]) if name in accepted else None,
            "dft_structure": None,
        }
        if geometry["dft_final"] is not None:
            final = in_order_of(assembled, source.read_structure(tree, geometry["dft_final"]["path"]))
            change, _ = source.cell_change(assembled, final)
            if name in accepted:
                fact["dft_structure"] = IN_REPOSITORY
                if abs(change - fact["dft_volume_change_pct"]) > 0.01:
                    raise source.BenchmarkError(f"{name}: the two commits give another label geometry")
            fact["dft_last_volume_change_pct"] = change
            if name in accepted:
                _write(final, out / "cifs" / "dft_final" / f"{name}.cif")
            ends[name] = final
        if name in accepted and raw is not None:
            read = in_order_of(assembled, label_geometry(raw, name))
            change, _ = source.cell_change(assembled, read)
            if abs(change - fact["dft_volume_change_pct"]) > 0.01:
                raise source.BenchmarkError(f"{name}: the raw outputs give another label geometry")
            if fact["dft_structure"] == IN_REPOSITORY:
                if displacement(ends[name], read)[1] > 1e-3:
                    raise source.BenchmarkError(f"{name}: the raw outputs hold another structure")
            else:
                fact["dft_structure"] = IN_RECORD
                _write(read, out / "cifs" / "dft_final" / f"{name}.cif")
        if geometry["prerelaxed"] is not None:
            archived = source.read_structure(tree, geometry["prerelaxed"]["path"])
            fact["archived_chgnet_volume_change_pct"] = source.cell_change(assembled, archived)[0]
        facts[name] = fact
    for name in controls(facts):
        assembled = source.read_structure(tree, f"data/catalogue/cifs/{name}.cif")
        _write(ends[name], out / "cifs" / "dft_end" / f"{name}.cif")
        for k in range(PERTURBATIONS):
            _write(perturbed(assembled, SEED + k), out / "cifs" / "perturbed" / f"{name}--{k}.cif")
    payload = {"benchmark_commit": tree.commit, "label_geometry_commit": later.commit, "frameworks": facts}
    (out / "facts.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    return payload


def controls(facts: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The structural failures and, for each, the accepted framework closest to it in size on the same net.

    Chosen by net and size only, among those whose final DFT structure is in the repository. A
    framework serves once; ties go to the name.
    """
    failed = sorted(n for n, f in facts.items() if f["class"] == STRUCTURAL)
    chosen = list(failed)
    for name in failed:
        fit = [
            (abs(f["n_atoms"] - facts[name]["n_atoms"]), other)
            for other, f in facts.items()
            if f["dft_structure"] == IN_REPOSITORY
            and f["topology"] == facts[name]["topology"]
            and other not in chosen
        ]
        if fit:
            chosen.append(min(fit)[1])
    return chosen


# ------------------------------------------------------------------------------------ run
def run(out: Path, engine: str = "chgnet", relax: Any = "chgnet") -> None:
    """Everything one engine needs. ``relax`` is the argument of the same name of ``mofsift.screen``.

    The structures as assembled and at the DFT geometry are described once and reused.
    """
    import mofsift as ms

    def screen(cifs: str, work: str, descriptors: Sequence[str] = (), relax: Any = None, **xtb: Any) -> Any:
        settings = {"describe": {**COMMON["describe"], "xtb": {**COMMON["describe"]["xtb"], **xtb}}}
        return ms.screen(
            out / "cifs" / cifs,
            workdir=out / work,
            project=f"mof45_{work}",
            descriptors=descriptors,
            relax=relax,
            filters=[],
            settings=settings,
        )

    both = ("zeo", "xtb")
    screen("as_assembled", "as_assembled", both)
    screen("dft_final", "dft_final", both)
    screen("as_assembled", "as_assembled_low_spin", ("xtb",), spin="low_spin")
    result = screen("as_assembled", engine, both, relax)
    folder = out / "cifs" / f"{engine}_relaxed"
    folder.mkdir(parents=True, exist_ok=True)
    for row in result.table.itertuples():
        if row.describe_relax_status == "ok":
            path = result.structure_path(row.id, "relaxed")
            (folder / f"{row.name}.cif").write_bytes(path.read_bytes())
    if engine == "chgnet":  # the occupation test and the disturbed starts belong to the main comparison
        screen(f"{engine}_relaxed", f"{engine}_low_spin", ("xtb",), spin="low_spin")
        screen("perturbed", f"{engine}_perturbed", (), relax)
    # where does the potential go from the geometry DFT ended at?
    screen("dft_end", f"{engine}_from_dft_end", (), relax)
    energies(out, engine, relax)


def energies(out: Path, engine: str, relax: Any) -> None:
    """Energy per atom from the potential for each structure at each geometry: one single point each."""
    import mofsift as ms
    from mofsift.describe.relax_backends import load, spec_of
    from mofsift.io.structures import read_structure

    chosen = ms.load(
        out / "cifs" / "dft_end", workdir=out / f"{engine}_from_dft_end", relax=relax, filters=[]
    )
    calculator = load(spec_of(chosen.config.describe.relax, chosen.workdir)).calculator
    found: dict[str, dict[str, float]] = {}

    def add(name: str, place: str, path: Path) -> None:
        atoms = read_structure(path)
        atoms.calc = calculator
        found.setdefault(name, {})[place] = float(atoms.get_potential_energy()) / len(atoms)

    for path in sorted((out / "cifs" / "dft_end").glob("*.cif")):
        add(path.stem, "dft_end", path)
        add(path.stem, "open", out / "cifs" / f"{engine}_relaxed" / path.name)
    for name, row in load_result(out, f"{engine}_from_dft_end").items():
        if row["describe_relax_status"] == "ok":
            add(name, "from_dft_end", row["_relaxed"])
    text = json.dumps(found, indent=1, sort_keys=True) + "\n"
    (out / f"{engine}_energies.json").write_text(text, encoding="utf-8", newline="\n")


def load_result(out: Path, work: str) -> dict[str, dict[str, Any]]:
    """The final table of a work folder as {file name: row}; with the time and the files behind it."""
    from mofsift.describe.relax import relaxed_path
    from mofsift.io.tables import read_table

    folder = out / work
    if not (folder / "05_filter.csv").is_file():
        return {}
    rows = {}
    for rid, row in read_table(folder / "05_filter.csv").iterrows():
        values = {k: None if pd.isna(v) else v for k, v in row.astype(object).items()}
        values["_given"], values["_relaxed"] = folder / str(row["cif_path"]), relaxed_path(folder, str(rid))
        record = folder / "describe" / "relax" / f"{rid}.json"
        values["_seconds"] = json.loads(record.read_text("utf-8"))["seconds"] if record.is_file() else None
        rows[row["name"]] = values
    return rows


# -------------------------------------------------------------------------------- compare
def displacement(reference, other) -> tuple[float, float]:
    """(root mean square, largest) distance in angstrom between matching atoms of two cells.

    Matched by index. The difference of the fractional coordinates is taken to the nearest image,
    a common shift of all atoms is removed, and it is measured in the cell of ``reference``, so a
    pure change of the cell gives zero.
    """
    shift = other.get_scaled_positions(wrap=False) - reference.get_scaled_positions(wrap=False)
    shift -= np.rint(shift)
    for _ in range(3):  # the mean of values near half a cell can itself need another image
        shift -= shift.mean(axis=0)
        shift -= np.rint(shift)
    length = np.linalg.norm(shift @ reference.cell.array, axis=1)
    return float(np.sqrt((length**2).mean())), float(length.max())


def bond_length_errors(reference, other) -> dict[str, float | None]:
    """Mean absolute error of the bond lengths of ``reference`` (the DFT geometry) in ``other``.

    The bonds are those of the reference. Bonds of a metal and bonds between non-metals are kept
    apart; bonds of H are left out of the second group, where they would dilute it.
    """
    from mofsift.chem import is_metal
    from mofsift.qc.dimensionality import periodic_bonds

    first, second, length, _ = periodic_bonds(reference, BOND_FACTOR)
    symbols = reference.get_chemical_symbols()
    groups: dict[str, list[float]] = {"metal": [], "organic": []}
    for i, j, d in zip(first, second, length, strict=True):
        if i >= j or "H" in (symbols[i], symbols[j]):
            continue
        metals = is_metal(symbols[i]) + is_metal(symbols[j])
        if metals == 2:
            continue
        groups["metal" if metals else "organic"].append(other.get_distance(int(i), int(j), mic=True) - d)
    return {name: float(np.abs(v).mean()) if v else None for name, v in groups.items()}


def paired(rows: Sequence[Mapping[str, Any]], before: str, after: str) -> dict[str, Any]:
    """Mean absolute error of two geometries on the same frameworks, and of their difference.

    Two intervals. The first resamples frameworks and takes them as independent, which frameworks with
    the same node are not. The second resamples whole nodes, with every framework of a node, and is the
    one to read for a statement about frameworks in general; with six nodes it is approximate itself.
    """
    used = [r for r in rows if _both(r, before, after)]
    pairs = [(abs(r[before]), abs(r[after])) for r in used]
    out: dict[str, Any] = {"n_pairs": len(pairs), "n_missing": len(rows) - len(pairs)}
    if len(pairs) < 5:
        return {**out, "reason": "fewer than 5 pairs: no statistic"}
    a, b = np.array(pairs, dtype=float).T
    low, high = _bootstrap(b - a)
    by_node: dict[tuple[Any, ...], list[float]] = {}
    for row, change in zip(used, b - a, strict=True):
        by_node.setdefault(tuple(row.get(k) for k in NODE_KEYS), []).append(float(change))
    grouped = _bootstrap_groups(list(by_node.values())) if len(by_node) >= FEWEST_NODES else None
    return {
        **out,
        "mae_before": stats.tidy(a.mean()),
        "mae_after": stats.tidy(b.mean()),
        "median_before": stats.tidy(np.median(a)),
        "median_after": stats.tidy(np.median(b)),
        "mean_change": stats.tidy((b - a).mean()),
        "mean_change_ci95": [stats.tidy(low), stats.tidy(high)],
        "n_nodes": len(by_node),
        "mean_change_ci95_by_node": [stats.tidy(x) for x in grouped] if grouped else None,
        "n_closer_after": int((b < a).sum()),
    }


def _both(row: Mapping[str, Any], *names: str) -> bool:
    return all(row.get(name) is not None and np.isfinite(row[name]) for name in names)


def _bootstrap(values: np.ndarray, n: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _bootstrap_groups(groups: Sequence[Sequence[float]], n: int = 10000) -> tuple[float, float]:
    """The interval of the mean over all members when whole groups are drawn with replacement."""
    rng = np.random.default_rng(SEED)
    sums, sizes = np.array([sum(g) for g in groups]), np.array([len(g) for g in groups])
    drawn = rng.integers(0, len(groups), (n, len(groups)))
    means = sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def gap_agreement(rows: Sequence[Mapping[str, Any]], column: str) -> dict[str, Any]:
    """An xTB number against the DFT gap: counts, error, and the order of the frameworks."""
    pairs = [(r["dft_gap_eV"], r[column]) for r in rows if _both(r, "dft_gap_eV", column)]
    out: dict[str, Any] = {"n_pairs": len(pairs), "n_missing": len(rows) - len(pairs)}
    if len(pairs) < 5:
        return {**out, "reason": "fewer than 5 pairs: no statistic"}
    y, x = np.array(pairs, dtype=float).T
    rest = (y.sum() - y) / (len(y) - 1)
    low, high = _bootstrap(np.abs(x - y))
    return {
        **out,
        "mae_eV": stats.tidy(np.abs(x - y).mean()),
        "mae_ci95": [stats.tidy(low), stats.tidy(high)],
        "mae_of_the_mean_of_the_others_eV": stats.tidy(np.abs(rest - y).mean()),
        "mean_signed_error_eV": stats.tidy((x - y).mean()),
        "spearman": stats.tidy(stats.spearman(x, y)),
        **_within_nodes([r for r in rows if _both(r, "dft_gap_eV", column)], column),
    }


def _within_nodes(rows: Sequence[dict[str, Any]], column: str) -> dict[str, Any]:
    """The same order asked among frameworks of one metal node, and what the node alone tells.

    A number that only separates the metals correlates with the gap over all frameworks and is of no
    use for choosing among frameworks of one node. Nodes with fewer than three rows are left out.
    """
    groups = [g for g in _by_node(rows).values() if len(g) >= 3]
    x, y, mean_error, node_mean = [], [], [], []
    for group in groups:
        values = np.array([[r[column], r["dft_gap_eV"]] for r in group], dtype=float)
        x += list(values[:, 0] - values[:, 0].mean())
        y += list(values[:, 1] - values[:, 1].mean())
        others = (values[:, 1].sum() - values[:, 1]) / (len(values) - 1)
        mean_error += list(np.abs(others - values[:, 1]))
        node_mean += list(others)
    known = [r["dft_gap_eV"] for group in groups for r in group]
    return {
        "within_node": {
            "n": len(x),
            "nodes": len(groups),
            "spearman_after_removing_the_node_means": stats.tidy(stats.spearman(x, y))
            if len(groups)
            else None,
        },
        "mean_dft_gap_of_the_others_with_the_same_node": {
            "mae_eV": stats.tidy(float(np.mean(mean_error))) if mean_error else None,
            "spearman": stats.tidy(stats.spearman(node_mean, known)) if len(groups) > 1 else None,
        },
    }


# -------------------------------------------------------------------------------- analyse
def per_structure(out: Path, engine: str = "chgnet") -> list[dict[str, Any]]:
    """One row per framework: outcome, geometry errors, bond network, descriptors, time."""
    from mofsift.describe.relax import bond_changes
    from mofsift.io.structures import read_structure

    facts = json.loads((out / "facts.json").read_text("utf-8"))["frameworks"]
    given, relaxed = load_result(out, "as_assembled"), load_result(out, engine)
    dft = load_result(out, "dft_final")
    low = {
        "as_assembled": load_result(out, "as_assembled_low_spin"),
        engine: load_result(out, f"{engine}_low_spin"),
    }
    rows = []
    for name, fact in facts.items():
        g, r, d = given[name], relaxed.get(name, {}), dft.get(name, {})
        done = r.get("describe_relax_status") == "ok"
        row: dict[str, Any] = {"id": name, **fact}
        row.update(
            relax_status=r.get("describe_relax_status"),
            relax_reason=r.get("describe_relax_skip_reason"),
            relax_seconds=r.get("_seconds"),
            volume_change_pct=r.get("relax_volume_change"),
            bonds_gone=r.get("relax_n_bonds_broken"),
            bonds_new=r.get("relax_n_bonds_formed"),
            metals_changed=r.get("relax_n_metal_coordination_changed"),
        )
        for column in ("converged", "pass", "n_steps", "fmax_initial", "fmax_final", "max_angle_change"):
            row[f"relax_{column}"] = r.get(f"relax_{column}")
        target = fact["dft_volume_change_pct"]
        if target is not None:  # relative to the DFT volume
            row["volume_error_as_assembled_pct"] = 100 * (100 / (100 + target) - 1)
            if done:
                exact = 100 * (r["relax_volume"] / fact["volume_as_assembled"])
                row["volume_error_relaxed_pct"] = 100 * (exact / (100 + target) - 1)
        if d:
            reference, first = read_structure(d["_given"]), read_structure(g["_given"])
            geometries = {
                "as_assembled": first,
                **({"relaxed": read_structure(r["_relaxed"])} if done else {}),
            }
            for label, atoms in geometries.items():
                row[f"rmsd_{label}_A"], row[f"max_displacement_{label}_A"] = displacement(reference, atoms)
                errors = bond_length_errors(reference, atoms)
                row[f"metal_bond_error_{label}_A"] = errors["metal"]
                row[f"organic_bond_error_{label}_A"] = errors["organic"]
                gone, new = bond_changes(reference, atoms, BOND_FACTOR)
                row[f"bonds_unlike_dft_{label}"] = gone + new
        for key, table in (("as_assembled", g), ("relaxed", r if done else {}), ("dft", d)):
            for column in ("lcd", "pld", "xtb_gap"):
                row[f"{column}_{key}"] = table.get(column)
        for column in ("lcd", "pld", "xtb_gap"):
            for key in ("as_assembled", "relaxed"):
                if _both(row, f"{column}_{key}", f"{column}_dft"):
                    row[f"{column}_error_{key}"] = row[f"{column}_{key}"] - row[f"{column}_dft"]
        row["xtb_unpaired_electrons"] = g.get("xtb_unpaired_electrons")
        row["xtb_gap_low_spin_as_assembled"] = low["as_assembled"].get(name, {}).get("xtb_gap")
        row["xtb_gap_low_spin_relaxed"] = low[engine].get(name, {}).get("xtb_gap")
        rows.append(row)
    return rows


def _where(rows: Sequence[dict[str, Any]], test: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
    return [row for row in rows if test(row)]


def _by_node(rows: Sequence[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in NODE_KEYS), []).append(row)
    return dict(sorted(groups.items()))


def analyse(out: Path, engine: str = "chgnet") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = per_structure(out, engine)
    source_facts = json.loads((out / "facts.json").read_text("utf-8"))
    labels = _where(rows, lambda r: r["class"] == "accepted")
    known = _where(labels, lambda r: r["dft_structure"])
    failed = _where(rows, lambda r: r["class"] == STRUCTURAL)
    seconds = [r["relax_seconds"] for r in rows if r["relax_seconds"] is not None]
    archived = [
        r["volume_change_pct"] - r["archived_chgnet_volume_change_pct"]
        for r in rows
        if _both(r, "volume_change_pct", "archived_chgnet_volume_change_pct")
    ]

    def flagged(group: Sequence[dict[str, Any]], test: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        seen = _where(group, lambda r: r["relax_status"] == "ok")
        return stats.proportion(sum(1 for r in seen if test(r)), len(seen))

    rules: dict[str, Callable[[dict[str, Any]], bool]] = {
        "relax_pass_false": lambda r: r["relax_pass"] is False or r["relax_pass"] == False,  # noqa: E712
        "not_converged": lambda r: not r["relax_converged"],
        "metal_coordination_changed": lambda r: (r["metals_changed"] or 0) > 0,
        "bond_network_changed": lambda r: (r["bonds_gone"] or 0) + (r["bonds_new"] or 0) > 0,
    }
    volume = ("volume_error_as_assembled_pct", "volume_error_relaxed_pct")
    closed = _where(labels, lambda r: r["xtb_unpaired_electrons"] == 0)
    opened = _where(labels, lambda r: r["xtb_unpaired_electrons"] not in (None, 0))
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "analysis": "What a relaxation with an interatomic potential adds on MOF45, by task",
        "generated_by": "benchmarks/mof45/relaxation_value.py",
        "engine": engine,
        "source": {
            "repository": source.REPOSITORY,
            "benchmark_commit": source_facts["benchmark_commit"],
            "label_geometry": {"path": LABEL_GEOMETRY, "commit": source_facts["label_geometry_commit"]},
        },
        "protocol": {
            "start": "the structure as assembled, the same file for every engine",
            "optimizer": "FIRE",
            "fmax_eV_per_A": 0.05,
            "max_steps": 1500,
            "cell": "variable",
            "dft_geometry": "evaluation only",
        },
        "population": {
            "frameworks": len(rows),
            "relaxed": sum(r["relax_status"] == "ok" for r in rows),
            "by_class": {
                c: sum(r["class"] == c for r in rows)
                for c in ("accepted", STRUCTURAL, "electronic", "walltime_or_budget")
            },
            "labels_with_dft_volume": len(labels),
            "labels_with_dft_structure": len(known),
            "labels_with_dft_structure_by_source": {
                where: sum(r["dft_structure"] == where for r in known) for where in (IN_REPOSITORY, IN_RECORD)
            },
            "labels_by_dft_start": {
                s: sum(r["dft_started_from"] == s for r in labels) for s in ("prerelaxed", "as_assembled")
            },
        },
        "volume_error_pct": {
            "all_labels": paired(labels, *volume),
            "dft_started_from_chgnet": paired(
                _where(labels, lambda r: r["dft_started_from"] == "prerelaxed"), *volume
            ),
            "by_node_after_seeing_the_data": {
                f"{topology}__{metal}-{node}": paired(group, *volume)
                | {
                    "mean_signed_error_after": stats.tidy(np.mean([r[volume[1]] for r in group])),
                    "mean_abs_errors": [
                        stats.tidy(np.mean([abs(r[column]) for r in group])) for column in volume
                    ],
                }
                for (topology, metal, node), group in _by_node(labels).items()
            },
            "dft_started_as_assembled": [
                {
                    "id": r["id"],
                    "as_assembled": stats.tidy(r[volume[0]]),
                    "relaxed": stats.tidy(r.get(volume[1])),
                }
                for r in labels
                if r["dft_started_from"] == "as_assembled"
            ],
        },
        "geometry_against_dft": {
            quantity: paired(known, f"{quantity}_as_assembled{unit}", f"{quantity}_relaxed{unit}")
            for quantity, unit in (
                ("rmsd", "_A"),
                ("metal_bond_error", "_A"),
                ("organic_bond_error", "_A"),
                ("bonds_unlike_dft", ""),
            )
        },
        "descriptors_against_the_same_at_the_dft_geometry": {
            c: paired(known, f"{c}_error_as_assembled", f"{c}_error_relaxed") for c in ("pld", "lcd")
        }
        | {
            f"xtb_gap_{group}": paired(
                [r for r in known if r in subset], "xtb_gap_error_as_assembled", "xtb_gap_error_relaxed"
            )
            for group, subset in (("closed_shell", closed), ("open_shell", opened))
        },
        "xtb_gap_against_the_dft_gap": {
            group: {
                f"{spin}_{geometry}": gap_agreement(subset, column)
                for spin, geometry, column in (
                    ("high_spin", "as_assembled", "xtb_gap_as_assembled"),
                    ("high_spin", "relaxed", "xtb_gap_relaxed"),
                    ("high_spin", "dft_geometry", "xtb_gap_dft"),
                    ("low_spin", "as_assembled", "xtb_gap_low_spin_as_assembled"),
                    ("low_spin", "relaxed", "xtb_gap_low_spin_relaxed"),
                )
            }
            for group, subset in (("closed_shell", closed), ("open_shell", opened))
        },
        "open_shell_if_the_lower_solutions_were_the_labels": {
            "replaced_gaps_eV": LOWER_SOLUTIONS_EV,
            "note": "looked at after the fact; only five frameworks were controlled, chosen for their labels",
            **{
                column: gap_agreement(
                    [r | {"dft_gap_eV": LOWER_SOLUTIONS_EV.get(r["id"], r["dft_gap_eV"])} for r in opened],
                    column,
                )
                for column in ("xtb_gap_relaxed", "xtb_gap_low_spin_relaxed", "xtb_gap_dft")
            },
            "gap_spread_by_node_eV": {
                f"{topology}__{metal}-{node}": {
                    "n": len(group),
                    "sd_of_the_labels": stats.tidy(np.std([r["dft_gap_eV"] for r in group], ddof=1)),
                    "sd_with_the_lower_solutions": stats.tidy(
                        np.std([LOWER_SOLUTIONS_EV.get(r["id"], r["dft_gap_eV"]) for r in group], ddof=1)
                    ),
                }
                for (topology, metal, node), group in _by_node(opened).items()
            },
        },
        "structural_failures": {
            "flagged": {name: flagged(failed, test) for name, test in rules.items()},
            "false_rejections": {name: flagged(labels, test) for name, test in rules.items()},
        },
        "time": {
            "unit": "seconds per structure, two CPU cores, the start of PyTorch included",
            "n": len(seconds),
            "total": stats.tidy(sum(seconds), 0),
            "median": stats.tidy(float(np.median(seconds)), 0) if seconds else None,
            "largest": stats.tidy(max(seconds), 0) if seconds else None,
        },
        "against_the_archived_chgnet_run": {
            "n": len(archived),
            "median_abs_difference_of_volume_change_pct": stats.tidy(np.median(np.abs(archived))),
            "largest_abs_difference_of_volume_change_pct": stats.tidy(np.abs(archived).max()),
        }
        if archived
        else None,
        "probes": probes(out, rows, engine),
        "not_measured": [
            "DFT savings: no framework was computed twice under the same conditions from both starts",
            *(
                [f"geometry errors for the {missing} labels whose final DFT structure was not read"]
                if (missing := len(labels) - len(known))
                else []
            ),
            "a rejection rate for unfinished DFT runs: whether those frameworks keep their shape is unknown",
        ],
    }
    return result, rows


def probes(out: Path, rows: Sequence[Mapping[str, Any]], engine: str) -> dict[str, Any]:
    """Why no collapse was seen: the same potential from the geometry DFT ended at, and disturbed."""
    file = out / f"{engine}_energies.json"
    energy = json.loads(file.read_text("utf-8")) if file.is_file() else {}
    facts = {r["id"]: r for r in rows}
    disturbed = load_result(out, f"{engine}_perturbed")

    ended = load_result(out, f"{engine}_from_dft_end")

    def one(name: str) -> dict[str, Any]:
        fact, row, e = facts[name], ended.get(name, {}), energy.get(name, {})
        last = fact["dft_last_volume_change_pct"]
        after = row.get("relax_volume")
        starts = [v for k, v in sorted(disturbed.items()) if k.startswith(f"{name}--")]

        def above(geometry: str) -> float | None:
            if "open" not in e or geometry not in e:
                return None
            return stats.tidy(1000 * (e[geometry] - e["open"]), 1)

        return {
            "id": name,
            "volume_change_pct": {
                "potential_from_as_assembled": stats.tidy(fact["volume_change_pct"], 2),
                "dft": stats.tidy(last, 1),
                "potential_from_the_dft_geometry": stats.tidy(
                    100 * (after / fact["volume_as_assembled"] - 1) if after else None, 1
                ),
                "potential_from_disturbed_starts": [
                    stats.tidy(100 * (v["relax_volume"] / fact["volume_as_assembled"] - 1), 1)
                    for v in starts
                    if v.get("relax_volume") is not None
                ],
            },
            "energy_above_the_minimum_found_from_as_assembled_meV_per_atom": {
                "at_the_dft_geometry": above("dft_end"),
                "relaxed_from_the_dft_geometry": above("from_dft_end"),
            },
            "relaxed_from_the_dft_geometry_converged": row.get("relax_converged"),
        }

    names = controls(facts)
    failed = [n for n in names if facts[n]["class"] == STRUCTURAL]
    kept = [n for n in names if n not in failed]
    return {
        "cell_could_deform": "yes: the cell was variable in every run (FrechetCellFilter)",
        "structural_failures": [one(n) for n in failed],
        "accepted_controls": [one(n) for n in kept],
        "disturbed_starts": {"per_framework": PERTURBATIONS, "rattle_A": RATTLE_A, "largest_strain": STRAIN},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("step", choices=("prepare", "run", "analyse"))
    parser.add_argument("--source", help="prepare: local checkout of the reference repository")
    parser.add_argument("--out", required=True, type=Path, help="work folder of this analysis")
    parser.add_argument(
        "--raw",
        type=Path,
        help="prepare: folder with the unpacked raw outputs (Zenodo 10.5281/zenodo.25618593); without it the "
        "final DFT structure is known for 18 of the 36 labels",
    )
    parser.add_argument(
        "--engine",
        default="chgnet",
        metavar="NAME[=module:function]",
        help="chgnet (default); mace=PATH, the file of a MACE model; or a name of yours and the function "
        "that returns the calculator, such as chgnet_d3=chgnet_d3:make (this folder on PYTHONPATH)",
    )
    parser.add_argument("--write", type=Path, help="analyse: folder for relaxation_value_mof45.json")
    args = parser.parse_args(argv)
    engine, _, how = args.engine.partition("=")
    how = how or engine
    start = time.time()
    try:
        if args.step == "prepare":
            if not args.source:
                parser.error("prepare needs --source")
            prepare(args.source, args.out, args.raw)
        elif args.step == "run":
            run(
                args.out.resolve(),
                engine,
                {"backend": "mace", "model_path": how} if engine == "mace" else how,
            )
        else:
            result, rows = analyse(args.out, engine)
            suffix = "" if engine == "chgnet" else f"_{engine}"
            name = f"relaxation_value_mof45{suffix}"
            for folder in (args.out, *([args.write] if args.write else [])):
                text = json.dumps(result, indent=2) + "\n"
                (folder / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")
            columns = list(dict.fromkeys(key for row in rows for key in row))
            with open(args.out / f"{name}.csv", "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    except source.BenchmarkError as err:
        print(f"relaxation_value: {err}", file=sys.stderr)
        return 1
    print(f"{args.step}: done in {time.time() - start:.0f} s, {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
