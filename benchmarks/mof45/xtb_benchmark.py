#!/usr/bin/env python3
"""Compare xTB quantities of a mofsift table with the accepted DFT gaps of MOF45.

    python benchmarks/mof45/xtb_benchmark.py --table as_assembled/work/03_describe.csv \\
        --mapping as_assembled/id_map.csv --columns xtb_gap --out xtb_benchmark.json

Inputs:

* one or more mofsift tables: the output of ``mofsift describe`` on the benchmark structures (a
  CSV or Parquet file), or the folder of a bundle;
* the mapping from mofsift record IDs to benchmark identifiers that
  ``prepare_xtb_benchmark.py`` writes, which also says on which geometry each record was computed;
* the benchmark manifest (default: the committed ``manifest.json``).

The reference is the accepted DFT (PBE-D3(BJ)) gap of a primary framework. Spin-sensitivity runs
are never rows of this comparison: a framework counts once per geometry, and a mapping that names
a framework twice for one geometry is refused.

Rules the statistics follow:

* **One quantity at a time.** Every column named in ``--columns`` is evaluated on its own.
* **No mixing of meanings.** A statistic is computed on rows of one geometry and of one shell
  class. The shell class is decided by the number of unpaired electrons the xTB calculation used
  (``--unpaired-column``): for a cell with unpaired electrons the legacy ``xtb_gap`` is a distance
  between occupation classes of a spin-restricted model, not the gap of a closed-shell cell, so
  the two are different quantities. ``--pool-shells`` adds a pooled statistic for a column whose
  definition is the same for every cell; without it none is computed.
* **Sample sizes are always shown**, and a statistic on fewer rows than ``--min-n`` (errors) or
  ``--min-n-rank`` (correlations, classification, enrichment) is not computed: it is reported as
  missing with the reason.
* A missing xTB value stays missing. It lowers the coverage; it is never replaced.

Reported per stratum: MAE, RMSE and mean signed error (xTB minus DFT) with bootstrap intervals;
Pearson and Spearman correlation with bootstrap intervals; classification of low DFT gaps by a
threshold on the xTB quantity, with exact binomial intervals, and the threshold-free ROC-AUC; hits
among the frameworks with the smallest xTB values against random selection; coverage of the
labels. Per geometry: how many calculations ran, failed or were skipped.

Strata, inside a geometry and a shell class: metal, node family, topology, open- or closed-shell
metal, whether the label comes from a spin-sensitivity run, and whether the spin solutions of
the framework disagree (``--spin-gap-range``).

The data set is small and selected. With 36 labels, of which 8 are closed-shell, most strata hold
fewer than ten frameworks; the intervals say how little such a number constrains.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import import_mof45 as source
import numpy as np
from mof45_stats import (
    LEVEL,
    binary_metrics,
    bootstrap_interval,
    confusion,
    mean_absolute_error,
    mean_signed_error,
    pearson,
    proportion,
    roc_auc,
    root_mean_square_error,
    spearman,
    tidy,
    top_k_enrichment,
)

SCHEMA_VERSION = "1.0"
MAPPING_COLUMNS = ("record_id", "benchmark_id", "geometry")
CLOSED, OPEN, UNKNOWN_SHELL, POOLED = "closed_shell", "open_shell", "unpaired_electrons_missing", "pooled"
STATUSES = ("ok", "failed", "skipped", "not_in_table", "status_missing")


class InputError(ValueError):
    """The table, the mapping and the manifest do not fit together."""


@dataclass(frozen=True)
class Settings:
    """Everything that changes a number of the report."""

    unpaired_column: str = "xtb_unpaired_electrons"
    status_column: str = "describe_xtb_status"
    low_gap_thresholds: tuple[float, ...] = (0.5, 1.0)
    xtb_thresholds: tuple[float, ...] | None = None  # default: the DFT thresholds
    top_k: tuple[int, ...] = (5, 10)
    min_n: int = 5
    min_n_rank: int = 8
    spin_gap_range: float = 0.1
    pool_shells: bool = False
    n_bootstrap: int = 2000
    seed: int = 0
    level: float = LEVEL

    def thresholds(self) -> list[tuple[float, float]]:
        """Pairs (threshold on the DFT gap, threshold on the xTB quantity)."""
        xtb = self.low_gap_thresholds if self.xtb_thresholds is None else self.xtb_thresholds
        if len(xtb) != len(self.low_gap_thresholds):
            raise InputError("give one xTB threshold for every DFT threshold")
        return list(zip(self.low_gap_thresholds, xtb, strict=True))


# ----------------------------------------------------------------- inputs
def read_table(path: str | Path):
    """A mofsift table as a DataFrame with an ``id`` column: a CSV or Parquet file, or a bundle folder."""
    import pandas as pd

    path = Path(path)
    if path.is_dir():
        from mofsift.export import read_bundle

        table = read_bundle(path).table
    elif path.suffix == ".parquet":
        table = pd.read_parquet(path)
    else:
        table = pd.read_csv(path, dtype={"id": "string"})
    if "id" not in table.columns:
        if table.index.name != "id":
            raise InputError(f"{path}: the table has no id column")
        table = table.reset_index()
    table["id"] = table["id"].astype(str)
    if table["id"].duplicated().any():
        raise InputError(f"{path}: an id appears more than once")
    return table


def read_mapping(path: str | Path) -> list[dict[str, str]]:
    """Rows of a mapping file: record_id, benchmark_id, geometry."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(set(MAPPING_COLUMNS) - set(reader.fieldnames or ()))
        if missing:
            raise InputError(f"{path}: missing column(s) {', '.join(missing)}")
        return [{key: row[key] for key in MAPPING_COLUMNS} for row in reader]


def _float(value: Any) -> float | None:
    import pandas as pd

    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _spin_agreement(framework: Mapping[str, Any], spin_gap_range: float) -> str:
    """single_solution, agree or disagree: do the converged spin solutions give the same gap?"""
    spin = framework["spin"]
    if spin["n_converged"] < 2:
        return "single_solution"
    return "disagree" if spin["gap_range_eV"] > spin_gap_range else "agree"


def _magnetic_sensitivity(framework: Mapping[str, Any], spin_gap_range: float) -> str:
    """sensitive when the label comes from a spin-sensitivity run or the solutions disagree."""
    agreement = _spin_agreement(framework, spin_gap_range)
    if framework["label"]["run_kind"] == "sibling" or agreement == "disagree":
        return "sensitive"
    return "single_solution" if agreement == "single_solution" else "not_sensitive"


def join(
    tables: Sequence[Any],
    mapping: Sequence[Mapping[str, str]],
    manifest: Mapping[str, Any],
    columns: Sequence[str],
    settings: Settings,
) -> list[dict[str, Any]]:
    """One row per (framework, geometry) of the mapping, with the DFT label and the xTB values.

    A record of the mapping that no table holds gives a row without values (status
    ``not_in_table``). A column that no table has is an error: a typing mistake in a column name
    must not look like missing values.
    """
    frameworks = {f["id"]: f for f in manifest["frameworks"]}
    records: dict[str, Mapping[str, Any]] = {}
    known: set[str] = set()
    for table in tables:
        known |= set(table.columns)
        for record in table.to_dict("records"):
            if record["id"] in records:
                raise InputError(f"record {record['id']} is in more than one table")
            records[record["id"]] = record
    absent = [c for c in (*columns, settings.unpaired_column) if c not in known]
    if absent:
        raise InputError(f"no table has the column(s): {', '.join(absent)}")

    seen: set[tuple[str, str]] = set()
    rows = []
    for entry in mapping:
        name, geometry = entry["benchmark_id"], entry["geometry"]
        if name not in frameworks:
            raise InputError(f"the mapping names {name}, which is not a primary framework of the benchmark")
        if (name, geometry) in seen:
            raise InputError(f"{name} appears twice for the geometry {geometry}: a framework counts once")
        seen.add((name, geometry))
        framework, record = frameworks[name], records.get(entry["record_id"])
        status = "not_in_table"
        if record is not None:
            status = "status_missing"
            if (
                settings.status_column in record
                and _float_or_text(record[settings.status_column]) is not None
            ):
                status = str(record[settings.status_column])
        unpaired = None if record is None else _float(record.get(settings.unpaired_column))
        rows.append(
            {
                "id": name,
                "record_id": entry["record_id"],
                "geometry": geometry,
                "status": status,
                "unpaired": unpaired,
                "shell": UNKNOWN_SHELL if unpaired is None else (CLOSED if unpaired == 0 else OPEN),
                "dft_gap": framework["label"]["gap_eV"],  # None without an accepted label
                "metal": framework["metal"],
                "node_family": framework["node_family"],
                "topology": framework["topology"],
                "shell_by_metal": "open_shell_metal"
                if framework["open_shell_metal"]
                else "closed_shell_metal",
                "label_source": "spin_sensitivity_run"
                if framework["label"]["run_kind"] == "sibling"
                else "own_run",
                "spin_solutions": _spin_agreement(framework, settings.spin_gap_range),
                "magnetic_sensitivity": _magnetic_sensitivity(framework, settings.spin_gap_range),
                "values": {c: (None if record is None else _float(record.get(c))) for c in columns},
            }
        )
    return rows


def _float_or_text(value: Any) -> Any:
    import pandas as pd

    return None if value is None or pd.isna(value) else value


# ------------------------------------------------------------- statistics
STRATA: dict[str, Callable[[Mapping[str, Any]], str]] = {
    "all": lambda row: "all",
    "metal": lambda row: row["metal"],
    "node_family": lambda row: row["node_family"],
    "topology": lambda row: row["topology"],
    "shell_by_metal": lambda row: row["shell_by_metal"],
    "label_source": lambda row: row["label_source"],
    "spin_solutions": lambda row: row["spin_solutions"],
    "magnetic_sensitivity": lambda row: row["magnetic_sensitivity"],
}
"""Stratifications applied inside one geometry and one shell class."""


def _with_interval(
    statistic: Callable[[np.ndarray, np.ndarray], float | None], x: np.ndarray, y: np.ndarray, s: Settings
) -> dict[str, Any]:
    value = statistic(x, y)
    interval = None
    if value is not None:
        interval = bootstrap_interval(statistic, x, y, n_resamples=s.n_bootstrap, seed=s.seed, level=s.level)
    return {
        "value": tidy(value),
        "ci_low": tidy(interval[0]) if interval else None,
        "ci_high": tidy(interval[1]) if interval else None,
    }


def _refused(n: int, minimum: int, what: str) -> dict[str, Any]:
    return {"computed": False, "reason": f"n = {n} is below the minimum of {minimum} for {what}"}


def leave_one_out_mean_mae(y: np.ndarray) -> float:
    """MAE of predicting every label by the mean of the other labels: what no descriptor achieves.

    ``|y_i - mean(y without i)| = n / (n - 1) |y_i - mean(y)|``.
    """
    n = len(y)
    return float(np.mean(np.abs(y - y.mean())) * n / (n - 1))


def summarise(result: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a report that is small enough to commit: whole shell classes and metals.

    The other strata are subsets of the same few labels; the full report (``--out``) has them.
    """
    kept = ("all", "metal")
    columns: dict[str, Any] = {}
    for column, geometries in result["columns"].items():
        columns[column] = {
            geometry: {
                **{k: v for k, v in part.items() if k not in ("shell_classes", "runs")},
                "n_structures": part["runs"]["n_structures"],
                "failure_rate": part["runs"]["failure_rate"],
                "shell_classes": {
                    shell: {k: v for k, v in strata.items() if k in kept}
                    for shell, strata in part["shell_classes"].items()
                },
            }
            for geometry, part in geometries.items()
        }
    return {
        **{k: v for k, v in result.items() if k != "columns"},
        "strata_kept": list(kept),
        "columns": columns,
    }


def stratum_statistics(rows: Sequence[Mapping[str, Any]], column: str, settings: Settings) -> dict[str, Any]:
    """Every statistic of one column on the rows of one stratum.

    ``rows`` are the frameworks of the stratum with an accepted label; those without a value in
    ``column`` count against the coverage and enter nothing else.
    """
    have = [r for r in rows if r["values"][column] is not None]
    x = np.array([r["values"][column] for r in have], dtype=float)
    y = np.array([r["dft_gap"] for r in have], dtype=float)
    n = len(have)
    out: dict[str, Any] = {
        "n": n,
        "n_labels": len(rows),
        "coverage": proportion(n, len(rows), settings.level),
    }
    if n < settings.min_n:
        out["errors"] = _refused(n, settings.min_n, "error statistics")
    else:
        out["errors"] = {
            "computed": True,
            "unit": "eV",
            "mae": _with_interval(mean_absolute_error, x, y, settings),
            "rmse": _with_interval(root_mean_square_error, x, y, settings),
            "mean_signed_error": _with_interval(mean_signed_error, x, y, settings),
            "baseline_mae": tidy(leave_one_out_mean_mae(y)),
        }
    if n < settings.min_n_rank:
        refusal = _refused(n, settings.min_n_rank, "correlation, classification and enrichment")
        out.update(correlation=refusal, low_gap=refusal, enrichment=refusal)
        return out
    out["correlation"] = {
        "computed": True,
        "pearson": _with_interval(pearson, x, y, settings),
        "spearman": _with_interval(spearman, x, y, settings),
    }
    classification, enrichment = [], []
    for dft_threshold, xtb_threshold in settings.thresholds():
        low = y < dft_threshold
        matrix = confusion((x < xtb_threshold).tolist(), low.tolist())
        classification.append(
            {
                "dft_threshold_eV": dft_threshold,
                "xtb_threshold": xtb_threshold,
                "confusion": matrix,
                **binary_metrics(matrix["tp"], matrix["fp"], matrix["fn"], matrix["tn"], settings.level),
                # larger score = more likely a low gap, so the score is minus the xTB value
                "roc_auc": tidy(roc_auc((-x[low]).tolist(), (-x[~low]).tolist())),
            }
        )
        for k in settings.top_k:
            found = top_k_enrichment(x.tolist(), low.tolist(), k)
            if found is not None:
                enrichment.append({"dft_threshold_eV": dft_threshold, **found})
    out["low_gap"] = {"computed": True, "thresholds": classification}
    out["enrichment"] = {"computed": True, "top_k": enrichment}
    return out


def run_summary(rows: Sequence[Mapping[str, Any]], column: str, settings: Settings) -> dict[str, Any]:
    """How the calculations of one geometry went, over every structure of the mapping."""

    def one(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        status = Counter(r["status"] if r["status"] in STATUSES else "status_missing" for r in group)
        attempted = status["ok"] + status["failed"]
        return {
            "n_structures": len(group),
            "status": {k: status.get(k, 0) for k in STATUSES},
            "failure_rate": proportion(status["failed"], attempted, settings.level),
            "with_a_value": proportion(
                sum(r["values"][column] is not None for r in group), len(group), settings.level
            ),
        }

    out = one(rows)
    for key in ("shell_by_metal", "metal"):
        out[f"by_{key}"] = {v: one([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    return out


def evaluate(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], settings: Settings) -> dict[str, Any]:
    """The whole report: per column, per geometry, per shell class, per stratum."""
    geometries = sorted({r["geometry"] for r in rows})
    report: dict[str, Any] = {}
    for column in columns:
        report[column] = {}
        for geometry in geometries:
            of_geometry = [r for r in rows if r["geometry"] == geometry]
            labelled = [r for r in of_geometry if r["dft_gap"] is not None]
            shells: dict[str, Any] = {}
            classes = [k for k in (CLOSED, OPEN, UNKNOWN_SHELL) if any(r["shell"] == k for r in labelled)]
            groups = {k: [r for r in labelled if r["shell"] == k] for k in classes}
            if settings.pool_shells:
                groups[POOLED] = labelled
            for shell, members in groups.items():
                shells[shell] = {}
                # labels whose calculation gave no unpaired-electron count have no value either:
                # they are counted once, under "all", and not broken down further
                strata = {"all": STRATA["all"]} if shell == UNKNOWN_SHELL else STRATA
                for name, key in strata.items():
                    values = sorted({key(r) for r in members})
                    shells[shell][name] = {
                        v: stratum_statistics([r for r in members if key(r) == v], column, settings)
                        for v in values
                    }
            report[column][geometry] = {
                "runs": run_summary(of_geometry, column, settings),
                "n_labels": len(labelled),
                "label_coverage": proportion(
                    sum(r["values"][column] is not None for r in labelled), len(labelled), settings.level
                ),
                "pooled_over_shell_classes": (
                    "computed on request (--pool-shells)"
                    if settings.pool_shells
                    else "not computed: rows with and without unpaired electrons are different quantities"
                ),
                "shell_classes": shells,
            }
    return report


def benchmark(
    tables: Sequence[Any],
    mapping: Sequence[Mapping[str, str]],
    manifest: Mapping[str, Any],
    columns: Sequence[str],
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Join the inputs and compute the report (what ``main`` writes)."""
    settings = settings or Settings()
    if not columns:
        raise InputError("name at least one xTB column to evaluate")
    if len(set(columns)) != len(columns):
        raise InputError("a column is named twice")
    rows = join(tables, mapping, manifest, columns, settings)
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": "xTB quantities against the accepted DFT gaps of MOF45",
        "generated_by": "benchmarks/mof45/xtb_benchmark.py",
        "benchmark": {
            "source": manifest["source"],
            "accepted_labels": manifest["counts"]["accepted_labels"],
            "primary_frameworks": manifest["counts"]["primary_frameworks"],
        },
        "settings": {
            "columns": list(columns),
            "unpaired_column": settings.unpaired_column,
            "status_column": settings.status_column,
            "low_gap_thresholds": [
                {"dft_threshold_eV": d, "xtb_threshold": x} for d, x in settings.thresholds()
            ],
            "top_k": list(settings.top_k),
            "min_n": settings.min_n,
            "min_n_rank": settings.min_n_rank,
            "spin_gap_range_eV": settings.spin_gap_range,
            "pool_shells": settings.pool_shells,
            "bootstrap": {"n_resamples": settings.n_bootstrap, "seed": settings.seed, "kind": "percentile"},
            "confidence_level": settings.level,
            "reference": "accepted DFT gap of the primary framework, eV",
            "error_sign": "xTB minus DFT",
        },
        "n_rows": len(rows),
        "columns": evaluate(rows, columns, settings),
    }


# ----------------------------------------------------------------- report
def _cell(record: Mapping[str, Any] | None) -> str:
    if record is None or record.get("value") is None:
        return "-"
    if record.get("ci_low") is None:
        return f"{record['value']:.3f}"
    return f"{record['value']:.3f} [{record['ci_low']:.3f}, {record['ci_high']:.3f}]"


def text_report(result: Mapping[str, Any]) -> str:
    """One line per stratum, always with its sample size."""
    lines = []
    for column, geometries in result["columns"].items():
        for geometry, found in geometries.items():
            runs = found["runs"]
            status = ", ".join(f"{k} {v}" for k, v in runs["status"].items() if v)
            covered = found["label_coverage"]
            lines.append(f"\n{column} on geometry {geometry}: {runs['n_structures']} structures ({status})")
            lines.append(f"  labels with a value: {covered['k']} of {covered['n']}")
            lines.append(f"  pooled over shell classes: {found['pooled_over_shell_classes']}")
            for shell, strata in found["shell_classes"].items():
                for name, values in strata.items():
                    for value, block in values.items():
                        label = f"{shell} / {name}={value}"
                        head = f"  {label:<58} n={block['n']:>2} of {block['n_labels']:>2} labels"
                        if not block["errors"]["computed"]:
                            lines.append(f"{head}  not computed: {block['errors']['reason']}")
                            continue
                        errors = block["errors"]
                        text = (
                            f"{head}  MAE {_cell(errors['mae'])}  signed {_cell(errors['mean_signed_error'])}"
                        )
                        if block["correlation"]["computed"]:
                            text += f"  Spearman {_cell(block['correlation']['spearman'])}"
                        else:
                            text += "  Spearman not computed (n too small)"
                        lines.append(text)
    return "\n".join(lines).lstrip("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="xTB quantities against the accepted DFT gaps of MOF45.")
    parser.add_argument(
        "--table",
        action="append",
        required=True,
        help="mofsift table (CSV, Parquet) or bundle folder; repeatable",
    )
    parser.add_argument(
        "--mapping", action="append", required=True, help="id_map.csv of prepare_xtb_benchmark.py; repeatable"
    )
    parser.add_argument("--manifest", help="benchmark manifest (default: the committed one)")
    parser.add_argument(
        "--columns", nargs="+", required=True, help="xTB columns to evaluate, each on its own"
    )
    parser.add_argument("--unpaired-column", default=Settings.unpaired_column)
    parser.add_argument("--status-column", default=Settings.status_column)
    parser.add_argument(
        "--low-gap", type=float, nargs="+", default=list(Settings.low_gap_thresholds), metavar="EV"
    )
    parser.add_argument(
        "--xtb-threshold",
        type=float,
        nargs="+",
        metavar="VALUE",
        help="threshold on the xTB quantity for each --low-gap value (default: the same values)",
    )
    parser.add_argument("--top-k", type=int, nargs="+", default=list(Settings.top_k))
    parser.add_argument(
        "--min-n", type=int, default=Settings.min_n, help="fewest rows for an error statistic"
    )
    parser.add_argument(
        "--min-n-rank", type=int, default=Settings.min_n_rank, help="fewest rows for correlation and ranking"
    )
    parser.add_argument("--spin-gap-range", type=float, default=Settings.spin_gap_range, metavar="EV")
    parser.add_argument(
        "--pool-shells", action="store_true", help="also pool rows with and without unpaired electrons"
    )
    parser.add_argument("--bootstrap", type=int, default=Settings.n_bootstrap, metavar="N")
    parser.add_argument("--seed", type=int, default=Settings.seed)
    parser.add_argument("--out", help="write the full report here (JSON)")
    parser.add_argument("--summary", help="write whole shell classes and metals only (JSON, for committing)")
    args = parser.parse_args(argv)
    settings = Settings(
        unpaired_column=args.unpaired_column,
        status_column=args.status_column,
        low_gap_thresholds=tuple(args.low_gap),
        xtb_thresholds=tuple(args.xtb_threshold) if args.xtb_threshold else None,
        top_k=tuple(args.top_k),
        min_n=args.min_n,
        min_n_rank=args.min_n_rank,
        spin_gap_range=args.spin_gap_range,
        pool_shells=args.pool_shells,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    try:
        manifest = source.load_manifest(args.manifest)
        tables = [read_table(path) for path in args.table]
        mapping = [row for path in args.mapping for row in read_mapping(path)]
        result = benchmark(tables, mapping, manifest, args.columns, settings)
    except (InputError, source.BenchmarkError, OSError) as err:
        print(f"xtb_benchmark: {err}", file=sys.stderr)
        return 1
    print(text_report(result))
    if args.out:
        Path(args.out).write_text(source.to_json(result), encoding="utf-8", newline="\n")
        print(f"\nwrote {args.out}")
    if args.summary:
        Path(args.summary).write_text(source.to_json(summarise(result)), encoding="utf-8", newline="\n")
        print(f"\nwrote {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
