"""The command group ``mofsift dft``.

``prepare`` writes run folders, ``parse`` reads them into tables, ``compare`` prints the magnetic
solutions found for each framework, ``check-potcar`` compares a POTCAR assembled by the user with
a ``POTCAR.spec``, ``preset`` prints the settings of a preset with their sources.

No command submits a job, contacts a cluster or writes a POTCAR.

Exit codes as for the other commands: 0 = done; 1 = the command could not do its work, or a
check failed; 2 = the config or an option is invalid.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from mofsift.config import ConfigError, load_config, resolve_path

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Optional interface to VASP: write input folders, read results, compare magnetic "
    "solutions. Writes no POTCAR and submits no job.",
)

_CONFIG_ARG = typer.Argument(..., help="Config file (see 'mofsift init').")


def _load(config: Path):
    try:
        cfg = load_config(config)
    except ConfigError as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(code=2) from err
    if cfg.dft.job.template is not None:  # like every path of the config: relative to its folder
        cfg.dft.job.template = resolve_path(config, cfg.dft.job.template)
    return cfg, resolve_path(config, cfg.workdir)


def _ids(ids: str | None, ids_file: Path | None) -> list[str] | None:
    if ids is None and ids_file is None:
        return None
    out: list[str] = []
    if ids:
        out += [part.strip() for part in ids.split(",") if part.strip()]
    if ids_file is not None:
        try:
            lines = ids_file.read_text(encoding="utf-8").splitlines()
        except OSError as err:
            typer.echo(f"--ids-file: cannot read {ids_file} ({err.strerror or err})", err=True)
            raise typer.Exit(code=2) from err
        out += [line.split("#")[0].strip() for line in lines if line.split("#")[0].strip()]
    return out


@app.command()
def prepare(
    config: Path = _CONFIG_ARG,
    ids: str = typer.Option(None, "--ids", help="Record IDs to prepare, comma separated."),
    ids_file: Path = typer.Option(
        None, "--ids-file", help="File with one record ID per line (# starts a comment)."
    ),
    where: str = typer.Option(
        None,
        "--where",
        help='Prepare the rows for which this filter expression is true, e.g. "xtb_gap < 1.0".',
    ),
    table: Path = typer.Option(
        None,
        "--table",
        help="Table the rows are taken from. Default: work/06_select.csv and its column select_selected; "
        "with --ids or --where, the last pipeline table in the work folder.",
    ),
    structure: str = typer.Option(
        None,
        "--structure",
        help="Geometry to start from: descriptor (the rule of the describe stage), generated or relaxed. "
        "Default: dft.structure of the config.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List every file that would be written, with its size, and write nothing."
    ),
    force: bool = typer.Option(
        False, "--force", help="Replace the input files of a run folder that exists with other inputs."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Write VASP input folders (POSCAR, INCAR, KPOINTS, POTCAR.spec, job script) for chosen rows."""
    from mofsift.dft.prepare import PrepareError
    from mofsift.dft.prepare import prepare as run_prepare

    cfg, workdir = _load(config)
    id_list = _ids(ids, ids_file)
    try:
        report = run_prepare(
            cfg,
            workdir,
            ids=id_list,
            where=where,
            table=table,
            structure=structure,
            dry_run=dry_run,
            force=force,
        )
    except PrepareError as err:
        typer.echo(f"dft prepare cannot run: {err}", err=True)
        raise typer.Exit(code=1) from err
    if as_json:
        typer.echo(json.dumps(report.as_dict(), indent=2))
    elif dry_run:
        for run in report.runs:
            if run.action == "would write":
                for name, size in run.files:
                    typer.echo(f"{size:>9d}  {report.out_dir / run.folder / name}")
    else:
        typer.echo(f"dft prepare: rows where {report.selection}")
        typer.echo(
            f"  geometry: {report.structure_rule}"
            + (
                " (the structure the describe stage used: relaxed where it exists and passed, else generated)"
                if report.structure_rule == "descriptor"
                else ""
            )
        )
        kinds: dict[str, int] = {}
        for source in report.sources.values():
            kinds[source["kind"]] = kinds.get(source["kind"], 0) + 1
        if kinds:
            typer.echo("  start structures: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))
        for run in report.runs:
            line = f"  {run.folder}: {run.action}"
            typer.echo(line + (f" ({run.detail})" if run.detail else ""))
        counts = report.counts()
        typer.echo(
            "  "
            + (", ".join(f"{n} {what}" for what, n in sorted(counts.items())) or "no run folder")
            + f"; {len(report.skipped)} structure(s) not prepared"
        )
        typer.echo(f"  folder: {report.out_dir}")
        typer.echo(
            "  next, by hand: build each POTCAR as POTCAR.spec says, set the EDIT_ values of run.slurm, "
            "submit it yourself. mofsift submits nothing."
        )
    if not as_json:
        for record_id, why in report.skipped:
            typer.echo(f"  not prepared: {record_id}: {why}", err=True)
        for note in report.notes:
            typer.echo(f"  note: {note}", err=dry_run)
    if report.skipped and not report.runs:
        raise typer.Exit(code=1)


@app.command()
def parse(
    config: Path = _CONFIG_ARG,
    as_json: bool = typer.Option(False, "--json", help="Print the summary as JSON."),
) -> None:
    """Read the run folders into work/dft/results.csv (one row per run) and labels.csv (one per record)."""
    from mofsift.dft import parse as parsing
    from mofsift.dft import results

    cfg, workdir = _load(config)
    dft_dir = workdir / cfg.dft.out_dir
    specs, notes = parsing.find_runs(dft_dir, workdir)
    if not specs:
        typer.echo(
            f"dft parse cannot run: no run folder under {dft_dir / parsing.RUNS_DIR} "
            f"(run 'mofsift dft prepare {config}' first)",
            err=True,
        )
        for note in notes:
            typer.echo(f"  note: {note}", err=True)
        raise typer.Exit(code=1)
    runs, labels = parsing.parse_runs(specs, cfg.dft.acceptance, parsing.qc_structure_check(cfg.qc))
    rows = [r.row for r in runs]
    results_path = results.write(results.frame(rows, results.RESULT_TYPES), dft_dir / results.RESULTS_NAME)
    labels_path = results.write(results.frame(labels, results.LABEL_TYPES), dft_dir / results.LABELS_NAME)
    summary = {
        "runs": len(rows),
        "records": len(labels),
        "status": parsing.status_counts(rows, "dft_status"),
        "category": parsing.status_counts(rows, "dft_category"),
        "fragile_runs": sum(1 for r in rows if r.get("dft_fragile") is True),
        "labels": parsing.status_counts(labels, "dft_label_category"),
        "rule_set": cfg.dft.acceptance.rule_set,
        "results": str(results_path),
        "labels_table": str(labels_path),
        "notes": notes,
    }
    if as_json:
        typer.echo(json.dumps(summary, indent=2))
        return
    status = summary["status"]
    typer.echo(
        f"dft parse: {len(rows)} run(s) of {len(labels)} record(s): {status.get('ok', 0)} ok, "
        f"{status.get('skipped', 0)} skipped (not run yet), {status.get('failed', 0)} failed (a file is "
        f"missing or cut short)"
    )
    typer.echo(f"  rule set {cfg.dft.acceptance.rule_set}:")
    for category, count in sorted(summary["category"].items()):
        typer.echo(f"    {count} x {category}")
    typer.echo(f"  {summary['fragile_runs']} run(s) flagged as fragile (see dft_fragile_reasons)")
    typer.echo("  labels: " + ", ".join(f"{n} {c}" for c, n in sorted(summary["labels"].items())))
    for note in notes:
        typer.echo(f"  note: {note}")
    typer.echo(f"  table: {results_path}")
    typer.echo(f"  table: {labels_path}")


@app.command()
def compare(
    config: Path = _CONFIG_ARG,
    ids: str = typer.Option(None, "--ids", help="Only these record IDs, comma separated."),
) -> None:
    """Print the magnetic solutions found for each record, from work/dft/results.csv."""
    import numpy as np
    import pandas as pd

    from mofsift.dft import results

    cfg, workdir = _load(config)
    path = workdir / cfg.dft.out_dir / results.RESULTS_NAME
    if not path.is_file():
        typer.echo(
            f"dft compare cannot run: {path} does not exist; run 'mofsift dft parse {config}' first", err=True
        )
        raise typer.Exit(code=1)
    table = results.read(path, results.RESULT_TYPES)
    wanted = [p.strip() for p in ids.split(",") if p.strip()] if ids else None
    if wanted:
        missing = [i for i in wanted if i not in set(table["id"])]
        if missing:
            typer.echo(f"dft compare: no run of {', '.join(missing)} in {path}", err=True)
            raise typer.Exit(code=2)
        table = table[table["id"].isin(wanted)]

    def cell(value, fmt: str) -> str:
        if pd.isna(value):
            return "-"
        return ("yes" if value else "no") if isinstance(value, (bool, np.bool_)) else format(value, fmt)

    def yes(value) -> bool:
        return not pd.isna(value) and bool(value)

    typer.echo(
        "Solutions found from the starts that were run. The lowest one found is not known to be the "
        "magnetic ground state."
    )
    for record_id, runs in table.groupby("id", sort=False):
        typer.echo(f"{record_id}: {len(runs)} run(s)")
        header = (
            f"  {'run':<14}{'start':<12}{'dE (eV)':>10}{'gap (eV)':>10}{'M (muB)':>10}{'sum|m| (muB)':>14}"
            f"  {'SCF':<6}{'as start':<10}"
        )
        typer.echo(header)
        for row in runs.itertuples(index=False):
            lowest = " lowest found" if yes(row.dft_lowest_found) else ""
            label = " gives the label" if yes(row.dft_gives_label) else ""
            typer.echo(
                f"  {row.run:<14}{cell(row.dft_configuration, ''):<12}"
                f"{cell(row.dft_relative_energy, '.4f'):>10}"
                f"{cell(row.dft_gap, '.4f'):>10}{cell(row.dft_total_magnetization, '.3f'):>10}"
                f"{cell(row.dft_abs_magnetization, '.3f'):>14}"
                f"  {cell(row.dft_converged_electronic, ''):<6}{cell(row.dft_moments_resemble_start, ''):<10}"
                f"{lowest}{label}"
            )


@app.command(name="check-potcar")
def check_potcar_command(
    potcar: Path = typer.Argument(..., help="The POTCAR you assembled."),
    spec: Path = typer.Option(
        None, "--spec", help="The POTCAR.spec to compare with. Default: next to the POTCAR."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the result as JSON."),
) -> None:
    """Compare the dataset titles and their order in a POTCAR with a POTCAR.spec. Nothing else is read."""
    from mofsift.dft.inputs import SPEC_NAME, InputError, check_potcar

    spec = spec or potcar.parent / SPEC_NAME
    for path, what in ((potcar, "POTCAR"), (spec, "--spec")):
        if not path.is_file():
            typer.echo(f"{what}: {path} is not a file", err=True)
            raise typer.Exit(code=2)
    try:
        result = check_potcar(potcar, spec)
    except (InputError, OSError) as err:
        typer.echo(f"check-potcar: {err}", err=True)
        raise typer.Exit(code=2) from err
    if as_json:
        typer.echo(json.dumps(result.as_dict(), indent=2))
    elif result.ok:
        typer.echo(
            f"{potcar}: the {len(result.found)} dataset(s) match {spec.name}, in order: "
            f"{' '.join(result.found)}"
        )
    else:
        typer.echo(f"{potcar}: does NOT match {spec}:", err=True)
        for problem in result.problems:
            typer.echo(f"  - {problem}", err=True)
        typer.echo("  expected, in order: " + " ".join(d for _, d in result.expected), err=True)
    if not result.ok:
        raise typer.Exit(code=1)


@app.command()
def preset(
    name: str = typer.Argument("mofal_v2", help="Name of the preset."),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
) -> None:
    """Print a preset: every tag, its value and where the reference study sets it."""
    from mofsift.dft.presets import get_preset, preset_table

    try:
        chosen = get_preset(name)
    except ValueError as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(code=2) from err
    rows = preset_table(chosen)
    extra = {
        "k_length_angstrom": [chosen.k_length, chosen.k_length_source],
        "gamma_relax_min_length_angstrom": [chosen.gamma_relax_min_length, chosen.gamma_relax_source],
        "initial_moments_bohr_magneton": [chosen.initial_moments, chosen.initial_moments_source],
        "potcar_datasets": [chosen.potcar_datasets, f"{chosen.potcar_library}; {chosen.potcar_source}"],
        "max_relax_rounds": [chosen.max_relax_rounds, chosen.relax_rounds_source],
    }
    if as_json:
        typer.echo(
            json.dumps({"name": chosen.name, "version": chosen.version, "tags": rows, **extra}, indent=2)
        )
        return
    typer.echo(f"{chosen.name} (version {chosen.version}): {chosen.description}")
    for row in rows:
        typer.echo(f"  {row['stage']:<11}{row['tag']:<22}{row['value']}  [{row['source']}]")
    for key, (value, source) in extra.items():
        typer.echo(f"  {key}: {value}  [{source}]")
