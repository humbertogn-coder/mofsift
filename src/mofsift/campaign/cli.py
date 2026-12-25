"""The command group ``mofsift campaign``.

No command submits a job or contacts a cluster. Exit codes as for the other commands: 0 = done;
1 = the step cannot be done or a check failed; 2 = the config or an option is invalid.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import typer

from mofsift.campaign.core import Campaign, CampaignError, labels_from_dft, labels_from_file, write_text
from mofsift.config import ConfigError
from mofsift.io.tables import TableError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Rounds of select, compute outside, ingest and retrain, with a record of every step. "
    "Starts no calculation.",
)
_DIR = typer.Argument(..., help="Campaign folder.")


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except ConfigError as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(code=2) from err
    except (TableError, OSError) as err:
        typer.echo(f"campaign: {err}", err=True)
        raise typer.Exit(code=1) from err
    except CampaignError as err:
        typer.echo(f"campaign: {err}", err=True)
        raise typer.Exit(code=1) from err


@app.command()
def init(
    config: Path = typer.Argument(..., help="Config file with an enabled select section."),
    folder: Path = typer.Argument(..., help="Folder to create."),
    name: str = typer.Option(None, "--name", help="Default: the name of the folder."),
    target: str = typer.Option("gap", "--target", help="What a label is."),
    unit: str = typer.Option("eV", "--unit", help="Unit of the label."),
    cost_unit: str = typer.Option("core-hours", "--cost-unit"),
    hit: str = typer.Option(None, "--hit", help='What counts as a hit, e.g. "value < 0.5".'),
    max_rounds: int = typer.Option(None, "--max-rounds", help="Stop after this many rounds."),
    max_calculations: int = typer.Option(
        None, "--max-calculations", help="Stop at this many outcomes, failures included."
    ),
    max_labels: int = typer.Option(None, "--max-labels", help="Stop at this many accepted labels."),
    max_cost: float = typer.Option(None, "--max-cost", help="Stop at this cost, failures included."),
    target_hits: int = typer.Option(None, "--target-hits", help="Stop at this many hits."),
) -> None:
    """Create a campaign folder."""
    with _errors():
        Campaign.create(
            folder,
            config,
            name=name or folder.resolve().name,
            target=target,
            unit=unit,
            cost_unit=cost_unit,
            hit=hit,
            stop={
                "max_rounds": max_rounds,
                "max_calculations": max_calculations,
                "max_labels": max_labels,
                "max_cost": max_cost,
                "target_hits": target_hits,
            },
        )
    typer.echo(f"campaign: created {folder}")


@app.command()
def status(folder: Path = _DIR) -> None:
    """Show the rounds, what is open, the stopping rules, and whether a recorded file changed."""
    with _errors():
        campaign = Campaign(folder)
        found = campaign.problems()
        if found:  # nothing else can be read safely
            typer.echo(f"campaign {campaign.state['name']}: the folder was changed")
            for problem in found:
                typer.echo(f"  CHANGED: {problem}", err=True)
            raise typer.Exit(code=1)
        labels, waiting, rounds = campaign.labels(), campaign.open_records(), campaign.rounds()
        typer.echo(f"campaign {campaign.state['name']}: {len(rounds)} round(s), {len(labels)} outcome(s)")
        for r in rounds:
            missing = [record for record in r.batch if record in waiting]
            typer.echo(f"  round {r.number}: {len(r.batch)} chosen, {len(missing)} without an outcome")
        for text in campaign.reached():
            typer.echo(f"  stopping rule holds: {text}")
        if campaign.cost_warning():
            typer.echo(f"  warning: {campaign.cost_warning()}", err=True)
    typer.echo("  every recorded file is unchanged")


@app.command()
def select(
    folder: Path = _DIR,
    allow_open: bool = typer.Option(False, "--allow-open", help="Although chosen records lack an outcome."),
    ignore_stop: str = typer.Option(None, "--ignore-stop", help="Go on past a stopping rule: the reason."),
) -> None:
    """Choose the next batch from work/05_filter.csv and freeze what was seen."""
    with _errors():
        campaign = Campaign(folder)
        blind = campaign.cost_warning()
        done = campaign.select(allow_open=allow_open, ignore_stop=ignore_stop)
    typer.echo(f"campaign: round {done.number}: {len(done.batch)} of {done.snapshot['n_pool']} chosen")
    for record in done.batch:
        typer.echo(f"  {record}")
    for warning in [*done.snapshot["warnings"], *([blind] if blind else [])]:
        typer.echo(f"  warning: {warning}", err=True)


@app.command()
def stop(folder: Path = _DIR, reason: str = typer.Option(..., "--reason", help="Why.")) -> None:
    """End the campaign by decision. 'select' then needs --ignore-stop; nothing is removed."""
    with _errors():
        campaign = Campaign(folder)
        campaign.require_intact()
        campaign.log("stop", {"reason": reason}, [])
    typer.echo(f"campaign: stopped ({reason})")


@app.command()
def prepare(
    folder: Path = _DIR,
    dry_run: bool = typer.Option(False, "--dry-run", help="List what would be written; write nothing."),
) -> None:
    """Write VASP input folders for the chosen records without an outcome. Submits nothing."""
    from mofsift.dft.prepare import PrepareError
    from mofsift.dft.prepare import prepare as dft_prepare

    with _errors():
        campaign = Campaign(folder)
        campaign.require_intact()
        waiting = campaign.open_records()
        if not waiting:
            raise CampaignError("no chosen record is waiting for a calculation")
        cfg, workdir = campaign.config()
        reports = []
        for r in campaign.rounds():  # the rows as the round froze them, whatever the work tables hold now
            ids = [record for record in r.batch if record in waiting]
            if not ids:
                continue
            try:
                table = r.folder / "selection.csv"
                reports.append(dft_prepare(cfg, workdir, ids=ids, table=table, dry_run=dry_run))
            except PrepareError as err:
                raise CampaignError(str(err)) from err
        counts: dict[str, int] = {}
        for part in reports:
            for what, n in part.counts().items():
                counts[what] = counts.get(what, 0) + n
        skipped = [entry for part in reports for entry in part.skipped]
        if not dry_run:
            campaign.log("prepare", {"records": waiting, "counts": counts}, [])
    text = ", ".join(f"{n} {what}" for what, n in sorted(counts.items())) or "no run folder"
    typer.echo(f"campaign: {text} in {reports[0].out_dir}")
    for record, why in skipped:
        typer.echo(f"  not prepared: {record}: {why}", err=True)
    typer.echo("  mofsift submits nothing: build each POTCAR, check the job scripts, submit them yourself")
    if skipped and not any(part.runs for part in reports):
        raise typer.Exit(code=1)


@app.command()
def ingest(
    folder: Path = _DIR,
    labels: Path = typer.Option(
        None,
        "--labels",
        help="CSV with id, outcome (accepted | excluded), value, unit, category, reason, cost, cost_unit. "
        "Default: labels.csv of 'mofsift dft parse'.",
    ),
    revise: str = typer.Option(None, "--revise", help="Replace outcomes ingested before: the reason."),
) -> None:
    """Add the outcomes of finished calculations, failed ones included."""
    with _errors():
        campaign = Campaign(folder)
        undecided: list[str] = []
        foreign: list[str] = []
        if labels is not None:
            new = labels_from_file(labels, campaign.state["target"]["unit"], campaign.state["cost_unit"])
        else:
            cfg, workdir = campaign.config()
            new, undecided = labels_from_dft(workdir, cfg.dft.out_dir, campaign.state["target"]["unit"])
            chosen = campaign.chosen()  # the work folder may hold runs that no round asked for
            foreign = [str(i) for i in new.index if i not in chosen]
            new, undecided = new.drop(index=foreign), [i for i in undecided if i in chosen]
        done = campaign.ingest(new, revise=revise)
    typer.echo(
        f"campaign: {done['added']} outcome(s) added, {done['revised']} revised, "
        f"{done['unchanged']} unchanged; {done['open']} chosen record(s) still open"
    )
    if undecided:
        typer.echo(f"  not ingested, no decision yet: {', '.join(undecided)}")
    if foreign:
        typer.echo(f"  not ingested, not chosen by this campaign: {', '.join(foreign)}")


@app.command()
def update(
    folder: Path = _DIR,
    spec: Path = typer.Option(..., "--spec", help="Training spec as for 'mofsift train', without 'output'."),
) -> None:
    """Train a new model with the accepted labels. Earlier models are kept."""
    from mofsift.campaign.models import update as train_update

    with _errors():
        done = train_update(Campaign(folder), spec)
    mine = done["campaign_labels"]
    typer.echo(
        f"campaign: model {done['number']:03d} ({done['model']}): {len(mine['training'])} label(s) of the "
        f"campaign for training, {len(mine['calibration'])} for calibration"
    )
    if done["campaign_labels_not_used"]:
        names = ", ".join(done["campaign_labels_not_used"])
        typer.echo(f"  not used, a feature is missing: {names}", err=True)
    for note in done["notes"]:
        typer.echo(f"  note: {note}")
    typer.echo(f"  folder: {done['folder']}")
    typer.echo(
        "  to use it: set predict.model in the config, then run 'mofsift predict' and 'mofsift filter'"
    )


@app.command()
def report(
    folder: Path = _DIR,
    out: Path = typer.Option(None, "--out", help="Write the full report here (JSON)."),
) -> None:
    """Outcomes and cost per round, and each retrained model against the first one."""
    from mofsift.campaign.report import build_report, report_text

    with _errors():
        campaign = Campaign(folder)
        campaign.require_intact()
        full = build_report(campaign)
    typer.echo(report_text(full))
    if out is not None:
        write_text(out, json.dumps(full, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        typer.echo(f"  wrote {out}")


@app.command()
def replay(folder: Path = _DIR) -> None:
    """Choose every batch again from its snapshot and compare the tables byte for byte."""
    with _errors():
        found = Campaign(folder).replay()
    for number, identical, note in found:
        typer.echo(f"  round {number}: " + ("identical" if identical else f"DIFFERENT ({note})"))
    if not all(identical for _, identical, _ in found):
        raise typer.Exit(code=1)
