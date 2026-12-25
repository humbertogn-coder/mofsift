"""``mofsift dft prepare``: which rows, which geometry, and the run folders that are written.

Layout, under ``<workdir>/<dft.out_dir>`` (default ``work/dft``)::

    runs/<record id>/<run label>/
        mofsift_dft.json      what the folder is: record, source structure and its SHA-256,
                              settings, magnetic configuration, element order, what is left to do
        POTCAR.spec           one dataset name per element, in POSCAR order (never a POTCAR)
        run.slurm             job script from the template; submitted by the user, by hand
        relax/  POSCAR INCAR KPOINTS
        static/ INCAR KPOINTS [POSCAR]

The static stage gets its POSCAR from the job script, which copies the CONTCAR of the
relaxation it follows (its own, or that of the reference run for a sibling configuration); a
run made of a static stage alone has its POSCAR written here.

Everything is planned in memory first, so ``--dry-run`` lists exactly the files and sizes a
real call writes. The same inputs give the same bytes; no file holds a time stamp. A run folder
that exists is left alone (and reported) unless ``--force`` is given; a folder without
``mofsift_dft.json`` is an unfinished preparation and is completed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
from ase import Atoms

from mofsift import __version__
from mofsift.config import Config
from mofsift.describe.relax import GENERATED, RELAXED, relaxed_path
from mofsift.dft import inputs, jobscript, magnetism
from mofsift.dft.config import DftConfig
from mofsift.dft.presets import Preset, get_preset
from mofsift.filters import FilterError, evaluate
from mofsift.io.structures import StructureError, read_structure
from mofsift.io.tables import STAGE_FILES, TableError, read_table, sha256_file

SELECT_TABLE = "06_select.csv"
SELECT_COLUMN = "select_selected"
METADATA_NAME = "mofsift_dft.json"
METADATA_SCHEMA = 1
RUNS_DIR = "runs"


class PrepareError(RuntimeError):
    """The preparation cannot be carried out as asked (nothing was written)."""


# ------------------------------------------------------------------------------ selection
@dataclass
class Selection:
    table_path: Path
    rows: pd.DataFrame
    how: str
    notes: list[str] = field(default_factory=list)


def latest_table(workdir: Path) -> Path | None:
    """The last pipeline table that exists in the work folder (select, then filter back to generate)."""
    for name in (SELECT_TABLE, *reversed(list(STAGE_FILES.values()))):
        if (workdir / name).is_file():
            return workdir / name
    return None


def _read(path: Path) -> pd.DataFrame:
    try:
        return read_table(path)
    except TableError as err:
        raise PrepareError(str(err)) from err


def select_rows(
    workdir: Path,
    ids: Sequence[str] | None = None,
    where: str | None = None,
    table: Path | None = None,
) -> Selection:
    """The rows to prepare: named IDs, a filter expression, or the selected rows of the select stage.

    Without ``ids`` and ``where``: the rows with ``select_selected`` true in ``06_select.csv``.
    With ``ids`` or ``where`` and no ``table``: the last pipeline table in the work folder. A row
    for which a filter expression cannot be decided (a value is missing) is not selected and is
    counted in the notes.
    """
    if ids is not None and where is not None:
        raise PrepareError("give --ids (or --ids-file) or --where, not both")
    if ids is None and where is None:
        path = table or workdir / SELECT_TABLE
        if not path.is_file():
            raise PrepareError(
                f"{path} does not exist: by default the structures to prepare are the rows selected "
                "by the select stage. Run that stage first, or name the rows with --ids, --ids-file "
                "or --where"
            )
        data = _read(path)
        if SELECT_COLUMN not in data.columns:
            raise PrepareError(
                f"{path} has no column {SELECT_COLUMN}: it is not a table of the select stage. Name "
                "the rows with --ids, --ids-file or --where"
            )
        chosen = data[data[SELECT_COLUMN].astype("boolean").fillna(False).to_numpy(dtype=bool)]
        return Selection(path, chosen, f"{SELECT_COLUMN} is true in {path.name}")
    path = table or latest_table(workdir)
    if path is None or not path.is_file():
        raise PrepareError(
            f"no table to take the rows from: {table or workdir} holds none (run 'mofsift generate' "
            "first, or give --table)"
        )
    data = _read(path)
    if ids is not None:
        wanted = list(dict.fromkeys(str(i) for i in ids))
        if not wanted:
            raise PrepareError("no ID was given")
        missing = [i for i in wanted if i not in data.index]
        if missing:
            raise PrepareError(
                f"{path.name} has no row with the ID {', '.join(missing[:5])}"
                + (f" (and {len(missing) - 5} more)" if len(missing) > 5 else "")
            )
        return Selection(path, data.loc[wanted], f"{len(wanted)} ID(s) named, rows of {path.name}")
    assert where is not None
    try:
        answer = evaluate(where, data)
    except FilterError as err:
        raise PrepareError(f"--where: {err}") from err
    notes = []
    undecided = int(answer.isna().sum())
    if undecided:
        notes.append(
            f"{undecided} row(s) of {path.name} were not selected because a value the expression needs is "
            f"missing"
        )
    chosen = data[answer.fillna(False).to_numpy(dtype=bool)]
    return Selection(path, chosen, f"{where!r} is true in {path.name}", notes)


# ------------------------------------------------------------------------------- geometry
@dataclass
class Source:
    kind: str
    path: Path
    relative: str
    rule: str


def _inside(relative: str) -> bool:
    return (
        not PurePosixPath(relative.replace("\\", "/")).is_absolute()
        and ".." not in PurePosixPath(relative.replace("\\", "/")).parts
    )


def generated_file(row: pd.Series, workdir: Path) -> Path | None:
    relative = row.get("cif_path")
    if relative is None or pd.isna(relative) or not _inside(str(relative)):
        return None
    return workdir / str(relative)


def source_structure(record_id: str, row: pd.Series, workdir: Path, mode: str) -> Source:
    """The structure file a run starts from, by the rule of the describe stage or as asked.

    ``descriptor``: the relaxed structure when ``descriptor_structure`` of the row says
    ``relaxed`` (a relaxation exists and passed its checks), otherwise the generated one. This is
    the rule ``mofsift export`` uses for the structure of a bundle. Raises ``PrepareError`` when
    the file the rule names does not exist; another file is never taken instead.
    """
    generated = generated_file(row, workdir)
    relaxed = relaxed_path(workdir, record_id)
    described = row.get("descriptor_structure")
    described = None if described is None or pd.isna(described) else str(described)
    if mode == "relaxed" or (mode == "descriptor" and described == RELAXED):
        if not relaxed.is_file():
            raise PrepareError(
                "no relaxed structure in the work folder"
                + (" although descriptor_structure says relaxed" if mode == "descriptor" else "")
            )
        rule = (
            "dft.structure: relaxed" if mode == "relaxed" else "descriptor_structure of the row is 'relaxed'"
        )
        return Source(RELAXED, relaxed, relaxed.relative_to(workdir).as_posix(), rule)
    if generated is None:
        raise PrepareError("the row has no usable cif_path")
    if not generated.is_file():
        raise PrepareError(f"structure file not found: {generated.relative_to(workdir).as_posix()}")
    if mode == "generated":
        rule = "dft.structure: generated"
    elif described is None:
        rule = "the row has no descriptor_structure (not described, or not relaxed): the generated structure"
    else:
        rule = f"descriptor_structure of the row is '{described}'"
    return Source(GENERATED, generated, generated.relative_to(workdir).as_posix(), rule)


# ----------------------------------------------------------------------------------- plan
@dataclass
class PlannedRun:
    record_id: str
    label: str
    folder: PurePosixPath
    """Relative to the DFT folder: ``runs/<id>/<label>``."""
    files: dict[str, bytes]
    """Relative path inside the run folder -> content. The metadata file is among them."""
    metadata: dict[str, Any]


@dataclass
class RecordPlan:
    record_id: str
    runs: list[PlannedRun] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    source: Source | None = None


def _configurations(
    atoms: Atoms, moments: Sequence[float], cfg: DftConfig, preset: Preset, notes: list[str]
) -> list[magnetism.Configuration]:
    """The starts asked for, in order, without duplicates; what cannot be built is noted."""
    out: list[magnetism.Configuration] = []

    def add(conf: magnetism.Configuration | None, name: str, why_not: str) -> None:
        if conf is None:
            notes.append(f"configuration {name}: {why_not}; not prepared")
            return
        for other in out:
            if other.moments == conf.moments or (
                other.moments == tuple(-m for m in conf.moments) and any(conf.moments)
            ):
                if other.label != conf.label:
                    notes.append(
                        f"configuration {conf.label} has the initial moments of {other.label} "
                        "(or their inversion); prepared once"
                    )
                return
        out.append(conf)

    sites = magnetism.magnetic_sites(moments)
    for name in cfg.magnetism.configurations:
        if name == "ferro":
            add(magnetism.ferro(moments), name, "")
        elif name == "alternating":
            add(
                magnetism.alternating(moments),
                name,
                f"needs two magnetic sites, the structure has {len(sites)}",
            )
        elif name == "pairs":
            add(
                magnetism.pairs(atoms, moments, preset),
                name,
                "the magnetic sites do not all form isolated pairs "
                f"(closer than {preset.pair_max_distance:g} angstrom, the next site at least "
                f"{preset.pair_isolation:g} times farther)",
            )
        elif name == "enumerate":
            if len(sites) < 2:
                notes.append(
                    f"configuration enumerate: the structure has {len(sites)} magnetic site(s); nothing to "
                    f"flip"
                )
                continue
            perms = None
            budget = cfg.magnetism.enumerate
            if budget.remove_symmetry_equivalent:
                perms = magnetism.site_permutations(atoms, sites, budget.symmetry_tolerance)
            found = magnetism.enumerate_flips(len(sites), budget.max_configurations, perms)
            notes.extend(f"configuration enumerate: {note}" for note in found.notes)
            if perms is not None:
                notes.append(
                    f"configuration enumerate: {found.symmetry_operations} permutation(s) of the magnetic "
                    f"sites from symmetry (tolerance {budget.symmetry_tolerance:g} angstrom)"
                )
            for flips in found.flips:
                add(magnetism.enumerated(moments, flips), magnetism.flip_label(flips), "")
        else:
            add(
                magnetism.explicit(name, moments, cfg.magnetism.explicit[name]),
                name,
                f"{len(cfg.magnetism.explicit[name])} moments given, the structure has {len(sites)} "
                f"magnetic site(s)",
            )
    return out


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def plan_record(
    record_id: str,
    atoms: Atoms,
    cfg: DftConfig,
    *,
    source: dict[str, Any],
    generated: dict[str, Any] | None,
    template: str,
) -> RecordPlan:
    """The run folders of one structure, as file contents. Raises nothing: problems are in the plan."""
    plan = RecordPlan(record_id)
    preset = get_preset(cfg.preset)
    try:
        inputs.check_user_tags(cfg.incar)
        ordered = inputs.sorted_structure(atoms)
        symbols = ordered.get_chemical_symbols()
        elements = inputs.element_order(symbols)
        base = magnetism.site_moments(
            symbols, magnetism.element_moments(preset, cfg.magnetism.initial_moments), preset
        )
        datasets = inputs.potcar_datasets(elements, preset, cfg.potcar.datasets)
        spec = inputs.potcar_spec_text(datasets, cfg.potcar.library or preset.potcar_library)
        poscar = inputs.poscar_text(ordered)
        configurations = _configurations(ordered, base, cfg, preset, plan.notes)
    except (inputs.InputError, magnetism.MagnetismError) as err:
        plan.error = str(err)
        return plan
    counts = [symbols.count(e) for e in elements]
    sites = magnetism.magnetic_sites(base)
    reference = configurations[0].label
    for position, conf in enumerate(configurations):
        sibling = position > 0
        static_only_sibling = sibling and cfg.magnetism.sibling_stages == "static"
        stages = ["static"] if static_only_sibling else list(cfg.stages)
        if static_only_sibling and "relax" in cfg.stages:
            geometry = f"../{reference}/relax/CONTCAR"
        elif "relax" in stages and "static" in stages:
            geometry = "relax/CONTCAR"
        else:
            geometry = ""
        files: dict[str, bytes] = {inputs.SPEC_NAME: spec.encode("utf-8")}
        stage_meta = []
        try:
            for stage in stages:
                mesh = inputs.kpoint_mesh(ordered, stage, cfg.kpoints, preset)
                incar = inputs.build_incar(
                    system=f"{record_id} {conf.label} ({stage})",
                    stage=stage,
                    symbols=symbols,
                    magmom=magnetism.magmom_text(conf.moments),
                    isym_zero=conf.isym_zero,
                    n_kpoints=mesh.n_points,
                    preset=preset,
                    user=cfg.incar,
                )
                files[f"{stage}/INCAR"] = incar.text().encode("utf-8")
                files[f"{stage}/KPOINTS"] = inputs.kpoints_text(mesh.grid).encode("utf-8")
                own_poscar = stage == stages[0] and not (stage == "static" and geometry)
                if own_poscar:
                    files[f"{stage}/POSCAR"] = poscar.encode("utf-8")
                stage_meta.append(
                    {
                        "name": stage,
                        "incar": incar.as_dict(),
                        "kpoints": {"grid": list(mesh.grid), "rule": mesh.rule, "centre": "Gamma"},
                        "poscar": "written by mofsift from the source structure"
                        if own_poscar
                        else f"copied by the job script from {geometry} when the stage starts",
                    }
                )
            script, left = jobscript.render(
                template,
                {
                    "record": record_id,
                    "run": conf.label,
                    "stages": " + ".join(stages),
                    "job_name": f"{record_id}_{conf.label}"[:60],
                    "max_relax_rounds": str(preset.max_relax_rounds),
                    "static_geometry": geometry,
                },
                cfg.job.variables,
            )
        except (inputs.InputError, jobscript.JobScriptError) as err:
            plan.error = str(err)
            plan.runs = []
            return plan
        files[jobscript.SCRIPT_NAME] = script.encode("utf-8")
        todo = [
            f"Build POTCAR in this folder from your licensed VASP library as {inputs.SPEC_NAME} says "
            f"({', '.join(d for _, d, _ in datasets)}), then run: mofsift dft check-potcar POTCAR --spec "
            f"{inputs.SPEC_NAME}",
        ]
        if left:
            todo.append(
                f"Set in {jobscript.SCRIPT_NAME}: " + ", ".join(jobscript.edit_marker(name) for name in left)
            )
        if static_only_sibling and geometry:
            todo.append(
                f"Run the reference run '{reference}' first: this run starts from its relaxed geometry "
                f"({geometry})"
            )
        todo.append(
            f"Submit {jobscript.SCRIPT_NAME} yourself (sbatch --account=YOUR_ACCOUNT "
            f"{jobscript.SCRIPT_NAME}); mofsift never submits"
        )
        todo.append("Afterwards: mofsift dft parse CONFIG")
        metadata = {
            "schema": METADATA_SCHEMA,
            "record_id": record_id,
            "run": conf.label,
            "role": "sibling" if sibling else "reference",
            "reference_run": reference,
            "geometry_from": geometry or None,
            "mofsift_version": __version__,
            "preset": {"name": preset.name, "version": preset.version},
            "source_structure": source,
            "generated_structure": generated,
            "settings": cfg.model_dump(mode="json"),
            "stages": stage_meta,
            "magnetic_configuration": conf.as_dict(sites),
            "initial_moments": [float(m) for m in conf.moments],
            "poscar": {
                "element_order": elements,
                "element_counts": counts,
                "n_atoms": len(symbols),
                "sha256": _sha(poscar.encode("utf-8")),
            },
            "potcar_spec": [{"element": e, "dataset": d, "from": w} for e, d, w in datasets],
            "files": {
                name: {"sha256": _sha(data), "bytes": len(data)} for name, data in sorted(files.items())
            },
            "to_do": todo,
        }
        files[METADATA_NAME] = _json_bytes(metadata)
        folder = PurePosixPath(RUNS_DIR) / record_id / conf.label
        plan.runs.append(PlannedRun(record_id, conf.label, folder, files, metadata))
    return plan


# ---------------------------------------------------------------------------------- write
@dataclass
class RunOutcome:
    record_id: str
    label: str
    folder: str
    action: str
    """written | would write | up to date | exists | completed | overwritten"""
    files: list[tuple[str, int]]
    detail: str = ""


@dataclass
class PrepareReport:
    out_dir: Path
    selection: str
    table: str
    structure_rule: str
    dry_run: bool
    runs: list[RunOutcome] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    """Records that could not be prepared, with the reason."""
    notes: list[str] = field(default_factory=list)
    sources: dict[str, dict[str, str]] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for run in self.runs:
            out[run.action] = out.get(run.action, 0) + 1
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "out_dir": str(self.out_dir),
            "selection": self.selection,
            "table": self.table,
            "structure_rule": self.structure_rule,
            "dry_run": self.dry_run,
            "counts": self.counts(),
            "runs": [
                {
                    "id": r.record_id,
                    "run": r.label,
                    "folder": r.folder,
                    "action": r.action,
                    "detail": r.detail,
                    "files": [{"path": p, "bytes": n} for p, n in r.files],
                }
                for r in self.runs
            ],
            "skipped": [{"id": i, "reason": why} for i, why in self.skipped],
            "sources": self.sources,
            "notes": self.notes,
        }


def _write_run(target: Path, files: dict[str, bytes]) -> None:
    """Write the files of a run folder; the metadata file last, so that its presence means "complete"."""
    for name in [n for n in sorted(files) if n != METADATA_NAME] + [METADATA_NAME]:
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(files[name])
        tmp.replace(path)


def _existing_state(target: Path, run: PlannedRun) -> str:
    """``absent``, ``unfinished`` (no metadata), ``same`` (every planned file as planned) or ``differs``."""
    if not target.exists():
        return "absent"
    if not (target / METADATA_NAME).is_file():
        return "unfinished"
    for name, data in run.files.items():
        path = target / name
        if not path.is_file() or path.read_bytes() != data:
            return "differs"
    return "same"


def prepare(
    cfg: Config,
    workdir: Path,
    *,
    ids: Sequence[str] | None = None,
    where: str | None = None,
    table: Path | None = None,
    structure: str | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> PrepareReport:
    """Plan the run folders of the chosen rows and write them (or, with ``dry_run``, list them)."""
    dft = cfg.dft
    mode = structure or dft.structure
    if mode not in ("descriptor", "generated", "relaxed"):
        raise PrepareError("--structure is descriptor, generated or relaxed")
    selection = select_rows(workdir, ids, where, table)
    try:
        template = jobscript.load_template(dft.job.template)
    except jobscript.JobScriptError as err:
        raise PrepareError(str(err)) from err
    out_dir = workdir / dft.out_dir
    report = PrepareReport(
        out_dir=out_dir,
        selection=selection.how,
        table=str(selection.table_path),
        structure_rule=mode,
        dry_run=dry_run,
        notes=list(selection.notes),
    )
    if "cif_path" not in selection.rows.columns and len(selection.rows):
        raise PrepareError(
            f"{selection.table_path} has no column cif_path: the structure files cannot be found"
        )
    for record_id, row in selection.rows.iterrows():
        record_id = str(record_id)
        try:
            source = source_structure(record_id, row, workdir, mode)
            atoms = read_structure(source.path)
        except (PrepareError, StructureError) as err:
            report.skipped.append((record_id, str(err)))
            continue
        generated = generated_file(row, workdir)
        generated_meta = None
        if generated is not None and generated.is_file():
            generated_meta = {
                "path": generated.relative_to(workdir).as_posix(),
                "sha256": sha256_file(generated),
            }
        source_meta = {
            "kind": source.kind,
            "path": source.relative,
            "sha256": sha256_file(source.path),
            "rule": source.rule,
        }
        report.sources[record_id] = {"kind": source.kind, "path": source.relative, "rule": source.rule}
        plan = plan_record(
            record_id, atoms, dft, source=source_meta, generated=generated_meta, template=template
        )
        if plan.error is not None:
            report.skipped.append((record_id, plan.error))
            continue
        report.notes += [f"{record_id}: {note}" for note in plan.notes]
        for run in plan.runs:
            target = out_dir / Path(*run.folder.parts)
            listing = [(name, len(data)) for name, data in sorted(run.files.items())]
            state = _existing_state(target, run)
            if state == "same":
                report.runs.append(
                    RunOutcome(record_id, run.label, run.folder.as_posix(), "up to date", listing)
                )
            elif state == "differs" and not force:
                report.runs.append(
                    RunOutcome(
                        record_id,
                        run.label,
                        run.folder.as_posix(),
                        "exists",
                        listing,
                        "the folder holds other inputs than this call would write; left as it is "
                        "(use --force to replace the input files)",
                    )
                )
            elif dry_run:
                detail = {
                    "differs": "would replace the input files (--force)",
                    "unfinished": "would complete",
                }
                report.runs.append(
                    RunOutcome(
                        record_id,
                        run.label,
                        run.folder.as_posix(),
                        "would write",
                        listing,
                        detail.get(state, ""),
                    )
                )
            else:
                _write_run(target, run.files)
                action = {"absent": "written", "unfinished": "completed", "differs": "overwritten"}[state]
                report.runs.append(RunOutcome(record_id, run.label, run.folder.as_posix(), action, listing))
    return report
