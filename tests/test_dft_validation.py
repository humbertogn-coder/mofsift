"""The validation of ``mofsift.dft`` against archived runs (``benchmarks/mof45/dft_validation.py``).

The comparison code is tested on a **synthetic** tree with the layout of the reference repository
and invented content (three frameworks, written below): what agrees must be counted as agreeing,
a planted difference must be reported, and what the files cannot decide must be listed as such.
The run on the real archive is behind the marker ``reference``; its committed result is compared
with what the script computes, and the numbers quoted in ``docs/dft.md`` with the result file.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sys
from pathlib import Path

import pytest

from conftest import write_cif
from dft_fixtures import oszicar_text, scaled, toy_framework, write_poscar, write_static_outputs
from mofsift.dft import inputs, magnetism
from mofsift.dft.config import DftIncarConfig, DftKpointsConfig
from mofsift.dft.presets import MOFAL_V2

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "mof45"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import dft_validation  # noqa: E402

RESULT = ROOT / "docs" / "data" / dft_validation.RESULT_NAME
PAGE = ROOT / "docs" / "dft.md"

ZN, CU, MN = "pcu__Zn-N1__short-H", "cds__Cu-N3__short-H", "pcu__Mn-N2__short-H"
COLUMNS = [
    "name", "iteration", "relax_converged_ionic", "relax_converged_electronic", "relax_ionic_steps",
    "relax_stopped", "relax_fmax_final", "gap_eV", "vbm_eV", "cbm_eV", "is_direct", "energy_eV",
    "static_converged_electronic", "total_magnetization", "static_fmax", "final_qc_passed",
    "mag_max_abs_ligand", "vol_change_pct", "max_angle_change_deg", "label_ok", "label_reasons",
    "gap_fm_start_eV", "spin_solution",
]  # fmt: skip


def _csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n", restval="")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")


def _inputs(folder: Path, name: str, atoms, stage: str, conf, write_structure: bool) -> None:
    """Input files as the study's script would have written them with the settings of the preset."""
    wanted = "relax" if stage == "relax" else "static"
    mesh = inputs.kpoint_mesh(atoms, wanted, DftKpointsConfig(), MOFAL_V2)
    incar = inputs.build_incar(
        system=f"{name} ({stage})",
        stage=wanted,
        symbols=atoms.get_chemical_symbols(),
        magmom=magnetism.magmom_text(conf.moments),
        isym_zero=conf.isym_zero,
        n_kpoints=mesh.n_points,
        preset=MOFAL_V2,
        user=DftIncarConfig(),
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "INCAR").write_text(incar.text(), newline="\n")
    (folder / "KPOINTS").write_text(inputs.kpoints_text(mesh.grid), newline="\n")
    if write_structure:
        (folder / "POSCAR").write_text(inputs.poscar_text(atoms), newline="\n")


def write_tree(root: Path) -> Path:
    """A synthetic tree. Zn: accepted. Cu: stopped by hand, label from ``static_bs``. Mn: collapse."""
    built = {ZN: toy_framework("Zn"), CU: toy_framework("Cu", repeat=(2, 1, 1)), MN: toy_framework("Mn")}
    change = {ZN: 0.95, CU: 1.02, MN: 0.60}
    iteration = {ZN: 0, CU: 1, MN: 0}
    for name, atoms in built.items():
        write_cif(root / "data/catalogue/cifs" / f"{name}.cif", atoms)
        run = root / "runs" / f"iter{iteration[name]}" / name
        ordered = inputs.sorted_structure(atoms)
        base = magnetism.site_moments(
            ordered.get_chemical_symbols(), magnetism.element_moments(MOFAL_V2), MOFAL_V2
        )
        final = scaled(ordered, change[name])
        _inputs(run / "relax", name, ordered, "relax", magnetism.ferro(base), True)
        _inputs(run / "static", name, ordered, "static", magnetism.ferro(base), False)
        write_poscar(run / "relax" / "CONTCAR", final)
        if name == ZN:
            (run / "relax" / "OSZICAR").write_text(oszicar_text([(20, -50.0, -50.0, 0.0)]), newline="\n")
            (run / "relax" / "RELAX_DONE").write_text("", newline="\n")
            write_static_outputs(run / "static", energy=-50.5, geometry=final)
        elif name == CU:
            (run / "relax" / "OSZICAR").write_text(
                oszicar_text([(15, -99.0, -99.0, 2.0)] * 3, unfinished=4), newline="\n"
            )
            (run / "relax" / "RELAX_DONE").write_text(
                "stopped after 3 ionic steps (synthetic)\n", newline="\n"
            )
            write_static_outputs(run / "static", energy=-100.1, magnetization=2.0, geometry=final)
            alternating = magnetism.alternating(base)  # stands in for the broken-symmetry start of the study
            bs = magnetism.Configuration("afmbs", "pairs", alternating.moments, "synthetic", isym_zero=True)
            _inputs(run / "static_bs", name, ordered, "static_bs", bs, False)
            (run / "static_bs" / "OSZICAR").write_text(
                oszicar_text([(30, -100.5, -100.5, 0.0)]), newline="\n"
            )
            write_poscar(run / "static_bs" / "POSCAR", final)
        else:
            (run / "relax" / "OSZICAR").write_text(
                oszicar_text([(25, -70.0, -70.0, 5.0)] * 2, unfinished=6), newline="\n"
            )
            (run / "EXCLUDED").write_text("framework collapse in DFT relaxation (synthetic)\n", newline="\n")
    accepted = {
        "relax_converged_electronic": True,
        "static_converged_electronic": True,
        "final_qc_passed": True,
        "mag_max_abs_ligand": 0.0,
        "max_angle_change_deg": 0.0,
        "label_ok": True,
    }
    rows = [
        {"name": ZN, "iteration": 0, **accepted, "relax_converged_ionic": True, "relax_ionic_steps": 1,
         "relax_stopped": False, "relax_fmax_final": 0.03, "gap_eV": 1.5, "vbm_eV": -1.0, "cbm_eV": 0.5,
         "is_direct": False, "energy_eV": -50.5, "total_magnetization": 0.0, "static_fmax": 0.03,
         "vol_change_pct": -5.0},
        {"name": CU, "iteration": 1, **accepted, "relax_converged_ionic": False, "relax_ionic_steps": 3,
         "relax_stopped": True, "relax_fmax_final": 0.1, "gap_eV": 1.75, "vbm_eV": -1.0, "cbm_eV": 0.75,
         "is_direct": True, "energy_eV": -100.5, "total_magnetization": 0.0, "static_fmax": 0.3,
         "vol_change_pct": 2.0, "gap_fm_start_eV": 1.5, "spin_solution": "afmbs-start"},
        {"name": f"{CU}__afmbs", "iteration": 1, "gap_eV": 1.75, "vbm_eV": -1.0, "cbm_eV": 0.75,
         "is_direct": True, "energy_eV": -100.5, "static_converged_electronic": True,
         "total_magnetization": 0.0, "mag_max_abs_ligand": 0.0, "label_ok": False,
         "label_reasons": "spin-state sensitivity run"},
        {"name": MN, "iteration": 0, "relax_converged_ionic": False, "relax_converged_electronic": True,
         "relax_ionic_steps": 2, "relax_stopped": False, "relax_fmax_final": 0.9, "vol_change_pct": -40.0,
         "max_angle_change_deg": 0.0, "label_ok": False, "label_reasons": "excluded: collapse"},
    ]  # fmt: skip
    _csv(root / "data/dft/dft_results.csv", COLUMNS, rows)
    _csv(
        root / "data/dft/pool_completion_results.csv",
        COLUMNS,
        [{"name": "cds__Co-N5__short-H", "iteration": 3}],
    )
    spin = [
        "name",
        "start",
        "energy_eV",
        "gap_eV",
        "mag_sum_abs_metal",
        "total_magnetization",
        "scf_converged",
    ]
    _csv(
        root / "data/dft/spin_solutions.csv",
        spin,
        [
            {
                "name": CU,
                "start": "fm-start",
                "energy_eV": -100.1,
                "gap_eV": 1.5,
                "total_magnetization": 2.0,
                "scf_converged": True,
            },
            {
                "name": CU,
                "start": "afmbs-start",
                "energy_eV": -100.5,
                "gap_eV": 1.75,
                "total_magnetization": 0.0,
                "scf_converged": True,
            },
        ],
    )
    _csv(
        root / "results/final/table_excluded.csv",
        ["name", "outcome"],
        [{"name": MN, "outcome": "collapse/shear"}],
    )
    return root


@pytest.fixture
def tree(tmp_path):
    return write_tree(tmp_path / "reference")


def _edit(path: Path, name: str, **values) -> None:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["name"] == name:
            row.update({k: str(v) for k, v in values.items()})
    _csv(path, list(rows[0]), rows)


# ------------------------------------------------------------------- synthetic tree
def test_tolerances_follow_the_printed_digits():
    # OSZICAR prints eight significant digits: -.47340929E+03 resolves 1e-5 eV, -.10877082E+04 1e-4 eV
    assert dft_validation.energy_tolerance(-473.40929) == pytest.approx(1e-5)
    assert dft_validation.energy_tolerance(-1087.7082) == pytest.approx(1e-4)
    assert dft_validation.energy_tolerance(-50.5) == pytest.approx(1e-6)
    assert dft_validation.GAP_TOLERANCE == 1e-4 and dft_validation.MAGNETIZATION_TOLERANCE == 1e-4


def test_what_agrees_is_counted_and_what_cannot_be_checked_is_listed(tree):
    result = dft_validation.run(tree)
    assert result["runs"] == {
        "rows_in_the_archived_tables": 5,
        "rows_with_files_in_the_repository": 4,
        "primary": 3,
        "siblings": 1,
        "status": {"ok": 2, "failed": 2},
    }
    assert result["disagreements"] == []
    q = result["quantities"]
    assert q["energy"] == {"compared": 3, "agree": 3, "disagree": 0}  # Zn, Cu fm, Cu afmbs
    assert q["gap"] == {"compared": 2, "agree": 2, "disagree": 0}  # no EIGENVAL for static_bs
    assert (
        q["vbm"]["agree"] == 1 and q["gap_is_direct"]["agree"] == 1
    )  # only Zn's row describes its own static run
    assert q["relax_ionic_steps"] == {"compared": 3, "agree": 3, "disagree": 0}
    assert q["volume_change"] == {"compared": 3, "agree": 3, "disagree": 0}  # -5 %, +2 %, -40 %
    assert q["structure_check"]["agree"] == 2 and q["static_scf_converged"]["agree"] == 3
    assert result["not_checkable"]["gap"] == [
        f"{CU} [afmbs]: no EIGENVAL in the repository (not collected for static_bs)",
        f"{MN} [fm]: no value in the tables",
    ]
    files = result["files_read"]["by_file"]
    assert files["OSZICAR"] == {"files": 6, "read": 6, "not_read": []} and files["EIGENVAL"]["read"] == 2
    assert (
        files["CONTCAR"]["read"] == 3 and files["OUTCAR"]["files"] == 0 and files["vasprun.xml"]["files"] == 0
    )
    assert result["not_checked"]["pool_completion"]["frameworks"] == 1
    assert result["rule_set"]["name"] == "mofal_labels_v1" and result["source"]["commit"] is None


def test_decisions_from_the_files_and_with_the_values_of_the_table(tree):
    result = dft_validation.run(tree)
    raw = result["labels_from_files"]
    # Zn accepted; Mn collapsed; Cu was stopped by hand and its last forces are in no file
    assert raw["decision"] == {"agree": 2, "disagree": 0, "undetermined": 1}
    assert raw["undetermined"][0]["framework"] == CU and "stopped by hand" in raw["undetermined"][0]["why"]
    assert raw["exclusion_class"] == {"compared": 1, "agree": 1} and raw["disagreements"] == []
    full = result["labels_with_outcar_quantities_from_the_table"]
    assert full["decision"] == {"agree": 3, "disagree": 0, "undetermined": 0}
    assert full["label_run"] == {"compared": 2, "agree": 2}  # Zn from fm, Cu from afmbs (0.4 eV lower)
    assert full["label_gap"] == {
        "compared": 1,
        "agree": 1,
        "not_checkable": 1,
    }  # no EIGENVAL for the Cu label
    assert full["values_taken_from_the_table"] > 0 and full["disagreements"] == []
    assert result["fragile"]["primary_runs_with_a_gap_flagged"] == [CU]
    assert result["fragile"]["reasons"] == {"relaxation without ionic convergence": 1}


def test_a_planted_difference_is_reported_with_both_values(tree):
    table = tree / "data/dft/dft_results.csv"
    _edit(table, ZN, gap_eV=1.6, energy_eV=-50.5001, vol_change_pct=-4.0, relax_ionic_steps=7)
    _edit(table, MN, label_ok=True)
    result = dft_validation.run(tree)
    found = {(d["run"], d["quantity"]): d for d in result["disagreements"]}
    assert set(found) == {
        (f"{ZN} [fm]", quantity) for quantity in ("gap", "energy", "volume_change", "relax_ionic_steps")
    }
    gap = found[(f"{ZN} [fm]", "gap")]
    assert (gap["mofsift"], gap["archive"], gap["likely_cause"]) == (1.5, 1.6, "not explained")
    assert found[(f"{ZN} [fm]", "relax_ionic_steps")]["mofsift"] == 1
    assert result["quantities"]["gap"] == {"compared": 2, "agree": 1, "disagree": 1}
    labels = result["labels_with_outcar_quantities_from_the_table"]
    assert labels["decision"]["disagree"] == 1
    wrong = [d for d in labels["disagreements"] if d["quantity"] == "label"]
    assert wrong[0]["framework"] == MN and wrong[0]["mofsift"] is False and wrong[0]["archive"] is True
    assert wrong[0]["mofsift_category"] == "collapse_or_shear"


def test_a_gap_that_another_occupation_rule_gives_is_explained(tree):
    # the lowest empty state holds 3e-6 electron: empty by the rule of the study, occupied as printed
    import numpy as np

    from dft_fixtures import EIGEN_ENERGIES, EIGEN_OCCUPATIONS, eigenval_text

    occupations = EIGEN_OCCUPATIONS.copy()
    occupations[1, 0, 1] = 0.000003
    (tree / "runs/iter0" / ZN / "static" / "EIGENVAL").write_text(
        eigenval_text(np.array(EIGEN_ENERGIES), occupations), newline="\n"
    )
    _edit(tree / "data/dft/dft_results.csv", ZN, gap_eV=0.25, vbm_eV=0.5, cbm_eV=0.75, is_direct=False)
    result = dft_validation.run(tree)
    gap = next(d for d in result["disagreements"] if d["quantity"] == "gap")
    assert (gap["mofsift"], gap["archive"]) == (1.5, 0.25)
    assert gap["likely_cause"] == "the archived value is the gap with unrounded occupations"


def test_inputs_written_again_are_compared_file_by_file(tree):
    report = dft_validation.regenerate_inputs(tree)
    assert report["runs_compared"] == 7 and report["not_compared"] == []  # 3 relax, 3 static, 1 static_bs
    assert report["files"] == {
        "INCAR": {"compared": 7, "identical": 7},
        "KPOINTS": {"compared": 7, "identical": 7},
        "MAGMOM": {"compared": 7, "identical": 6},
        "POSCAR": {"compared": 3, "identical": 3},
    }
    # the broken-symmetry rule of the preset does not apply to the toy copper framework (no isolated pair)
    assert report["differences"] == [
        {
            "run": f"iter1/{CU}/static_bs",
            "file": "MAGMOM",
            "difference": "the rule of afmbs does not apply to this structure",
        }
    ]
    assert report["start_structures"] == {"as assembled": 3}
    incar = tree / "runs/iter0" / ZN / "relax" / "INCAR"
    incar.write_text(
        incar.read_text().replace("NELM = 120", "NELM = 200").replace("LMAXMIX = 4\n", ""), newline="\n"
    )
    (tree / "runs/iter0" / ZN / "relax" / "KPOINTS").write_text(
        "Automatic kpoint scheme\n0\nGamma\n2 2 2\n", newline="\n"
    )
    changed = dft_validation.regenerate_inputs(tree)
    assert changed["files"]["INCAR"] == {"compared": 7, "identical": 6}
    assert changed["incar_difference_patterns"] == [
        {
            "pattern": "LMAXMIX: None in the archive, 4 from the preset; "
            "NELM: 200 in the archive, 120 from the preset",
            "runs": 1,
        }
    ]
    kpoints = [d for d in changed["differences"] if d["file"] == "KPOINTS"]
    assert kpoints == [
        {
            "run": f"iter0/{ZN}/relax",
            "file": "KPOINTS",
            "difference": {"mofsift": "6 6 6", "archive": "2 2 2"},
        }
    ]


def test_the_script_writes_its_result_file_and_nothing_into_the_source(tree, tmp_path, capsys):
    before = sorted(
        (p.relative_to(tree).as_posix(), p.stat().st_size) for p in tree.rglob("*") if p.is_file()
    )
    assert dft_validation.main(["--source", str(tree), "--out", str(tmp_path / "out")]) == 0
    after = sorted((p.relative_to(tree).as_posix(), p.stat().st_size) for p in tree.rglob("*") if p.is_file())
    assert before == after
    written = json.loads((tmp_path / "out" / dft_validation.RESULT_NAME).read_text())
    assert written["schema_version"] == "1.0" and "energy: 3 of 3 agree" in capsys.readouterr().out
    assert dft_validation.main(["--source", str(tmp_path / "nothing"), "--out", str(tmp_path / "o2")]) == 2


# -------------------------------------------------- the committed result and the page
def test_the_committed_result_is_complete_and_consistent():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    assert result["schema_version"] == dft_validation.SCHEMA_VERSION
    assert (
        result["source"]["commit"].startswith("3cadf19") and result["rule_set"]["name"] == "mofal_labels_v1"
    )
    for counts in result["quantities"].values():
        assert counts["compared"] == counts["agree"] + counts["disagree"]
    assert sum(c["disagree"] for c in result["quantities"].values()) == len(result["disagreements"])
    for entry in result["disagreements"]:
        assert entry["likely_cause"] and {"run", "quantity", "mofsift", "archive"} <= set(entry)
    assert result["runs"]["primary"] == 27 and result["runs"]["siblings"] == 10  # the three iterations
    assert result["not_checked"]["pool_completion"] == {
        "frameworks": 18,
        "rows": 33,
        "why": result["not_checked"]["pool_completion"]["why"],
    }
    files = result["files_read"]["by_file"]
    assert (files["OSZICAR"]["files"], files["EIGENVAL"]["files"], files["CONTCAR"]["files"]) == (62, 23, 41)
    assert files["OUTCAR"]["files"] == 0 and files["vasprun.xml"]["files"] == 0
    text = RESULT.read_text(encoding="utf-8")
    assert "/home/" not in text and "TITEL" not in text  # no path of a machine, nothing of a POTCAR


def test_the_numbers_of_the_page_are_those_of_the_result_file():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    page = " ".join(PAGE.read_text(encoding="utf-8").split())
    q = result["quantities"]
    for name, label in (
        ("energy", "Final energy"),
        ("total_magnetization", "Total magnetisation"),
        ("gap", "Gap"),
        ("gap_is_direct", "Direct or indirect"),
        ("static_scf_converged", "SCF convergence of the static"),
        ("relax_ionic_steps", "Ionic steps"),
        ("volume_change", "Volume change"),
        ("max_angle_change", "Largest angle change"),
        ("structure_check", "Structural check"),
    ):
        assert f"| {label}" in page and f"| {q[name]['compared']} | {q[name]['agree']} |" in page, name
    raw, full = result["labels_from_files"], result["labels_with_outcar_quantities_from_the_table"]
    assert f"{raw['decision']['agree']} of {raw['frameworks']} decisions agree" in page
    assert f"{raw['decision']['undetermined']} are undetermined" in page
    assert f"all {full['decision']['agree']} decisions agree" in page and full["decision"]["disagree"] == 0
    inputs_again = result["inputs_written_again"]["files"]
    for name in ("INCAR", "KPOINTS", "MAGMOM", "POSCAR"):
        assert f"| {name} | {inputs_again[name]['compared']} | {inputs_again[name]['identical']} |" in page, (
            name
        )
    for entry in result["disagreements"]:
        assert entry["run"].split(" [")[0] in page, entry["run"]


# ----------------------------------------------------------------- the real archive
@pytest.mark.reference
def test_the_real_archive_gives_the_committed_result(tmp_path):
    from bench_helpers import git, reference_checkout

    source = reference_checkout()
    assert dft_validation.main(["--source", str(source), "--out", str(tmp_path)]) == 0
    fresh = json.loads((tmp_path / dft_validation.RESULT_NAME).read_text(encoding="utf-8"))
    committed = json.loads(RESULT.read_text(encoding="utf-8"))
    for key in ("mofsift_version", "source"):
        fresh.pop(key), committed.pop(key)
    assert fresh == committed
    if shutil.which("git") and (source / ".git").exists():
        assert (
            git(source, "status", "--short", "--ignored").strip() == ""
        )  # nothing was written into the source


# ------------------------------------------------- the page against the code it describes
def test_the_page_shows_the_preset_and_the_column_dictionary_of_the_code():
    from mofsift.dft import results
    from mofsift.dft.presets import preset_table

    page = PAGE.read_text(encoding="utf-8")
    for row in preset_table(MOFAL_V2):
        if row["stage"] == "rule":
            assert f"| `{row['tag']}` | {row['value']} | `{row['source']}` |" in page, row["tag"]
        else:
            assert f"| {row['stage']} | `{row['tag']}` | `{row['value']}` | `{row['source']}` |" in page, row[
                "tag"
            ]
    assert results.dictionary_markdown(results.RESULT_COLUMNS, results.RESULT_TYPES) in page
    assert results.dictionary_markdown(results.LABEL_COLUMNS, results.LABEL_TYPES) in page
    for dataset in MOFAL_V2.potcar_datasets.values():
        assert f"`{dataset}`" in page
    from mofsift.dft import rules

    for category in rules.CATEGORY_PRIORITY:
        assert f"| `{category}` |" in page, category
    for message in rules.FATAL_MESSAGES:
        assert message in page


def test_the_pages_keep_the_wording_rules():
    magnetism_page = " ".join((ROOT / "docs" / "magnetism.md").read_text(encoding="utf-8").split())
    assert "It is not known to be the magnetic ground state" in magnetism_page
    assert "`high_spin` and `low_spin` of the xTB sub-stage are not magnetic configurations" in magnetism_page
    assert "mofsift ran none of these calculations" in magnetism_page
    for page in (PAGE, ROOT / "docs" / "magnetism.md"):
        text = page.read_text(encoding="utf-8").lower()
        for claim in ("proves", "we recommend", "recommended value", "the ground state is", "is conducting"):
            assert claim not in text, f"{page.name}: {claim}"
    dft_page = " ".join(PAGE.read_text(encoding="utf-8").split())
    assert "It never writes, copies, stores or prints a `POTCAR`" in dft_page
    assert "It never submits a job and never contacts a cluster" in dft_page
    assert "The 45 of 45 is therefore the result after a correction made on these same data" in dft_page
