"""What leaves the repository: names and numbers that must agree, and files that must stay behind."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
import zipfile
from fnmatch import fnmatch
from pathlib import Path

import pytest
import yaml

import mofsift

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_deposit  # noqa: E402

PENDING = build_deposit.pending((ROOT / build_deposit.PENDING).read_text("utf-8"))
STUDY_DOI = "10.5281/zenodo.25618593"


def project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))


def test_the_two_citation_files_say_the_same():
    """Zenodo reads .zenodo.json and then ignores CITATION.cff, so the two must not drift apart."""
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))
    zenodo = json.loads((ROOT / ".zenodo.json").read_text("utf-8"))
    assert cff["title"] == zenodo["title"] and cff["keywords"] == zenodo["keywords"]
    assert cff["license"] == zenodo["license"] == project()["project"]["license"]
    names = [f"{a['family-names']}, {a['given-names']}" for a in cff["authors"]]
    assert names == [c["name"] for c in zenodo["creators"]]
    assert [a["affiliation"] for a in cff["authors"]] == [c["affiliation"] for c in zenodo["creators"]]
    families = [a["family-names"] for a in cff["authors"]]
    for family, author in zip(families, project()["project"]["authors"], strict=True):
        assert author["name"].endswith(family)


def test_the_doi_of_the_study_is_not_taken_for_that_of_the_package():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))
    zenodo = json.loads((ROOT / ".zenodo.json").read_text("utf-8"))
    assert cff.get("doi") != STUDY_DOI and "doi" not in zenodo
    related = {r["identifier"]: r["relation"] for r in zenodo["related_identifiers"]}
    assert related[STUDY_DOI] == "references"


def test_the_next_major_version_of_pormake_is_not_installed_by_itself():
    """1.0 changed the cell it builds; see the note in pyproject.toml. Raise the limit with the code."""
    (wanted,) = project()["project"]["optional-dependencies"]["generate"]
    assert wanted == "pormake>=0.2.3,<1"


def test_the_website_has_one_address():
    """It will change when the project gets a domain: then in all these places at once."""
    urls = project()["project"]["urls"]
    home = urls["Homepage"]
    assert home.startswith("https://") and home.endswith("/")
    assert yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))["url"] == home
    readme = (ROOT / "README.md").read_text("utf-8")
    hosts = set(re.findall(r"https://[\w.-]*workers\.dev/", readme + json.dumps(urls)))
    assert hosts == {home}
    for path in ("explorer/", "start/", "examples/#recipes"):
        assert f"{home}{path}" in readme


def test_a_development_version_claims_no_release():
    if "dev" not in mofsift.__version__:
        pytest.skip("this is a release")
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))
    assert "date-released" not in cff and "doi" not in cff
    readme = (ROOT / "README.md").read_text("utf-8")
    assert "no release yet" in readme and "pip install mofsift\n" not in readme


def test_files_without_a_settled_licence_are_in_no_package():
    assert PENDING
    if (ROOT / "LEFT_OUT.txt").is_file():
        pytest.skip("this is the curated archive, which does not hold them")
    for path in PENDING:
        assert (ROOT / path).is_file(), f"{path} does not exist; remove it from the list"
    targets = project()["tool"]["hatch"]["build"]["targets"]
    assert targets["wheel"]["packages"] == ["src/mofsift"]
    roots = [p.strip("/") for p in targets["sdist"]["include"]]
    for path in PENDING:
        assert not any(path == r or path.startswith(r + "/") for r in roots), path


def test_the_pages_that_quote_files_without_a_settled_licence_are_listed():
    """The curated archive leaves out the files and not the pages. docs/releasing.md lists the pages."""
    data = [Path(p).name for p in PENDING if p.startswith("docs/data/")]
    pages = [
        p
        for p in (ROOT / "docs").glob("*.md")
        if f"docs/{p.name}" not in PENDING and p.name != "releasing.md"
    ]
    quoting = {p.name for p in pages if any(name in p.read_text("utf-8") for name in data)}
    text = (ROOT / "docs/releasing.md").read_text("utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| Curated archive"))
    assert set(re.findall(r"\]\(([\w-]+\.md)\)", row)) == quoting


def test_the_curated_archive_leaves_them_out_and_is_reproducible(tmp_path):
    if subprocess.run(["git", "rev-parse"], cwd=ROOT, capture_output=True).returncode:
        pytest.skip("not a git checkout")
    tracked = subprocess.run(["git", "ls-files", build_deposit.PENDING], cwd=ROOT, capture_output=True).stdout
    committed = subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{build_deposit.PENDING}"], cwd=ROOT, capture_output=True
    )
    if not tracked or committed.returncode:
        pytest.skip("the list is not committed yet")
    first, kept, left = build_deposit.build("HEAD", tmp_path / "a")
    second, _, _ = build_deposit.build("HEAD", tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    assert set(PENDING) <= set(left) and not set(PENDING) & set(kept)
    names = [n.split("/", 1)[1] for n in zipfile.ZipFile(first).namelist()]
    assert names == kept and "LEFT_OUT.txt" in names and "src/mofsift/api.py" in names
    for bad in ("*POTCAR*", "*qmof.csv", "docs/development/*"):
        assert not [n for n in names if fnmatch(n, bad) and not n.endswith(".spec")], bad


def test_links_of_the_readme_work_on_the_package_index():
    """The package index shows the README alone, so its relative links are rewritten when it is built."""
    hook = project()["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]
    rule = hook["substitutions"][0]
    text = (ROOT / "README.md").read_text("utf-8")
    shown = re.sub(rule["pattern"], rule["replacement"], text)
    links = re.findall(r"\]\(([^)\s]+)\)", shown)
    assert links and all(link.startswith(("https://", "#")) for link in links)
    for path in re.findall(r"blob/main/([^)#\s]+)", shown):
        assert (ROOT / path).exists(), path
