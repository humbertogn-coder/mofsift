# Releasing mofsift

For maintainers. The version on `main` is a development version (`X.Y.Z.dev0`) between releases.

## Before the first release (0.1.0)

State on December 30, 2026. *Required* boxes belong to the release; *recommended* ones may stay open if the page
named says so.

| | Item | Kind | State |
|---|---|---|---|
| ☐ | [CI](https://github.com/humbertogn-coder/mofsift/actions/workflows/ci.yml?query=branch%3Amain) green on the very commit that is released, in every job of [validation.md](validation.md#tests) | required | look at that commit; an earlier green run does not count |
| ☐ | Licence of the files in `scripts/pending_permission.txt`, or the curated archive for the deposit | required | the authors decide |
| ☐ | Authors, order, spelling of the names, affiliations, ORCID in `CITATION.cff` and `.zenodo.json` | required | the authors confirm |
| ☐ | A person outside the project follows [install.md](install.md) and [python.md](python.md) | recommended | nobody yet |
| ☐ | `examples/slurm/smoke_test.slurm` submitted once, then a small job array ([describe.md](describe.md#on-a-cluster)) | recommended | not run; [validation.md](validation.md) says so |
| ☐ | One run under WSL | recommended | not run; [install.md](install.md) says so |
| ☐ | The Zeo++ `network` binary | recommended | tested against a stand-in; [install.md](install.md) says so |
| ☐ | PORMAKE and CHGNet on Windows | recommended | not run; [install.md](install.md) says so |

## Steps

1. **Choose the version.** Semantic versioning. Before 1.0 a minor version (0.2.0) may change
   the config, the columns or the bundle; say so in the changelog. A change of the bundle that an
   older reader cannot ignore needs a new major `schema_version` in
   `src/mofsift/export/bundle.py`, because viewers check it.

2. **Start from a clean `main` with green CI.** Look at the run of the commit itself, not at that of a branch.

   ```bash
   git status                      # nothing to commit
   pytest -m "not external"        # core tier
   pytest -m external              # needs PORMAKE, pyzeo and tblite; runs the tutorial
   ruff check . && ruff format --check .
   ```

3. **Regenerate what is generated and confirm that nothing changes.**

   ```bash
   python -m mofsift.config > src/mofsift/schemas/config.schema.json
   python -m mofsift.export.schemas src/mofsift/schemas
   python -m mofsift.docgen docs
   git status                      # still nothing to commit
   ```

4. **Set the version in the two places that hold it** (a test checks that they agree):

   - `src/mofsift/__init__.py`: `__version__ = "0.1.0"`
   - `CITATION.cff`: `version: 0.1.0`, and add `date-released: YYYY-MM-DD`

   In `CHANGELOG.md`, rename `## [Unreleased]` to `## [0.1.0] - YYYY-MM-DD` and put a new, empty
   `## [Unreleased]` above it. In `README.md` update the status note, and in `pyproject.toml` the
   "Development Status" classifier. Finish [release-notes-0.1.0.md](release-notes-0.1.0.md).

5. **Build and check the packages**, in a new folder and from a clean checkout.

   ```bash
   pip install build twine
   python -m build --outdir dist-0.1.0
   python -m twine check dist-0.1.0/*
   (cd dist-0.1.0 && sha256sum mofsift-* > SHA256SUMS)
   python -m venv /tmp/release-env
   /tmp/release-env/bin/pip install dist-0.1.0/*.whl
   cd /tmp && /tmp/release-env/bin/mofsift --version && /tmp/release-env/bin/mofsift doctor
   ```

   The version printed must be the new one, and `doctor` must find the core tools.

6. **Decide how the DOI is made, before the GitHub release exists.** One way only, never both for one version.

   - *Automatic.* Zenodo archives the snapshot of the tag, with every tracked file. It is an option only when
     `scripts/pending_permission.txt` names no file. Sign in to Zenodo with GitHub and switch on this one
     repository; the release of step 8 then makes the record.
   - *By hand.* `python scripts/build_deposit.py --rev v0.1.0 --out dist-deposit` writes the archive without these
     files. Leave the repository switched off in Zenodo, create a new upload, and take title, description,
     authors, keywords and related identifiers from `.zenodo.json`.

   `.zenodo.json` holds the metadata for Zenodo and is meant to be read instead of `CITATION.cff`; a test keeps
   the two equal. The DOI 10.5281/zenodo.25618593 is that of the DFT data of the study: it is a related
   identifier and never the DOI of mofsift.

7. **Commit, tag and push.**

   ```bash
   git commit -am "Release 0.1.0"
   git tag -a v0.1.0 -m "mofsift 0.1.0"
   git push && git push origin v0.1.0
   ```

8. **Create the release on GitHub** from the tag (Releases, "Draft a new release"). Paste the release notes and
   attach the two packages and `SHA256SUMS`.

9. **Check the record on Zenodo**: authors, licence, the files, and that both DOIs open: the one of the version and the
   general one of all versions. If the record is missing or wrong, look for the cause in the existing one before
   making another.

10. **PyPI** (below), then **go back to a development version**: `0.2.0.dev0` in the two places of step 4. Write the
    DOIs in `README.md` and `CITATION.cff`: the general one to cite the project, that of the version to repeat a
    result. Update the website; the steps are in the README of its own repository. It installs and cites one commit or
    tag, and refuses to build when a part of it comes from another.

## PyPI

A file uploaded to PyPI can never be replaced: a mistake needs a new version number. **The name `mofsift` was free on
December 27, 2026 and nobody holds it for us.** Until it is registered, no page may tell people to run
`pip install mofsift`, because anybody could publish something under that name.

`.github/workflows/publish-pypi.yml` uploads the files of a GitHub release without a stored password (trusted
publishing). It runs only when a person starts it. Once, before the first use:

1. On PyPI, with two-factor authentication: "Publishing", add a pending publisher with project `mofsift`, owner
   `humbertogn-coder`, repository `mofsift`, workflow `publish-pypi.yml`, environment `pypi`.
2. On GitHub: Settings, Environments, new environment `pypi`, with yourself as required reviewer and `v*` tags or
   `main` as the only allowed source.

Then, for each release: Actions, "Publish to PyPI", "Run workflow", the tag. Afterwards, in a new environment:

```bash
python -m pip install "mofsift==0.1.0"
python -c "import mofsift; print(mofsift.__version__)"
```

Only then change the install commands of the README and of [install.md](install.md) to the package index.

## What may be distributed, and what waits for the authors

`scripts/pending_permission.txt` names the files whose source no licence covers yet, and says for each what it holds. The
folders behind them are `data/prerelaxed`, `data/xtb` and `runs` of the reference repository.

| Where | What it holds of them | State |
|---|---|---|
| Wheel and sdist | none; a test and the `build` job look | may be distributed |
| Curated archive (`scripts/build_deposit.py`) | none of the files. Four of its pages quote numbers from them: [benchmarks.md](benchmarks.md), [dft.md](dft.md), [magnetism.md](magnetism.md), [relaxation-value.md](relaxation-value.md) | the authors confirm the quoted numbers |
| Snapshot of a tag, which GitHub offers and Zenodo would archive by itself | all of them | only after the authors name the three folders in the licence of the reference repository |
| Website, page Benchmarks | numbers from two of them, `manifest.json` and `relaxation_value_mof45.json`; marked as a draft and kept from search engines | the authors read the page |

Nobody but the authors changes this table's last column: not a licence, not an author, not `benchmarksReviewed` of the
website.

## What a release must not contain

Checked by `mofsift validate` for bundles, by `.gitignore` for the repository and by `tests/test_distribution.py`
for the packages; look anyway.

- Unpublished results, structures or predictions of a study.
- `qmof.csv` or any other third-party dataset. The package ships counts derived from QMOF, with
  its licence and citation, not the data.
- VASP files (`POTCAR`, `WAVECAR`, `CHGCAR`), trained models, credentials, account names of a
  cluster.
- Files of `scripts/pending_permission.txt`, as long as it names any.
