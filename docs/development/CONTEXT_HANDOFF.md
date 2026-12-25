# Context handoff

For whoever resumes this work. Read this page, then [PROGRESS.md](PROGRESS.md).

- **Task**: extend mofsift into a discovery platform, in six phases (brief of 2026-12-24). Plan:
  [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Decisions and limits on claims:
  [SCIENTIFIC_ASSUMPTIONS.md](SCIENTIFIC_ASSUMPTIONS.md). Audit: [INITIAL_AUDIT.md](INITIAL_AUDIT.md).
- **Repositories**: mofsift, branch `dev/platform` (base `ccd3f77` = `main` on GitHub). Reference
  `MOF_3D_Generator` at `3cadf19` (tags `v1.0`, `v1.1`), read-only.
- **Never**: push, release, submit jobs, upload data, include POTCAR files, edit the reference repository.
- **Checks**: `env -u PYTHONUNBUFFERED python -m pytest -q -m "not external and not relax"`; `ruff check .`;
  `ruff format --check .` (it also formats Python blocks inside Markdown); regenerate the generated files after any
  change of the config model or of a column (commands in the plan).
- **Worktrees**: each package is developed in `/home/claude/work/wt/<name>` on `feat/<name>` and merged centrally;
  helper scripts in `/home/claude/work/tools/` (`regen.sh`, `matrix.sh`, `fullcheck.sh`, conflict helpers).
- **Phases 1 to 6 are on the branch.** What is open: [REMAINING_WORK.md](REMAINING_WORK.md).
- **State**: see the table and the log in PROGRESS.md; each task page under `progress/` lists files, tests run with
  their results, limits and next steps.
