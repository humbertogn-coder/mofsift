"""The job script of a run folder, rendered from a template. Nothing here starts a job.

A template is text with ``{{name}}`` placeholders. mofsift fills the ones that describe the run
(:data:`RUN_VARIABLES`); the user fills the rest through ``dft.job.variables``. A placeholder
without a value becomes ``EDIT_<NAME>``, and the generic template refuses to run while such a
value is left in a line that is not a comment. No account, user name or path of a cluster is
part of the package: the account is given on the ``sbatch`` command line.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from importlib import resources
from pathlib import Path

TEMPLATE_NAME = "vasp_run.slurm"
SCRIPT_NAME = "run.slurm"
RUN_VARIABLES = ("record", "run", "stages", "job_name", "max_relax_rounds", "static_geometry")
"""Placeholders mofsift fills itself; a user value for one of them is refused."""
SITE_VARIABLES = ("time", "nodes", "ntasks", "setup", "vasp_std", "vasp_gam", "launcher")
"""Placeholders of the generic template that depend on the cluster and have no default."""
_PLACEHOLDER = re.compile(r"\{\{\s*([a-z][a-z0-9_]*)\s*\}\}")


class JobScriptError(ValueError):
    """The job script cannot be written as asked."""


def builtin_template() -> str:
    return resources.files("mofsift.dft").joinpath("templates", TEMPLATE_NAME).read_text(encoding="utf-8")


def load_template(path: Path | None) -> str:
    """The text of the user's template, or of the generic one."""
    if path is None:
        return builtin_template()
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as err:
        raise JobScriptError(f"dft.job.template: cannot read {path} ({err.strerror or err})") from err


def placeholders(template: str) -> list[str]:
    return list(dict.fromkeys(_PLACEHOLDER.findall(template)))


def edit_marker(name: str) -> str:
    return f"EDIT_{name.upper()}"


def render(template: str, run: Mapping[str, str], user: Mapping[str, str]) -> tuple[str, list[str]]:
    """The script, and the placeholders that were left as ``EDIT_<NAME>`` for the user to set."""
    clash = sorted(set(user) & set(RUN_VARIABLES))
    if clash:
        raise JobScriptError(f"dft.job.variables: {', '.join(clash)} is set by mofsift for every run")
    known = set(placeholders(template))
    unused = sorted(set(user) - known)
    if unused:
        raise JobScriptError(
            f"dft.job.variables: the template has no placeholder {', '.join(unused)} "
            f"(it has: {', '.join(sorted(known - set(RUN_VARIABLES))) or 'none'})"
        )
    left: list[str] = []

    def fill(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in run:
            return str(run[name])
        if name in user:
            return str(user[name])
        if name not in left:
            left.append(name)
        return f"# {edit_marker(name)}" if name == "setup" else edit_marker(name)

    return _PLACEHOLDER.sub(fill, template), left
