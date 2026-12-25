"""The text of VASP input files: POSCAR, INCAR, KPOINTS and ``POTCAR.spec``.

Every function returns text; nothing here writes a file, so that a dry run and a real run
produce the same bytes. No time stamp, host name or path enters a file. No function reads or
writes a ``POTCAR``, except :func:`check_potcar`, which reads the title lines of a file the
user assembled and nothing else.
"""

from __future__ import annotations

import difflib
import importlib.util
import json
import re
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from mofsift.dft.config import DftIncarConfig, DftKpointsConfig, IncarValue
from mofsift.dft.presets import Preset

SPEC_NAME = "POTCAR.spec"
SPEC_HOW = (
    "Build the POTCAR yourself from your licensed copy of the VASP PAW library: concatenate the "
    "POTCAR files of the datasets above, in this order (the element order of the POSCAR). "
    "mofsift never writes, copies or stores a POTCAR. Check the result with: "
    "mofsift dft check-potcar POTCAR --spec POTCAR.spec"
)


class InputError(ValueError):
    """An input file cannot be written as asked."""


# ----------------------------------------------------------------------------- structure
def sorted_structure(atoms: Atoms) -> Atoms:
    """The atoms grouped by element, in the order VASP input writers of pymatgen use.

    Elements are ordered by electronegativity (``Structure.get_sorted_structure``), atoms of one
    element keep their order. This is the order of the POSCAR files of the reference study, and
    the order of MAGMOM and of ``POTCAR.spec``.
    """
    from pymatgen.core import Element

    symbols = atoms.get_chemical_symbols()
    order = sorted(range(len(atoms)), key=lambda i: Element(symbols[i]).X)
    return atoms[order]


def element_order(symbols: Sequence[str]) -> list[str]:
    """The elements in order of first appearance."""
    return list(dict.fromkeys(symbols))


def poscar_text(atoms: Atoms) -> str:
    """A POSCAR (VASP 5 format, direct coordinates) as pymatgen writes it; atoms must be grouped."""
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.vasp import Poscar

    symbols = atoms.get_chemical_symbols()
    blocks = [s for i, s in enumerate(symbols) if i == 0 or symbols[i - 1] != s]
    if len(blocks) != len(set(blocks)):
        raise InputError("the atoms are not grouped by element; use sorted_structure first")
    structure = AseAtomsAdaptor.get_structure(atoms)
    return Poscar(structure, sort_structure=False).get_str()


# -------------------------------------------------------------------------------- KPOINTS
def round_half_even(x: float) -> int:
    """Python's ``round``: to the nearest integer, a tie to the even one (the study's code)."""
    return round(x)


def density_mesh(lengths: Sequence[float], length: float) -> tuple[int, int, int]:
    """``n_i = max(1, round(length / a_i))`` for each lattice-vector length ``a_i`` (angstrom).

    ``round`` is Python's: a tie goes to the even integer (25 / 10 = 2.5 gives 2).
    """
    return tuple(max(1, round_half_even(length / float(a))) for a in lengths)  # type: ignore[return-value]


@dataclass(frozen=True)
class Mesh:
    grid: tuple[int, int, int]
    rule: str

    @property
    def n_points(self) -> int:
        """Points of the full grid (before symmetry reduction by VASP)."""
        return int(np.prod(self.grid))


def kpoint_mesh(atoms: Atoms, stage: str, cfg: DftKpointsConfig, preset: Preset) -> Mesh:
    """The Gamma-centred mesh of a stage, and the rule that gave it."""
    lengths = [float(x) for x in atoms.cell.lengths()]
    if cfg.mode == "gamma":
        return Mesh((1, 1, 1), "Gamma point only (dft.kpoints.mode: gamma)")
    if cfg.mode == "density":
        assert cfg.length is not None
        return Mesh(
            density_mesh(lengths, cfg.length),
            f"n_i = max(1, round({cfg.length:g} / a_i)) (dft.kpoints.mode: density)",
        )
    if stage == "relax" and min(lengths) >= preset.gamma_relax_min_length:
        return Mesh(
            (1, 1, 1),
            f"Gamma point only: relaxation, every lattice vector is at least "
            f"{preset.gamma_relax_min_length:g} angstrom (preset {preset.name})",
        )
    return Mesh(
        density_mesh(lengths, preset.k_length),
        f"n_i = max(1, round({preset.k_length:g} / a_i)) (preset {preset.name})",
    )


def kpoints_text(grid: Sequence[int]) -> str:
    """A Gamma-centred automatic mesh, as ``Kpoints.gamma_automatic`` of pymatgen writes it."""
    return "Automatic kpoint scheme\n0\nGamma\n" + " ".join(str(int(n)) for n in grid) + "\n"


# ---------------------------------------------------------------------------------- INCAR
def format_value(value: IncarValue) -> str:
    if isinstance(value, bool):
        return ".TRUE." if value else ".FALSE."
    if isinstance(value, float):
        return repr(value)
    return str(value)


_KNOWN_TAGS: frozenset[str] | None = None


def known_incar_tags() -> frozenset[str]:
    """The INCAR tags pymatgen knows (its ``incar_parameters.json``), read without importing it."""
    global _KNOWN_TAGS
    if _KNOWN_TAGS is None:
        spec = importlib.util.find_spec("pymatgen")
        folder = Path(next(iter(spec.submodule_search_locations))) if spec else None  # type: ignore[arg-type]
        path = folder / "io" / "vasp" / "incar_parameters.json" if folder else None
        try:
            _KNOWN_TAGS = frozenset(json.loads(path.read_text(encoding="utf-8")))  # type: ignore[union-attr]
        except (OSError, ValueError, AttributeError):
            _KNOWN_TAGS = frozenset()
    return _KNOWN_TAGS


def check_user_tags(cfg: DftIncarConfig) -> None:
    """Refuse a user tag that is not a VASP tag (VASP would ignore it without a word)."""
    known = known_incar_tags()
    if not known:
        return
    for where in ("all", "relax", "static"):
        for tag in getattr(cfg, where):
            if tag not in known and tag not in cfg.allow_unknown_tags:
                close = difflib.get_close_matches(tag, sorted(known), n=1)
                hint = f"; did you mean {close[0]}?" if close else ""
                raise InputError(
                    f"dft.incar.{where}: {tag} is not an INCAR tag known to pymatgen{hint} "
                    "(list it under dft.incar.allow_unknown_tags if it is right)"
                )


@dataclass
class Incar:
    """The tags of one INCAR in the order they are written, and where each value comes from."""

    system: str
    tags: dict[str, str] = field(default_factory=dict)
    origin: dict[str, str] = field(default_factory=dict)
    removed: dict[str, str] = field(default_factory=dict)
    """Tags of the preset that are not written, with the reason (VASP then uses its default)."""

    def text(self) -> str:
        lines = [f"SYSTEM = {self.system}", *(f"{k} = {v}" for k, v in self.tags.items())]
        return "\n".join(lines) + "\n"

    def set(self, tag: str, value: str, origin: str) -> None:
        self.tags[tag] = value
        self.origin[tag] = origin
        self.removed.pop(tag, None)

    def remove(self, tag: str, why: str) -> None:
        if self.tags.pop(tag, None) is not None:
            self.origin.pop(tag, None)
            self.removed[tag] = why

    def as_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "tags": dict(self.tags),
            "origin": dict(self.origin),
            "left_to_vasp_default": dict(self.removed),
        }


def build_incar(
    *,
    system: str,
    stage: str,
    symbols: Sequence[str],
    magmom: str,
    isym_zero: bool,
    n_kpoints: int,
    preset: Preset,
    user: DftIncarConfig,
) -> Incar:
    """The INCAR of one stage: fixed tags of the preset, MAGMOM, its rules, then the user's tags.

    The order of the tags and of the rules is that of ``write_inputs`` of the study, so that the
    file can be compared line by line with an archived one. A user tag replaces a value in place
    or is appended; a user tag set to null removes the tag. A rule of the preset does not undo a
    choice of the user: with ``ALGO`` set by the user the rule ``algo_all`` is not applied, and so
    on for ``ISYM``, ``KPAR``, ``ISMEAR`` and ``SIGMA``.
    """
    if stage not in preset.stage_tags:
        raise InputError(f"unknown stage {stage!r}")
    overrides: dict[str, IncarValue | None] = {**user.all, **getattr(user, stage)}
    incar = Incar(system=system)
    for tag in preset.stage_tags[stage]:
        incar.set(tag.name, tag.value, f"preset {preset.name} ({tag.source})")
    incar.set("MAGMOM", magmom, "mofsift (dft.magnetism)")
    rule = {r.name: r for r in preset.rules}

    def by_rule(name: str) -> str:
        return f"preset {preset.name}, rule {name} ({rule[name].source})"

    if isym_zero and "ISYM" not in overrides:
        incar.set("ISYM", "0", by_rule("isym_broken_symmetry"))
    if set(symbols) & preset.algo_all_elements and "ALGO" not in overrides:
        incar.set("ALGO", "All", by_rule("algo_all"))
    if n_kpoints >= 2 and "KPAR" not in overrides:
        incar.set("KPAR", "2", by_rule("kpar"))
    algo = overrides.get("ALGO", incar.tags.get("ALGO"))
    smearing_by_user = "ISMEAR" in overrides or "SIGMA" in overrides
    if stage == "static" and n_kpoints >= 4 and str(algo) != "All" and not smearing_by_user:
        incar.set("ISMEAR", "-5", by_rule("tetrahedron"))
        incar.remove("SIGMA", by_rule("tetrahedron"))
    for tag, value in overrides.items():
        if value is None:
            if tag in incar.tags:
                incar.remove(tag, "removed by the user (dft.incar): VASP default")
        else:
            incar.set(tag, format_value(value), "user (dft.incar)")
    if str(incar.tags.get("ISPIN")) != "2" and any(m != 0 for m in _expand(magmom)):
        raise InputError(
            f"ISPIN = {incar.tags.get('ISPIN', '(VASP default 1)')} contradicts the initial moments "
            "mofsift writes (MAGMOM); keep ISPIN = 2 or set every moment to 0 in dft.magnetism"
        )
    return incar


def _expand(magmom: str) -> list[float]:
    from mofsift.dft.magnetism import parse_magmom

    return parse_magmom(magmom)


def parse_incar(text: str) -> dict[str, str]:
    """``TAG = value`` lines of an INCAR as a dict; comments after ``#`` or ``!`` are dropped."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        for part in re.split(r";", re.split(r"[#!]", line, maxsplit=1)[0]):
            if "=" in part:
                key, value = part.split("=", 1)
                if key.strip():
                    out[key.strip().upper()] = value.strip()
    return out


# ----------------------------------------------------------------------------- POTCAR.spec
def potcar_datasets(
    elements: Sequence[str], preset: Preset, user: Mapping[str, str]
) -> list[tuple[str, str, str]]:
    """(element, dataset, where the choice comes from) for each element, in the order given."""
    out, unknown = [], []
    for element in elements:
        if element in user:
            out.append((element, user[element], "user (dft.potcar.datasets)"))
        elif element in preset.potcar_datasets:
            out.append(
                (element, preset.potcar_datasets[element], f"preset {preset.name} ({preset.potcar_source})")
            )
        else:
            unknown.append(element)
    if unknown:
        raise InputError(
            f"no pseudopotential dataset is named for {', '.join(unknown)}: the preset {preset.name} "
            "records none, and mofsift does not guess one; name it under dft.potcar.datasets"
        )
    return out


def potcar_spec_text(datasets: Sequence[tuple[str, str, str]], library: str) -> str:
    """``POTCAR.spec``: one line ``element dataset`` per element in POSCAR order, then how to use it."""
    lines = [
        "# POTCAR.spec: which pseudopotential dataset each element needs. This is not a POTCAR.",
        f"# Library the dataset names refer to: {library}",
        "# element dataset",
        *(f"{element} {dataset}" for element, dataset, _ in datasets),
    ]
    wrapped = textwrap.wrap(SPEC_HOW, width=98, initial_indent="# ", subsequent_indent="# ")
    return "\n".join([*lines, *wrapped]) + "\n"


def parse_potcar_spec(text: str) -> list[tuple[str, str]]:
    """(element, dataset) per line of a ``POTCAR.spec``.

    A line with one word (the format of the reference study: the element only) gives the element
    as the dataset name.
    """
    out = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].split()
        if not line:
            continue
        if len(line) > 2:
            raise InputError(f"POTCAR.spec: cannot read the line {raw.strip()!r}")
        out.append((line[0], line[-1]))
    if not out:
        raise InputError("POTCAR.spec names no element")
    return out


_TITEL_RE = re.compile(r"^\s*TITEL\s*=\s*(.*\S)\s*$")


@dataclass
class PotcarCheck:
    ok: bool
    expected: list[tuple[str, str]]
    found: list[str]
    """Dataset names read from the TITEL lines, in file order."""
    problems: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "expected": [{"element": e, "dataset": d} for e, d in self.expected],
            "found": list(self.found),
            "problems": list(self.problems),
        }


def potcar_titles(path: str | Path) -> list[str]:
    """Dataset names of the TITEL lines of a POTCAR, in order. Nothing else of the file is kept.

    A title reads ``TITEL  = PAW_PBE Cu_pv 06Sep2000``; the dataset name is its second word.
    The file is read line by line and no line is stored.
    """
    names = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "TITEL" not in line:
                continue
            match = _TITEL_RE.match(line)
            if match:
                words = match.group(1).split()
                names.append(words[1] if len(words) > 1 else words[0])
    return names


def check_potcar(potcar: str | Path, spec: str | Path) -> PotcarCheck:
    """Compare the datasets of a POTCAR, by title and order, with a ``POTCAR.spec``."""
    expected = parse_potcar_spec(Path(spec).read_text(encoding="utf-8"))
    found = potcar_titles(potcar)
    problems = []
    if not found:
        problems.append("the file holds no TITEL line: it is not a POTCAR")
    elif len(found) != len(expected):
        problems.append(f"{len(found)} dataset(s) in the POTCAR, {len(expected)} element(s) in the spec")
    for position, ((element, dataset), name) in enumerate(zip(expected, found, strict=False), start=1):
        if name != dataset:
            same_element = name.split("_")[0] == element
            what = "another dataset of the element" if same_element else "another element"
            problems.append(
                f"position {position}: the spec names {dataset} for {element}, the POTCAR holds {name} "
                f"({what})"
            )
    return PotcarCheck(not problems, expected, found, problems)
