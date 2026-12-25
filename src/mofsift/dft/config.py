"""The ``dft`` section of the config.

Everything is optional and nothing in the pipeline reads it: the section only matters to the
``mofsift dft`` commands. This module must not import :mod:`mofsift.config` (which imports
it) nor anything slow.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IncarValue = bool | int | float | str
StageName = Literal["relax", "static"]
STAGES: tuple[str, ...] = ("relax", "static")

RESERVED_TAGS = ("SYSTEM", "MAGMOM")
"""INCAR tags that the package writes itself and a user may therefore not set."""
STATIC_FIXED_TAGS = ("IBRION", "NSW")
"""Tags that make a stage a static calculation; an override would change what the stage is."""

NAMED_CONFIGURATIONS = ("ferro", "alternating", "pairs", "enumerate")
RESERVED_LABELS = ("fm", "afm", "afmbs")
_LABEL_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_TAG_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_ELEMENT_RE = re.compile(r"^[A-Z][a-z]?$")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


def _check_tags(tags: dict[str, IncarValue | None], where: str) -> dict[str, IncarValue | None]:
    for tag in tags:
        if not _TAG_RE.match(tag):
            raise ValueError(f"{tag!r} is not an INCAR tag (tags are written in capitals, for example ENCUT)")
        if tag in RESERVED_TAGS:
            raise ValueError(
                f"{tag} cannot be set in dft.incar.{where}: mofsift writes it itself"
                + (" from dft.magnetism" if tag == "MAGMOM" else "")
            )
    return tags


class DftIncarConfig(_Model):
    """INCAR tags set by the user, on top of the preset. A tag set to null is left out of the file."""

    all: dict[str, IncarValue | None] = Field(
        default_factory=dict,
        description="Tags for every stage, as TAG: value. null removes a tag of the preset, which "
        "leaves it to the default of VASP. SYSTEM and MAGMOM cannot be set.",
    )
    relax: dict[str, IncarValue | None] = Field(
        default_factory=dict, description="Tags for the relaxation only; they win over 'all'."
    )
    static: dict[str, IncarValue | None] = Field(
        default_factory=dict,
        description="Tags for the static calculation only; they win over 'all'. IBRION and NSW "
        "cannot be set here.",
    )
    allow_unknown_tags: list[str] = Field(
        default_factory=list,
        description="Tags that 'mofsift dft prepare' accepts although the tag list of pymatgen does "
        "not know them. Any other unknown tag is refused, because VASP ignores a misspelt tag.",
    )

    @field_validator("all", "relax", "static")
    @classmethod
    def _tags(cls, v: dict[str, IncarValue | None], info) -> dict[str, IncarValue | None]:
        return _check_tags(v, info.field_name)

    @model_validator(mode="after")
    def _static_stays_static(self) -> DftIncarConfig:
        for tag in STATIC_FIXED_TAGS:
            if tag in self.static:
                raise ValueError(
                    f"{tag} cannot be set in dft.incar.static: the stage is a calculation at fixed "
                    "geometry (IBRION = -1, NSW = 0)"
                )
        if self.relax.get("NSW") == 0:
            raise ValueError("dft.incar.relax: NSW = 0 would make the relaxation a static calculation")
        return self


class DftKpointsConfig(_Model):
    """The k-point mesh. Always centred on Gamma."""

    mode: Literal["preset", "gamma", "density"] = Field(
        "preset",
        description="preset: the rule of the preset. gamma: the Gamma point only, in every stage. "
        "density: n_i = max(1, round(length / a_i)) along each lattice vector of length a_i, in "
        "every stage.",
    )
    length: float | None = Field(
        None,
        gt=0,
        le=1000,
        description="The length of the density rule, in angstrom. Required with mode: density; "
        "not allowed otherwise.",
    )

    @model_validator(mode="after")
    def _length_with_density(self) -> DftKpointsConfig:
        if self.mode == "density" and self.length is None:
            raise ValueError("mode: density needs 'length' (angstrom)")
        if self.mode != "density" and self.length is not None:
            raise ValueError(f"'length' is only used with mode: density (mode is {self.mode})")
        return self


class DftPotcarConfig(_Model):
    """Which pseudopotential dataset is named for each element in POTCAR.spec."""

    datasets: dict[str, str] = Field(
        default_factory=dict,
        description="Dataset per element, for example {V: V_sv}. Wins over the preset. An element "
        "that neither the preset nor this key names stops the preparation of its structure.",
    )
    library: str | None = Field(
        None,
        description="Name of the PAW library the datasets are meant from, written into POTCAR.spec "
        "as a comment (for example potpaw_PBE.54). null = the library the preset names.",
    )

    @field_validator("datasets")
    @classmethod
    def _names(cls, v: dict[str, str]) -> dict[str, str]:
        for element, dataset in v.items():
            if not _ELEMENT_RE.match(element):
                raise ValueError(f"{element!r} is not an element symbol")
            if not re.match(r"^[A-Za-z0-9_.+-]+$", dataset) or not dataset.startswith(element):
                raise ValueError(
                    f"dataset {dataset!r} for {element}: a dataset name starts with the element "
                    f"symbol, for example {element} or {element}_pv"
                )
        return v


class DftEnumerateConfig(_Model):
    """The budget of the enumeration of collinear configurations (configuration 'enumerate')."""

    max_configurations: int = Field(
        4,
        ge=1,
        le=64,
        description="Hard cap on the configurations kept, the ferromagnetic one included. The "
        "command says so when the cap cuts the list.",
    )
    remove_symmetry_equivalent: bool = Field(
        False,
        description="Also remove configurations that a symmetry operation of the structure maps "
        "onto one already kept.",
    )
    symmetry_tolerance: float = Field(
        0.01,
        gt=0,
        le=1.0,
        description="Distance tolerance (angstrom) of the symmetry search and of the matching of "
        "sites, used with remove_symmetry_equivalent.",
    )


class DftMagnetismConfig(_Model):
    """Initial magnetic moments and the configurations a run is prepared for."""

    initial_moments: dict[str, float] = Field(
        default_factory=dict,
        description="Initial moment per element in Bohr magnetons, for example {V: 3.0}. Wins over "
        "the preset. A metal that neither names stops the preparation of its structure.",
    )
    configurations: list[str] = Field(
        default_factory=lambda: ["ferro"],
        description="Configurations to prepare, the first one being the reference run: ferro "
        "(all moments parallel), alternating (signs alternate over the magnetic sites in POSCAR "
        "order), pairs (+m and -m on the two metals of every isolated pair), enumerate (flipped "
        "subsets within dft.magnetism.enumerate), or a label defined under 'explicit'.",
    )
    explicit: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Configurations given by hand, as label: [moments of the magnetic sites in "
        "POSCAR order, in Bohr magnetons]. A structure with another number of magnetic sites is "
        "reported and skipped for that label.",
    )
    sibling_stages: Literal["static", "all"] = Field(
        "static",
        description="What the configurations after the first one run: static = one static "
        "calculation at the relaxed geometry of the reference run; all = the same stages as the "
        "reference run, from the same start structure.",
    )
    enumerate: DftEnumerateConfig = Field(default_factory=DftEnumerateConfig)

    @field_validator("initial_moments")
    @classmethod
    def _moments(cls, v: dict[str, float]) -> dict[str, float]:
        for element, moment in v.items():
            if not _ELEMENT_RE.match(element):
                raise ValueError(f"{element!r} is not an element symbol")
            if not abs(moment) <= 10:
                raise ValueError(f"initial moment of {element}: {moment} is not between -10 and 10")
        return v

    @field_validator("explicit")
    @classmethod
    def _labels(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        for label, moments in v.items():
            if not _LABEL_RE.match(label):
                raise ValueError(
                    f"label {label!r}: use lower-case letters, digits and '_', starting with a letter"
                )
            if label in RESERVED_LABELS or label in NAMED_CONFIGURATIONS or label.startswith("flip"):
                raise ValueError(f"label {label!r} is used by mofsift; choose another")
            if not moments:
                raise ValueError(f"label {label!r}: give one moment per magnetic site")
            if any(not abs(m) <= 10 for m in moments):
                raise ValueError(f"label {label!r}: a moment is not between -10 and 10")
        return v

    @model_validator(mode="after")
    def _known_configurations(self) -> DftMagnetismConfig:
        if not self.configurations:
            raise ValueError("configurations: name at least one (the default is [ferro])")
        seen: set[str] = set()
        for name in self.configurations:
            if name not in NAMED_CONFIGURATIONS and name not in self.explicit:
                raise ValueError(
                    f"configurations: {name!r} is neither one of {', '.join(NAMED_CONFIGURATIONS)} "
                    "nor a label defined under 'explicit'"
                )
            if name in seen:
                raise ValueError(f"configurations: {name!r} is listed twice")
            seen.add(name)
        if self.configurations[0] == "enumerate":
            raise ValueError(
                "configurations: 'enumerate' cannot be the first entry; the first one is the "
                "reference run (the enumeration starts with the ferromagnetic configuration, so "
                "write [ferro, enumerate])"
            )
        return self


class DftJobConfig(_Model):
    """The job script written into every run folder. mofsift never submits it."""

    template: Path | None = Field(
        None,
        description="A job-script template of your own, with {{name}} placeholders. null = the "
        "generic Slurm template of the package.",
    )
    variables: dict[str, str] = Field(
        default_factory=dict,
        description="Values for the placeholders of the template, for example {time: '12:00:00', "
        "ntasks: '48'}. A placeholder without a value is written as EDIT_<NAME>, and the script "
        "refuses to run while one is left. Account names do not belong here: give the account on "
        "the sbatch command line.",
    )

    @field_validator("variables")
    @classmethod
    def _variable_names(cls, v: dict[str, str]) -> dict[str, str]:
        for name, value in v.items():
            if not re.match(r"^[a-z][a-z0-9_]*$", name):
                raise ValueError(f"variable {name!r}: use lower-case letters, digits and '_'")
            if name == "account":
                raise ValueError(
                    "an account is not stored in a config or a job script; give it on the command "
                    "line: sbatch --account=... run.slurm"
                )
            if "\n" in value and name != "setup":
                raise ValueError(f"variable {name!r}: only 'setup' may span several lines")
        return v


class DftAcceptanceConfig(_Model):
    """Thresholds of the acceptance rule set and of the flag for fragile results."""

    rule_set: Literal["mofal_labels_v1"] = Field(
        "mofal_labels_v1",
        description="The named rule set; mofal_labels_v1 reproduces the rules of the reference "
        "study (docs/dft.md lists them).",
    )
    max_volume_change: float = Field(
        20.0, gt=0, description="A cell volume that changed by more than this, in percent, excludes the run."
    )
    max_angle_change: float = Field(
        10.0, gt=0, description="A cell angle that changed by more than this, in degrees, excludes the run."
    )
    collapse_reference: Literal["generated", "poscar"] = Field(
        "generated",
        description="The structure the final cell is compared with: generated = the structure as "
        "assembled (the rule of the study); poscar = the first POSCAR of the run.",
    )
    stopped_max_force: float = Field(
        0.25,
        gt=0,
        description="A relaxation stopped by hand counts as finished when its last largest force "
        "is at most this, in eV/angstrom.",
    )
    static_force_limit: float = Field(
        0.05,
        gt=0,
        description="A relaxation whose last SCF cycle did not converge is accepted when the "
        "converged static calculation on its geometry has no force above this, in eV/angstrom.",
    )
    max_ligand_moment: float = Field(
        0.3,
        gt=0,
        description="A magnetic moment above this on a non-metal atom, in Bohr magnetons, excludes the run.",
    )
    solution_energy_margin: float = Field(
        1e-3,
        ge=0,
        description="Another magnetic solution replaces that of the reference run only when its "
        "energy is lower by more than this, in eV per cell.",
    )
    occupation_threshold: float = Field(
        1e-8, gt=0, lt=1, description="A state counts as occupied when its occupation is above this."
    )
    occupation_decimals: int | None = Field(
        4,
        ge=1,
        le=12,
        description="Occupations are rounded to this many decimals before the threshold is applied "
        "(4 is the precision of vasprun.xml, which the study read). null = as printed in EIGENVAL.",
    )
    fragile_gap_margin: float = Field(
        0.1,
        ge=0,
        description="A gap below this, in eV, is flagged as close to zero. A choice of mofsift, not "
        "of the study.",
    )
    fragile_gap_shift: float = Field(
        1e-3,
        ge=0,
        description="A gap that moves by more than this, in eV, between the occupation rules is "
        "flagged (1 meV is the criterion of the occupation check of the study).",
    )
    moment_uniform_tolerance: float = Field(
        0.5,
        gt=0,
        description="Metal atoms of one element whose moments differ in magnitude by this or more, "
        "in Bohr magnetons, are flagged as a non-uniform spin state.",
    )
    moment_min: float = Field(
        0.15,
        gt=0,
        description="A site with a moment below this, in Bohr magnetons, counts as non-magnetic "
        "when final moments are compared with the start.",
    )


class DftConfig(_Model):
    """Optional interface to VASP: input folders, magnetic configurations, parsing, acceptance.

    Used only by the ``mofsift dft`` commands. No POTCAR is written and no job is submitted.
    """

    preset: Literal["mofal_v2"] = Field(
        "mofal_v2",
        description="Named settings. mofal_v2 reproduces the inputs of the reference study "
        "(MOF_3D_Generator, protocol v2): PBE-D3(BJ), 520 eV, spin-polarised; see docs/dft.md.",
    )
    out_dir: Path = Field(
        Path("dft"), description="Folder of the run folders and result tables, inside the work folder."
    )
    structure: Literal["descriptor", "generated", "relaxed"] = Field(
        "descriptor",
        description="The geometry a run starts from: descriptor = the rule of the describe stage "
        "(the relaxed structure where descriptor_structure says so, else the generated one); "
        "generated = always as built; relaxed = the pre-relaxed structure, and a row without one "
        "is skipped.",
    )
    stages: list[StageName] = Field(
        default_factory=lambda: ["relax", "static"],
        description="Stages of the reference run, in order: relax (cell and atoms), static (fixed "
        "geometry; gives the gap). The study ran both.",
    )
    incar: DftIncarConfig = Field(default_factory=DftIncarConfig)
    kpoints: DftKpointsConfig = Field(default_factory=DftKpointsConfig)
    potcar: DftPotcarConfig = Field(default_factory=DftPotcarConfig)
    magnetism: DftMagnetismConfig = Field(default_factory=DftMagnetismConfig)
    job: DftJobConfig = Field(default_factory=DftJobConfig)
    acceptance: DftAcceptanceConfig = Field(default_factory=DftAcceptanceConfig)

    @field_validator("out_dir")
    @classmethod
    def _inside_workdir(cls, v: Path) -> Path:
        if v.is_absolute() or ".." in v.parts or str(v) in ("", "."):
            raise ValueError("a folder name inside the work folder, without '..'")
        return v

    @field_validator("stages")
    @classmethod
    def _stage_order(cls, v: list[str]) -> list[str]:
        if v not in (["relax", "static"], ["relax"], ["static"]):
            raise ValueError("stages is [relax, static], [relax] or [static]")
        return v

    @model_validator(mode="after")
    def _siblings_need_a_relaxation(self) -> DftConfig:
        if len(self.magnetism.configurations) > 1 and self.magnetism.sibling_stages == "static":
            if "static" not in self.stages:
                raise ValueError(
                    "magnetism.sibling_stages: static needs a static stage in dft.stages, so that "
                    "the solutions are compared at one geometry and with the same settings"
                )
        return self
