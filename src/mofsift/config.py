"""Run configuration: pydantic models, YAML loading and validation.

A config file declares the whole pipeline (generate -> qc -> describe -> score -> filter ->
export). Unknown keys are rejected so that a typo never silently changes a run. Paths are
stored as written and resolved against the folder of the config file when they are used,
so the config hash does not depend on the machine.

Regenerate the published JSON Schema after changing a model::

    python -m mofsift.config > src/mofsift/schemas/config.schema.json
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from mofsift.chemistry.config import ChemistryConfig
from mofsift.dft.config import DftConfig
from mofsift.filters import validate_expression
from mofsift.select.config import SelectConfig

AutoBool = bool | Literal["auto"]
"""``auto`` runs a stage when its tool is installed and skips it (with a recorded reason) when not."""

ScoreComponent = Literal[
    "linker_sa",
    "linker_sc",
    "linker_size",
    "linker_rotatable_bonds",
    "precedent_node",
    "precedent_topology",
    "precedent_linker",
    "precedent_pair",
]
NOT_IN_AGGREGATE = {"precedent_node": "it does not separate synthesised from hypothetical MOFs"}
"""Components that may be reported but not weighted (see docs/score-validation.md)."""

_PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def valid_project_name(name: str) -> bool:
    """True for a name that can be used as ``project``: letters, digits, '_', '-' and '.'."""
    return bool(_PROJECT_RE.match(name))


class ConfigError(ValueError):
    """Raised when a config file is missing, is not valid YAML, or fails validation."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


def _no_duplicates(values: list[str], what: str) -> list[str]:
    seen: set[str] = set()
    dup = sorted({v for v in values if v in seen or seen.add(v)})
    if dup:
        raise ValueError(f"duplicate {what}: {', '.join(dup)}")
    return values


class LinkersConfig(_Model):
    """Organic linkers given as SMILES and converted to PORMAKE building blocks."""

    smiles_file: Path | None = Field(
        None, description="Text file with one 'SMILES name' pair per line; lines starting with # are ignored."
    )
    smiles: dict[str, str] = Field(
        default_factory=dict, description="Linkers written inline, as name: SMILES."
    )
    connection_distance: float = Field(
        0.75,
        gt=0,
        le=1.5,
        description="Distance (angstrom) from the anchor atom to the connection point; half a C-C bond.",
    )
    conformers: int = Field(
        10, ge=1, le=200, description="Conformers embedded per linker; the lowest in energy is kept."
    )

    @model_validator(mode="after")
    def _something_to_do(self) -> LinkersConfig:
        if self.smiles_file is None and not self.smiles:
            raise ValueError("give smiles_file, smiles, or both")
        return self


class GenerateConfig(_Model):
    """Where candidate structures come from."""

    source: Literal["pormake", "cifs"] = Field(
        "pormake", description="'pormake' assembles structures; 'cifs' reads existing CIF files."
    )
    topologies: list[str] = Field(default_factory=list, description="PORMAKE topology names, e.g. pcu.")
    nodes: list[str] = Field(default_factory=list, description="PORMAKE node building blocks, e.g. N16.")
    edges: list[str] = Field(
        default_factory=list,
        description="PORMAKE edge building blocks, e.g. E14. Leave empty to connect the nodes directly.",
    )
    linkers: LinkersConfig | None = Field(
        None,
        description="Linkers given as SMILES. With two connection points they are used as edges, "
        "with three or more as organic nodes, next to the blocks listed in nodes and edges.",
    )
    building_block_dir: Path | None = Field(
        None, description="Optional folder with extra building blocks in PORMAKE .xyz format."
    )
    cif_dir: Path | None = Field(None, description="Folder with CIF files, or one CIF file (source: cifs).")
    max_atoms: int | None = Field(
        None, gt=0, description="Skip structures larger than this. null = no limit."
    )

    @field_validator("topologies", "nodes", "edges")
    @classmethod
    def _unique(cls, v: list[str], info) -> list[str]:
        return _no_duplicates(v, info.field_name)

    @model_validator(mode="after")
    def _source_requirements(self) -> GenerateConfig:
        if self.source == "pormake":
            missing = [k for k in ("topologies", "nodes") if not getattr(self, k)]
            if missing:
                raise ValueError(f"source 'pormake' needs non-empty: {', '.join(missing)}")
        elif self.cif_dir is None:
            raise ValueError("source 'cifs' needs cif_dir")
        return self


class DimensionalityConfig(_Model):
    """Periodic dimensionality of the bonded network, and which structures are accepted for it."""

    enabled: bool = Field(
        True,
        description="Work out in how many directions each bonded network is periodic and apply the "
        "three policies below. false = not computed: the qc_dimensionality columns stay empty and "
        "the rule of the previous version applies (see require_single_framework).",
    )
    accepted_dimensions: list[Literal[0, 1, 2, 3]] = Field(
        default_factory=lambda: [2, 3],
        description="Accepted periodic ranks: 0 = molecules and clusters, 1 = chains, 2 = sheets, "
        "3 = frameworks. Every periodic network of the structure must have one of them. [3] accepts "
        "frameworks only.",
    )
    allow_interpenetration: bool = Field(
        True,
        description="Accept structures with qc_interpenetration_candidate true (two periodic networks "
        "that necessarily pass through each other). false = they fail.",
    )
    guest_policy: Literal["fail", "report", "ignore"] = Field(
        "fail",
        description="Finite components (guest molecules, detached fragments, single atoms) next to a "
        "periodic network: fail = the structure fails (right for assembled structures, where a "
        "detached fragment is an assembly error); report = accepted, with a note in "
        "qc_dimensionality_reason (for experimental CIFs with solvent); ignore = accepted without a "
        "note. They are counted in qc_n_finite_components in every case.",
    )

    @field_validator("accepted_dimensions")
    @classmethod
    def _some_and_unique(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("give at least one dimension; to switch the check off set enabled: false")
        if len(set(v)) != len(v):
            raise ValueError("each dimension may appear once")
        return v


class DuplicatesConfig(_Model):
    """Optional search for rows that hold the same periodic structure (pymatgen StructureMatcher)."""

    enabled: bool = Field(
        False,
        description="Compare the structures of the table with each other and write structure_id, "
        "duplicate_of, duplicate_kind, composition_group and conformation_group. Nothing is merged "
        "or removed. false = only geometry_hash is written.",
    )
    ltol: float = Field(
        0.05,
        gt=0,
        description="Fractional tolerance on the cell lengths (pymatgen ltol; its own default is 0.2).",
    )
    stol: float = Field(
        0.10,
        gt=0,
        description="Largest accepted displacement of an atom, in units of (volume / atoms)^(1/3) "
        "(pymatgen stol; its own default is 0.3).",
    )
    angle_tol: float = Field(
        2.0,
        gt=0,
        description="Tolerance on the cell angles, in degrees (pymatgen angle_tol; its own default is 5).",
    )
    max_atoms: int = Field(
        500,
        gt=0,
        description="Structures with more atoms are compared by geometry_hash only; duplicate_note says so.",
    )
    max_group_size: int = Field(
        100,
        gt=1,
        description="Largest number of different structures of one reduced composition that are "
        "compared with each other (the number of comparisons grows with its square). A larger group "
        "is compared by geometry_hash only; duplicate_note says so.",
    )


class QCConfig(_Model):
    """Thresholds of the built-in structural checks (distances in angstrom)."""

    min_distance: float = Field(0.70, gt=0, description="No pair of atoms may be closer than this.")
    min_distance_heavy: float = Field(
        1.00, gt=0, description="No heavy-heavy or H-H pair may be closer than this."
    )
    nonbonded_factor: float = Field(
        0.80, gt=0, description="Non-bonded contacts must exceed this fraction of the covalent-radius sum."
    )
    bond_factor: float = Field(1.20, gt=0, description="Multiplier on covalent radii used to detect bonds.")
    require_single_framework: bool | None = Field(
        None,
        description="Kept for configs of earlier versions. true = more than one connected component, "
        "or an atom without a bond, fails (the previous default). false = no number of components "
        "fails, whatever dimensionality.guest_policy and dimensionality.allow_interpenetration say. "
        "null = those two keys decide; with dimensionality.enabled false, null means true.",
    )
    check_valence: bool = Field(
        True,
        description="H needs exactly one non-metal neighbour (metals count only when closer than the "
        "sum of the covalent radii), or one metal and nothing else; C needs two to four non-metal "
        "neighbours, or one next to a metal (cyanide, carbonyl).",
    )
    check_composition: bool = Field(
        True, description="Formula must equal the sum of the building blocks (when they are known)."
    )
    max_node_rmsd: float | None = Field(
        0.30,
        gt=0,
        description="Largest accepted misfit (angstrom) between a node and its vertex in the topology, "
        "as reported by PORMAKE. null = do not check.",
    )
    dimensionality: DimensionalityConfig = Field(default_factory=DimensionalityConfig)
    duplicates: DuplicatesConfig = Field(default_factory=DuplicatesConfig)
    chemistry: ChemistryConfig = Field(default_factory=ChemistryConfig)

    def fragment_rule(self) -> Literal["single", "policies", "none"]:
        """Which rule decides on components next to the main network.

        ``single``: the rule of the previous version (exactly one connected component, no atom
        without a bond). ``policies``: ``dimensionality.guest_policy`` and
        ``dimensionality.allow_interpenetration``. ``none``: no number of components fails.
        """
        if self.require_single_framework is None:
            return "policies" if self.dimensionality.enabled else "single"
        return "single" if self.require_single_framework else "none"


class GeometryConfig(_Model):
    """Pore geometry from Zeo++."""

    enabled: AutoBool = Field(
        "auto",
        description="auto = run when the tool is installed, otherwise skip and record why; "
        "true = the stage is wanted (see on_missing); false = never run.",
    )
    tool: Literal["pyzeo", "zeopp"] = Field(
        "pyzeo", description="'pyzeo' = Python bindings (pip); 'zeopp' = the 'network' binary."
    )
    probe_radius: float = Field(1.86, gt=0, description="Probe radius in angstrom for accessible properties.")
    high_accuracy: Literal[False, "OCC", "DEF"] = Field(
        "OCC",
        description="Zeo++ high-accuracy Voronoi decomposition (-ha). OCC is the faster setting, DEF the "
        "most thorough and much slower on large cells, false turns it off.",
    )
    fallback: list[Literal[False, "OCC", "DEF"]] = Field(
        default_factory=lambda: ["DEF", False],
        description="Settings tried in this order when Zeo++ stops on a structure with high_accuracy. "
        "The column zeo_high_accuracy records which setting produced each row. [] = do not retry.",
    )
    timeout_minutes: float | None = Field(
        None, gt=0, description="Stop an attempt that takes longer than this; the next setting is then tried."
    )
    on_missing: Literal["skip", "error"] = Field(
        "skip", description="What to do when enabled is true and the tool is not installed."
    )

    @field_validator("fallback")
    @classmethod
    def _fallback_unique(cls, v: list[Any]) -> list[Any]:
        if len(set(map(str, v))) != len(v):
            raise ValueError("each setting may appear once")
        return v


class XtbConfig(_Model):
    """Semi-empirical electronic proxies (band gap, band edges) from tblite."""

    enabled: AutoBool = Field(
        "auto",
        description="auto = run when tblite is installed, otherwise skip and record why; "
        "true = the stage is wanted (see on_missing); false = never run.",
    )
    method: Literal["GFN1-xTB", "GFN2-xTB"] = Field("GFN1-xTB", description="The xTB Hamiltonian.")
    periodic: bool = Field(
        True, description="Keep true for frameworks: a finite cluster is a different system."
    )
    max_atoms: int = Field(300, gt=0, description="Structures above this size are skipped, not truncated.")
    spin: Literal["high_spin", "low_spin"] = Field(
        "high_spin",
        description="Number of unpaired electrons imposed on the spin-restricted calculation. high_spin: "
        "rule of thumb (M(II) high-spin count for Mn, Fe, Co, Ni, Cu; zero for every other element). "
        "low_spin: none, or one when the electron count is odd. Neither is a magnetic configuration: "
        "the method has no spin polarisation (docs/electronic-descriptors.md).",
    )
    electronic_temperature: float = Field(500.0, gt=0, description="Electronic temperature in kelvin.")
    max_iterations: int = Field(500, ge=1, description="Maximum number of SCF iterations.")
    orbital_character: bool = Field(
        True,
        description="Also report where the frontier levels sit (Mulliken populations on metal atoms, "
        "element classes and metal d shells; the xtb_filled_, xtb_empty_ and xtb_singly_ columns). It "
        "uses the orbital coefficients and the overlap matrix of the same calculation and adds no "
        "measurable time. false = leave these columns empty.",
    )
    timeout_minutes: float | None = Field(
        None, gt=0, description="Stop a structure that takes longer than this and record it as failed."
    )
    on_missing: Literal["skip", "error"] = Field(
        "skip", description="What to do when enabled is true and tblite is not installed."
    )


class RelaxConfig(_Model):
    """Pre-relaxation with an interatomic potential: CHGNet, a MACE model or a calculator of the user."""

    enabled: AutoBool = Field(
        False,
        description="false = never run (the default: a relaxation takes minutes per structure and "
        "changes the structure the descriptors are computed on); true = the relaxation is wanted "
        "(see on_missing); auto = run when the backend is installed, otherwise skip and record why.",
    )
    backend: Literal["chgnet", "mace", "calculator"] = Field(
        "chgnet",
        description="Where the ASE calculator of the relaxation comes from. chgnet = the pretrained "
        "CHGNet model of the installed chgnet package (the default); mace = a MACE model (model_path, "
        "or model_name with allow_model_download); calculator = a function of yours (calculator). The "
        "optimisation, the checks and the columns are the same for all three (docs/relax.md).",
    )
    model: Literal["chgnet"] = Field(
        "chgnet",
        description="The potential of the chgnet backend. This version knows the pretrained CHGNet "
        "model; the other backends do not read this key.",
    )
    model_version: str | None = Field(
        None,
        min_length=1,
        description="chgnet backend: which pretrained model of the installed chgnet package to load, "
        "for example '0.3.0'. null = the default model of the installed package.",
    )
    model_path: Path | None = Field(
        None,
        description="mace backend: the file of the MACE model. calculator backend, optional: a model "
        "file whose path is passed to your function as the keyword model_path. The SHA-256 of the "
        "file is recorded with every relaxation.",
    )
    model_name: str | None = Field(
        None,
        min_length=1,
        description="mace backend, instead of model_path: the name of a MACE-MP foundation model that "
        "mace-torch fetches into its cache. Accepted only with allow_model_download: true.",
    )
    allow_model_download: bool = Field(
        False,
        description="Allow the mace backend to download the model named by model_name. false (the "
        "default) = mofsift never downloads model weights.",
    )
    device: str = Field(
        "cpu",
        pattern=r"^(cpu|mps|cuda(:\d+)?)$",
        description="mace backend: the device the model runs on (cpu, cuda, cuda:1, mps). The chgnet "
        "backend runs on the CPU; a calculator of yours chooses its own device.",
    )
    precision: Literal["float32", "float64"] = Field(
        "float64", description="mace backend: floating-point precision of the model."
    )
    calculator: str | None = Field(
        None,
        pattern=r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$",
        description="calculator backend: 'package.module:function', a function that returns an ASE "
        "calculator. It is imported and called in the worker process only. It is code you choose to "
        "run; mofsift does not inspect it.",
    )
    calculator_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="calculator backend: keyword arguments passed to the function (values that JSON "
        "can hold). They are part of the settings a stored relaxation belongs to.",
    )
    fmax: float = Field(
        0.05,
        gt=0,
        description="Stop when the largest force is below this (eV/angstrom). With relax_cell the "
        "stress on the cell counts as a force too.",
    )
    max_steps: int = Field(
        1500,
        ge=1,
        description="Largest number of optimiser steps. A run that needs more is recorded with "
        "relax_converged false.",
    )
    relax_cell: bool = Field(
        True, description="Relax the cell together with the atoms. false = atoms only, fixed cell."
    )
    max_atoms: int = Field(500, gt=0, description="Structures above this size are not relaxed.")
    max_volume_change: float = Field(
        20.0,
        gt=0,
        description="Largest accepted change of the cell volume, in percent. Above it the row gets "
        "relax_pass false.",
    )
    max_angle_change: float = Field(
        10.0,
        gt=0,
        description="Largest accepted change of a cell angle, in degrees. Above it the row gets "
        "relax_pass false.",
    )
    use_for_descriptors: bool = Field(
        True,
        description="Compute pore geometry and xTB on the relaxed structure where it has relax_pass "
        "true. false = always use the structure as built; the relaxation is then a screen only.",
    )
    timeout_minutes: float | None = Field(
        None, gt=0, description="Stop a structure that takes longer than this and record it as failed."
    )
    on_missing: Literal["skip", "error"] = Field(
        "skip", description="What to do when enabled is true and the backend is not installed."
    )

    @field_validator("calculator_kwargs")
    @classmethod
    def _kwargs_are_json(cls, v: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(v, allow_nan=False)
        except (TypeError, ValueError) as err:
            raise ValueError(f"the keyword arguments must be values that JSON can hold ({err})") from None
        return v

    @model_validator(mode="after")
    def _keys_fit_the_backend(self) -> RelaxConfig:
        """A key that the chosen backend does not read is an error, not a setting silently ignored."""
        given = {
            "model_version": self.model_version is not None,
            "model_path": self.model_path is not None,
            "model_name": self.model_name is not None,
            "allow_model_download": self.allow_model_download,
            "device": self.device != "cpu",
            "precision": self.precision != "float64",
            "calculator": self.calculator is not None,
            "calculator_kwargs": bool(self.calculator_kwargs),
        }
        read_by = {
            "chgnet": {"model_version"},
            "mace": {"model_path", "model_name", "allow_model_download", "device", "precision"},
            "calculator": {"calculator", "calculator_kwargs", "model_path"},
        }
        unread = [key for key, is_set in given.items() if is_set and key not in read_by[self.backend]]
        if unread:
            raise ValueError(f"backend: {self.backend} does not read {', '.join(unread)}")
        if self.backend == "mace":
            if given["model_path"] and given["model_name"]:
                raise ValueError("backend: mace takes model_path or model_name, not both")
            if not given["model_path"] and not given["model_name"]:
                raise ValueError("backend: mace needs model_path, the file of a MACE model")
            if given["model_name"] and not self.allow_model_download:
                raise ValueError(
                    f"model_name: {self.model_name} names a model that would have to be downloaded, and "
                    "mofsift does not download model weights unless the config allows it: give the file "
                    "with model_path, or set allow_model_download: true"
                )
        if self.backend == "calculator" and not given["calculator"]:
            raise ValueError("backend: calculator needs calculator, as 'package.module:function'")
        return self


StoredResultPolicy = Literal["recompute", "keep", "reject"]
"""What is done with a stored result that the present method would not produce in the same way.

``keep`` uses it as an archived result, marked as such; ``recompute`` computes it again when the
call can (tool installed, sub-stage asked for) and uses the archived result until then;
``reject`` never uses it."""


class ReuseConfig(_Model):
    """Which stored results of relaxation, pore geometry and xTB are reused (see docs/reproducibility.md)."""

    algorithm_changed: StoredResultPolicy = Field(
        "keep",
        description="A result made by an older algorithm version that the sub-stage still reads: its "
        "values are computed as they are today, and columns added since then are empty. keep = show "
        "the archived result (describe_<sub-stage>_origin says so; no calculation is repeated unasked); "
        "recompute = compute it again when the tool is installed and the sub-stage is asked for, and "
        "show the archived result until then; reject = never show it. A result of a version the "
        "sub-stage can no longer read is computed again whatever this says.",
    )
    backend_changed: StoredResultPolicy = Field(
        "keep",
        description="A result made by another backend, or another version of it, than the one "
        "installed here. keep = use it (the column describe_<sub-stage>_backend and the manifest say "
        "what produced it); recompute and reject as for algorithm_changed.",
    )
    model_changed: StoredResultPolicy = Field(
        "recompute",
        description="A relaxation made with a model that the installed package does not hold (another "
        "version or another checksum of the weights). Values as for algorithm_changed.",
    )
    no_provenance: StoredResultPolicy = Field(
        "keep",
        description="A result stored by a version of mofsift that recorded no provenance. keep = use "
        "it, marked no_provenance; recompute and reject as for algorithm_changed.",
    )
    backend_missing: Literal["keep", "reject"] = Field(
        "keep",
        description="A result whose backend is not installed on this machine, so that nothing can be "
        "compared. keep = use it (tables can be assembled without the tools); reject = do not.",
    )


class RetryConfig(_Model):
    """Limits of 'mofsift describe --retry-failed' and '--retry-reason'."""

    max_attempts: int = Field(
        3,
        ge=1,
        description="Largest number of failed attempts per structure, sub-stage and settings, the "
        "first one included. When it is reached, --retry-failed and --retry-reason leave the failure "
        "as it is and say so; --force computes it again all the same. Interrupted attempts do not count.",
    )


class DescribeConfig(_Model):
    """Descriptors added to every candidate: composition, pore geometry and xTB proxies."""

    only_qc_passed: bool = Field(
        True,
        description="Run the relaxation, pore geometry and xTB only on structures that passed qc. Set "
        "to false to run them on every structure.",
    )
    only_relax_passed: bool = Field(
        True,
        description="Do not run pore geometry and xTB on structures that have relax_pass false. Rows "
        "that were not relaxed are not affected.",
    )
    composition: bool = Field(True, description="Composition statistics (always available).")
    relax: RelaxConfig = Field(default_factory=RelaxConfig)
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    xtb: XtbConfig = Field(default_factory=XtbConfig)
    reuse: ReuseConfig = Field(default_factory=ReuseConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)


class StrainConfig(_Model):
    """Strain of the linker in the structure (MMFF94s). Reported on its own, never part of the aggregate."""

    enabled: bool = Field(
        False,
        description="Write linker_strain and its status columns. The value of a structure that was not "
        "relaxed is mostly an artefact of the assembly.",
    )


class SbuConfig(_Model):
    """Families of secondary building units: nuclearity, coordination, bridges, connectivity."""

    enabled: bool = Field(False, description="Write the sbu_ columns.")


class AggregateConfig(_Model):
    """Optional rank-based summary of the score components. It is not a probability."""

    enabled: bool = Field(False, description="Write the column score_aggregate.")
    weights: dict[str, float] = Field(
        default_factory=dict,
        description="Positive weight per component, e.g. {linker_sc: 1, precedent_linker: 1}. Only "
        "listed components count; precedent_node cannot be weighted.",
    )

    @field_validator("weights")
    @classmethod
    def _positive(cls, v: dict[str, float]) -> dict[str, float]:
        bad = sorted(k for k, w in v.items() if w <= 0)
        if bad:
            raise ValueError(f"weights must be positive: {', '.join(bad)}")
        return v


class ScoreConfig(_Model):
    """Synthetic-accessibility components, reported separately."""

    components: list[ScoreComponent] = Field(
        default_factory=lambda: [
            "linker_sa",
            "linker_sc",
            "linker_size",
            "linker_rotatable_bonds",
            "precedent_topology",
            "precedent_node",
            "precedent_linker",
            "precedent_pair",
        ],
        description="The components to compute; each one is a column of the same name.",
    )
    strain: StrainConfig = Field(default_factory=StrainConfig)
    sbu: SbuConfig = Field(default_factory=SbuConfig)
    aggregate: AggregateConfig = Field(default_factory=AggregateConfig)

    @field_validator("components")
    @classmethod
    def _unique(cls, v: list[str]) -> list[str]:
        return _no_duplicates(v, "components")

    @model_validator(mode="after")
    def _aggregate_matches_components(self) -> ScoreConfig:
        agg = self.aggregate
        if agg.enabled and not agg.weights:
            raise ValueError("aggregate.enabled needs aggregate.weights")
        unknown = sorted(set(agg.weights) - set(self.components))
        if unknown:
            raise ValueError(f"aggregate.weights for components that are not listed: {', '.join(unknown)}")
        for name in sorted(set(agg.weights) & set(NOT_IN_AGGREGATE)):
            raise ValueError(f"aggregate.weights: {name} cannot be weighted: {NOT_IN_AGGREGATE[name]}")
        return self


class PredictConfig(_Model):
    """Prediction of a property with a trained surrogate model (optional stage, off by default)."""

    enabled: bool = Field(
        False,
        description="Run the predict stage between score and filter: it writes work/04a_predict.csv "
        "and the filters can then use the prediction columns.",
    )
    model: Path | None = Field(
        None,
        description="Folder of a model written by 'mofsift train' (model.joblib and model_card.json). "
        "Required when enabled. Loading a model file runs code: use only a model from a source you trust.",
    )
    on_missing_feature: Literal["skip", "fail", "impute"] = Field(
        "skip",
        description="A row lacks a feature the model reads: skip = not predicted, with the reason; "
        "fail = the same with status failed; impute = replaced by the training median and recorded "
        "in prediction_imputed_features.",
    )
    interval_level: float | None = Field(
        0.9,
        gt=0,
        lt=1,
        description="Nominal coverage of the split conformal interval (prediction_lower, "
        "prediction_upper); null = no interval. Needs a model trained with a calibration set.",
    )
    applicability: Literal["auto", "none", "mofal_range", "zscore_distance"] = Field(
        "auto",
        description="Applicability rule behind prediction_ood: auto = the first rule stored in the "
        "model card; none = not assessed; or a rule by name, which the model card must hold.",
    )
    on_version_mismatch: Literal["error", "warn"] = Field(
        "error",
        description="The model was written with another scikit-learn version than the installed one: "
        "error = do not load it; warn = load it and report the difference.",
    )

    @model_validator(mode="after")
    def _model_given(self) -> PredictConfig:
        if self.enabled and self.model is None:
            raise ValueError("predict.enabled is true but predict.model (the model folder) is not set")
        return self


class ExportConfig(_Model):
    """The bundle written by the export: table, records for a viewer, structures, manifest."""

    out_dir: Path | None = Field(
        None, description="Folder of the bundle. Default: export/<project>, next to the config file."
    )
    viewer_bundle: bool = Field(True, description="Also write the rows as JSON records (candidates.json).")
    include_cifs: bool = Field(True, description="Copy the structure file of every exported row.")
    table_format: Literal["csv", "parquet"] = Field(
        "csv", description="Format of the exported table. parquet needs pyarrow."
    )


class ToolsConfig(_Model):
    """Optional explicit paths to external binaries (otherwise they are looked up on PATH)."""

    zeopp: Path | None = Field(None, description="Path to the Zeo++ 'network' binary.")
    xtb: Path | None = Field(
        None, description="Path to the xtb binary. Reserved: this version runs xTB through tblite."
    )


class Config(_Model):
    """Top-level run configuration."""

    project: str = Field(description="Short name of the run; used in file names and the manifest.")
    seed: int = Field(0, ge=0, description="Seed of everything random (the 3D embedding of SMILES linkers).")
    workdir: Path = Field(Path("work"), description="Folder for intermediate tables and structures.")
    generate: GenerateConfig
    qc: QCConfig = Field(default_factory=QCConfig)
    describe: DescribeConfig = Field(default_factory=DescribeConfig)
    score: ScoreConfig = Field(default_factory=ScoreConfig)
    predict: PredictConfig = Field(default_factory=PredictConfig)
    filter: list[str] = Field(
        default_factory=list,
        description="Row filters applied as an explicit step, e.g. 'qc_pass == True'. A row is "
        "exported when every filter is true for it.",
    )
    select: SelectConfig = Field(default_factory=SelectConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    dft: DftConfig = Field(default_factory=DftConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)

    @field_validator("project")
    @classmethod
    def _project_slug(cls, v: str) -> str:
        if not valid_project_name(v):
            raise ValueError("use letters, digits, '_', '-' or '.', starting with a letter or digit")
        return v

    @field_validator("filter")
    @classmethod
    def _filters_parse(cls, v: list[str]) -> list[str]:
        for expr in v:
            validate_expression(expr)
        return v

    def canonical_json(self) -> str:
        """Deterministic JSON of the validated config (defaults included)."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        """SHA-256 of :meth:`canonical_json`; recorded in the export manifest."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def _all_field_names(model: type[BaseModel], seen: set[type] | None = None) -> set[str]:
    seen = seen if seen is not None else set()
    if model in seen:
        return set()
    seen.add(model)
    names = set(model.model_fields)
    for f in model.model_fields.values():
        for ann in (f.annotation, *get_args(f.annotation)):  # also models inside "Model | None"
            if isinstance(ann, type) and issubclass(ann, BaseModel):
                names |= _all_field_names(ann, seen)
    return names


def _format_errors(err: ValidationError, source: str) -> str:
    known = sorted(_all_field_names(Config))
    lines = [f"{source}: {err.error_count()} problem(s) in the config"]
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "(top level)"
        msg = e["msg"].removeprefix("Value error, ")
        if e["type"] == "extra_forbidden":
            close = difflib.get_close_matches(str(e["loc"][-1]), known, n=1)
            msg = "unknown key" + (f"; did you mean '{close[0]}'?" if close else "")
        elif e["type"] == "missing":
            msg = "required key is missing"
        lines.append(f"  - {loc}: {msg}")
    return "\n".join(lines)


def parse_config(data: Any, source: str = "config") -> Config:
    """Validate an already-loaded mapping."""
    if not isinstance(data, dict):
        raise ConfigError(
            f"{source}: the config must be a YAML mapping (key: value), got {type(data).__name__}"
        )
    try:
        return Config.model_validate(data)
    except ValidationError as err:
        raise ConfigError(_format_errors(err, source)) from err


def load_config(path: str | Path) -> Config:
    """Read and validate a YAML config file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as err:
        raise ConfigError(f"{path}: cannot read the config file ({err.strerror or err})") from err
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as err:
        raise ConfigError(f"{path}: not valid YAML ({err})") from err
    return parse_config(data, source=str(path))


def export_dir(config_file: str | Path, cfg: Config) -> Path:
    """Folder of the bundle for ``cfg``: ``export.out_dir``, or ``export/<project>`` by default."""
    return resolve_path(config_file, cfg.export.out_dir or Path("export") / cfg.project)


def resolve_path(config_file: str | Path, value: str | Path) -> Path:
    """Resolve a path written in a config against the folder that holds the config file."""
    value = Path(value)
    return value if value.is_absolute() else Path(config_file).resolve().parent / value


def config_json_schema() -> dict[str, Any]:
    """JSON Schema (draft 2020-12) of the config file."""
    schema = Config.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://github.com/humbertogn-coder/mofsift/schemas/config.schema.json"
    return schema


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(config_json_schema(), indent=2, sort_keys=True))
