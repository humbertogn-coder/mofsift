"""Named settings for VASP inputs. One preset: ``mofal_v2``, the inputs of the reference study.

A tag of an INCAR written by mofsift comes from exactly one of three places, and
:func:`mofsift.dft.inputs.build_incar` records which: the preset (with the line of the study's
code it was read from), the user (``dft.incar``), or it is absent and VASP uses its default.
mofsift adds no value of its own.

``mofal_v2`` is "protocol v2" of MOF_3D_Generator (https://github.com/humbertogn-coder/MOF_3D_Generator,
commit ``3cadf19``; the files named below are identical at the tags ``v1.0`` and ``v1.1``):
``src/mofal/vasp.py`` writes the inputs, ``hpc/make_potcar.sh`` names the datasets and
``hpc/run_relax_static.slrm`` runs the stages. The study ran VASP 6.3.2. The earlier
protocol of its first iteration (``EDIFFG = -0.03``, ``NELM = 200``, no ``LMAXMIX``, ``KPAR = 4``,
a k-mesh in the relaxation) is not a preset; ``benchmarks/mof45/dft_validation.py`` lists which
archived inputs differ from the preset and how.
"""

from __future__ import annotations

from dataclasses import dataclass, field

REFERENCE_COMMIT = "3cadf19"
_VASP = "src/mofal/vasp.py"


@dataclass(frozen=True)
class Tag:
    """One INCAR tag of a preset: its value as written, and where the study sets it."""

    name: str
    value: str
    source: str
    note: str = ""


@dataclass(frozen=True)
class Rule:
    """A conditional change of the tags, applied after the fixed tags, in the order listed."""

    name: str
    text: str
    source: str


@dataclass(frozen=True)
class Preset:
    name: str
    version: int
    description: str
    common: tuple[Tag, ...]
    relax: tuple[Tag, ...]
    static: tuple[Tag, ...]
    rules: tuple[Rule, ...]
    k_length: float
    k_length_source: str
    gamma_relax_min_length: float
    gamma_relax_source: str
    initial_moments: dict[str, float]
    initial_moments_source: str
    nonmetal_moment: float
    algo_all_elements: frozenset[str]
    pair_max_distance: float
    pair_isolation: float
    pair_min_moment: float
    pair_source: str
    potcar_datasets: dict[str, str]
    potcar_library: str
    potcar_source: str
    max_relax_rounds: int
    relax_rounds_source: str
    vasp_version: str
    stage_tags: dict[str, tuple[Tag, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "stage_tags", {"relax": self.common + self.relax, "static": self.common + self.static}
        )


def _tags(source: str, **values: str) -> tuple[Tag, ...]:
    return tuple(Tag(name, value, source) for name, value in values.items())


MOFAL_V2 = Preset(
    name="mofal_v2",
    version=1,
    description="Protocol v2 of the reference study (MOF_3D_Generator): PBE with D3(BJ), 520 eV, "
    "spin-polarised with high-spin initial moments, relaxation of cell and atoms, then a static "
    "calculation. No Hubbard U.",
    common=_tags(
        f"{_VASP}:29-32",
        PREC="Accurate",
        ENCUT="520",
        LASPH=".TRUE.",
        ISPIN="2",
        IVDW="12",
        LREAL="Auto",
        NCORE="4",
        LWAVE=".FALSE.",
        LMAXMIX="4",
    ),
    relax=_tags(
        f"{_VASP}:33-35",
        EDIFF="1E-5",
        NELM="120",
        ALGO="Normal",
        ISMEAR="0",
        SIGMA="0.01",
        IBRION="2",
        ISIF="3",
        NSW="300",
        EDIFFG="-0.05",
        LCHARG=".FALSE.",
        LORBIT="11",
    ),
    static=_tags(
        f"{_VASP}:36-38",
        EDIFF="1E-6",
        NELM="300",
        ALGO="Normal",
        ISMEAR="0",
        SIGMA="0.01",
        IBRION="-1",
        NSW="0",
        LCHARG=".FALSE.",
        LORBIT="11",
        NEDOS="3001",
    ),
    rules=(
        Rule(
            "isym_broken_symmetry",
            "ISYM = 0 in a run whose initial moments are not all parallel by construction "
            "(configurations pairs, enumerate and explicit). The study set it in its "
            "broken-symmetry static runs and in its magnetic control runs; its 'alternating' runs "
            "(--afm) did not set it, and neither does mofsift for that configuration.",
            f"{_VASP}:126-128; scripts/32_magnetic_controls.py:172",
        ),
        Rule(
            "algo_all",
            "ALGO = All when the structure holds Fe, Co or Ni.",
            f"{_VASP}:27, 129-130",
        ),
        Rule(
            "kpar",
            "KPAR = 2 when the mesh has two or more k-points (parallelisation; no effect on results).",
            f"{_VASP}:134-136",
        ),
        Rule(
            "tetrahedron",
            "Static stage with four or more k-points and ALGO other than All: ISMEAR = -5 and no SIGMA.",
            f"{_VASP}:138-140",
        ),
    ),
    k_length=25.0,
    k_length_source=f"{_VASP}:25, 41-42",
    gamma_relax_min_length=12.0,
    gamma_relax_source=f"{_VASP}:26, 132-133",
    initial_moments={"Mn": 5.0, "Fe": 4.0, "Co": 3.0, "Ni": 2.0, "Cu": 1.0, "Zn": 0.0, "Mg": 0.0, "Zr": 0.0},
    initial_moments_source=f"{_VASP}:23-24, 45-61",
    nonmetal_moment=0.0,
    algo_all_elements=frozenset({"Fe", "Co", "Ni"}),
    pair_max_distance=4.5,
    pair_isolation=1.5,
    pair_min_moment=2.0,
    pair_source=f"{_VASP}:64-105",
    potcar_datasets={
        "Mn": "Mn_pv",
        "Fe": "Fe_pv",
        "Co": "Co",
        "Ni": "Ni_pv",
        "Cu": "Cu_pv",
        "Zn": "Zn",
        "Mg": "Mg_pv",
        "Zr": "Zr_sv",
        "C": "C",
        "H": "H",
        "N": "N",
        "O": "O",
        "F": "F",
    },
    potcar_library="potpaw_PBE.52",
    potcar_source="hpc/make_potcar.sh:7, 10-11",
    max_relax_rounds=6,
    relax_rounds_source="hpc/run_relax_static.slrm:34, 41-44",
    vasp_version="6.3.2",
)

PRESETS: dict[str, Preset] = {MOFAL_V2.name: MOFAL_V2}


def get_preset(name: str) -> Preset:
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown DFT preset {name!r}; available: {', '.join(sorted(PRESETS))}") from None


def preset_table(preset: Preset) -> list[dict[str, str]]:
    """The preset as rows (stage, tag, value, source), for the documentation and ``mofsift dft preset``."""
    rows = []
    for stage, tags in (("all stages", preset.common), ("relax", preset.relax), ("static", preset.static)):
        rows += [{"stage": stage, "tag": t.name, "value": t.value, "source": t.source} for t in tags]
    rows += [{"stage": "rule", "tag": r.name, "value": r.text, "source": r.source} for r in preset.rules]
    return rows
