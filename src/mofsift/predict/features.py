"""Feature sets: named, versioned lists of descriptors computed from a table.

A feature set has ordered feature names, the logical inputs it needs (with units), a unit for
every feature, a version and a function that turns the inputs of one row into the features. The
registry holds the sets by name, so a model card can say which set, in which version, a model
was trained on, and :func:`compute_features` can rebuild exactly those columns for another table.

Where the inputs come from is a separate question. An :class:`InputMap` names, for every logical
input, the column of a table that holds it; three maps are built in: ``mofsift`` (the columns
of the working tables), ``mofal`` (the column names of the reference study's catalogue) and
``qmof`` (the column names of the QMOF database table).

**Missing values.** A feature whose input is missing is missing (NaN in the matrix); nothing is
replaced by zero or by a default. :class:`FeatureTable` gives, per row, the reason, and the
prediction stage does not predict such a row unless the config asks for imputation.

``mofal_c``
-----------
The 64 descriptors of the surrogate of the reference study ("feature set C" of ``mofal.features``
in MOF_3D_Generator, MIT, Copyright (c) 2026 C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena),
in the same order and with the same arithmetic, so that the numbers agree to the last bit. It is
a compatibility preset: its quirks are kept on purpose and are listed in ``docs/machine-learning.md``.

* ``mean_Z``, ``std_Z``, ``mean_eneg``, ``std_eneg`` run over the elements of a table of 28
  elements only; every other element (Mg, Al, Li, Na, Si, Sn among them) is left out of the
  numerator and of the denominator.
* ``C_per_atom``, ``N_per_atom``, ``O_per_atom`` and ``H_per_atom`` equal ``frac_C``, ``frac_N``,
  ``frac_O`` and ``frac_H``: 60 distinct columns.
* Fractions are divided by the ``n_atoms`` input, not by the atom sum of the formula.
* Three ratios carry ``+ 1`` in the denominator and ``LCD_over_PLD`` carries ``+ 1e-6``.
* The metal lists are those of the study (49 metals, 29 transition metals), not ``mofsift.chem``.
* ``has_open_shell`` and ``has_main_group_metal`` look at the primary metal only (the most
  abundant metal; the first in the order of the formula on a tie).
* The formula is read with the pattern ``([A-Z][a-z]?)(\\d*)`` wherever it matches: brackets,
  charges and fractional counts are not understood.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

_A = "angstrom"


# ------------------------------------------------------------------ registry
@dataclass(frozen=True)
class FeatureInput:
    """One logical input of a feature set."""

    name: str
    unit: str | None
    description: str
    kind: str = "number"  # number | text


@dataclass(frozen=True)
class InputMap:
    """Which table column holds each logical input.

    ``relaxed_columns`` replaces a column for the rows whose ``structure_column`` says that the
    descriptors were computed on the relaxed structure, so that all inputs of a row describe the
    same structure.
    """

    name: str
    columns: Mapping[str, str]
    relaxed_columns: Mapping[str, str] = field(default_factory=dict)
    structure_column: str | None = None
    description: str = ""


@dataclass(frozen=True)
class FeatureSet:
    """A named, versioned list of features and the function that computes one row of them."""

    name: str
    version: str
    feature_names: tuple[str, ...]
    units: Mapping[str, str | None]
    inputs: tuple[FeatureInput, ...]
    compute_row: Callable[[Mapping[str, Any]], dict[str, float | None]]
    description: str = ""

    @property
    def label(self) -> str:
        """``name@version``, as it is written into tables and model cards."""
        return f"{self.name}@{self.version}"

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(i.name for i in self.inputs)


_FEATURE_SETS: dict[str, FeatureSet] = {}
_INPUT_MAPS: dict[str, InputMap] = {}


class FeatureError(ValueError):
    """A feature set or an input map is unknown, or a table cannot provide the inputs."""


def register_feature_set(feature_set: FeatureSet) -> FeatureSet:
    """Add a feature set to the registry. A name can be registered once."""
    if feature_set.name in _FEATURE_SETS:
        raise FeatureError(f"feature set {feature_set.name!r} is already registered")
    if len(set(feature_set.feature_names)) != len(feature_set.feature_names):
        raise FeatureError(f"feature set {feature_set.name!r}: feature names are not unique")
    if set(feature_set.units) != set(feature_set.feature_names):
        raise FeatureError(f"feature set {feature_set.name!r}: every feature needs a unit entry (or None)")
    _FEATURE_SETS[feature_set.name] = feature_set
    return feature_set


def get_feature_set(name: str) -> FeatureSet:
    try:
        return _FEATURE_SETS[name]
    except KeyError:
        known = ", ".join(sorted(_FEATURE_SETS))
        raise FeatureError(f"unknown feature set {name!r}; known: {known}") from None


def feature_sets() -> dict[str, FeatureSet]:
    """The registered feature sets, by name."""
    return dict(_FEATURE_SETS)


def register_input_map(input_map: InputMap) -> InputMap:
    if input_map.name in _INPUT_MAPS:
        raise FeatureError(f"input map {input_map.name!r} is already registered")
    _INPUT_MAPS[input_map.name] = input_map
    return input_map


def get_input_map(name: str | InputMap | Mapping[str, str]) -> InputMap:
    """An input map by name; a mapping ``{input: column}`` is taken as a map of its own."""
    if isinstance(name, InputMap):
        return name
    if isinstance(name, Mapping):
        return InputMap("custom", dict(name), description="given by the caller")
    try:
        return _INPUT_MAPS[name]
    except KeyError:
        known = ", ".join(sorted(_INPUT_MAPS))
        raise FeatureError(f"unknown input map {name!r}; known: {known}") from None


def input_maps() -> dict[str, InputMap]:
    return dict(_INPUT_MAPS)


# ------------------------------------------------------------------ computing
@dataclass
class FeatureTable:
    """The features of a table.

    ``values`` has one float column per feature, in the order of the feature set, NaN where a
    feature is missing. ``missing`` gives, for a row with a missing feature, the reason (missing
    value otherwise). ``input_structure`` says which structure the inputs describe (``generated``
    or ``relaxed``) when the input map distinguishes them.
    """

    feature_set: FeatureSet
    input_map: InputMap
    values: pd.DataFrame
    missing: pd.Series
    input_structure: pd.Series

    @property
    def complete(self) -> pd.Series:
        """Mask of the rows that have every feature."""
        return self.missing.isna()


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    if isinstance(value, (float, np.floating)):
        return not math.isfinite(float(value))
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def resolve_inputs(
    table: pd.DataFrame, feature_set: FeatureSet, input_map: str | InputMap | Mapping[str, str] = "mofsift"
) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    """The logical inputs of ``feature_set`` as columns, read from ``table`` through ``input_map``.

    Returns the inputs (object columns; a missing value is ``None``), the structure each row's
    inputs describe, and, per input, the text that names its source in a reason
    (``pld (column pld)``). An input whose column is not in the table is missing for every row.
    """
    imap = get_input_map(input_map)
    unknown = sorted(set(imap.columns) - set(feature_set.input_names))
    if unknown:
        raise FeatureError(
            f"input map {imap.name!r} names input(s) that feature set {feature_set.name!r} does not "
            f"have: {', '.join(unknown)}"
        )
    unmapped = [i for i in feature_set.input_names if i not in imap.columns]
    if unmapped:
        raise FeatureError(
            f"input map {imap.name!r} gives no column for input(s) {', '.join(unmapped)} of feature "
            f"set {feature_set.name!r}"
        )
    relaxed = pd.Series(False, index=table.index)
    structure = pd.Series(pd.NA, index=table.index, dtype="string")
    if imap.structure_column is not None and imap.structure_column in table.columns:
        structure = table[imap.structure_column].astype("string")
        relaxed = structure.eq("relaxed").fillna(False).astype(bool)
    out: dict[str, list[Any]] = {}
    sources: dict[str, str] = {}
    for spec in feature_set.inputs:
        column = imap.columns[spec.name]
        sources[spec.name] = f"{spec.name} (column {column})"
        values = table[column].astype(object).tolist() if column in table.columns else [None] * len(table)
        other = imap.relaxed_columns.get(spec.name)
        if other is not None and relaxed.any():
            sources[spec.name] = f"{spec.name} (column {column}, or {other} for a relaxed structure)"
            alt = table[other].astype(object).tolist() if other in table.columns else [None] * len(table)
            values = [a if r else v for v, a, r in zip(values, alt, relaxed.to_numpy(), strict=True)]
        out[spec.name] = [None if _is_missing(v) else v for v in values]
    return pd.DataFrame(out, index=table.index, dtype=object), structure, sources


def compute_features(
    table: pd.DataFrame,
    feature_set: str | FeatureSet = "mofal_c",
    input_map: str | InputMap | Mapping[str, str] = "mofsift",
) -> FeatureTable:
    """Compute a feature set for every row of ``table``.

    Nothing is imputed: a feature that needs a missing or unusable input is NaN, and the row's
    entry in ``missing`` says which input it was.
    """
    fset = get_feature_set(feature_set) if isinstance(feature_set, str) else feature_set
    imap = get_input_map(input_map)
    inputs, structure, sources = resolve_inputs(table, fset, imap)
    kinds = {i.name: i.kind for i in fset.inputs}
    rows: list[list[float]] = []
    reasons: list[Any] = []
    for record in inputs.to_dict(orient="records"):
        problems: list[str] = []
        clean: dict[str, Any] = {}
        for name, value in record.items():
            if value is None:
                problems.append(f"missing input {sources[name]}")
                clean[name] = None
            elif kinds[name] == "number":
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    number = math.nan
                if not math.isfinite(number):
                    problems.append(f"input {sources[name]} is not a number: {value!r}")
                    clean[name] = None
                else:
                    clean[name] = number
            else:
                clean[name] = str(value)
        try:
            found = fset.compute_row(clean)
        except FeatureError as err:
            problems.append(str(err))
            found = {}
        row = [math.nan if found.get(name) is None else float(found[name]) for name in fset.feature_names]
        if not problems and any(math.isnan(v) for v in row):
            lacking = [n for n, v in zip(fset.feature_names, row, strict=True) if math.isnan(v)]
            problems.append("not defined for this row: " + ", ".join(lacking))
        rows.append(row)
        reasons.append("; ".join(problems) if problems else pd.NA)
    values = pd.DataFrame(
        np.array(rows, dtype=float).reshape(len(table), len(fset.feature_names)),
        index=table.index,
        columns=list(fset.feature_names),
    )
    return FeatureTable(
        feature_set=fset,
        input_map=imap,
        values=values,
        missing=pd.Series(reasons, index=table.index, dtype="string"),
        input_structure=structure,
    )


# ------------------------------------------------------------------- mofal_c
# Element tables of mofal.features (MOF_3D_Generator, src/mofal/features.py:26-52), copied as they
# are. They differ from the lists of mofsift.chem and mofsift.describe.composition on purpose.
_METALS = [
    "Li",
    "Na",
    "K",
    "Rb",
    "Cs",
    "Be",
    "Mg",
    "Ca",
    "Sr",
    "Ba",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Al",
    "Ga",
    "In",
    "Tl",
    "Sn",
    "Pb",
    "Sb",
    "Bi",
    "Ge",
    "Si",
]
_TRANSITION_METALS = [
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
]
_OPEN_SHELL_3D = ["Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu"]
_MAIN_GROUP_METALS = [
    "Li",
    "Na",
    "K",
    "Rb",
    "Cs",
    "Be",
    "Mg",
    "Ca",
    "Sr",
    "Ba",
    "Al",
    "Ga",
    "In",
    "Tl",
    "Sn",
    "Pb",
    "Sb",
    "Bi",
    "Ge",
    "Si",
]
_COMMON_ELEMENTS = [
    "H",
    "C",
    "N",
    "O",
    "F",
    "S",
    "Cl",
    "Br",
    "I",
    "P",
    "B",
    "Li",
    "Na",
    "K",
    "Mg",
    "Ca",
    "Ba",
    "Al",
    "Si",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Zr",
    "Cd",
    "Ag",
    "Sn",
    "Pb",
    "Hg",
]
_HETERO = ("N", "O", "S", "F", "Cl", "Br", "I")
_ATOMIC_NUMBER = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17,
    "K": 19, "Ca": 20, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26,
    "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Br": 35, "Ag": 47, "Cd": 48,
    "I": 53, "Ba": 56, "Hg": 80, "Pb": 82, "Zr": 40,
}  # fmt: skip
_ELECTRONEGATIVITY = {
    "H": 2.20, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98,
    "P": 2.19, "S": 2.58, "Cl": 3.16, "K": 0.82, "Ca": 1.00,
    "Ti": 1.54, "V": 1.63, "Cr": 1.66, "Mn": 1.55, "Fe": 1.83,
    "Co": 1.88, "Ni": 1.91, "Cu": 1.90, "Zn": 1.65, "Br": 2.96,
    "Ag": 1.93, "Cd": 1.69, "I": 2.66, "Ba": 0.89, "Hg": 2.00, "Pb": 2.33,
    "Zr": 1.33,
}  # fmt: skip

MOFAL_C_GEOMETRY = (
    "n_atoms", "density", "PLD_A", "LCD_A", "vol_A3", "LCD_minus_PLD", "LCD_over_PLD", "vol_per_atom",
)  # fmt: skip
MOFAL_C_COMPOSITION = (
    "n_metals_total", "metal_frac", "n_transition_metals", "transition_metal_frac",
    "n_open_shell_3d", "open_shell_3d_frac", "has_transition_metal", "has_open_shell",
    "has_main_group_metal", "C_per_atom", "N_per_atom", "O_per_atom", "H_per_atom", "N_O_ratio",
    "C_metal_ratio", "O_metal_ratio", "hetero_atoms", "hetero_frac", "mean_Z", "std_Z", "mean_eneg",
    "std_eneg",
)  # fmt: skip
MOFAL_C_ELEMENT_FRACTIONS = tuple(f"frac_{el}" for el in _COMMON_ELEMENTS)
MOFAL_C_FEATURES = MOFAL_C_GEOMETRY + MOFAL_C_COMPOSITION + MOFAL_C_ELEMENT_FRACTIONS
"""The 64 feature names of the reference study's surrogate, in its order (8 + 22 + 34)."""
MOFAL_C_STATISTICS_ELEMENTS = tuple(_ATOMIC_NUMBER)
"""The 28 elements that enter ``mean_Z``, ``std_Z``, ``mean_eneg`` and ``std_eneg``."""

_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def mofal_parse_formula(formula: str) -> dict[str, int]:
    """Element counts as ``mofal.features.parse_formula`` reads them, in the order of the formula.

    The pattern is applied wherever it matches after spaces are removed; text it does not match
    is passed over. For a plain formula (``C24H12O13Zn4``) this is the composition.
    """
    counts: dict[str, int] = {}
    for element, number in _FORMULA_RE.findall(formula.replace(" ", "")):
        counts[element] = counts.get(element, 0) + (int(number) if number else 1)
    return counts


def _weighted_mean(comp: Mapping[str, int], prop: Mapping[str, float]) -> float | None:
    num = sum(prop[e] * n for e, n in comp.items() if e in prop)
    den = sum(n for e, n in comp.items() if e in prop)
    return num / den if den else None


def _weighted_std(comp: Mapping[str, int], prop: Mapping[str, float]) -> float | None:
    mu = _weighted_mean(comp, prop)
    if mu is None:
        return None
    num = sum(n * (prop[e] - mu) ** 2 for e, n in comp.items() if e in prop)
    den = sum(n for e, n in comp.items() if e in prop)
    return float(np.sqrt(num / den))


def mofal_c_composition(comp: Mapping[str, int], n_atoms: float) -> dict[str, float | None]:
    """The 22 composition features and the 34 element fractions of one composition.

    ``n_atoms`` is the number of atoms of the cell as given by the table; the study divides by
    it (by 1 when it is below 1), not by the atom sum of the formula.
    """
    metals = {k: v for k, v in comp.items() if k in _METALS}
    primary = max(metals, key=metals.get) if metals else "none"  # first in formula order on a tie
    n = max(n_atoms, 1)
    n_metals = sum(comp.get(m, 0) for m in _METALS)
    n_tm = sum(comp.get(m, 0) for m in _TRANSITION_METALS)
    n_os = sum(comp.get(m, 0) for m in _OPEN_SHELL_3D)
    hetero = sum(comp.get(e, 0) for e in _HETERO)
    out: dict[str, float | None] = {
        "n_metals_total": n_metals,
        "metal_frac": n_metals / n,
        "n_transition_metals": n_tm,
        "transition_metal_frac": n_tm / n,
        "n_open_shell_3d": n_os,
        "open_shell_3d_frac": n_os / n,
        "has_transition_metal": int(n_tm > 0),
        "has_open_shell": int(primary in _OPEN_SHELL_3D),
        "has_main_group_metal": int(primary in _MAIN_GROUP_METALS),
        "C_per_atom": comp.get("C", 0) / n,
        "N_per_atom": comp.get("N", 0) / n,
        "O_per_atom": comp.get("O", 0) / n,
        "H_per_atom": comp.get("H", 0) / n,
        "N_O_ratio": comp.get("N", 0) / (comp.get("O", 0) + 1),
        "C_metal_ratio": comp.get("C", 0) / (n_metals + 1),
        "O_metal_ratio": comp.get("O", 0) / (n_metals + 1),
        "hetero_atoms": hetero,
        "hetero_frac": hetero / n,
        "mean_Z": _weighted_mean(comp, _ATOMIC_NUMBER),
        "std_Z": _weighted_std(comp, _ATOMIC_NUMBER),
        "mean_eneg": _weighted_mean(comp, _ELECTRONEGATIVITY),
        "std_eneg": _weighted_std(comp, _ELECTRONEGATIVITY),
    }
    for element in _COMMON_ELEMENTS:
        out[f"frac_{element}"] = comp.get(element, 0) / n
    return out


def _mofal_c_row(inputs: Mapping[str, Any]) -> dict[str, float | None]:
    """Feature set C of one row. An input that is ``None`` leaves the features that need it out."""
    n_atoms, density = inputs.get("n_atoms"), inputs.get("density")
    pld, lcd, volume = inputs.get("pld"), inputs.get("lcd"), inputs.get("volume")
    formula = inputs.get("formula")
    if n_atoms is not None and n_atoms <= 0:
        raise FeatureError(f"input n_atoms is not positive: {n_atoms:g}")
    out: dict[str, float | None] = {
        "n_atoms": n_atoms,
        "density": density,
        "PLD_A": pld,
        "LCD_A": lcd,
        "vol_A3": volume,
        "LCD_minus_PLD": None if lcd is None or pld is None else lcd - pld,
        "LCD_over_PLD": None if lcd is None or pld is None else lcd / (pld + 1e-6),
        "vol_per_atom": None if volume is None or n_atoms is None else volume / n_atoms,
    }
    if formula is not None and n_atoms is not None:
        comp = mofal_parse_formula(formula)
        if not comp:
            raise FeatureError(f"input formula holds no element symbol: {formula!r}")
        out.update(mofal_c_composition(comp, n_atoms))
    return out


_MOFAL_C_UNITS: dict[str, str | None] = dict.fromkeys(MOFAL_C_FEATURES)
_MOFAL_C_UNITS |= {
    "n_atoms": "atoms per cell",
    "density": "g/cm3",
    "PLD_A": _A,
    "LCD_A": _A,
    "vol_A3": "angstrom3",
    "LCD_minus_PLD": _A,
    "vol_per_atom": "angstrom3",
    "n_metals_total": "atoms per cell",
    "n_transition_metals": "atoms per cell",
    "n_open_shell_3d": "atoms per cell",
    "hetero_atoms": "atoms per cell",
    "mean_eneg": "Pauling",
    "std_eneg": "Pauling",
}

MOFAL_C = register_feature_set(
    FeatureSet(
        name="mofal_c",
        version="1",
        feature_names=MOFAL_C_FEATURES,
        units=_MOFAL_C_UNITS,
        inputs=(
            FeatureInput("n_atoms", "atoms per cell", "Number of atoms in the unit cell."),
            FeatureInput("density", "g/cm3", "Mass of the cell divided by its volume."),
            FeatureInput("pld", _A, "Pore limiting diameter (largest free sphere, Zeo++ Df)."),
            FeatureInput("lcd", _A, "Largest cavity diameter (largest included sphere, Zeo++ Di)."),
            FeatureInput("volume", "angstrom3", "Volume of the unit cell."),
            FeatureInput("formula", None, "Formula of the unit cell, plain element counts.", kind="text"),
        ),
        compute_row=_mofal_c_row,
        description=(
            "Feature set C of the reference study (MOF_3D_Generator, src/mofal/features.py): 8 geometry, "
            "22 composition and 34 element-fraction descriptors. A compatibility preset; its "
            "definitions are kept as they are."
        ),
    )
)

register_input_map(
    InputMap(
        name="mofsift",
        columns={
            "n_atoms": "n_atoms",
            "density": "density",
            "pld": "pld",
            "lcd": "lcd",
            "volume": "volume",
            "formula": "formula",
        },
        relaxed_columns={"density": "relax_density", "volume": "relax_volume"},
        structure_column="descriptor_structure",
        description=(
            "Working tables of mofsift: n_atoms and formula from generate, density and volume from qc, "
            "pld and lcd from describe.geometry. For a row whose descriptor_structure is 'relaxed' the "
            "density and the volume are those of the relaxed structure (relax_density, relax_volume), "
            "the structure pld and lcd were computed on."
        ),
    )
)
register_input_map(
    InputMap(
        name="mofal",
        columns={
            "n_atoms": "n_atoms",
            "density": "density",
            "pld": "PLD_A",
            "lcd": "LCD_A",
            "volume": "vol_A3",
            "formula": "formula",
        },
        description="Column names of the reference study's candidate tables (passed.csv with zeopp.csv).",
    )
)
register_input_map(
    InputMap(
        name="qmof",
        columns={
            "n_atoms": "info.natoms",
            "density": "info.density",
            "pld": "info.pld",
            "lcd": "info.lcd",
            "volume": "info.volume",
            "formula": "info.formula",
        },
        description="Column names of the QMOF database table (qmof.csv), as the reference study read it.",
    )
)
