"""The feature registry and the compatibility preset ``mofal_c`` (64 descriptors).

The expectations of the unit tests are worked out by hand in the comments. The comparison with
the code of the reference study is behind the marker ``reference``.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from bench_helpers import git, reference_checkout
from mofsift.predict import features as F
from mofsift.predict.features import (
    MOFAL_C_FEATURES,
    FeatureError,
    FeatureInput,
    FeatureSet,
    compute_features,
    get_feature_set,
    get_input_map,
    mofal_c_composition,
    mofal_parse_formula,
)


def _table(**columns) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.Index([f"r{i}" for i in range(n)], name="id"))


MOF5 = {
    "formula": "C24H12O13Zn4",
    "n_atoms": 53,
    "density": 0.55,
    "pld": 8.0,
    "lcd": 12.0,
    "volume": 17225.0,
}


# ------------------------------------------------------------------ the set
def test_the_preset_has_64_names_in_the_order_of_the_study():
    fset = get_feature_set("mofal_c")
    assert fset.label == "mofal_c@1"
    assert len(fset.feature_names) == 64 == len(set(fset.feature_names))
    assert fset.feature_names[:8] == (
        "n_atoms",
        "density",
        "PLD_A",
        "LCD_A",
        "vol_A3",
        "LCD_minus_PLD",
        "LCD_over_PLD",
        "vol_per_atom",
    )
    assert fset.feature_names[8] == "n_metals_total" and fset.feature_names[29] == "std_eneg"
    assert fset.feature_names[30] == "frac_H" and fset.feature_names[-1] == "frac_Hg"
    assert fset.input_names == ("n_atoms", "density", "pld", "lcd", "volume", "formula")
    assert fset.units["density"] == "g/cm3" and fset.units["PLD_A"] == "angstrom"
    assert fset.units["metal_frac"] is None and fset.units["mean_eneg"] == "Pauling"
    assert set(fset.units) == set(fset.feature_names)


def test_features_of_a_framework_worked_out_by_hand():
    """C24H12O13Zn4 with 53 atoms (the composition of MOF-5)."""
    found = compute_features(_table(**{k: [v] for k, v in MOF5.items()}))
    assert found.complete.all() and found.missing.isna().all()
    row = found.values.iloc[0]
    assert list(found.values.columns) == list(MOFAL_C_FEATURES)
    assert row["n_atoms"] == 53 and row["density"] == 0.55 and row["vol_A3"] == 17225.0
    assert row["LCD_minus_PLD"] == 4.0
    assert row["LCD_over_PLD"] == 12.0 / (8.0 + 1e-6)  # the study adds 1e-6 to the denominator
    assert row["vol_per_atom"] == 17225.0 / 53
    assert row["n_metals_total"] == 4 and row["metal_frac"] == 4 / 53
    assert row["n_transition_metals"] == 4 and row["has_transition_metal"] == 1
    # Zn is a transition metal of the study's list but not one of Ti-Cu
    assert row["n_open_shell_3d"] == 0 and row["has_open_shell"] == 0 and row["has_main_group_metal"] == 0
    assert row["C_per_atom"] == 24 / 53 and row["O_per_atom"] == 13 / 53 and row["H_per_atom"] == 12 / 53
    assert row["N_per_atom"] == 0 and row["N_O_ratio"] == 0  # 0 / (13 + 1)
    assert row["C_metal_ratio"] == 24 / 5 and row["O_metal_ratio"] == 13 / 5  # metals + 1
    assert row["hetero_atoms"] == 13 and row["hetero_frac"] == 13 / 53
    # mean Z = (24*6 + 12*1 + 13*8 + 4*30) / 53 = 380 / 53
    assert row["mean_Z"] == pytest.approx(380 / 53, rel=1e-15)
    variance = (24 * (6 - 380 / 53) ** 2 + 12 * (1 - 380 / 53) ** 2 + 13 * (8 - 380 / 53) ** 2) / 53
    variance += 4 * (30 - 380 / 53) ** 2 / 53
    assert row["std_Z"] == pytest.approx(math.sqrt(variance), rel=1e-14)
    # mean electronegativity = (24*2.55 + 12*2.20 + 13*3.44 + 4*1.65) / 53 = 138.92 / 53
    assert row["mean_eneg"] == pytest.approx(138.92 / 53, rel=1e-14)
    assert row["frac_Zn"] == 4 / 53 and row["frac_Cu"] == 0 and row["frac_Hg"] == 0


def test_four_per_atom_fractions_duplicate_four_element_fractions():
    row = compute_features(_table(**{k: [v] for k, v in MOF5.items()})).values.iloc[0]
    for element in "CNOH":
        assert row[f"{element}_per_atom"] == row[f"frac_{element}"]


def test_mean_z_and_electronegativity_skip_elements_outside_the_table_of_28():
    """Mg is a metal of the study but has no entry in its tables of Z and electronegativity."""
    comp = mofal_parse_formula("C8H4Mg2O6")
    assert comp == {"C": 8, "H": 4, "Mg": 2, "O": 6}
    found = mofal_c_composition(comp, 20)
    # over C, H and O only: (8*6 + 4*1 + 6*8) / 18 = 100 / 18, not 124 / 20
    assert found["mean_Z"] == pytest.approx(100 / 18, rel=1e-15)
    assert found["mean_eneg"] == pytest.approx((8 * 2.55 + 4 * 2.20 + 6 * 3.44) / 18, rel=1e-14)
    # ... while the counts and fractions do see the magnesium
    assert found["n_metals_total"] == 2 and found["metal_frac"] == 0.1 and found["frac_Mg"] == 0.1
    assert found["n_transition_metals"] == 0 and found["has_transition_metal"] == 0
    assert found["has_main_group_metal"] == 1 and found["has_open_shell"] == 0
    assert "Mg" not in F.MOFAL_C_STATISTICS_ELEMENTS and len(F.MOFAL_C_STATISTICS_ELEMENTS) == 28


def test_a_composition_without_any_tabulated_element_has_no_statistics():
    found = mofal_c_composition({"Mg": 2, "Al": 1}, 3)
    assert found["mean_Z"] is None and found["std_Z"] is None and found["mean_eneg"] is None
    table = _table(**{**{k: [v] for k, v in MOF5.items()}, "formula": ["Mg2Al"], "n_atoms": [3]})
    result = compute_features(table)
    assert not result.complete.iloc[0]
    assert result.missing.iloc[0] == "not defined for this row: mean_Z, std_Z, mean_eneg, std_eneg"
    assert np.isnan(result.values.iloc[0]["mean_Z"]) and result.values.iloc[0]["frac_Mg"] == 2 / 3


def test_the_primary_metal_of_a_tie_is_the_first_in_the_formula():
    copper_first = mofal_c_composition(mofal_parse_formula("C2CuMgO4"), 8)
    magnesium_first = mofal_c_composition(mofal_parse_formula("C2MgCuO4"), 8)
    assert (copper_first["has_open_shell"], copper_first["has_main_group_metal"]) == (1, 0)
    assert (magnesium_first["has_open_shell"], magnesium_first["has_main_group_metal"]) == (0, 1)
    # both counts do not depend on the order
    assert copper_first["n_open_shell_3d"] == magnesium_first["n_open_shell_3d"] == 1


def test_fractions_are_divided_by_the_atom_count_of_the_table():
    """The study divides by ``n_atoms`` as given, not by the atom sum of the formula."""
    found = mofal_c_composition({"C": 2, "O": 2}, 8)
    assert found["C_per_atom"] == 0.25 and found["frac_O"] == 0.25 and found["hetero_frac"] == 0.25


def test_the_formula_pattern_of_the_study():
    assert mofal_parse_formula("C24 H12 O13 Zn4") == {"C": 24, "H": 12, "O": 13, "Zn": 4}
    assert mofal_parse_formula("CuCu2") == {"Cu": 3}
    assert list(mofal_parse_formula("ZnC2O4")) == ["Zn", "C", "O"]  # order of the formula is kept


# ------------------------------------------------------------ missing input
def test_a_missing_input_leaves_its_features_missing_and_names_the_reason():
    table = _table(
        formula=["C24H12O13Zn4", "C24H12O13Zn4", pd.NA],
        n_atoms=pd.array([53, 53, 53], dtype="Int64"),
        density=pd.array([0.55, 0.55, 0.55], dtype="Float64"),
        pld=pd.array([8.0, pd.NA, 8.0], dtype="Float64"),
        lcd=pd.array([12.0, 12.0, 12.0], dtype="Float64"),
        volume=pd.array([17225.0, 17225.0, 17225.0], dtype="Float64"),
    )
    found = compute_features(table)
    assert found.complete.tolist() == [True, False, False]
    assert found.missing.tolist()[1] == "missing input pld (column pld)"
    assert found.missing.tolist()[2] == "missing input formula (column formula)"
    second = found.values.iloc[1]
    assert (
        np.isnan(second["PLD_A"]) and np.isnan(second["LCD_minus_PLD"]) and np.isnan(second["LCD_over_PLD"])
    )
    assert second["LCD_A"] == 12.0 and second["metal_frac"] == 4 / 53  # never zero, never a default
    third = found.values.iloc[2]
    assert np.isnan(third["metal_frac"]) and np.isnan(third["frac_C"]) and third["density"] == 0.55


def test_a_missing_column_is_a_missing_input_for_every_row():
    table = _table(formula=["CH4"], n_atoms=[5], density=[0.1], volume=[1000.0])
    found = compute_features(table)
    assert found.missing.iloc[0] == "missing input pld (column pld); missing input lcd (column lcd)"


def test_unusable_inputs_are_reported_not_guessed():
    table = _table(**{k: [v, v, v] for k, v in MOF5.items()})
    table["n_atoms"] = [53, 0, 53]
    table["density"] = table["density"].astype(object)
    table.loc["r2", "density"] = "dense"
    found = compute_features(table)
    assert found.missing.tolist()[0] is pd.NA
    assert found.missing.tolist()[1] == "input n_atoms is not positive: 0"
    assert found.missing.tolist()[2] == "input density (column density) is not a number: 'dense'"
    assert found.values.iloc[1].isna().all()


def test_a_relaxed_row_takes_density_and_volume_of_the_relaxed_structure():
    table = _table(**{k: [v, v, v] for k, v in MOF5.items()})
    table["descriptor_structure"] = pd.array(["generated", "relaxed", "relaxed"], dtype="string")
    table["relax_density"] = pd.array([pd.NA, 0.60, pd.NA], dtype="Float64")
    table["relax_volume"] = pd.array([pd.NA, 15800.0, 15800.0], dtype="Float64")
    found = compute_features(table)
    assert found.input_structure.tolist() == ["generated", "relaxed", "relaxed"]
    assert found.values["density"].tolist()[:2] == [0.55, 0.60]
    assert found.values["vol_A3"].tolist() == [17225.0, 15800.0, 15800.0]
    # the density of the relaxed structure is not known: missing, not the density as built
    assert np.isnan(found.values["density"].iloc[2])
    assert found.missing.iloc[2] == (
        "missing input density (column density, or relax_density for a relaxed structure)"
    )


# ------------------------------------------------------------- input maps
def test_the_input_maps_of_other_tables():
    catalogue = _table(
        formula=["C24H12O13Zn4"], n_atoms=[53], density=[0.55], PLD_A=[8.0], LCD_A=[12.0], vol_A3=[17225.0]
    )
    qmof = catalogue.rename(
        columns={
            "formula": "info.formula",
            "n_atoms": "info.natoms",
            "density": "info.density",
            "PLD_A": "info.pld",
            "LCD_A": "info.lcd",
            "vol_A3": "info.volume",
        }
    )
    plain = compute_features(_table(**{k: [v] for k, v in MOF5.items()}))
    for table, name in ((catalogue, "mofal"), (qmof, "qmof")):
        assert compute_features(table, "mofal_c", name).values.equals(plain.values)
    custom = compute_features(qmof, "mofal_c", dict(get_input_map("qmof").columns))
    assert custom.values.equals(plain.values) and custom.input_map.name == "custom"


def test_wrong_names_are_errors():
    with pytest.raises(FeatureError, match="unknown feature set 'mofal_d'; known: mofal_c"):
        get_feature_set("mofal_d")
    with pytest.raises(FeatureError, match="unknown input map 'csd'"):
        get_input_map("csd")
    table = _table(**{k: [v] for k, v in MOF5.items()})
    with pytest.raises(FeatureError, match="gives no column for input"):
        compute_features(table, "mofal_c", {"n_atoms": "n_atoms"})
    with pytest.raises(FeatureError, match="does not have: gap"):
        compute_features(table, "mofal_c", {**get_input_map("mofsift").columns, "gap": "gap"})


def test_another_feature_set_can_be_registered(monkeypatch):
    monkeypatch.setattr(F, "_FEATURE_SETS", dict(F._FEATURE_SETS))
    small = FeatureSet(
        name="two_numbers",
        version="3",
        feature_names=("double_density", "atoms"),
        units={"double_density": "g/cm3", "atoms": None},
        inputs=(FeatureInput("density", "g/cm3", "Density."), FeatureInput("n_atoms", None, "Atoms.")),
        compute_row=lambda row: {
            "double_density": None if row["density"] is None else 2 * row["density"],
            "atoms": row["n_atoms"],
        },
    )
    F.register_feature_set(small)
    assert "two_numbers" in F.feature_sets()
    found = compute_features(
        _table(density=[0.5, None], n_atoms=[3, 4]),
        "two_numbers",
        {"density": "density", "n_atoms": "n_atoms"},
    )
    assert found.values["double_density"].tolist()[0] == 1.0 and found.values["atoms"].tolist() == [3.0, 4.0]
    assert found.missing.tolist()[1] == "missing input density (column density)"
    with pytest.raises(FeatureError, match="already registered"):
        F.register_feature_set(small)
    with pytest.raises(FeatureError, match="every feature needs a unit"):
        F.register_feature_set(
            FeatureSet("bad", "1", ("a",), {}, (), compute_row=lambda row: {})  # type: ignore[arg-type]
        )


# ----------------------------------------------------------------- reference
_REFERENCE_SCRIPT = """
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1] + "/src")
import pandas as pd
from mofal.features import FEATURE_SET_C, featurize_candidates
cat = pd.read_csv(sys.argv[1] + "/data/catalogue/passed.csv")
geo = pd.read_csv(sys.argv[1] + "/data/catalogue/zeopp.csv")
out = featurize_candidates(cat, geo).set_index("name")[FEATURE_SET_C]
print(json.dumps({"names": list(FEATURE_SET_C), "index": list(out.index),
                  "values": [[float(v).hex() for v in row] for row in out.to_numpy(float)]}))
"""


@pytest.mark.reference
def test_the_64_features_equal_those_of_the_reference_code_on_its_catalogue():
    """The study's own ``featurize_candidates`` against ``mofal_c`` on the same inputs.

    The reference code runs in a separate interpreter that writes no bytecode, so nothing is
    written into the reference checkout. Values travel as hexadecimal floats: the comparison is
    exact, name by name and in order.
    """
    import json

    checkout = reference_checkout()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [sys.executable, "-B", "-c", _REFERENCE_SCRIPT, str(checkout)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    expected = json.loads(done.stdout)
    assert expected["names"] == list(MOFAL_C_FEATURES)

    passed = pd.read_csv(checkout / "data" / "catalogue" / "passed.csv")
    zeopp = pd.read_csv(checkout / "data" / "catalogue" / "zeopp.csv")
    table = passed.merge(zeopp, on="name", how="left")
    table["density"] = table["density_zeo"].fillna(table["density"])  # the study prefers the Zeo++ density
    found = compute_features(table.set_index("name"), "mofal_c", "mofal")

    assert list(found.values.index) == expected["index"] and len(expected["index"]) == 131
    assert found.complete.all()
    reference = np.array([[float.fromhex(v) for v in row] for row in expected["values"]])
    ours = found.values.to_numpy()
    for position, name in enumerate(MOFAL_C_FEATURES):
        assert np.array_equal(ours[:, position], reference[:, position]), name
    assert git(checkout, "status", "--short", "--ignored") == ""
