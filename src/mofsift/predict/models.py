"""Model presets and the fitted models behind them.

``mofal_extra_trees`` is the surrogate of the reference study (MOF_3D_Generator,
``src/mofal/surrogate.py``): five members (``SEEDS``, line 15), each a pipeline of a median
imputer and ``ExtraTreesRegressor(n_estimators=300, max_features="sqrt", min_samples_leaf=2)``
(``ET_PARAMS``, line 16; pipeline, lines 51-52), every other parameter at its scikit-learn
default (no bootstrap), features unscaled. The prediction is the mean of the member means and
comes with two spreads (:mod:`mofsift.predict.uncertainty`).

Two baselines exist for comparisons: ``mean`` (the mean of the training targets for every row)
and ``ridge`` (median imputer, standardisation, ridge regression). A baseline has no spread.

An ensemble of another size is configured with :class:`ModelSpec` (members, trees, seeds).

The fitted estimators are plain scikit-learn objects held in a dictionary, so the file written
by :mod:`mofsift.predict.registry` contains no class of mofsift.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mofsift.predict.uncertainty import KIND_TREE_SPREAD, ensemble_statistics

MOFAL_SEEDS = (42, 123, 456, 789, 2024)
INSTALL_HINT = "pip install 'mofsift[ml]'"
PAYLOAD_FORMAT = "mofsift-estimator"
PAYLOAD_VERSION = 1
_CHUNK_ROWS = 4096


class MissingDependencyError(RuntimeError):
    """scikit-learn is needed and is not installed."""


class ModelError(ValueError):
    """A model cannot be built, stored, read or applied."""


def require_sklearn() -> Any:
    """The scikit-learn module, or :class:`MissingDependencyError` with the command that installs it."""
    try:
        import sklearn
    except ImportError as err:
        raise MissingDependencyError(
            f"scikit-learn is not installed; training and prediction need it. Install it with: {INSTALL_HINT}"
        ) from err
    return sklearn


class ModelSpec(BaseModel):
    """What kind of model to train. Unknown keys are errors."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["extra_trees", "ridge", "mean"] = Field(
        "extra_trees", description="extra_trees (an ensemble of forests), ridge or mean (baselines)."
    )
    n_members: int = Field(5, ge=1, description="Forests in the ensemble; they differ by their seed only.")
    n_estimators: int = Field(300, ge=1, description="Trees per forest.")
    max_features: Literal["sqrt", "log2"] | float | None = Field(
        "sqrt", description="Features tried at each split: sqrt, log2, a fraction, or null for all."
    )
    min_samples_leaf: int = Field(2, ge=1, description="Smallest number of training rows in a leaf.")
    seeds: list[int] | None = Field(
        None,
        description="One seed per member. Default: the training seed, the training seed + 1, and so on.",
    )
    alpha: float = Field(1.0, ge=0, description="Regularisation strength of the ridge baseline.")

    @model_validator(mode="after")
    def _seeds_match_members(self) -> ModelSpec:
        if self.seeds is not None and self.kind == "extra_trees":
            if len(self.seeds) != self.n_members:
                raise ValueError(f"{len(self.seeds)} seed(s) for {self.n_members} member(s)")
            if len(set(self.seeds)) != len(self.seeds):
                raise ValueError("the seeds of the members must differ")
        return self

    def member_seeds(self, seed: int) -> list[int]:
        return list(self.seeds) if self.seeds is not None else [seed + i for i in range(self.n_members)]

    def hyperparameters(self) -> dict[str, Any]:
        """The parameters that define the model of this kind, as they go into a model card."""
        if self.kind == "extra_trees":
            return {
                "estimator": "sklearn.ensemble.ExtraTreesRegressor",
                "n_members": self.n_members,
                "n_estimators": self.n_estimators,
                "max_features": self.max_features,
                "min_samples_leaf": self.min_samples_leaf,
                "imputer": "median",
                "other_parameters": "scikit-learn defaults",
            }
        if self.kind == "ridge":
            return {
                "estimator": "sklearn.linear_model.Ridge",
                "alpha": self.alpha,
                "imputer": "median",
                "scaling": "StandardScaler",
            }
        return {"estimator": "mean of the training targets"}


MODEL_PRESETS: dict[str, ModelSpec] = {
    "mofal_extra_trees": ModelSpec(
        kind="extra_trees",
        n_members=5,
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        seeds=list(MOFAL_SEEDS),
    ),
    "ridge": ModelSpec(kind="ridge"),
    "mean": ModelSpec(kind="mean"),
}


def get_model_spec(preset: str) -> ModelSpec:
    try:
        return MODEL_PRESETS[preset].model_copy(deep=True)
    except KeyError:
        known = ", ".join(sorted(MODEL_PRESETS))
        raise ModelError(f"unknown model preset {preset!r}; known: {known}") from None


@dataclass
class Prediction:
    """The prediction of every row; a spread the model does not have is ``None``."""

    mean: np.ndarray
    sigma_tree: np.ndarray | None = None
    sigma_seed: np.ndarray | None = None

    @property
    def uncertainty(self) -> np.ndarray | None:
        """The spread a decision rule may use: ``sigma_tree`` (kind ``tree_spread``), when there is one."""
        return self.sigma_tree

    @property
    def uncertainty_kind(self) -> str | None:
        return KIND_TREE_SPREAD if self.sigma_tree is not None else None


@dataclass
class FittedModel:
    """A fitted model: its kind and a payload of scikit-learn objects and numbers."""

    kind: str
    payload: dict[str, Any]

    @property
    def n_members(self) -> int:
        return len(self.payload["members"]) if self.kind == "extra_trees" else 1

    @property
    def n_trees(self) -> int | None:
        if self.kind != "extra_trees":
            return None
        return sum(len(m.named_steps["m"].estimators_) for m in self.payload["members"])

    def tree_predictions(self, features: np.ndarray) -> list[np.ndarray]:
        """Per member, the prediction of each tree for each row: arrays of shape (trees, rows)."""
        if self.kind != "extra_trees":
            raise ModelError(f"a model of kind {self.kind!r} has no trees")
        out = []
        for member in self.payload["members"]:
            imputed = member.named_steps["imp"].transform(features)
            out.append(np.stack([tree.predict(imputed) for tree in member.named_steps["m"].estimators_]))
        return out

    def predict(self, features: np.ndarray) -> Prediction:
        """Predict rows given as a float matrix in the feature order of the model.

        A missing feature (NaN) is replaced by the training median of the imputer; the caller
        decides beforehand whether such rows are predicted at all.
        """
        x = np.asarray(features, dtype=float)
        if x.ndim != 2:
            raise ModelError("features must be a matrix of rows and feature columns")
        if x.shape[0] == 0:
            empty = np.zeros(0)
            return Prediction(empty, *((empty, empty) if self.kind == "extra_trees" else (None, None)))
        if self.kind == "mean":
            return Prediction(np.full(x.shape[0], float(self.payload["value"])))
        if self.kind == "ridge":
            return Prediction(np.asarray(self.payload["pipeline"].predict(x), dtype=float))
        parts = [
            ensemble_statistics(self.tree_predictions(x[start : start + _CHUNK_ROWS]))
            for start in range(0, x.shape[0], _CHUNK_ROWS)
        ]

        def joined(name: str) -> np.ndarray | None:
            values = [getattr(p, name) for p in parts]
            return None if values[0] is None else np.concatenate(values)

        return Prediction(joined("mean"), joined("sigma_tree"), joined("sigma_seed"))  # type: ignore[arg-type]


def fit_model(
    spec: ModelSpec, features: np.ndarray, target: Sequence[float], *, seed: int = 0, n_jobs: int = 1
) -> FittedModel:
    """Fit a model of ``spec`` on a float matrix and its targets (no missing target)."""
    x, y = np.asarray(features, dtype=float), np.asarray(target, dtype=float)
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ModelError("features and targets must have one row per training example")
    if x.shape[0] < 2:
        raise ModelError(f"training needs at least 2 rows, got {x.shape[0]}")
    if not np.isfinite(y).all():
        raise ModelError("a training target is missing; unlabelled rows cannot be trained on")
    if spec.kind == "mean":
        return FittedModel("mean", {"value": float(np.mean(y))})
    require_sklearn()
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    if spec.kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        pipeline = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("m", Ridge(alpha=spec.alpha)),
            ]
        )
        pipeline.fit(x, y)
        return FittedModel("ridge", {"pipeline": pipeline})

    from sklearn.ensemble import ExtraTreesRegressor

    members = []
    for member_seed in spec.member_seeds(seed):
        pipeline = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "m",
                    ExtraTreesRegressor(
                        random_state=member_seed,
                        n_jobs=n_jobs,
                        n_estimators=spec.n_estimators,
                        max_features=1.0 if spec.max_features is None else spec.max_features,
                        min_samples_leaf=spec.min_samples_leaf,
                    ),
                ),
            ]
        )
        pipeline.fit(x, y)
        members.append(pipeline)
    return FittedModel("extra_trees", {"members": members})
