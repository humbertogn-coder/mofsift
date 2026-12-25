"""Prediction: feature sets, surrogate models, spreads, intervals and applicability.

Importing this package is cheap and needs no optional dependency: it registers the columns of
the ``predict`` stage and the feature sets. scikit-learn (extra ``ml``) is imported only when a
model is trained, loaded or applied.
"""

from mofsift.predict.features import (
    FeatureError,
    FeatureSet,
    FeatureTable,
    compute_features,
    feature_sets,
    get_feature_set,
)

__all__ = [
    "FeatureError",
    "FeatureSet",
    "FeatureTable",
    "compute_features",
    "feature_sets",
    "get_feature_set",
]
