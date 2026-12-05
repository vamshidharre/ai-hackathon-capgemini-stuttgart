"""The single object stored in model.joblib.

AutoMLModel = input-schema guard + fitted sklearn Pipeline (AutoFeatures -> estimator
or ensemble) + label decoding + per-class probability scaling (tuned on OOF for macro-F1).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class SchemaError(ValueError):
    """Raised when the input does not match the training schema (clear, user-facing)."""


class AutoMLModel:
    def __init__(self, pipeline, classes, feature_columns, *, target, id_column=None,
                 class_scale=None, ignored_columns=(), metadata=None):
        self.pipeline = pipeline                    # predict_proba -> columns aligned with `classes`
        self.classes_ = np.asarray(classes, dtype=object)  # original string labels
        self.feature_columns = list(feature_columns)        # raw input columns required
        self.target = target
        self.id_column = id_column
        self.class_scale = None if class_scale is None else np.asarray(class_scale, dtype="float64")
        self.ignored_columns = list(ignored_columns)  # known at training, dropped silently
        self.metadata = dict(metadata or {})

    # ----------------------------------------------------------- schema guard
    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise SchemaError(f"Expected a pandas DataFrame, got {type(df).__name__}")
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise SchemaError(
                f"{len(missing)} required column(s) missing: {missing[:20]}"
                + (" ..." if len(missing) > 20 else "")
                + f". Expected columns: see metadata.json['input_schema']."
            )
        ignore = {self.id_column, self.target, *self.ignored_columns}
        extra = [c for c in df.columns if c not in self.feature_columns and c not in ignore]
        if extra:
            warnings.warn(f"Ignoring {len(extra)} extra column(s): {extra[:10]}", stacklevel=3)
        return df[self.feature_columns]

    # ------------------------------------------------------------- inference
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.validate(df)
        if len(X) == 0:
            return np.zeros((0, len(self.classes_)))
        p = np.asarray(self.pipeline.predict_proba(X), dtype="float64")
        if self.class_scale is not None:
            p = p * self.class_scale
            p = p / p.sum(axis=1, keepdims=True)
        return p

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        p = self.predict_proba(df)
        return self.classes_[np.argmax(p, axis=1)] if len(p) else np.array([], dtype=object)


class MeanEnsemble(ClassifierMixin, BaseEstimator):
    """Pre-fitted container used as the final Pipeline step: equal-weight mean of member probabilities.

    Members are already fitted on integer labels 0..K-1 (built by the trainer; no fit() here).
    A member that saw fewer classes is re-aligned to the full K columns via its `classes_`.
    """

    def __init__(self, members, n_classes: int, names=None):
        self.members = list(members)
        self.n_classes = int(n_classes)
        self.names = list(names or [type(m).__name__ for m in self.members])
        self.classes_ = np.arange(self.n_classes)

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def fit(self, X, y=None):  # members arrive pre-fitted; fit is a no-op so the Pipeline contract holds
        return self

    def _member_proba(self, m, X) -> np.ndarray:
        p = np.asarray(m.predict_proba(X), dtype="float64")
        cls = np.asarray(getattr(m, "classes_", np.arange(p.shape[1]))).astype(int)
        if p.shape[1] == self.n_classes and np.array_equal(cls, self.classes_):
            return p
        full = np.zeros((p.shape[0], self.n_classes))
        full[:, cls] = p
        return full

    def predict_proba(self, X) -> np.ndarray:
        p = sum(self._member_proba(m, X) for m in self.members) / len(self.members)
        s = p.sum(axis=1, keepdims=True)
        return p / np.where(s > 0, s, 1.0)

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
