"""The single object stored in model.joblib.

AutoMLModel = input-schema guard + fitted sklearn Pipeline (AutoFeatures -> estimator
or ensemble) + label decoding + per-class probability scaling (tuned on OOF for macro-F1).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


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
