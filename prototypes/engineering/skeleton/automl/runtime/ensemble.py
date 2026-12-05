"""Serialisable inference object stored in model.joblib. numpy/pandas/sklearn only."""
from __future__ import annotations

import numpy as np
import pandas as pd


class EnsembleModel:
    """predict(DataFrame of raw feature columns) -> original label strings."""

    def __init__(self, pipelines, weights: list[float], class_weights, labels: list[str],
                 id_column: str | None = None, target: str = "target", feature_columns: list[str] | None = None):
        self.pipelines, self.weights, self.class_weights, self.labels = pipelines, weights, class_weights, labels
        self.id_column, self.target, self.feature_columns = id_column, target, feature_columns or []

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(X), len(self.labels)))
        for p, w in zip(self.pipelines, self.weights):
            out[:, np.asarray(p.classes_)] += w * p.predict_proba(X)
        return out

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pr = self.predict_proba(X)
        if self.class_weights is not None:
            pr = pr * np.asarray(self.class_weights)
        return np.asarray(self.labels)[pr.argmax(1)]
