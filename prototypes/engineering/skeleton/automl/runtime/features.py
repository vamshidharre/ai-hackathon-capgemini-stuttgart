"""Generic feature transformer. Fitted inside the final sklearn Pipeline -> serialised in model.joblib.

Contract:
    fit(X: DataFrame raw columns (no target), y=None) -> self
    transform(X: DataFrame) -> DataFrame (float32 numerics + pandas 'category' columns)
Robustness guarantees (unit-tested):
    * missing input columns -> created as NaN (warning stored in self.warnings_)
    * extra input columns -> ignored
    * unseen categories -> NaN category (LightGBM treats as missing)
    * column order of output is identical to fit time (self.feature_names_out_)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin

EPOCH = pd.Timestamp("1970-01-01")


class FeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, drop_columns: list[str] | None = None, date_columns: list[str] | None = None,
                 categorical_columns: list[str] | None = None, date_diffs: bool = True,
                 missing_indicators: bool = True, frequency_encoding: bool = True,
                 max_date_pairs: int = 45):
        self.drop_columns = drop_columns
        self.date_columns = date_columns
        self.categorical_columns = categorical_columns
        self.date_diffs = date_diffs
        self.missing_indicators = missing_indicators
        self.frequency_encoding = frequency_encoding
        self.max_date_pairs = max_date_pairs

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y=None) -> "FeatureBuilder":
        drop = set(self.drop_columns or [])
        self.input_columns_ = [c for c in X.columns if c not in drop]
        self.date_columns_ = [c for c in (self.date_columns or []) if c in self.input_columns_]
        cat = set(self.categorical_columns or [])
        self.cat_columns_ = [c for c in self.input_columns_ if c not in self.date_columns_
                             and (c in cat or not is_numeric_dtype(X[c]))]
        self.categories_ = {c: pd.Index(X[c].dropna().astype(str).unique()) for c in self.cat_columns_}
        self.freq_ = {c: X[c].astype(str).value_counts(normalize=True).to_dict() for c in self.cat_columns_} \
            if self.frequency_encoding else {}
        miss = X[self.input_columns_].isna().mean()
        self.missing_cols_ = [c for c in self.input_columns_ if 0.001 <= miss[c] <= 0.999] \
            if self.missing_indicators else []
        self.warnings_: list[str] = []
        self.feature_names_out_ = list(self._transform(X).columns)
        return self

    # ------------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._transform(X)
        return out.reindex(columns=self.feature_names_out_)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.input_columns_:
            if c not in X.columns:
                X[c] = np.nan
                if c not in getattr(self, "warnings_", []):
                    self.warnings_.append(f"missing column {c}")
        cols: dict[str, pd.Series] = {}
        days: dict[str, pd.Series] = {}
        for c in self.date_columns_:
            d = pd.to_datetime(X[c].astype("string"), errors="coerce", format="mixed")
            days[c] = ((d - EPOCH).dt.days).astype("float32")
            cols[c] = days[c]
            cols[f"{c}__month"] = d.dt.month.astype("float32")
            cols[f"{c}__dow"] = d.dt.day_of_week.astype("float32")
        if self.date_diffs:
            names = list(days)
            pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]][: self.max_date_pairs]
            for a, b in pairs:
                cols[f"{a}__minus__{b}"] = days[a] - days[b]
        for c in self.input_columns_:
            if c in self.date_columns_:
                continue
            if c in self.cat_columns_:
                s = X[c].astype("string")
                s = s.where(s.isin(self.categories_[c]))          # unseen -> NaN (pandas>=3 would raise)
                cols[c] = pd.Categorical(s.astype(object).where(s.notna(), None), categories=self.categories_[c])
                if self.frequency_encoding:
                    cols[f"{c}__freq"] = X[c].astype(str).map(self.freq_[c]).astype("float32").fillna(0.0)
            else:
                cols[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")
        for c in self.missing_cols_:
            cols[f"{c}__isna"] = X[c].isna().astype("float32")
        return pd.DataFrame(cols, index=X.index)


class OrdinalCats(BaseEstimator, TransformerMixin):
    """category -> codes (NaN=-1), then NaN fill; for sklearn models without native categorical support."""

    def __init__(self, fill: float = -999.0):
        self.fill = fill

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in X.columns:
            if isinstance(X[c].dtype, pd.CategoricalDtype):
                X[c] = X[c].cat.codes.astype("float32")
        return X.fillna(self.fill).to_numpy(dtype="float32")
