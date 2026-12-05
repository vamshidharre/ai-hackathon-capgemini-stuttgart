"""Generic, dataset-agnostic feature transformer (fitted, pickled inside model.joblib).

Input : pandas DataFrame with raw columns (any dtypes; strings are fine - CSVs are
        read with dtype=str so the fitted schema, not pandas inference, decides types).
Output: float64 numpy array, columns described by get_feature_names_out().
"""
from __future__ import annotations

import itertools
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DATE_FORMATS = ("ISO8601", "%d.%m.%Y", "%m/%d/%Y", "%d/%m/%Y", "%Y%m%d")
_LEADING_ZERO = re.compile(r"^0\d+$")
_EPOCH = pd.Timestamp("1970-01-01")


def _as_str_series(s: pd.Series) -> pd.Series:
    """Normalise any column to stripped strings with NaN for missing/empty."""
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        out = s.astype("float64").map(lambda v: np.nan if pd.isna(v) else repr(float(v)).removesuffix(".0"))
    else:
        out = s.astype("str").where(s.notna(), np.nan)
        out = out.str.strip()
        out = out.where(out.ne("") & out.str.lower().ne("nan"), np.nan)
    return out.astype("object")


def _to_float(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return s.astype("float64")
    return pd.to_numeric(_as_str_series(s), errors="coerce").astype("float64")


def _parse_dates(s: pd.Series, fmt: str) -> pd.Series:
    st = _as_str_series(s)
    if fmt == "ISO8601":
        return pd.to_datetime(st, errors="coerce", format="ISO8601")
    return pd.to_datetime(st, errors="coerce", format=fmt)


class AutoFeatures(BaseEstimator, TransformerMixin):
    """Type inference + dates + missing flags + categorical encodings.

    Parameters are plain values so the Strategist's strategy.json can set them.
    """

    def __init__(
        self,
        drop_columns=(),
        categorical_columns=(),
        numeric_columns=(),
        date_min_parse_rate=0.9,
        numeric_min_parse_rate=0.98,
        max_date_pairs=45,
        sentinel_year=2090,
        rare_category_min_count=1,
    ):
        self.drop_columns = drop_columns
        self.categorical_columns = categorical_columns
        self.numeric_columns = numeric_columns
        self.date_min_parse_rate = date_min_parse_rate
        self.numeric_min_parse_rate = numeric_min_parse_rate
        self.max_date_pairs = max_date_pairs
        self.sentinel_year = sentinel_year
        self.rare_category_min_count = rare_category_min_count

    # ------------------------------------------------------------------ fit
    def _infer_kind(self, name: str, s: pd.Series) -> str:
        if name in self.categorical_columns:
            return "categorical"
        if name in self.numeric_columns:
            return "numeric"
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            return "numeric"
        st = _as_str_series(s).dropna()
        if st.empty:
            return "empty"
        num = pd.to_numeric(st, errors="coerce")
        if num.notna().mean() >= self.numeric_min_parse_rate:
            # numeric-looking codes with leading zeros ("007") stay categorical
            if st.str.match(_LEADING_ZERO).any():
                return "categorical"
            return "numeric"
        for fmt in DATE_FORMATS:
            if _parse_dates(st, fmt).notna().mean() >= self.date_min_parse_rate:
                self.date_formats_[name] = fmt
                return "date"
        return "categorical"

    def fit(self, X, y=None):
        X = self._frame(X)
        self.input_columns_ = [c for c in X.columns if c not in set(self.drop_columns)]
        self.kinds_, self.date_formats_, self.cat_maps_, self.cat_freq_ = {}, {}, {}, {}
        self.dropped_ = {c: "strategy" for c in self.drop_columns if c in X.columns}
        n = len(X)
        for c in self.input_columns_:
            s = X[c]
            if s.nunique(dropna=False) <= 1:
                self.dropped_[c] = "constant"
                continue
            kind = self._infer_kind(c, s)
            if kind == "empty":
                self.dropped_[c] = "all_missing"
                continue
            self.kinds_[c] = kind
            if kind == "categorical":
                vc = _as_str_series(s).value_counts(dropna=True)
                vc = vc[vc >= self.rare_category_min_count]
                cats = sorted(vc.index.tolist())
                self.cat_maps_[c] = {v: i for i, v in enumerate(cats)}
                self.cat_freq_[c] = {v: float(vc[v]) / n for v in cats}
        self.missing_cols_ = [
            c for c in self.kinds_ if 0.0 < X[c].isna().mean() < 1.0 or _as_str_series(X[c]).isna().any()
        ]
        dates = [c for c, k in self.kinds_.items() if k == "date"]
        self.date_pairs_ = list(itertools.combinations(dates, 2))[: self.max_date_pairs]
        self.feature_names_out_ = np.array(self._names(), dtype=object)
        return self

    def _names(self):
        names = []
        for c, k in self.kinds_.items():
            if k == "numeric":
                names.append(c)
            elif k == "categorical":
                names += [f"{c}__code", f"{c}__freq"]
            elif k == "date":
                names += [f"{c}__days", f"{c}__month", f"{c}__dow", f"{c}__sentinel"]
        names += [f"{a}__minus__{b}" for a, b in self.date_pairs_]
        names += [f"{c}__isna" for c in self.missing_cols_]
        return names

    # ------------------------------------------------------------ transform
    def _frame(self, X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"AutoFeatures expects a pandas DataFrame, got {type(X).__name__}")
        return X

    def transform(self, X):
        X = self._frame(X)
        missing = [c for c in self.kinds_ if c not in X.columns]
        if missing:
            raise ValueError(f"Input is missing required columns: {missing}")
        cols, days = [], {}
        for c, k in self.kinds_.items():
            s = X[c]
            if k == "numeric":
                cols.append(_to_float(s).to_numpy())
            elif k == "categorical":
                st = _as_str_series(s)
                code = st.map(self.cat_maps_[c]).astype("float64")
                # unseen (non-missing but not in map) -> -1 ; missing stays NaN
                code = code.where(~(code.isna() & st.notna()), -1.0)
                freq = st.map(self.cat_freq_[c]).astype("float64").fillna(0.0)
                cols += [code.to_numpy(), freq.to_numpy()]
            elif k == "date":
                d = _parse_dates(s, self.date_formats_[c])
                sentinel = (d.dt.year >= self.sentinel_year).fillna(False).to_numpy(dtype="float64")
                d = d.where(d.dt.year < self.sentinel_year)
                dd = ((d - _EPOCH).dt.total_seconds() / 86400.0).astype("float64")
                days[c] = dd
                cols += [dd.to_numpy(), d.dt.month.astype("float64").to_numpy(),
                         d.dt.day_of_week.astype("float64").to_numpy(), sentinel]
        for a, b in self.date_pairs_:
            cols.append((days[a] - days[b]).to_numpy())
        for c in self.missing_cols_:
            cols.append(_as_str_series(X[c]).isna().to_numpy(dtype="float64"))
        if not cols:
            return np.zeros((len(X), 0))
        return np.column_stack(cols).astype("float64")

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_
