"""Generic tabular feature transformer (prototype for automl/features.py).

Contract:
  fit(X: pd.DataFrame, y=None) -> self      (learns column roles + encodings from train only)
  transform(X: pd.DataFrame) -> pd.DataFrame (float32 columns, stable order = self.feature_names_out_)
  categorical_indices_: list[int]  -> positions of ordinal-coded categoricals in the output (for LGBM/HGB)
Picklable (only plain python / numpy / pandas state), no lambdas.
"""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

_EPOCH = np.datetime64("1970-01-01")


def _is_str_col(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s))


def _parse_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype("string"), errors="coerce", format="ISO8601")


class AutoFeaturizer(BaseEstimator, TransformerMixin):
    def __init__(self, drop_cols=(), date_parse_min_rate=0.95, missing_indicators=True,
                 missing_indicator_min_rate=0.001, date_diffs=True, date_parts=True,
                 max_date_cols_for_diffs=12, sentinel_year_hi=2090, sentinel_year_lo=1901,
                 freq_encoding=True, cat_min_count=5, cat_max_levels=1000,
                 id_unique_ratio=0.98, sentinels=True):
        self.drop_cols = drop_cols
        self.date_parse_min_rate = date_parse_min_rate
        self.missing_indicators = missing_indicators
        self.missing_indicator_min_rate = missing_indicator_min_rate
        self.date_diffs = date_diffs
        self.date_parts = date_parts
        self.max_date_cols_for_diffs = max_date_cols_for_diffs
        self.sentinel_year_hi = sentinel_year_hi
        self.sentinel_year_lo = sentinel_year_lo
        self.freq_encoding = freq_encoding
        self.cat_min_count = cat_min_count
        self.cat_max_levels = cat_max_levels
        self.id_unique_ratio = id_unique_ratio
        self.sentinels = sentinels

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y=None):
        X = X.drop(columns=[c for c in self.drop_cols if c in X.columns])
        n = len(X)
        self.dropped_ = {}
        self.num_cols_, self.date_cols_, self.cat_cols_ = [], [], []
        seen_hash = {}
        for c in X.columns:
            s = X[c]
            nun = s.nunique(dropna=True)
            if nun <= 1:
                self.dropped_[c] = "constant"
                continue
            h = hashlib.md5(pd.util.hash_pandas_object(s, index=False).values.tobytes()).hexdigest()
            if h in seen_hash:
                self.dropped_[c] = f"duplicate_of:{seen_hash[h]}"
                continue
            seen_hash[h] = c
            if _is_str_col(s):
                nn = s.dropna()
                d = _parse_dates(nn.head(2000))
                if len(nn) and d.notna().mean() >= self.date_parse_min_rate:
                    self.date_cols_.append(c)
                elif nun >= self.id_unique_ratio * n:
                    self.dropped_[c] = "id_like"
                else:
                    self.cat_cols_.append(c)
            else:
                self.num_cols_.append(c)
        # missing indicators
        miss = X.isna().mean()
        self.miss_cols_ = [c for c in (self.num_cols_ + self.date_cols_ + self.cat_cols_)
                           if self.missing_indicators and self.missing_indicator_min_rate <= miss[c] < 1.0]
        # categorical vocab (rare -> code 0 'other', unseen -> 0, missing -> NaN)
        self.cat_maps_, self.cat_freq_ = {}, {}
        for c in self.cat_cols_:
            vc = X[c].astype("string").value_counts(dropna=True)
            keep = vc[vc >= self.cat_min_count].index[: self.cat_max_levels]
            self.cat_maps_[c] = {k: i + 1 for i, k in enumerate(sorted(keep))}
            self.cat_freq_[c] = (vc / n).to_dict()
        # sentinel detection for dates
        self.date_sentinel_ = {}
        for c in self.date_cols_:
            d = _parse_dates(X[c])
            yr = d.dt.year
            self.date_sentinel_[c] = self.sentinels and bool(((yr >= self.sentinel_year_hi) | (yr <= self.sentinel_year_lo)).any())
        self.diff_cols_ = self.date_cols_[: self.max_date_cols_for_diffs] if self.date_diffs else []
        out = self._transform(X.iloc[:5])
        self.feature_names_out_ = list(out.columns)
        self.categorical_indices_ = [self.feature_names_out_.index(c) for c in self.cat_cols_]
        self.categorical_cardinality_ = {c: len(self.cat_maps_[c]) + 1 for c in self.cat_cols_}
        return self

    # ------------------------------------------------------------ transform
    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = {}
        for c in self.num_cols_:
            cols[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
        for c in self.cat_cols_:
            s = X[c].astype("string")
            codes = s.map(self.cat_maps_[c]).astype("float64")
            codes = codes.fillna(0.0).where(s.notna(), np.nan)  # unseen/rare -> 0, missing -> NaN
            cols[c] = codes
        days = {}
        for c in self.date_cols_:
            d = _parse_dates(X[c])
            yr = d.dt.year
            sent = pd.Series(False, index=X.index) if not self.date_sentinel_.get(c, False) else (yr >= self.sentinel_year_hi) | (yr <= self.sentinel_year_lo)
            dd = (d - pd.Timestamp("1970-01-01")).dt.days.astype("float64")
            if self.date_sentinel_.get(c, False):
                cols[f"{c}__is_sentinel"] = sent.astype("float64")
                dd = dd.where(~sent, np.nan)
            days[c] = dd
            cols[f"{c}__days"] = dd
            if self.date_parts:
                cols[f"{c}__year"] = yr.astype("float64").where(~sent, np.nan)
                cols[f"{c}__month"] = d.dt.month.astype("float64")
                cols[f"{c}__dow"] = d.dt.dayofweek.astype("float64")
        dc = self.diff_cols_
        for i in range(len(dc)):
            for j in range(i + 1, len(dc)):
                cols[f"{dc[j]}__minus__{dc[i]}"] = days[dc[j]] - days[dc[i]]
        for c in self.miss_cols_:
            cols[f"{c}__isna"] = X[c].isna().astype("float64")
        if self.freq_encoding:
            for c in self.cat_cols_:
                cols[f"{c}__freq"] = X[c].astype("string").map(self.cat_freq_[c]).astype("float64").fillna(0.0)
        out = pd.DataFrame(cols, index=X.index)
        return out.astype("float32")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=[c for c in self.drop_cols if c in X.columns])
        out = self._transform(X)
        return out[self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


FEATURE_SETS = {
    "a_raw": dict(sentinels=False, missing_indicators=False, date_diffs=False, date_parts=False, freq_encoding=False),
    "b_miss": dict(missing_indicators=True, date_diffs=False, date_parts=False, freq_encoding=False),
    "c_dates": dict(missing_indicators=True, date_diffs=True, date_parts=True, freq_encoding=False),
    "d_freq": dict(missing_indicators=True, date_diffs=True, date_parts=True, freq_encoding=True),
}
