"""Fit planned tabular feature transformations and preserve a stable inference schema."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

ISO_DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?"
SENTINEL_MIN_YEAR = 1901
SENTINEL_MAX_YEAR = 2090


def parse_dates(series: pd.Series, *, mask_sentinels: bool = False) -> pd.Series:
    """Parse ISO-like date strings cleanly across pandas 2.x and 3.x (factorized over unique values)."""
    codes, uniques = pd.factorize(series, sort=False)
    if len(uniques) == 0:
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    u_strings = pd.Series(uniques).astype("string").str.strip()
    iso_like = u_strings.where(u_strings.str.match(ISO_DATE_PATTERN, na=False))
    u_parsed = pd.to_datetime(iso_like.str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
    if mask_sentinels:
        is_sentinel = u_parsed.dt.year.le(SENTINEL_MIN_YEAR) | u_parsed.dt.year.ge(SENTINEL_MAX_YEAR)
        u_parsed = u_parsed.mask(is_sentinel)
    u_vals = u_parsed.to_numpy()
    out = np.empty(len(series), dtype=u_vals.dtype)
    out.fill(np.datetime64("NaT", "ns"))
    valid = codes >= 0
    out[valid] = u_vals[codes[valid]]
    return pd.Series(out, index=series.index)


def sentinel_date_mask(series: pd.Series) -> pd.Series:
    """Flag far-future or far-past placeholder dates (e.g., 2099-12-31 evergreen contracts)."""
    parsed = parse_dates(series, mask_sentinels=False)
    flagged = parsed.dt.year.le(SENTINEL_MIN_YEAR) | parsed.dt.year.ge(SENTINEL_MAX_YEAR)
    return flagged.fillna(False).astype(float)


def dates_to_days(series: pd.Series, *, mask_sentinels: bool = True) -> pd.Series:
    """Convert dates to integer days since 1970-01-01 while masking extreme sentinels."""
    parsed = parse_dates(series, mask_sentinels=mask_sentinels)
    return (parsed - pd.Timestamp("1970-01-01")).dt.days.astype("float64")


def category_codes(features: pd.DataFrame) -> pd.DataFrame:
    """Return fitted category codes as floats with unseen and missing values mapped to NaN."""
    if features.shape[1] == 0:
        return pd.DataFrame(index=features.index)
    codes = {name: features[name].cat.codes.astype("float64") for name in features}
    encoded = pd.DataFrame(codes, index=features.index)
    return encoded.where(encoded >= 0)


class PrepareFeatures(TransformerMixin, BaseEstimator):
    """Leakage-safe, deterministic feature transformer shared by CV, refit, and inference."""

    def __init__(self, transforms: dict, derived: dict | None = None):
        self.transforms = transforms
        self.derived = derived

    def fit(self, X: pd.DataFrame, y=None):
        derived = self.derived or {}
        sources = {col for item in derived.values() for col in item.get("sources", ())}
        self.input_columns_ = [
            col for col, action in self.transforms.items() if action != "drop" or col in sources
        ]
        self.categories_: dict[str, pd.Index] = {}
        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.sentinel_date_cols_: list[str] = []
        self.text_encoders_: dict[str, tuple[TfidfVectorizer, TruncatedSVD | None, list[str]]] = {}
        self.pair_categories_: dict[str, pd.Index] = {}

        n_rows = max(len(X), 1)
        for col in self.input_columns_:
            action = self.transforms[col]
            if action == "categorical":
                as_cat = X[col].astype("string").astype("category")
                self.categories_[col] = as_cat.cat.categories
                if len(as_cat.cat.categories) > 20:
                    counts = X[col].astype("string").value_counts(dropna=True)
                    self.freq_maps_[col] = {
                        str(k): float(np.log1p(v) / np.log1p(n_rows)) for k, v in counts.items()
                    }
            elif action == "date_to_days":
                mask = sentinel_date_mask(X[col])
                if float(mask.sum()) > 0:
                    self.sentinel_date_cols_.append(col)
            elif action == "free_text":
                texts = X[col].astype("string").fillna("").to_numpy(dtype=str)
                vec = TfidfVectorizer(
                    ngram_range=(1, 2), max_features=1500, sublinear_tf=True, min_df=2,
                )
                try:
                    tfidf = vec.fit_transform(texts)
                except ValueError:
                    vec = TfidfVectorizer(ngram_range=(1, 1), max_features=200, min_df=1)
                    tfidf = vec.fit_transform(texts)
                n_comp = min(16, tfidf.shape[1] - 1, max(1, tfidf.shape[0] - 1))
                if n_comp >= 2:
                    svd = TruncatedSVD(n_components=n_comp, random_state=0)
                    svd.fit(tfidf)
                    names = [f"{col}__svd_{i}" for i in range(n_comp)]
                    self.text_encoders_[col] = (vec, svd, names)
                else:
                    names = [f"{col}__tfidf_{i}" for i in range(tfidf.shape[1])]
                    self.text_encoders_[col] = (vec, None, names)

        for name, item in derived.items():
            if item.get("transform") == "concat_pair":
                a, b = item["arguments"]
                pair = _concat_series(X[a], X[b])
                self.pair_categories_[name] = pair.astype("category").cat.categories

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "input_columns_")
        missing = [col for col in self.input_columns_ if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {', '.join(missing)}")

        # Canonical column selection guarantees column-order and extra-column invariance
        raw = X.loc[:, self.input_columns_]
        out_cols: dict[str, pd.Series] = {}

        for col in self.input_columns_:
            action = self.transforms[col]
            if action == "drop":
                continue
            if action == "categorical":
                cats = self.categories_[col]
                s_str = raw[col].astype("string")
                s_known = s_str.where(s_str.isin(cats))
                out_cols[col] = pd.Series(pd.Categorical(s_known, categories=cats), index=X.index)
                if col in self.freq_maps_:
                    fmap = self.freq_maps_[col]
                    mapped = s_str.map(fmap).astype("float64").fillna(0.0)
                    out_cols[f"{col}__freq"] = mapped
            elif action == "date_to_days":
                out_cols[col] = dates_to_days(raw[col], mask_sentinels=True)
                if col in self.sentinel_date_cols_:
                    out_cols[f"{col}__is_sentinel"] = sentinel_date_mask(raw[col])
            elif action == "free_text":
                texts = raw[col].astype("string").fillna("")
                out_cols[f"{col}__char_len"] = texts.str.len().astype("float64")
                vec, svd, names = self.text_encoders_[col]
                tfidf = vec.transform(texts.to_numpy(dtype=str))
                mat = svd.transform(tfidf) if svd is not None else tfidf.toarray()
                for idx, feat_name in enumerate(names):
                    out_cols[feat_name] = pd.Series(mat[:, idx], index=X.index, dtype="float64")
            else:
                out_cols[col] = pd.to_numeric(raw[col], errors="coerce").astype("float64")

        for name, item in (getattr(self, "derived", None) or {}).items():
            if item.get("transform") == "concat_pair":
                a, b = item["arguments"]
                pair = _concat_series(raw[a], raw[b])
                cats = self.pair_categories_[name]
                pair_known = pair.where(pair.isin(cats))
                out_cols[name] = pd.Series(pd.Categorical(pair_known, categories=cats), index=X.index)
            else:
                out_cols[name] = derived_values(raw, item)

        return pd.DataFrame(out_cols, index=X.index)


def _concat_series(first: pd.Series, second: pd.Series) -> pd.Series:
    a = first.astype("string").fillna("__MISSING__")
    b = second.astype("string").fillna("__MISSING__")
    return a + "__" + b


def derived_values(table: pd.DataFrame, item: dict) -> pd.Series:
    """Compute a single vectorized derived feature from a validated DSL specification."""
    action, args = item["transform"], item["arguments"]
    first = table[args[0]]
    if action == "missing_indicator":
        return first.isna().astype("float64")
    if action == "equals":
        a = first.astype("string")
        b = table[args[1]].astype("string")
        eq = a.eq(b)
        both_missing = first.isna() & table[args[1]].isna()
        return eq.fillna(False).mask(first.isna() ^ table[args[1]].isna(), 0.0).mask(both_missing, np.nan).astype("float64")
    if action == "ratio":
        num = pd.to_numeric(first, errors="coerce").astype("float64")
        den = pd.to_numeric(table[args[1]], errors="coerce").astype("float64")
        return num.divide(den.where(den != 0.0))
    if action == "date_diff":
        d1 = parse_dates(first, mask_sentinels=True)
        d2 = parse_dates(table[args[1]], mask_sentinels=True)
        return (d1 - d2).dt.days.astype("float64")
    if action == "sentinel_flag":
        dates = parse_dates(first, mask_sentinels=False)
        return dates.eq(pd.Timestamp(args[1])).astype("float64").where(dates.notna())
    # date_in_window: preserve far-future upper bounds (e.g. 2099-12-31 evergreen agreements)
    dates = parse_dates(first, mask_sentinels=False)
    if len(item["sources"]) == 1:
        lower, upper = pd.Timestamp(args[1]), pd.Timestamp(args[2])
        present = dates.notna()
    else:
        lower = parse_dates(table[args[1]], mask_sentinels=False)
        upper = parse_dates(table[args[2]], mask_sentinels=False)
        present = dates.notna() & lower.notna() & upper.notna()
    return dates.between(lower, upper).astype("float64").where(present)
