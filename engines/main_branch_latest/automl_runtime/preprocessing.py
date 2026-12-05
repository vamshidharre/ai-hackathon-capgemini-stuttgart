"""Fit the planned transformations and keep a stable inference schema."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def parse_dates(series):
    strings = series.astype("string")
    iso_dates = strings.where(strings.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"))
    return pd.to_datetime(iso_dates, format="%Y-%m-%d", errors="coerce")


def dates_to_days(series):
    return (parse_dates(series) - pd.Timestamp("1970-01-01")).dt.days


def category_codes(features):
    """Return fitted category codes with unknowns and missing values as NaN."""
    codes = {name: features[name].cat.codes for name in features}
    encoded = pd.DataFrame(codes, index=features.index)
    return encoded.where(encoded >= 0)


class PrepareFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, transforms, derived=None):
        self.transforms = transforms
        self.derived = derived

    def fit(self, X, y=None):
        sources = {column for item in (self.derived or {}).values() for column in item["sources"]}
        self.input_columns_ = [
            column for column, action in self.transforms.items() if action != "drop" or column in sources
        ]
        self.categories_ = {
            column: X[column].astype("string").astype("category").cat.categories
            for column in self.input_columns_
            if self.transforms[column] == "categorical"
        }
        return self

    def transform(self, X):
        check_is_fitted(self)
        missing = [column for column in self.input_columns_ if column not in X]
        if missing:
            raise ValueError(f"Missing required feature columns: {', '.join(missing)}")
        features = X.loc[:, self.input_columns_].copy()
        for column, dtype in self.categories_.items():
            features[column] = pd.Categorical(features[column].astype("string"), categories=dtype)
        for column in self.input_columns_:
            if self.transforms[column] == "date_to_days":
                features[column] = dates_to_days(features[column])
        for name, item in (getattr(self, "derived", None) or {}).items():
            features[name] = derived_values(X, item)
        drops = [name for name in self.input_columns_ if self.transforms[name] == "drop"]
        return features.drop(columns=drops) if drops else features


def derived_values(table, item):
    action, args = item["transform"], item["arguments"]
    first = table[args[0]]
    if action == "missing_indicator":
        return first.isna().astype(float)
    if action == "equals":
        return first.astype("string").eq(table[args[1]].astype("string")).astype(float)
    dates = parse_dates(first)
    if action == "date_diff":
        return (dates - parse_dates(table[args[1]])).dt.days
    if action == "sentinel_flag":
        return dates.eq(pd.Timestamp(args[1])).astype(float).where(dates.notna())
    if len(item["sources"]) == 1:
        lower, upper = pd.Timestamp(args[1]), pd.Timestamp(args[2])
        present = dates.notna()
    else:
        lower, upper = (parse_dates(table[column]) for column in args[1:])
        present = dates.notna() & lower.notna() & upper.notna()
    return dates.between(lower, upper).astype(float).where(present)
