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
        # Label-free statistics of fitted derived features (levels of a combination, value frequencies).
        self.derived_state_ = {
            name: fit_derived(X, item) for name, item in (self.derived or {}).items()
            if item["transform"] in FITTED_DERIVED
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
        state = getattr(self, "derived_state_", {})
        for name, item in (getattr(self, "derived", None) or {}).items():
            features[name] = derived_values(X, item, state.get(name))
        drops = [name for name in self.input_columns_ if self.transforms[name] == "drop"]
        return features.drop(columns=drops) if drops else features


FITTED_DERIVED = {"combine", "frequency"}


def combined(table, args):
    """Join two columns into one label; missing if either part is missing."""
    return table[args[0]].astype("string") + "|" + table[args[1]].astype("string")


def fit_derived(table, item):
    args = item["arguments"]
    if item["transform"] == "combine":
        return combined(table, args).astype("category").cat.categories
    values = table[args[0]].astype("string")
    return (values.value_counts() / len(table)).to_dict()


def derived_values(table, item, state=None):
    action, args = item["transform"], item["arguments"]
    first = table[args[0]]
    if action == "missing_indicator":
        return first.isna().astype(float)
    if action == "ratio":
        numerator = pd.to_numeric(first, errors="coerce").astype(float)
        denominator = pd.to_numeric(table[args[1]], errors="coerce").astype(float)
        return numerator / denominator.where(denominator != 0)
    if action == "combine":
        values = combined(table, args)
        return pd.Categorical(values, categories=state if state is not None else values.dropna().unique())
    if action == "frequency":
        # Share of fitted rows with the same value; values never seen in fitting count as 0.
        values = first.astype("string")
        return values.map(state or {}).astype(float).fillna(0.0).where(values.notna())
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
