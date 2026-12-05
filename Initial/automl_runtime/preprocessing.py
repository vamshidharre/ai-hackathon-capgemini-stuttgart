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


class PrepareFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, transforms):
        self.transforms = transforms

    def fit(self, X, y=None):
        self.input_columns_ = [
            column for column, action in self.transforms.items() if action != "drop"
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
        return features
