"""Summarize a CSV without persisting example values."""

import pandas as pd
from pandas.api.types import is_numeric_dtype

from automl_runtime.preprocessing import parse_dates


def profile_table(table, target):
    profile = {"rows": len(table), "target": target, "columns": {}}
    for column in table if target is None else table.drop(columns=target):
        series = table[column]
        counts = series.value_counts()
        observed = int(counts.sum())
        cardinality = len(counts)
        textual = not is_numeric_dtype(series)
        date_fraction = 0.0
        sentinel_count = 0
        if textual and observed:
            dates = parse_dates(series)
            date_fraction = float(dates.notna().sum() / observed)
            if date_fraction >= 0.95:
                sentinel_count = int(dates.dt.year.ge(2090).sum())

        top_fraction = float(counts.iloc[0] / len(series)) if observed else 0.0
        profile["columns"][column] = {
            "dtype": str(series.dtype),
            "missing_percent": 100 * (len(series) - observed) / len(series),
            "cardinality": cardinality,
            "near_constant": top_fraction >= 0.9999,
            "unique_per_row": cardinality == len(series) and len(series) > 1,
            "textual": textual,
            "date_parse_fraction": date_fraction,
            "is_date": date_fraction >= 0.95,
            "far_future_dates": sentinel_count,
        }

    if target is None:
        return profile
    counts = [int(count) for count in table[target].value_counts()]
    profile["class_balance"] = {
        "classes": len(counts),
        "counts_descending": counts,
        "missing": int(table[target].isna().sum()),
    }
    return profile
