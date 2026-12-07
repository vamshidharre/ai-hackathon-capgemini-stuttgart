"""CSV input and submission table builder shared by training and standalone inference."""

from __future__ import annotations

import warnings

import pandas as pd


def read_features_csv(path, plan: dict) -> pd.DataFrame:
    """Read an inference or test CSV while preserving string dtypes for categoricals, dates, text, and IDs."""
    dtypes = {
        name: "string"
        for name, spec in plan["columns"].items()
        if spec["transform"] in {"categorical", "date_to_days", "free_text"}
    }
    if plan.get("id_column") is not None:
        dtypes[plan["id_column"]] = "string"
    df = pd.read_csv(path, dtype=dtypes, low_memory=False)
    target = plan.get("target")
    if target and target in df.columns and target != plan.get("id_column"):
        warnings.warn(f"Ignoring target column {target!r} present in input features CSV.", stacklevel=2)
        df = df.drop(columns=[target])
    return df


def prediction_table(model, features: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """Produce a validated two-column (id, target) prediction table."""
    identifier = plan.get("id_column")
    if identifier is None:
        identifier = "index" if plan["target"] == "id" else "id"
        identifiers = pd.Series(range(1, len(features) + 1), dtype="string")
    else:
        if identifier not in features.columns:
            raise ValueError(f"Missing identifier column: {identifier}")
        identifiers = features[identifier].astype("string").str.strip()
    if identifiers.isna().any() or identifiers.eq("").any() or not identifiers.is_unique:
        raise ValueError(f"Identifier column must contain unique, nonempty values: {identifier}")
    return pd.DataFrame({
        identifier: identifiers.to_numpy(),
        plan["target"]: model.predict(features),
    })
