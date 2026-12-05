"""CSV input and submission output shared by training and inference."""

import pandas as pd


def read_features_csv(path, plan):
    dtypes = {
        name: "string"
        for name, spec in plan["columns"].items()
        if spec["transform"] in {"categorical", "date_to_days"}
    }
    dtypes.update({
        name: "object" for name, spec in plan["columns"].items()
        if spec["transform"] == "keep" and spec.get("textual")
    })
    if plan["id_column"] is not None:
        dtypes[plan["id_column"]] = "string"
    return pd.read_csv(path, dtype=dtypes, low_memory=False)


def prediction_table(model, features, plan):
    identifier = plan["id_column"]
    if identifier is None:
        identifier = "index" if plan["target"] == "id" else "id"
        identifiers = pd.Series(range(1, len(features) + 1), dtype="string")
    else:
        if identifier not in features:
            raise ValueError(f"Missing identifier column: {identifier}")
        identifiers = features[identifier].astype("string").str.strip()
    if identifiers.isna().any() or identifiers.eq("").any() or not identifiers.is_unique:
        raise ValueError(f"Identifier column must contain unique, nonempty values: {identifier}")
    return pd.DataFrame({
        identifier: identifiers.to_numpy(),
        plan["target"]: model.predict(features),
    })
