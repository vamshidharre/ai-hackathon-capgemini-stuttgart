#!/usr/bin/env python
"""Batch + in-process inference for the model in this folder.

CLI:
    python predict.py --input new_data.csv --output predictions.csv [--proba]
Python:
    from predict import predict, load_model
    preds = predict(df)            # DataFrame [<id column>, <target>]

Exit codes: 0 ok | 2 input/schema error (message on stderr) | 1 unexpected error.
This file is identical for every generated project; everything dataset-specific
lives in model.joblib and metadata.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # make the vendored automl_runtime importable (also under python -I)
    sys.path.insert(0, str(HERE))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from automl_runtime import SchemaError  # noqa: E402

MODEL_PATH = HERE / "model.joblib"
METADATA = json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))
ID_COLUMN = METADATA.get("id_column")
TARGET = METADATA["target"]
_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = joblib.load(MODEL_PATH)
    return _MODEL


def read_csv(path) -> pd.DataFrame:
    """Read every column as string; the fitted schema (not pandas) decides types."""
    return pd.read_csv(path, dtype=str, keep_default_na=True, encoding="utf-8-sig")


def predict(df: pd.DataFrame, return_proba: bool = False) -> pd.DataFrame:
    model = load_model()
    proba = model.predict_proba(df)
    labels = model.classes_[proba.argmax(axis=1)] if len(proba) else []
    if ID_COLUMN and ID_COLUMN in df.columns:
        out = pd.DataFrame({ID_COLUMN: df[ID_COLUMN].to_numpy()})
    else:
        out = pd.DataFrame({"row_index": range(len(df))})
    out[TARGET] = pd.Series(labels, dtype=object)
    if return_proba:
        for j, c in enumerate(model.classes_):
            out[f"proba_{c}"] = proba[:, j] if len(proba) else []
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=f"Predict '{TARGET}' for a CSV file.")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--proba", action="store_true", help="also write proba_<class> columns")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        df = read_csv(args.input)
        out = predict(df, return_proba=args.proba)
    except (SchemaError, FileNotFoundError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    dt = time.perf_counter() - t0
    print(f"wrote {len(out)} predictions to {args.output} in {dt:.2f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
