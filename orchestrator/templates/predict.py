"""Run the saved standalone tabular classification pipeline on a CSV file."""

import argparse
import json
from pathlib import Path

import joblib

from automl_runtime.prediction import prediction_table, read_features_csv

PROJECT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input features CSV")
    parser.add_argument("--output", type=Path, required=True, help="Output predictions CSV")
    args = parser.parse_args()
    plan = json.loads((PROJECT / "feature_plan.json").read_text(encoding="utf-8"))
    model = joblib.load(PROJECT / "model.joblib")
    features = read_features_csv(args.input, plan)
    prediction_table(model, features, plan).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
