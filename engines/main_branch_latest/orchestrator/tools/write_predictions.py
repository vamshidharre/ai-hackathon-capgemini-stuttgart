"""Write ordered predictions and check their CSV format."""

import csv
import importlib.util
from pathlib import Path

from automl_runtime.prediction import prediction_table


def write_predictions(path, model, features, plan):
    predictions = prediction_table(model, features, plan)
    predictions.to_csv(path, index=False)
    expected_ids = predictions.iloc[:, 0].tolist()
    scorer_path = Path(__file__).resolve().parents[2] / "baseline" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("official_scorer", scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    try:
        identifiers = list(scorer.load_label_csv(path, "predictions"))
        validator = "official"
    except ValueError as exc:
        if not str(exc).startswith("predictions is missing required columns:"):
            raise
        # The organizer's scorer only accepts its fixed challenge headers.
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != list(predictions.columns):
                raise ValueError("Prediction headers differ from the feature plan") from exc
            identifiers = []
            for identifier, label in reader:
                if not label.strip():
                    raise ValueError("Prediction labels must be nonempty") from exc
                identifiers.append(identifier)
        validator = "generic"
    if identifiers != expected_ids:
        raise ValueError("Predictions do not match the input identifiers in order")
    return {"rows": len(predictions), "validator": validator}
