"""Write ordered CSV predictions and verify submission format integrity."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

from automl_runtime.prediction import prediction_table


def write_predictions(path: Path, model, features, plan: dict) -> dict:
    predictions = prediction_table(model, features, plan)
    predictions.to_csv(path, index=False)
    expected_ids = predictions.iloc[:, 0].tolist()
    scorer_path = Path(__file__).resolve().parents[2] / "baseline" / "evaluate.py"
    validator = "generic"
    identifiers: list[str] | None = None

    if scorer_path.is_file():
        spec = importlib.util.spec_from_file_location("official_scorer", scorer_path)
        if spec and spec.loader:
            scorer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(scorer)
            try:
                identifiers = list(scorer.load_label_csv(path, "predictions"))
                validator = "official"
            except ValueError as exc:
                if not str(exc).startswith("predictions is missing required columns:"):
                    raise

    if identifiers is None:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != list(predictions.columns):
                raise ValueError("Prediction headers differ from the feature plan")
            identifiers = []
            for identifier, label in reader:
                if not label.strip():
                    raise ValueError("Prediction labels must be nonempty")
                identifiers.append(identifier)

    if identifiers != expected_ids:
        raise ValueError("Predictions do not match the input identifiers in order")
    return {"rows": len(predictions), "validator": validator}
