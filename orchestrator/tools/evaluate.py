"""Reference estimators and common metrics for grouped validation."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from automl_runtime.preprocessing import PrepareFeatures
from baseline.baseline_model import build_pipeline as build_official_tree

METRIC_KEYS = ("macro_f1", "balanced_accuracy", "weighted_f1", "accuracy", "macro_fpr")


def reference_plan(profile, identifier, excluded=None):
    excluded = excluded or {}
    return {
        "agent": "fallback", "target": profile["target"], "id_column": identifier,
        "excluded_leakage": excluded,
        "columns": {
            column: ({"transform": "drop", "reason": excluded.get(column, "Exclude the record identifier")}
                     if column == identifier or column in excluded else
                     {"transform": "date_to_days" if info["is_date"] else "keep", "textual": info["textual"],
                      "reason": "Official baseline preprocessing"})
            for column, info in profile["columns"].items()
        },
    }


def classes_pass_gate(model, min_support):
    return all(stats["f1"] > 0 or stats["train_support"] < min_support
               for stats in model["per_class"].values())


def classification_scores(truth, predicted):
    labels = sorted(set(truth))
    matrix = confusion_matrix(truth, predicted, labels=sorted(set(truth) | set(predicted)))
    positives = matrix.sum(axis=1)
    negatives = len(truth) - positives
    present = positives > 0
    false_positives = matrix.sum(axis=0) - matrix.diagonal()
    false_positive_rates = np.divide(
        false_positives, negatives, out=np.zeros(len(matrix)), where=negatives > 0,
    )
    return {
        "macro_f1": float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float((matrix.diagonal()[present] / positives[present]).mean()),
        "weighted_f1": float(f1_score(truth, predicted, labels=labels, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_fpr": float(false_positive_rates[present].mean()),
    }


def summarize_scores(fold_scores, truth, predicted, train_support):
    summary = {}
    for key in METRIC_KEYS:
        values = [fold[key] for fold in fold_scores]
        summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    labels = sorted(train_support.index)
    scores = f1_score(truth, predicted, labels=labels, average=None, zero_division=0)
    support = truth.value_counts()
    summary["per_class"] = {
        label: {
            "f1": float(score),
            "support": int(support.get(label, 0)),
            "train_support": int(train_support[label]),
        }
        for label, score in zip(labels, scores)
    }
    summary["folds"] = fold_scores
    return summary
