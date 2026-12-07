"""Score a pipeline run from its out-of-fold predictions and compare it fold by fold with a base run.

Usage: python experiments/toward_999/score_run.py <repo> <run id> [<base run id>]
Adoption rule (2026-12-05): fewer errors AND macro-F1 not lower AND macro-F1 higher on at least 4 of 5 folds.
"""
import json, sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

REPO = Path(sys.argv[1])

def load(run):
    o = pd.read_csv(REPO / "runs" / run / "oof_predictions.csv").set_index("source_index").sort_index()
    folds = [(g.actual, g.predicted) for _, g in o.groupby("fold")]
    return {
        "run": run, "rows": len(o), "errors": int((o.actual != o.predicted).sum()),
        "accuracy": float((o.actual == o.predicted).mean()),
        "macro_f1": sum(f1_score(a, p, labels=sorted(set(a)), average="macro", zero_division=0) for a, p in folds) / len(folds),
        "balanced_accuracy": sum(balanced_accuracy_score(a, p) for a, p in folds) / len(folds),
        "fold_macro_f1": [round(float(f1_score(a, p, labels=sorted(set(a)), average="macro", zero_division=0)), 4) for a, p in folds],
        "fold_errors": [int((a != p).sum()) for a, p in folds],
    }

s = load(sys.argv[2])
if len(sys.argv) > 3:
    b = load(sys.argv[3])
    s["folds_won_macro_f1"] = sum(x > y for x, y in zip(s["fold_macro_f1"], b["fold_macro_f1"]))
    s["folds_with_fewer_errors"] = sum(x < y for x, y in zip(s["fold_errors"], b["fold_errors"]))
    s["adopt"] = bool(s["errors"] < b["errors"] and s["macro_f1"] >= b["macro_f1"] and s["folds_won_macro_f1"] >= 4)
    s["vs"] = {"base_errors": b["errors"], "base_macro_f1": round(b["macro_f1"], 4)}
print(json.dumps(s, indent=1))
