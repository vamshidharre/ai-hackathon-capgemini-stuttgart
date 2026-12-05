"""Metrics identical in definition to the official baseline/evaluate.py (macro over classes present in y_true;
checked by tests/unit/test_evaluator_parity.py)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .contracts import Metrics


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str] | None = None,
                    with_confusion: bool = True) -> Metrics:
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    labels = labels or sorted(set(y_true) | set(y_pred))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    n = cm.sum()
    fp = cm.sum(axis=0) - np.diag(cm)
    tn = n - cm.sum(axis=1) - fp
    fpr = np.where(fp + tn > 0, fp / np.maximum(fp + tn, 1), 0.0)
    # official baseline/evaluate.py: macro average over classes present in y_true only
    true_set = set(y_true)
    present = [i for i, lab in enumerate(labels) if lab in true_set]
    return Metrics(
        macro_f1=float(np.mean(f[present])),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        weighted_f1=float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_fpr=float(np.mean(fpr[present])),
        per_class={lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                         "fpr": float(fpr[i]), "support": int(s[i])} for i, lab in enumerate(labels)},
        confusion=cm.tolist() if with_confusion else None,
    )


def beats_baselines(candidate: Metrics, baselines: dict[str, Metrics], metric: str = "macro_f1",
                    margin: float = 0.02) -> bool:
    """Degeneracy guard (catches the collapsed-LightGBM case: 0.061 vs dummy 0.050).
    Candidates only need to beat Dummy by `margin`; the reference DecisionTree is NOT a gate but
    competes in the ranking as a normal candidate (rejecting everything below DT made small/noisy
    datasets fall into safe mode, measured in the edge-case matrix)."""
    c = getattr(candidate, metric)
    dummy = getattr(baselines["dummy"], metric) if "dummy" in baselines else 0.0
    return c > dummy + margin


def test_pred_distribution(pred_labels, class_counts_train: dict[str, int], n_test: int) -> dict:
    """Diagnostic only (never used for tuning): predicted test class counts vs. counts expected from the
    training prior. Large ratios on rare classes hint that the hidden test score is below CV."""
    import math
    from collections import Counter
    pred = Counter(str(p) for p in pred_labels)
    n_train = sum(class_counts_train.values()) or 1
    out: dict = {}
    worst = 0.0
    for c, cnt in sorted(class_counts_train.items()):
        exp = cnt / n_train * n_test
        got = pred.get(c, 0)
        out[c] = {"predicted": int(got), "expected": round(exp, 1)}
        if exp >= 1:
            worst = max(worst, abs(math.log((got + 0.5) / (exp + 0.5))))
    return {"per_class": out, "max_abs_log_ratio": round(worst, 3)}
