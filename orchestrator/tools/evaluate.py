"""Reference baselines, confusion/calibration metrics, and Bootstrap Bias-Corrected CV (BBC-CV)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

METRIC_KEYS = ("macro_f1", "balanced_accuracy", "weighted_f1", "accuracy", "macro_fpr")


def reference_plan(profile: dict, identifier: str | None, excluded: dict | None = None) -> dict:
    """Build the clean feature plan shared by same-fold reference baselines (Dummy & DecisionTree)."""
    excluded = excluded or {}
    return {
        "agent": "fallback",
        "target": profile["target"],
        "id_column": identifier,
        "excluded_leakage": excluded,
        "columns": {
            column: (
                {"transform": "drop", "reason": excluded.get(column, "Exclude the record identifier")}
                if column == identifier or column in excluded
                else {
                    "transform": "date_to_days" if info["is_date"] else "keep",
                    "textual": info["textual"],
                    "reason": "Official baseline preprocessing",
                }
            )
            for column, info in profile["columns"].items()
        },
    }


def classes_pass_gate(model: dict, min_support: int) -> bool:
    return all(
        stats["f1"] > 0 or stats["train_support"] < min_support
        for stats in model["per_class"].values()
    )


def classification_scores(truth, predicted) -> dict[str, float]:
    labels = sorted(set(truth))
    all_labels = sorted(set(truth) | set(predicted))
    matrix = confusion_matrix(truth, predicted, labels=all_labels)
    positives = matrix.sum(axis=1)
    negatives = len(truth) - positives
    present = positives > 0
    false_positives = matrix.sum(axis=0) - matrix.diagonal()
    false_positive_rates = np.divide(
        false_positives, negatives, out=np.zeros(len(matrix)), where=negatives > 0,
    )
    return {
        "macro_f1": float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float((matrix.diagonal()[present] / positives[present]).mean()) if present.any() else 0.0,
        "weighted_f1": float(f1_score(truth, predicted, labels=labels, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_fpr": float(false_positive_rates[present].mean()) if present.any() else 0.0,
    }


def calibration_diagnostics(truth: pd.Series, prob_df: pd.DataFrame | None, labels: list[str]) -> dict:
    """Compute multiclass log-loss and top-label Expected Calibration Error (ECE) on OOF probabilities."""
    if prob_df is None or prob_df.empty:
        return {}
    prob_cols = [f"probability:{lbl}" for lbl in labels]
    if not all(col in prob_df.columns for col in prob_cols):
        return {}
    probs = np.clip(prob_df[prob_cols].to_numpy(dtype=np.float64), 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    y_idx = np.asarray([label_to_idx[val] for val in truth], dtype=np.int64)
    present = np.unique(y_idx)
    try:
        ll = float(log_loss(y_idx, probs, labels=np.arange(len(labels)))) if len(present) >= 2 else 0.0
    except ValueError:
        ll = 0.0
    confidences = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_idx).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confidences >= b0) & (confidences <= b1 if b1 == 1.0 else confidences < b1)
        if mask.any():
            ece += float(mask.mean() * abs(correct[mask].mean() - confidences[mask].mean()))
    return {"log_loss": round(ll, 5), "ece": round(ece, 5)}


def top_confused_pairs(truth: pd.Series, predicted, labels: list[str], top_k: int = 5) -> list[dict]:
    """Return the top off-diagonal (actual -> predicted) confusion pairs for Evaluator diagnosis."""
    cm = confusion_matrix(truth, predicted, labels=labels)
    pairs = []
    row_sums = cm.sum(axis=1)
    for i, actual in enumerate(labels):
        for j, pred in enumerate(labels):
            if i != j and cm[i, j] > 0:
                pairs.append({
                    "actual": actual,
                    "predicted": pred,
                    "count": int(cm[i, j]),
                    "actual_share": round(float(cm[i, j] / max(row_sums[i], 1)), 4),
                })
    pairs.sort(key=lambda item: (-item["count"], item["actual"], item["predicted"]))
    return pairs[:top_k]


def summarize_scores(
    fold_scores: list[dict[str, float]],
    truth: pd.Series,
    predicted,
    train_support: pd.Series,
    prob_df: pd.DataFrame | None = None,
) -> dict:
    """Aggregate per-fold scores, pooled OOF Macro-F1 (CV_agg), per-class P/R/F1, and confusion pairs."""
    summary: dict = {}
    for key in METRIC_KEYS:
        values = [fold[key] for fold in fold_scores]
        summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}

    labels = sorted(train_support.index)
    pooled = classification_scores(truth, predicted)
    summary["pooled_oof"] = {key: round(val, 6) for key, val in pooled.items()}

    cm = confusion_matrix(truth, predicted, labels=labels)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros(len(labels), dtype=float), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros(len(labels), dtype=float), where=(tp + fn) > 0)
    f1s = f1_score(truth, predicted, labels=labels, average=None, zero_division=0)
    support = truth.value_counts()

    summary["per_class"] = {
        label: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": float(s),
            "support": int(support.get(label, 0)),
            "train_support": int(train_support[label]),
        }
        for label, p, r, s in zip(labels, prec, rec, f1s)
    }
    summary["top_confusions"] = top_confused_pairs(truth, predicted, labels)
    cal = calibration_diagnostics(truth, prob_df, labels)
    if cal:
        summary["calibration"] = cal
    summary["folds"] = fold_scores
    return summary


def bbc_cv_estimate(
    truth: pd.Series,
    oof_predictions: dict[str, np.ndarray],
    groups: np.ndarray | None = None,
    n_boot: int = 300,
    seed: int = 0,
) -> dict:
    """Bootstrap Bias-Corrected CV (Tsamardinos et al., 2018) with 95% CI at zero extra model fits."""
    model_names = [name for name in oof_predictions if name not in {"dummy"}]
    if not model_names or len(truth) < 20:
        return {}
    labels = sorted(set(truth))
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    y_idx = np.asarray([label_to_idx[val] for val in truth], dtype=np.int64)
    n_classes = len(labels)
    pred_idx = {
        name: np.asarray([label_to_idx.get(val, -1) for val in oof_predictions[name]], dtype=np.int64)
        for name in model_names
    }

    def fast_macro_f1(y_sub: np.ndarray, p_sub: np.ndarray) -> float:
        valid = (p_sub >= 0) & (p_sub < n_classes)
        pairs = y_sub[valid] * n_classes + p_sub[valid]
        cm = np.bincount(pairs, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
        tp = np.diag(cm).astype(np.float64)
        pos = cm.sum(axis=1).astype(np.float64)
        pred_pos = cm.sum(axis=0).astype(np.float64)
        present = pos > 0
        if not present.any():
            return 0.0
        denom = pos[present] + pred_pos[present]
        f1 = np.divide(2.0 * tp[present], denom, out=np.zeros_like(denom), where=denom > 0)
        return float(f1.mean())

    rng = np.random.RandomState(seed)
    n_rows = len(y_idx)
    oob_scores: list[float] = []

    if groups is not None and len(np.unique(groups)) >= 10:
        uniq_groups, inv = np.unique(groups, return_inverse=True)
        n_grp = len(uniq_groups)
        for _ in range(n_boot):
            sampled_g = rng.randint(0, n_grp, size=n_grp)
            in_bag_g = np.bincount(sampled_g, minlength=n_grp)
            in_weights = in_bag_g[inv]
            in_mask = in_weights > 0
            oob_mask = ~in_mask
            if not oob_mask.any() or not in_mask.any():
                continue
            best_name = max(model_names, key=lambda m: fast_macro_f1(y_idx[in_mask], pred_idx[m][in_mask]))
            oob_scores.append(fast_macro_f1(y_idx[oob_mask], pred_idx[best_name][oob_mask]))
    else:
        for _ in range(n_boot):
            idx = rng.randint(0, n_rows, size=n_rows)
            in_bag = np.zeros(n_rows, dtype=bool)
            in_bag[idx] = True
            oob = ~in_bag
            if not oob.any():
                continue
            best_name = max(model_names, key=lambda m: fast_macro_f1(y_idx[idx], pred_idx[m][idx]))
            oob_scores.append(fast_macro_f1(y_idx[oob], pred_idx[best_name][oob]))

    if not oob_scores:
        return {}
    arr = np.asarray(oob_scores, dtype=np.float64)
    return {
        "macro_f1": round(float(arr.mean()), 5),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 5),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 5),
        "bootstrap_draws": int(len(arr)),
        "candidates_considered": len(model_names),
    }
