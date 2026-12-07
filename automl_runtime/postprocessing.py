"""Post-hoc temperature calibration and regularized LOFO class-multiplier decision rules."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.utils.validation import check_is_fitted

from .preprocessing import category_codes

EPS = 1e-12


def string_object_matrix(df: pd.DataFrame) -> np.ndarray:
    """Convert categorical/string DataFrame to object ndarray for OneHotEncoder without lambdas."""
    return df.astype("string").fillna("__MISSING__").to_numpy(dtype=object)


def _compute_sqrt_weights(y) -> dict:
    s = pd.Series(y)
    counts = s.value_counts()
    max_c = float(counts.max())
    return {cls: float(min(50.0, (max_c / max(float(cnt), 1.0)) ** 0.5)) for cls, cnt in counts.items()}


class DampedWeightEstimator(ClassifierMixin, BaseEstimator):
    """Serializable wrapper fitting an estimator with square-root balanced class weights."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        weights = _compute_sqrt_weights(y)
        est = clone(self.estimator)
        if hasattr(est, "set_params") and "class_weight" in est.get_params(deep=False):
            est.set_params(class_weight=weights)
            self.estimator_ = est.fit(X, y)
        else:
            sample_w = np.asarray([weights[val] for val in y], dtype=np.float64)
            self.estimator_ = est.fit(X, y, sample_weight=sample_w)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


class SafeHGBClassifier(ClassifierMixin, BaseEstimator):
    """Serializable HistGradientBoosting wrapper capping native categorical features at <= 254 levels."""

    def __init__(self, params: dict | None = None):
        self.params = params

    def fit(self, X: pd.DataFrame, y):
        params = dict(self.params or {})
        cat_cols = [col for col in X.columns if isinstance(X[col].dtype, pd.CategoricalDtype)]
        num_cols = [col for col in X.columns if col not in cat_cols]
        native_mask = [len(X[col].cat.categories) <= 254 for col in cat_cols]
        self.cat_cols_ = cat_cols
        self.num_cols_ = num_cols
        X_mat = self._encode(X)
        cat_flags = (*native_mask, *([False] * len(num_cols))) if (cat_cols or num_cols) else False
        self.classifier_ = HistGradientBoostingClassifier(
            **params, categorical_features=cat_flags,
        ).fit(X_mat, y)
        self.classes_ = self.classifier_.classes_
        return self

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        parts = []
        if self.cat_cols_:
            parts.append(category_codes(X[self.cat_cols_]))
        if self.num_cols_:
            parts.append(X[self.num_cols_])
        return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=X.index)

    def predict_proba(self, X: pd.DataFrame):
        return self.classifier_.predict_proba(self._encode(X))

    def predict(self, X: pd.DataFrame):
        return self.classifier_.predict(self._encode(X))


def calibrate_probabilities(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply multiclass temperature scaling in log-probability space."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    if abs(temperature - 1.0) < 1e-6:
        return clipped / clipped.sum(axis=1, keepdims=True)
    logits = np.log(clipped) / max(float(temperature), 0.05)
    return softmax(logits, axis=1)


def fit_temperature(oof_probs: np.ndarray, y_idx: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing multiclass negative log-likelihood on OOF."""
    clipped = np.clip(np.asarray(oof_probs, dtype=np.float64), EPS, 1.0)
    log_p = np.log(clipped)
    rows = np.arange(len(y_idx))

    def nll(temp: float) -> float:
        scaled = log_p / temp
        lse = logsumexp(scaled, axis=1)
        return float(np.mean(lse - scaled[rows, y_idx]))

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success and math.isfinite(res.x) else 1.0


def _optimize_log_multipliers(
    cal_probs: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    min_support: int = 20,
    l2_reg: float = 0.02,
) -> np.ndarray:
    """Fit support-shrunk log-multipliers: 1-DoF prior offset + coordinate ascent on viable classes."""
    counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
    priors = np.maximum(counts / max(counts.sum(), 1.0), EPS)
    log_p = np.log(np.clip(cal_probs, EPS, 1.0))
    present_labels = np.flatnonzero(counts > 0)

    def score_offsets(offsets: np.ndarray) -> float:
        preds = (log_p + offsets[None, :]).argmax(axis=1)
        macro = float(f1_score(y_idx, preds, labels=present_labels, average="macro", zero_division=0))
        penalty = l2_reg * float(np.mean((offsets - base_offsets) ** 2))
        return macro - penalty

    # Step 1: 1-parameter Menon logit-adjustment grid (impossible to overfit even on 3-row classes)
    best_tau = 0.0
    best_macro = float(f1_score(y_idx, log_p.argmax(axis=1), labels=present_labels, average="macro", zero_division=0))
    for tau in (-0.5, -0.35, -0.2, -0.1, 0.1, 0.2, 0.35, 0.5):
        cand_offsets = -tau * np.log(priors)
        cand_offsets -= np.mean(cand_offsets)
        preds = (log_p + cand_offsets[None, :]).argmax(axis=1)
        macro = float(f1_score(y_idx, preds, labels=present_labels, average="macro", zero_division=0))
        if macro > best_macro + 1e-6:
            best_macro = macro
            best_tau = tau

    base_offsets = -best_tau * np.log(priors)
    base_offsets -= np.mean(base_offsets)
    offsets = base_offsets.copy()
    best_obj = score_offsets(offsets)

    # Step 2: Coordinate ascent ONLY on classes with sufficient support (>= min_support)
    eligible = np.flatnonzero(counts >= min_support)
    grid = np.linspace(-0.9, 0.9, 19)
    for _ in range(2):
        improved = False
        for c in eligible:
            cur = offsets[c]
            for delta in grid:
                offsets[c] = base_offsets[c] + delta
                val = score_offsets(offsets)
                if val > best_obj + 1e-5:
                    best_obj = val
                    cur = offsets[c]
                    improved = True
            offsets[c] = cur
        if not improved:
            break

    offsets -= np.mean(offsets)
    return offsets


def fit_decision_rule_lofo(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    classes: np.ndarray,
    *,
    min_support: int = 20,
    min_gain: float = 0.002,
) -> dict:
    """Evaluate temperature + class-multiplier tuning strictly via Leave-One-Fold-Out (LOFO)."""
    class_to_idx = {label: i for i, label in enumerate(classes)}
    y_idx = np.asarray([class_to_idx[val] for val in y_true], dtype=np.int64)
    n_classes = len(classes)
    unique_folds = np.unique(folds)
    present_labels = np.flatnonzero(np.bincount(y_idx, minlength=n_classes) > 0)

    raw_preds = oof_probs.argmax(axis=1)
    raw_pooled = float(f1_score(y_idx, raw_preds, labels=present_labels, average="macro", zero_division=0))

    if len(unique_folds) < 2:
        # Demo 1-fold mode: fit temperature + 1-DoF prior offset directly when needed
        temp = fit_temperature(oof_probs, y_idx)
        cal = calibrate_probabilities(oof_probs, temp)
        offsets = _optimize_log_multipliers(cal, y_idx, n_classes, min_support=min_support)
        tuned_preds = (np.log(np.clip(cal, EPS, 1.0)) + offsets[None, :]).argmax(axis=1)
        tuned_pooled = float(f1_score(y_idx, tuned_preds, labels=present_labels, average="macro", zero_division=0))
        adopt = tuned_pooled >= raw_pooled + min_gain
        return {
            "adopted": bool(adopt),
            "temperature": temp if adopt else 1.0,
            "multipliers": np.exp(offsets).tolist() if adopt else [1.0] * n_classes,
            "raw_pooled_macro_f1": raw_pooled,
            "lofo_pooled_macro_f1": tuned_pooled if adopt else raw_pooled,
            "lofo_fold_wins": int(adopt),
            "folds_checked": 1,
        }

    lofo_preds = np.empty_like(y_idx)
    fold_wins = 0
    for f in unique_folds:
        tr_mask = folds != f
        va_mask = ~tr_mask
        temp_f = fit_temperature(oof_probs[tr_mask], y_idx[tr_mask])
        cal_tr = calibrate_probabilities(oof_probs[tr_mask], temp_f)
        offsets_f = _optimize_log_multipliers(cal_tr, y_idx[tr_mask], n_classes, min_support=min_support)
        cal_va = calibrate_probabilities(oof_probs[va_mask], temp_f)
        pred_va = (np.log(np.clip(cal_va, EPS, 1.0)) + offsets_f[None, :]).argmax(axis=1)
        lofo_preds[va_mask] = pred_va

        va_present = np.unique(y_idx[va_mask])
        f_raw = float(f1_score(y_idx[va_mask], raw_preds[va_mask], labels=va_present, average="macro", zero_division=0))
        f_tun = float(f1_score(y_idx[va_mask], pred_va, labels=va_present, average="macro", zero_division=0))
        if f_tun > f_raw + 1e-6:
            fold_wins += 1

    lofo_pooled = float(f1_score(y_idx, lofo_preds, labels=present_labels, average="macro", zero_division=0))
    counts = np.bincount(y_idx, minlength=n_classes)
    per_cls_raw = f1_score(y_idx, raw_preds, labels=np.arange(n_classes), average=None, zero_division=0)
    per_cls_lofo = f1_score(y_idx, lofo_preds, labels=np.arange(n_classes), average=None, zero_division=0)
    viable = counts >= min_support
    no_new_zero = bool(np.all((per_cls_lofo[viable] > 0) | (per_cls_raw[viable] == 0)))
    majority_folds = fold_wins >= math.ceil(0.6 * len(unique_folds))
    adopt = (lofo_pooled >= raw_pooled + min_gain) and majority_folds and no_new_zero

    if adopt:
        full_temp = fit_temperature(oof_probs, y_idx)
        full_cal = calibrate_probabilities(oof_probs, full_temp)
        full_offsets = _optimize_log_multipliers(full_cal, y_idx, n_classes, min_support=min_support)
        multipliers = np.exp(full_offsets).tolist()
    else:
        full_temp = 1.0
        multipliers = [1.0] * n_classes

    return {
        "adopted": bool(adopt),
        "temperature": float(full_temp),
        "multipliers": multipliers,
        "raw_pooled_macro_f1": raw_pooled,
        "lofo_pooled_macro_f1": lofo_pooled,
        "lofo_fold_wins": int(fold_wins),
        "folds_checked": int(len(unique_folds)),
        "lofo_predictions": classes[lofo_preds] if adopt else classes[raw_preds],
    }


class PostHocDecisionClassifier(ClassifierMixin, BaseEstimator):
    """Serializable wrapper applying temperature calibration and learned class multipliers."""

    def __init__(self, estimator, temperature: float = 1.0, multipliers: list[float] | None = None):
        self.estimator = estimator
        self.temperature = temperature
        self.multipliers = multipliers

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        self._apply_rule_arrays()
        return self

    @classmethod
    def from_prefitted(cls, fitted_estimator, temperature: float = 1.0, multipliers: list[float] | None = None):
        inst = cls(estimator=fitted_estimator, temperature=temperature, multipliers=multipliers)
        inst.estimator_ = fitted_estimator
        inst.classes_ = fitted_estimator.classes_
        inst._apply_rule_arrays()
        return inst

    def _apply_rule_arrays(self) -> None:
        n_cls = len(self.classes_)
        if self.multipliers is None:
            self.multipliers_ = np.ones(n_cls, dtype=np.float64)
        else:
            arr = np.asarray(self.multipliers, dtype=np.float64)
            self.multipliers_ = arr if len(arr) == n_cls else np.ones(n_cls, dtype=np.float64)

    @property
    def named_steps(self):
        check_is_fitted(self, "estimator_")
        return getattr(self.estimator_, "named_steps", {})

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        raw = self.estimator_.predict_proba(X)
        return calibrate_probabilities(raw, self.temperature)

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        scores = probs * self.multipliers_[None, :]
        return self.classes_[scores.argmax(axis=1)]
