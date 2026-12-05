"""TRAIN stage: generic features -> baselines -> two LightGBM presets (OOF) -> guard -> mean ensemble -> refit.

Recipe (IMPLEMENTATION_PLAN.md §5, decisions D3, D8-D14):
  * AutoFeatures is fitted once on all training rows (label-free, so allowed for CV); every model sees the same Xf.
  * Baselines Dummy(prior) and DecisionTree(depth 20, balanced) run on the SAME folds -> honest comparison.
  * Default pair: lgbm_p2 (sqrt-balanced sample weights, 200 trees) + lgbm_p1 (balanced, 540 regularised trees).
    Budget fallback: if p1 does not fit the remaining budget, lgbm_p3 (p2's trees with fully balanced weights,
    ~1/3 of p1's cost) takes its place instead of dropping the second model. Measured 16:30: on the case data p3 is
    as good as p1 (strict 0.9090 vs 0.9108, bal.acc 0.9199 vs 0.9172, dup-aware 0.9570 vs 0.9577) but on small /
    messy data p1 is clearly better (messy_leak hold-out 0.917 vs 0.846), so p1 stays the default.
    No native categoricals (integer codes + frequency), no Optuna, no early stopping by default.
  * Guard D9: reject a candidate that is not clearly better than Dummy or predicts < 50 % of the classes;
    one retry with min_child_weight=1 and half the learning rate (fixes the measured LightGBM collapse).
  * Final model = equal-weight mean of the surviving presets; the DecisionTree is shipped instead only
    if it scores higher (score = 0.5 macro-F1 + 0.5 balanced accuracy).
  * Budget: the first candidate always finishes; later candidates are skipped when the measured speed of the
    first one says they would not fit (incl. refit + packaging reserve).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from automl_runtime import AutoFeatures, AutoMLModel, MeanEnsemble

from .budget import Budget, pick_threads
from .contracts import CandidateResult, Metrics, Strategy, TrainResult
from .evaluator import compute_metrics

Splits = list[tuple[np.ndarray, np.ndarray]]

PRESETS: dict[str, dict] = {
    # tuned once on the case data (Optuna, dup-aware CV), then frozen: generic, CPU-friendly defaults
    "lgbm_p1": dict(n_estimators=540, learning_rate=0.11, num_leaves=22, min_child_samples=6,
                    colsample_bytree=0.42, subsample=0.59, subsample_freq=1, reg_lambda=3.8, max_bin=127,
                    class_weight="balanced"),
    # sqrt-balanced sample weights (set in fit); min_child_weight=1 prevents the rare-class hessian collapse
    "lgbm_p2": dict(n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_weight=1.0),
    # same trees, fully balanced sample weights (set in fit): the cheap diversity partner of p2
    "lgbm_p3": dict(n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_weight=1.0),
}
# sample-weight power per preset: 0.5 = sqrt-balanced, 1.0 = balanced, None = class_weight in params / none
WEIGHT_POWER = {"lgbm_p2": 0.5, "lgbm_p3": 1.0}
# relative cost per fold vs lgbm_p2 (measured: case 290 s vs 73 s per 5 folds, messy 6.5 s vs 2.2 s; p3 70 s vs 64 s)
REL_COST = {"lgbm_p2": 1.0, "lgbm_p1": 3.5, "lgbm_p3": 1.1}
PACKAGE_RESERVE_S = 30.0


class NoModelError(RuntimeError):
    """Nothing beats Dummy -> orchestrator exit code 4."""


@dataclass
class TrainData:
    X: pd.DataFrame            # raw feature columns (no target), read as strings
    y: np.ndarray              # int-encoded labels 0..K-1
    labels: list[str]          # index -> original label string
    groups: np.ndarray | None  # CV groups (split signature or duplicate-row hash) or None
    target: str = "target"
    id_column: str | None = None
    group_scheme: str = "none"


@dataclass
class TrainArtifacts:
    """In-memory outputs the orchestrator needs besides the TrainResult contract."""
    model: AutoMLModel
    oof_proba: np.ndarray
    fold_index: np.ndarray
    splits: Splits
    Xf: np.ndarray
    candidates_oof: dict[str, np.ndarray] = field(default_factory=dict)


def encode_target(y_raw: pd.Series) -> tuple[np.ndarray, list[str]]:
    labels = sorted(y_raw.astype(str).unique())
    idx = {lab: i for i, lab in enumerate(labels)}
    return y_raw.astype(str).map(idx).to_numpy(), labels


def make_splits(data: TrainData, n_folds: int, seed: int) -> tuple[Splits, str]:
    if data.groups is not None:
        for rs in (seed, seed + 1, seed + 2, seed + 3):
            cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=rs)
            splits = list(cv.split(data.X, data.y, data.groups))
            if _all_classes_in_train(splits, data.y, n_folds):
                return splits, f"StratifiedGroupKFold({n_folds}, groups={data.group_scheme})"
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(data.X, data.y)), f"StratifiedKFold({n_folds})"


def _all_classes_in_train(splits: Splits, y: np.ndarray, k: int) -> bool:
    counts = np.bincount(y)
    need = np.where(counts >= k)[0]
    return all(np.isin(need, np.unique(y[tr])).all() for tr, _ in splits)


def score(m: Metrics) -> float:
    return 0.5 * m.macro_f1 + 0.5 * m.balanced_accuracy


def sqrt_balanced_weights(y: np.ndarray, power: float = 0.5) -> np.ndarray:
    counts = np.bincount(y).astype("float64")
    w = (len(y) / (len(counts) * np.maximum(counts, 1))) ** power
    return w[y]


def build_estimator(name: str, seed: int, threads: int, retry: bool = False):
    import lightgbm as lgb
    params = dict(PRESETS[name])
    if retry:
        params["min_child_weight"] = 1.0
        params["learning_rate"] = params["learning_rate"] / 2
    return lgb.LGBMClassifier(**params, random_state=seed, n_jobs=threads, verbose=-1,
                              deterministic=True, force_row_wise=True)


def fit_estimator(name: str, Xf: np.ndarray, y: np.ndarray, seed: int, threads: int, retry: bool = False):
    est = build_estimator(name, seed, threads, retry)
    if WEIGHT_POWER.get(name) is not None:
        est.fit(Xf, y, sample_weight=sqrt_balanced_weights(y, WEIGHT_POWER[name]))
    else:
        est.fit(Xf, y)
    return est


def _aligned_proba(est, X: np.ndarray, K: int) -> np.ndarray:
    p = est.predict_proba(X)
    cls = np.asarray(est.classes_).astype(int)
    out = np.zeros((len(X), K), dtype="float64")
    out[:, cls] = p
    return out


def cv_oof(fit: Callable[[np.ndarray, np.ndarray], object], Xf: np.ndarray, y: np.ndarray, splits: Splits, K: int,
           deadline: Callable[[], bool] | None = None) -> tuple[np.ndarray, list[float], list[float]]:
    """OOF probabilities (n, K), per-fold macro-F1, per-fold seconds. TimeoutError if deadline() before a fold."""
    oof = np.zeros((len(y), K), dtype="float64")
    f1s, secs = [], []
    for tr, va in splits:
        if deadline is not None and deadline():
            raise TimeoutError("train budget exhausted mid-CV")
        t = time.perf_counter()
        est = fit(Xf[tr], y[tr])
        oof[va] = _aligned_proba(est, Xf[va], K)
        secs.append(time.perf_counter() - t)
        f1s.append(compute_metrics(y[va], oof[va].argmax(1), with_confusion=False).macro_f1)
    return oof, f1s, secs


def guard(m: Metrics, oof: np.ndarray, y: np.ndarray, dummy_f1: float) -> tuple[bool, str]:
    """D9: catches the collapsed-booster case (measured macro-F1 0.061 vs dummy 0.050)."""
    if not np.isfinite(oof).all():
        return False, "non-finite probabilities"
    if m.macro_f1 < dummy_f1 + 0.02:
        return False, f"macro-F1 {m.macro_f1:.4f} < dummy {dummy_f1:.4f} + 0.02"
    K = oof.shape[1]
    predicted = len(np.unique(oof.argmax(1)))
    if K > 2 and predicted < 0.5 * K:
        return False, f"predicts only {predicted}/{K} classes"
    return True, "ok"


def candidate_order(strategy: Strategy) -> list[str]:
    return {"both": ["lgbm_p2", "lgbm_p1"], "balanced": ["lgbm_p1"], "sqrt": ["lgbm_p2"]}[strategy.imbalance]


BUDGET_FALLBACK = {"lgbm_p1": "lgbm_p3"}   # cheaper stand-in when the preferred candidate does not fit the budget


def train(data: TrainData, strategy: Strategy, budget: Budget, run_dir: Path, seed: int, n_jobs: int,
          log: Callable[..., None] = lambda *a, **k: None) -> tuple[TrainResult, TrainArtifacts]:
    """Never raises for a single failing candidate; raises NoModelError only if nothing beats Dummy."""
    t0 = time.perf_counter()
    K = len(data.labels)
    labels = np.asarray(data.labels, dtype=object)
    threads = pick_threads(n_jobs)
    drops = list(dict.fromkeys([*strategy.drop_columns, *([data.id_column] if data.id_column else [])]))
    feats = AutoFeatures(drop_columns=tuple(c for c in drops if c in data.X.columns),
                         categorical_columns=tuple(strategy.categorical_columns))
    Xf = feats.fit_transform(data.X)
    log("metric", name="features", n_inputs=int(Xf.shape[1]), dropped=len(feats.dropped_), threads=threads)

    splits, scheme = make_splits(data, strategy.cv_folds, seed)
    fold_index = np.full(len(data.y), -1, dtype=int)
    for i, (_, va) in enumerate(splits):
        fold_index[va] = i

    # ---- baselines on the same folds
    dummy_oof = np.zeros((len(data.y), K))
    for tr, va in splits:
        d = DummyClassifier(strategy="prior").fit(np.zeros((len(tr), 1)), data.y[tr])
        dummy_oof[va] = _aligned_proba(d, np.zeros((len(va), 1)), K)
    dt_fit = lambda X, y: DecisionTreeClassifier(max_depth=20, class_weight="balanced",  # noqa: E731
                                                 random_state=seed).fit(X, y)
    dt_oof, dt_f1s, dt_secs = cv_oof(dt_fit, Xf, data.y, splits, K)
    baselines = {"dummy": compute_metrics(labels[data.y], labels[dummy_oof.argmax(1)], data.labels, False),
                 "dtree": compute_metrics(labels[data.y], labels[dt_oof.argmax(1)], data.labels, False)}
    log("metric", name="baselines", dummy=round(baselines["dummy"].macro_f1, 4),
        dtree=round(baselines["dtree"].macro_f1, 4), dtree_s=round(sum(dt_secs), 1))

    # ---- candidates
    cands: list[CandidateResult] = []
    oofs: dict[str, np.ndarray] = {}
    used_retry: dict[str, bool] = {}
    p2_fold_s: float | None = None
    deadline = lambda: budget.remaining_for("train") - PACKAGE_RESERVE_S <= 0  # noqa: E731
    for i, name in enumerate(candidate_order(strategy)):
        if i > 0 and p2_fold_s is not None:
            def need(n: str) -> float:      # CV of this candidate + refit of all members + packaging reserve
                return (REL_COST[n] * p2_fold_s * len(splits)
                        + 1.25 * p2_fold_s * sum(REL_COST[m] for m in [*oofs, n]) + PACKAGE_RESERVE_S)
            if need(name) > budget.remaining_for("train"):
                alt = BUDGET_FALLBACK.get(name)
                cands.append(_failed(name, "skipped_budget", f"needs ~{need(name):.0f}s, "
                                     f"{budget.remaining_for('train'):.0f}s left"
                                     + (f"; using {alt} instead" if alt else "")))
                log("budget", name=name, decision="skip", est_s=round(need(name)), left_s=round(budget.remaining()),
                    fallback=alt)
                if not alt or need(alt) > budget.remaining_for("train"):
                    continue
                name = alt
        for retry in (False, True):
            try:
                fit = lambda X, y, n=name, r=retry: fit_estimator(n, X, y, seed, threads, r)  # noqa: E731
                oof, f1s, secs = cv_oof(fit, Xf, data.y, splits, K, None if i == 0 else deadline)
                m = compute_metrics(labels[data.y], labels[oof.argmax(1)], data.labels, False)
                ok, why = guard(m, oof, data.y, baselines["dummy"].macro_f1)
                if p2_fold_s is None:
                    p2_fold_s = float(np.mean(secs)) / REL_COST[name]
                cands.append(CandidateResult(model=name + ("_retry" if retry else ""), params=_jsonable(PRESETS[name]),
                                             cv_metrics=m, fold_scores=f1s, fit_seconds=float(sum(secs)),
                                             status="ok" if ok else "rejected_by_guard",
                                             error=None if ok else why))
                log("metric", name=f"cv_{name}", macro_f1=round(m.macro_f1, 4),
                    bal_acc=round(m.balanced_accuracy, 4), seconds=round(sum(secs), 1), guard=why, retry=retry)
                if ok:
                    oofs[name] = oof
                    used_retry[name] = retry
                    break
            except TimeoutError as e:
                cands.append(_failed(name, "timeout", str(e)))
                break
            except Exception as e:  # noqa: BLE001 - candidate isolation is the point
                cands.append(_failed(name, "failed", f"{type(e).__name__}: {e}"))
                break

    # ---- selection
    dt_cand = CandidateResult(model="dtree", params={"max_depth": 20, "class_weight": "balanced"},
                              cv_metrics=baselines["dtree"], fold_scores=dt_f1s, fit_seconds=float(sum(dt_secs)))
    cands.append(dt_cand)
    dt_ok, _ = guard(baselines["dtree"], dt_oof, data.y, baselines["dummy"].macro_f1)
    if not oofs and not dt_ok:
        raise NoModelError("no candidate beats the Dummy baseline")
    members = list(oofs)
    if members:
        blend = sum(oofs[n] for n in members) / len(members)
        blend_m = compute_metrics(labels[data.y], labels[blend.argmax(1)], data.labels)
    if not members or (dt_ok and score(baselines["dtree"]) > score(blend_m)):
        members, blend = ["dtree"], dt_oof
        blend_m = compute_metrics(labels[data.y], labels[dt_oof.argmax(1)], data.labels)
    safe_mode = not oofs                 # no boosted candidate survived (a fairly winning tree is not degraded)
    fold_f1 = [compute_metrics(data.y[va], blend[va].argmax(1), with_confusion=False).macro_f1 for _, va in splits]
    log("metric", name="ensemble", members=members, macro_f1=round(blend_m.macro_f1, 4),
        bal_acc=round(blend_m.balanced_accuracy, 4))

    # ---- refit on all rows
    t_refit = time.perf_counter()
    fitted = [dt_fit(Xf, data.y) if n == "dtree" else fit_estimator(n, Xf, data.y, seed, threads, used_retry[n])
              for n in members]
    log("metric", name="refit", seconds=round(time.perf_counter() - t_refit, 1))
    summary = "DecisionTree(depth 20)" if safe_mode else (
        f"mean({', '.join(members)})" if len(members) > 1 else members[0]) + " on AutoFeatures"
    pipe = Pipeline([("features", feats), ("model", MeanEnsemble(fitted, K, members))])
    model = AutoMLModel(pipe, labels, list(feats.kinds_), target=data.target, id_column=data.id_column,
                        ignored_columns=list(feats.dropped_), metadata={"model_summary": summary, "cv_scheme": scheme})
    model_path = run_dir / "model.joblib"
    joblib.dump(model, model_path, compress=3)
    np.save(run_dir / "oof_proba.npy", blend.astype("float32"))
    np.save(run_dir / "folds.npy", fold_index)

    result = TrainResult(candidates=cands, ensemble_members=members, ensemble_weights=[1 / len(members)] * len(members),
                         class_weights=None, oof_metrics=blend_m, baseline_metrics=baselines,
                         guard_passed=not safe_mode, cv_scheme=scheme, model_path=str(model_path),
                         refit_rows=len(data.y), train_seconds=time.perf_counter() - t0, safe_mode=safe_mode,
                         n_splits=len(splits), fold_macro_f1=fold_f1, model_summary=summary,
                         n_model_inputs=int(Xf.shape[1]))
    return result, TrainArtifacts(model=model, oof_proba=blend, fold_index=fold_index, splits=splits, Xf=Xf,
                                  candidates_oof=oofs)


def _jsonable(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool))}


def _failed(name: str, status: str, err: str) -> CandidateResult:
    z = Metrics(macro_f1=0, balanced_accuracy=0, weighted_f1=0, accuracy=0, macro_fpr=0)
    return CandidateResult(model=name, params={}, cv_metrics=z, fold_scores=[], fit_seconds=0,
                           status=status, error=err[:300])
