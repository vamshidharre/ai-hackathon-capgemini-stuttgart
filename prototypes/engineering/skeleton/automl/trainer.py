"""CV, model search, ensemble, per-class scaling, sanity guard, refit.

Skeleton status: baselines + default-param candidates + OOF ensemble + class scaling + refit work;
Optuna search (`search_params`) is the TODO filled in by the ML track (same signature).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .budget import Budget
from .contracts import CandidateResult, Metrics, ModelSpec, Strategy, TrainResult
from .evaluator import beats_baselines, compute_metrics
from .runtime.ensemble import EnsembleModel
from .runtime.features import FeatureBuilder, OrdinalCats

Splits = list[tuple[np.ndarray, np.ndarray]]


class NoModelError(RuntimeError):
    """Nothing beats Dummy -> orchestrator exit code 4."""


@dataclass
class TrainData:
    X: pd.DataFrame            # raw feature columns (no target)
    y: np.ndarray              # int-encoded labels 0..K-1
    labels: list[str]          # index -> original label string
    groups: np.ndarray | None  # duplicate-row hash groups
    target: str = "target"
    id_column: str | None = None


def encode_target(y_raw: pd.Series) -> tuple[np.ndarray, list[str]]:
    labels = sorted(y_raw.astype(str).unique())
    idx = {l: i for i, l in enumerate(labels)}
    return y_raw.astype(str).map(idx).to_numpy(), labels


def make_splits(data: TrainData, n_folds: int, seed: int) -> tuple[Splits, str]:
    if data.groups is not None:
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(cv.split(data.X, data.y, data.groups)), f"StratifiedGroupKFold({n_folds}, groups=row_hash)"
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(data.X, data.y)), f"StratifiedKFold({n_folds})"


def build_estimator(spec_name: str, params: dict, n_classes: int, seed: int, n_jobs: int):
    if spec_name == "lgbm":
        import lightgbm as lgb
        base = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight="balanced",
                    random_state=seed, n_jobs=n_jobs, verbose=-1, deterministic=True, force_row_wise=True)
        return lgb.LGBMClassifier(**{**base, **params})
    if spec_name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(**{"class_weight": "balanced", "random_state": seed,
                                                 "categorical_features": "from_dtype", **params})
    if spec_name == "extratrees":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(**{"n_estimators": 300, "class_weight": "balanced_subsample",
                                       "min_samples_leaf": 1, "n_jobs": n_jobs, "random_state": seed, **params})
    if spec_name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**{"max_iter": 500, "class_weight": "balanced", **params})
    if spec_name == "dtree":
        return DecisionTreeClassifier(**{"max_depth": 20, "random_state": seed, **params})
    raise ValueError(f"unknown model {spec_name}")


def needs_dense_numeric(name: str) -> bool:
    """sklearn trees/logreg cannot take pandas 'category' -> ordinal-encode inside a wrapper step."""
    return name in {"extratrees", "logreg", "dtree"}


def make_pipeline(fb_params: dict, model_name: str, params: dict, n_classes: int, seed: int, n_jobs: int) -> Pipeline:
    steps = [("features", FeatureBuilder(**fb_params))]
    if needs_dense_numeric(model_name):
        steps.append(("dense", OrdinalCats()))
    steps.append(("model", build_estimator(model_name, params, n_classes, seed, n_jobs)))
    return Pipeline(steps)


def cv_oof(make: Callable[[], Pipeline], data: TrainData, splits: Splits, n_classes: int,
           budget: Budget | None = None) -> tuple[np.ndarray, list[float], float]:
    """Return OOF probabilities (n, K), per-fold macro-F1, seconds. Raises TimeoutError if budget gone.
    Pass budget=None for the first candidate: it is always allowed to finish (guaranteed model)."""
    oof = np.zeros((len(data.y), n_classes), dtype="float32")
    scores, t0 = [], time.perf_counter()
    for tr, va in splits:
        if budget is not None and budget.remaining_for("train") <= 0:
            raise TimeoutError("train budget exhausted mid-CV")
        p = make().fit(data.X.iloc[tr], data.y[tr])
        proba = p.predict_proba(data.X.iloc[va])
        cls = p.classes_ if hasattr(p, "classes_") else np.arange(n_classes)
        oof[np.ix_(va, np.asarray(cls))] = proba
        scores.append(compute_metrics(data.y[va], np.asarray(cls)[proba.argmax(1)],
                                      with_confusion=False).macro_f1)
    return oof, scores, time.perf_counter() - t0


def search_params(spec: ModelSpec, data: TrainData, splits: Splits, fb_params: dict, seconds: float,
                  seed: int, n_jobs: int) -> tuple[dict, int]:
    """TODO(ML track): Optuna TPE(seed) with n_trials=spec.n_trials and timeout=seconds, MedianPruner on folds.
    Returns (best_params, n_trials_done). Skeleton: returns spec.params, 0."""
    return dict(spec.params), 0


def tune_class_scaling(oof: np.ndarray, y: np.ndarray, rounds: int = 2,
                       grid: tuple[float, ...] = (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0)) -> np.ndarray:
    """Coordinate ascent on per-class multiplicative weights maximising OOF macro-F1."""
    from sklearn.metrics import f1_score
    w = np.ones(oof.shape[1])
    best = f1_score(y, (oof * w).argmax(1), average="macro")
    for _ in range(rounds):
        for k in range(oof.shape[1]):
            for g in grid:
                w2 = w.copy(); w2[k] = g
                s = f1_score(y, (oof * w2).argmax(1), average="macro")
                if s > best + 1e-6:
                    best, w = s, w2
    return w


def run_baselines(data: TrainData, splits: Splits, fb_params: dict, n_classes: int, seed: int
                  ) -> tuple[dict[str, Metrics], np.ndarray, list[float], float]:
    out = {}
    oof = np.zeros((len(data.y), n_classes))
    for tr, va in splits:
        d = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(tr), 1)), data.y[tr])
        oof[va, d.predict(np.zeros((len(va), 1)))] = 1
    out["dummy"] = compute_metrics(data.y, oof.argmax(1), with_confusion=False)
    oof_dt, fs, secs = cv_oof(lambda: make_pipeline(fb_params, "dtree", {}, n_classes, seed, 1), data, splits, n_classes)
    out["dtree"] = compute_metrics(data.y, oof_dt.argmax(1), with_confusion=False)
    return out, oof_dt, fs, secs


def train(data: TrainData, strategy: Strategy, fb_params: dict, budget: Budget, run_dir: Path,
          seed: int, n_jobs: int, log: Callable[..., None] = lambda *a, **k: None) -> TrainResult:
    """Full training stage. Never raises for a single failing candidate; raises only if *nothing* works."""
    t0 = time.perf_counter()
    K = len(data.labels)
    splits, scheme = make_splits(data, strategy.cv_folds, seed)
    baselines, oof_dt, fs_dt, secs_dt = run_baselines(data, splits, fb_params, K, seed)
    log("metric", name="baselines", **{k: round(v.macro_f1, 4) for k, v in baselines.items()})
    shares = budget.split({m.name: m.time_share for m in strategy.models})
    cands: list[CandidateResult] = []
    oofs: dict[str, np.ndarray] = {}
    for i, spec in enumerate(strategy.models):
        try:
            params, n_done = search_params(spec, data, splits, fb_params, shares[spec.name], seed, n_jobs)
            oof, fold_scores, secs = cv_oof(lambda: make_pipeline(fb_params, spec.name, params, K, seed, n_jobs),
                                             data, splits, K, budget if (i > 0 or oofs) else None)
            m = compute_metrics(data.y, oof.argmax(1), with_confusion=False)
            ok = beats_baselines(m, baselines)
            cands.append(CandidateResult(model=spec.name, params=params, cv_metrics=m, fold_scores=fold_scores,
                                         fit_seconds=secs, n_trials_done=n_done,
                                         status="ok" if ok else "rejected_by_guard"))
            if ok:
                oofs[spec.name] = oof
            log("metric", name=f"cv_{spec.name}", macro_f1=round(m.macro_f1, 4), seconds=round(secs, 1), guard=ok)
        except TimeoutError as e:
            cands.append(_failed(spec, "timeout", str(e))); break
        except Exception as e:  # noqa: BLE001 - candidate isolation is the point
            cands.append(_failed(spec, "failed", f"{type(e).__name__}: {e}"))
    safe_mode = not oofs   # no searched model survived -> reference tree only (degraded)
    if beats_baselines(baselines["dtree"], baselines):   # reference DT competes like any candidate
        oofs["dtree"] = oof_dt
        cands.append(CandidateResult(model="dtree", params={}, cv_metrics=baselines["dtree"], fold_scores=fs_dt,
                                     fit_seconds=secs_dt))
    if not oofs:
        raise NoModelError("no candidate beats the Dummy baseline")
    ranked = sorted(oofs, key=lambda n: next(c.cv_metrics.macro_f1 for c in cands if c.model == n), reverse=True)
    members = ranked[: strategy.ensemble_top_k]
    weights = [1.0 / len(members)] * len(members)  # TODO(ML track): fit weights on OOF
    blend = sum(w * oofs[n] for w, n in zip(weights, members))
    cw = tune_class_scaling(blend, data.y) if strategy.class_scaling else None
    final_pred = (blend * (cw if cw is not None else 1)).argmax(1)
    oof_metrics = compute_metrics(np.asarray(data.labels)[data.y], np.asarray(data.labels)[final_pred])
    # refit on all rows
    fitted = []
    for n in members:
        params = next(c.params for c in cands if c.model == n)
        fitted.append(make_pipeline(fb_params, n, params, K, seed, n_jobs).fit(data.X, data.y))
    model = EnsembleModel(fitted, weights, cw, data.labels, id_column=data.id_column, target=data.target,
                          feature_columns=list(data.X.columns))
    model_path = run_dir / "model.joblib"
    joblib.dump(model, model_path, compress=3)
    return TrainResult(candidates=cands, ensemble_members=members, ensemble_weights=weights,
                       class_weights=None if cw is None else [float(x) for x in cw], oof_metrics=oof_metrics,
                       baseline_metrics=baselines, guard_passed=not safe_mode, cv_scheme=scheme,
                       model_path=str(model_path), refit_rows=len(data.y),
                       train_seconds=time.perf_counter() - t0, safe_mode=safe_mode)


def _failed(spec: ModelSpec, status: str, err: str) -> CandidateResult:
    z = Metrics(macro_f1=0, balanced_accuracy=0, weighted_f1=0, accuracy=0, macro_fpr=0)
    return CandidateResult(model=spec.name, params={}, cv_metrics=z, fold_scores=[], fit_seconds=0,
                           status=status, error=err[:300])
