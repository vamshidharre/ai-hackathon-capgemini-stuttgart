"""Speed variants on the pipeline's grouped folds: macro-F1 and 5-fold fit + predict wall time.

Usage (from the repo root): python experiments/final_push/speed_variants.py ["variant name" ...]
No names = all variants (about 6 minutes on 4 cores). Measured numbers: docs/experiments_toward_097.md, "Speed variants".
"""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
REPO = str(Path(__file__).resolve().parents[2]); sys.path.insert(0, REPO + "/experiments/toward_097")
which = sys.argv[1:]; sys.argv = ["x", REPO]
t0 = time.perf_counter()
import feature_screen as fs
print(f"load + grouped split: {time.perf_counter()-t0:.1f}s", flush=True)
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score
from joblib import Parallel, delayed
y, splits, t = fs.y, fs.splits, fs.t
K = len(np.unique(y)); X = fs.cats(fs.base)
Xh = X.copy(); Xh["assortment_wave_id"] = Xh["assortment_wave_id"].cat.codes.astype("float64")  # >255 categories -> ordinal for HistGB
g = pd.util.hash_pandas_object(t.drop(columns=["row_id", "contact"]), index=False).to_numpy()
OOF = {}
REF = np.array([0.9795, 0.9516, 0.9464, 0.9748, 0.971])  # current blend, same folds

def rows_and_weights(tr, dedup, cap, cap_only=None):
    """Training rows and weights: balanced class weights on the original fold, times duplicate count, times cap ratio."""
    n = np.bincount(y[tr], minlength=K); cw = len(tr) / (K * n)
    idx, w = tr, np.ones(len(tr))
    if dedup:
        d = pd.DataFrame({"i": tr, "g": g[tr], "y": y[tr]}).groupby(["g", "y"], sort=False).agg(i=("i", "first"), c=("i", "size"))
        idx, w = d.i.to_numpy(), d.c.to_numpy().astype(float)
    if cap:
        rng = np.random.default_rng(0); keep = np.ones(len(idx), bool); w = w.copy()
        for c in range(K):
            if cap_only is not None and c != cap_only: continue
            m = np.flatnonzero(y[idx] == c)
            if len(m) > cap:
                drop = rng.choice(m, len(m) - cap, replace=False); keep[drop] = False
                kept = np.setdiff1d(m, drop); w[kept] *= w[m].sum() / w[kept].sum()
        idx, w = idx[keep], w[keep]
    return idx, w * cw[y[idx]]

def fit_fold(kind, params, tr, va, dedup, cap, cap_only):
    idx, w = rows_and_weights(tr, dedup, cap, cap_only)
    if kind == "lgbm":
        m = LGBMClassifier(num_leaves=31, min_child_samples=5, verbose=-1, random_state=0, **params)
        return va, m.fit(X.iloc[idx], y[idx], sample_weight=w).predict_proba(X.iloc[va]), len(idx)
    m = HistGradientBoostingClassifier(early_stopping=False, random_state=0, categorical_features="from_dtype", **params)
    return va, m.fit(Xh.iloc[idx], y[idx], sample_weight=w).predict_proba(Xh.iloc[va]), len(idx)

def run(name, kind, params, dedup=False, cap=None, cap_only=None, fold_parallel=False):
    if which and name not in which: return
    s = time.perf_counter()
    if fold_parallel:
        res = Parallel(n_jobs=4)(delayed(fit_fold)(kind, params, tr, va, dedup, cap, cap_only) for tr, va in splits)
    else:
        res = [fit_fold(kind, params, tr, va, dedup, cap, cap_only) for tr, va in splits]
    sec = time.perf_counter() - s
    P = np.zeros((len(y), K))
    for va, p, _ in res: P[va] = p
    f = np.array([f1_score(y[va], P[va].argmax(1), average="macro") for _, va in splits])
    ba = np.mean([balanced_accuracy_score(y[va], P[va].argmax(1)) for _, va in splits])
    OOF[name] = P
    print(f"{name:34s} F1 {f.mean():.4f} ±{f.std(ddof=1):.4f} bal {ba:.4f} | {sec:5.1f}s | train rows/fold {int(np.mean([r[2] for r in res])):6d} | folds won vs blend {int((f>REF).sum())}/5 | {np.round(f,4).tolist()}", flush=True)

L100 = dict(n_estimators=100, learning_rate=0.1, n_jobs=4)
run("L400 (pipeline LightGBM)", "lgbm", dict(n_estimators=400, learning_rate=0.05, n_jobs=4))
run("L100", "lgbm", L100)
run("L100 dedup", "lgbm", L100, dedup=True)
run("L100 dedup cap09=8000", "lgbm", L100, dedup=True, cap=8000, cap_only=8)
run("L100 dedup capAll=3000", "lgbm", L100, dedup=True, cap=3000)
run("L100 dedup capAll=1500", "lgbm", L100, dedup=True, cap=1500)
run("L100 dedup capAll=3000 bin63", "lgbm", {**L100, "max_bin": 63}, dedup=True, cap=3000)
run("L100 dedup capAll=3000 bin63 sub", "lgbm", {**L100, "max_bin": 63, "colsample_bytree": 0.7, "subsample": 0.6, "subsample_freq": 1}, dedup=True, cap=3000)
run("L100 dedup capAll=3000 foldpar", "lgbm", {**L100, "n_jobs": 1}, dedup=True, cap=3000, fold_parallel=True)
H = dict(learning_rate=0.1)
run("H300 (pipeline HistGB)", "hgb", {**H, "max_iter": 300})
run("H100", "hgb", {**H, "max_iter": 100})
run("H100 dedup capAll=3000", "hgb", {**H, "max_iter": 100}, dedup=True, cap=3000)
run("H200 dedup capAll=3000", "hgb", {**H, "max_iter": 200}, dedup=True, cap=3000)
run("H300 dedup capAll=3000", "hgb", {**H, "max_iter": 300}, dedup=True, cap=3000)
run("L100 foldpar", "lgbm", {**L100, "n_jobs": 1}, fold_parallel=True)
run("L100 bin63", "lgbm", {**L100, "max_bin": 63})
run("L100 bin63 foldpar", "lgbm", {**L100, "max_bin": 63, "n_jobs": 1}, fold_parallel=True)
run("L100 goss", "lgbm", {**L100, "data_sample_strategy": "goss"})
run("L150 bin63 foldpar", "lgbm", {**L100, "n_estimators": 150, "max_bin": 63, "n_jobs": 1}, fold_parallel=True)
run("L100 colsample0.7", "lgbm", {**L100, "colsample_bytree": 0.7})

for a, b in [("L400 (pipeline LightGBM)", "H300 (pipeline HistGB)"), ("L100", "H100"), ("L100", "H300 (pipeline HistGB)")]:
    if a in OOF and b in OOF:
        p = OOF[a] + OOF[b]
        f = np.array([f1_score(y[va], p[va].argmax(1), average="macro") for _, va in splits])
        print(f"blend {a} + {b}: F1 {f.mean():.4f} ±{f.std(ddof=1):.4f} | folds won vs blend {int((f>REF).sum())}/5 | {np.round(f,4).tolist()}", flush=True)
