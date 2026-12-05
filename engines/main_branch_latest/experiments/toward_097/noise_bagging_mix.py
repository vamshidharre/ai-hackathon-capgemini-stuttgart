"""Seed noise, 5-seed bagging, mixing with a pipeline run's OOF, and the revision-number test.

Usage: python experiments/toward_097/noise_bagging_mix.py <repo> [<run id with oof_predictions.csv>]
"""
import sys, warnings
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
import feature_screen as fs  # builds data, grouped folds, base and extra features from sys.argv[1]

y, splits = fs.y, fs.splits
SUB = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8)

def lgbm(seed, **kw):
    return LGBMClassifier(class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1, **SUB, **kw)

def folds(X, seed):
    return np.array([f1_score(y[va], lgbm(seed).fit(X.iloc[tr], y[tr]).predict(X.iloc[va]), average="macro") for tr, va in splits])

Xb = fs.cats(fs.base)
Xa = fs.cats(pd.concat([fs.base, *fs.extra.values()], axis=1))
for name, X in [("base", Xb), ("all-feat", Xa)]:
    for seed in (1, 2, 3):
        s = folds(X, seed)
        print(f"{name:9s} seed {seed}: {s.mean():.4f} {np.round(s, 4).tolist()}", flush=True)

P = np.zeros((len(y), len(np.unique(y))))
fold_of = np.zeros(len(y), int)
for k, (tr, va) in enumerate(splits):
    P[va] = sum(lgbm(s).fit(Xa.iloc[tr], y[tr]).predict_proba(Xa.iloc[va]) for s in range(5)) / 5
    fold_of[va] = k
bag = [f1_score(y[fold_of == k], P[fold_of == k].argmax(1), average="macro") for k in range(5)]
print(f"all-feat 5-seed bag: {np.mean(bag):.4f} {np.round(bag, 4).tolist()}", flush=True)

if len(sys.argv) > 2:  # mix with a pipeline run's out-of-fold probabilities (same grouped folds)
    classes = sorted(fs.t.contact.astype(str).unique())
    o = pd.read_csv(fs.REPO / "runs" / sys.argv[2] / "oof_predictions.csv").set_index("source_index").sort_index()
    Q = o[[f"probability:{c}" for c in classes]].to_numpy()
    for w in (0, 0.5, 1):
        M = w * Q + (1 - w) * P
        s = [f1_score(y[fold_of == k], M[fold_of == k].argmax(1), average="macro") for k in range(5)]
        print(f"mix weight on pipeline OOF {w}: {np.mean(s):.4f} {np.round(s, 4).tolist()}", flush=True)

X = fs.base.copy()
for c in ["packaging_revision_no", "assortment_edition_no"]:
    X[c] = X[c].astype(str)
s = fs.run(X)
print(f"revision numbers as categorical: {s.mean():.4f} vs numeric {fs.run(fs.base).mean():.4f}", flush=True)
