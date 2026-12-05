"""(1) ExtraTrees / RandomForest as another team used them, (2) automatic column pruning by importance.

Usage: python experiments/toward_097/trees_and_pruning.py <repo>
Grouped folds and fast prep from feature_screen.py. Importance is computed inside each training fold only.
"""
import time, warnings
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")
import feature_screen as fs

y, splits, X = fs.y, fs.splits, fs.cats(fs.base)
cat_cols = [c for c in X if str(X[c].dtype) == "category"]
high = [c for c in cat_cols if X[c].nunique() > 255]
X_ord = X.copy()
X_ord[cat_cols] = OrdinalEncoder().fit_transform(X[cat_cols].astype(str))  # label codes only, no target info
X_ord = X_ord.fillna(-1)

def scores(pred_by_fold):
    f = [f1_score(y[va], p, average="macro") for (_, va), p in zip(splits, pred_by_fold)]
    acc = np.mean([accuracy_score(y[va], p) for (_, va), p in zip(splits, pred_by_fold)])
    ba = np.mean([balanced_accuracy_score(y[va], p) for (_, va), p in zip(splits, pred_by_fold)])
    return np.mean(f), np.std(f, ddof=1), ba, acc, f

def show(name, preds, sec):
    m, s, ba, acc, f = scores(preds)
    print(f"{name:40s} macroF1 {m:.4f} ± {s:.4f} | balAcc {ba:.4f} | accuracy {acc:.4f} | {sec:6.1f}s | folds {np.round(f, 4).tolist()}", flush=True)

print(f"Training columns used: {X.shape[1]} (37 raw features minus 3 near-constant)", flush=True)
for name, model in [
    ("ExtraTrees 500, max_features 0.45", ExtraTreesClassifier(500, max_features=0.45, class_weight="balanced", n_jobs=-1, random_state=0)),
    ("RandomForest 500, max_features 0.35", RandomForestClassifier(500, max_features=0.35, class_weight="balanced", n_jobs=-1, random_state=0)),
]:
    t0 = time.perf_counter()
    preds = [model.fit(X_ord.iloc[tr], y[tr]).predict(X_ord.iloc[va]) for tr, va in splits]
    show(name, preds, time.perf_counter() - t0)

def hgb_fit_predict(cols, tr, va):
    a, b = X.iloc[tr][cols].copy(), X.iloc[va][cols].copy()
    h = [c for c in high if c in cols]
    if h:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        a[h] = enc.fit_transform(a[h].astype(str)); b[h] = enc.transform(b[h].astype(str))
    m = HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, learning_rate=0.1, early_stopping=False,
                                       random_state=0, categorical_features="from_dtype")
    return m.fit(a, y[tr]).predict(b)

# rank columns inside each training fold with a quick LightGBM (gain importance)
t0 = time.perf_counter()
ranking = []
for tr, _ in splits:
    lg = LGBMClassifier(n_estimators=100, class_weight="balanced", importance_type="gain", n_jobs=-1, verbose=-1, random_state=0)
    lg.fit(X.iloc[tr], y[tr])
    ranking.append(list(pd.Series(lg.feature_importances_, index=X.columns).sort_values(ascending=False).index))
print(f"Importance ranking (5 folds): {time.perf_counter() - t0:.1f}s", flush=True)
top = pd.Series([r.index(c) for r in ranking for c in X.columns], index=[c for _ in ranking for c in X.columns]).groupby(level=0).mean().sort_values()
print("Average rank, top 15:", list(top.index[:15]), flush=True)
print("Bottom 10:", list(top.index[-10:]), flush=True)
for k in [8, 12, 16, 20, 25, X.shape[1]]:
    t0 = time.perf_counter()
    preds = [hgb_fit_predict(r[:k], tr, va) for r, (tr, va) in zip(ranking, splits)]
    show(f"HistGB on top {k} columns", preds, time.perf_counter() - t0)
