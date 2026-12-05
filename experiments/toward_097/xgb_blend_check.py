"""LightGBM + XGBoost (hist) blend and honest early stopping, on our grouped folds.

Usage: python experiments/toward_097/xgb_blend_check.py <repo> [<extra site dir holding xgboost>]
Same fast data prep as feature_screen.py (dates as days, text as pandas categories, 3 near-constant columns dropped),
so compare models with each other here, not with pipeline run scores.
"""
import sys, time, warnings
if len(sys.argv) > 2:
    sys.path.append(sys.argv[2])  # appended, so the project's own numpy/scipy still load first
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
import feature_screen as fs

y, splits = fs.y, fs.splits
X = fs.cats(fs.base)
K = len(np.unique(y))
groups = pd.util.hash_pandas_object(fs.t.drop(columns=["row_id", "contact"]), index=False).to_numpy()
LGBM = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=5, class_weight="balanced",
            n_jobs=-1, verbose=-1, random_state=0)  # orchestrator/config.py LIGHTGBM_PARAMS
cat_cols = [c for c in X if str(X[c].dtype) == "category"]
high = [c for c in cat_cols if X[c].nunique() > 255]

def hgb_frames(tr, va):
    a, b = X.iloc[tr].copy(), X.iloc[va].copy()
    if high:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        a[high] = enc.fit_transform(a[high].astype(str)); b[high] = enc.transform(b[high].astype(str))
    return a, b

def fit_lgbm(tr, va):
    return LGBMClassifier(**LGBM).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])

def fit_hgb(tr, va):
    a, b = hgb_frames(tr, va)
    m = HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, learning_rate=0.1, early_stopping=False,
                                       random_state=0, categorical_features="from_dtype")
    return m.fit(a, y[tr]).predict_proba(b)

def fit_xgb(tr, va):
    m = XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=6, tree_method="hist", enable_categorical=True,
                      max_cat_to_onehot=1, n_jobs=-1, random_state=0)
    return m.fit(X.iloc[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr])).predict_proba(X.iloc[va])

stopped_at = []
def fit_lgbm_es(tr, va):  # 1000 trees, stop after 50 rounds without gain on a grouped holdout from the TRAINING fold
    inner_tr, inner_va = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(tr, y[tr], groups[tr]))
    a, b = tr[inner_tr], tr[inner_va]
    m = LGBMClassifier(**{**LGBM, "n_estimators": 1000})
    m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], callbacks=[early_stopping(50, verbose=False)])
    stopped_at.append(m.best_iteration_)
    return m.predict_proba(X.iloc[va])

P, secs = {}, {}
for name, fn in [("LightGBM 400", fit_lgbm), ("HistGB 300", fit_hgb), ("XGBoost hist 400", fit_xgb),
                 ("LightGBM 1000 + early stop 50", fit_lgbm_es)]:
    P[name] = np.zeros((len(y), K)); t0 = time.perf_counter()
    for tr, va in splits:
        P[name][va] = fn(tr, va)
    secs[name] = time.perf_counter() - t0

def report(name, prob, sec):
    f = [f1_score(y[va], prob[va].argmax(1), average="macro") for _, va in splits]
    ba = np.mean([balanced_accuracy_score(y[va], prob[va].argmax(1)) for _, va in splits])
    print(f"{name:34s} F1 {np.mean(f):.4f} ± {np.std(f, ddof=1):.4f}  balAcc {ba:.4f}  5-fold fit {sec:6.1f}s  folds {np.round(f, 4).tolist()}", flush=True)
    return np.array(f)

ref = None
for name in P:
    f = report(name, P[name], secs[name])
    ref = f if name == "LightGBM 400" else ref
print(f"   early stopping chose {stopped_at} trees", flush=True)
for combo in [("LightGBM 400", "HistGB 300"), ("LightGBM 400", "XGBoost hist 400"), ("HistGB 300", "XGBoost hist 400"),
              ("LightGBM 400", "HistGB 300", "XGBoost hist 400")]:
    f = report(" + ".join(c.split()[0] for c in combo), sum(P[c] for c in combo) / len(combo), sum(secs[c] for c in combo))
