"""Cost of one Optuna-style trial (single holdout, early stopping) vs full CV; DT baseline under same CV; small-dataset end-to-end time."""
import sys, time, json, runpy
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier
import lightgbm as lgb
sys.argv = [sys.argv[0], sys.argv[1], "5", "/dev/null"]  # unused
DATA = sys.argv[1]
src = open(__file__.replace("trial_timing.py", "skeleton_timing.py")).read()
featurize_src = src.split("def featurize")[1].split("t0 = time.perf_counter(); F = featurize")[0]
ns = {"pd": pd, "np": np, "is_numeric_dtype": pd.api.types.is_numeric_dtype}
exec("def featurize" + featurize_src, ns)
featurize = ns["featurize"]
df = pd.read_csv(f"{DATA}/data/train.csv", low_memory=False)
y_raw = df.pop("contact").astype(str); df.pop("row_id")
classes = np.array(sorted(y_raw.unique())); y = np.searchsorted(classes, y_raw)
F = featurize(df); groups = pd.util.hash_pandas_object(df, index=False).values
out = {}
# DT baseline under dup-aware 5-fold (ordinal-coded)
Fo = F.copy()
for c in Fo.columns:
    if str(Fo[c].dtype) == "category": Fo[c] = Fo[c].cat.codes
Fo = Fo.fillna(-1)
oof = np.zeros(len(y), int); t0 = time.perf_counter()
for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Fo, y, groups):
    oof[va] = DecisionTreeClassifier(max_depth=20, random_state=42).fit(Fo.iloc[tr], y[tr]).predict(Fo.iloc[va])
out["dt_feat_sgkf5"] = dict(macro_f1=f1_score(y, oof, average="macro"), bal_acc=balanced_accuracy_score(y, oof), seconds=time.perf_counter()-t0)
print(out, flush=True)
# one holdout trial with early stopping
tr, va = next(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(F, y, groups))
for lr in (0.1,):
    t0 = time.perf_counter()
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=lr, num_leaves=31, class_weight="balanced", num_threads=2,
                           verbose=-1, random_state=0, min_child_samples=5, colsample_bytree=0.7)
    m.fit(F.iloc[tr], y[tr], eval_set=[(F.iloc[va], y[va])], callbacks=[lgb.early_stopping(50, verbose=False)])
    p = m.predict(F.iloc[va])
    out[f"holdout_trial_lr{lr}"] = dict(macro_f1=f1_score(y[va], p, average="macro"), best_iter=m.best_iteration_, seconds=time.perf_counter()-t0)
    print(out, flush=True)
# small dataset end-to-end (breast cancer)
from sklearn.datasets import load_breast_cancer
X, yb = load_breast_cancer(return_X_y=True, as_frame=True)
t0 = time.perf_counter(); Fb = featurize(X)
oof = np.zeros(len(yb))
for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Fb, yb, pd.util.hash_pandas_object(X, index=False).values):
    oof[va] = lgb.LGBMClassifier(n_estimators=300, class_weight="balanced", num_threads=2, verbose=-1).fit(Fb.iloc[tr], yb.iloc[tr]).predict(Fb.iloc[va])
out["breast_cancer_cv5"] = dict(macro_f1=f1_score(yb, oof, average="macro"), seconds=time.perf_counter()-t0)
json.dump(out, open(__file__.replace(".py", "_result.json"), "w"), indent=2, default=float)
print(json.dumps(out, indent=1, default=float))
