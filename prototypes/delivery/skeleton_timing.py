"""Walking-skeleton timing: generic features + LGBM balanced, dup-aware CV vs plain CV, OOF class scaling.
Measures what the MVP pipeline costs in wall-clock on this machine (2 threads)."""
import sys, time, json, hashlib
import numpy as np, pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
import lightgbm as lgb

DATA = sys.argv[1]; NFOLD = int(sys.argv[2]) if len(sys.argv) > 2 else 5
T = {}
t0 = time.perf_counter()
df = pd.read_csv(f"{DATA}/data/train.csv", low_memory=False)
te = pd.read_csv(f"{DATA}/data/test_features.csv", low_memory=False)
T["load"] = time.perf_counter() - t0
y_raw = df.pop("contact").astype(str); ids = df.pop("row_id"); te.pop("row_id")
classes = np.array(sorted(y_raw.unique())); y = np.searchsorted(classes, y_raw)

def featurize(X, cats=None):
    X = X.copy(); out = {}
    datecols = []
    for c in X.columns:
        s = X[c]
        if not is_numeric_dtype(s):
            sample = s.dropna().astype(str).head(200)
            if len(sample) and sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9:
                datecols.append(c)
    days = {}
    for c in datecols:
        d = pd.to_datetime(X[c], errors="coerce")
        v = (d - pd.Timestamp("1970-01-01")).dt.days.astype("float")
        out[c + "__sentinel"] = (d.dt.year >= 2099).astype(float)
        v[d.dt.year >= 2099] = np.nan
        days[c] = v; out[c + "__days"] = v
    for i, a in enumerate(datecols):
        for b in datecols[i+1:]:
            out[f"{a}-{b}"] = days[a] - days[b]
    for c in X.columns:
        if c in datecols: 
            out[c + "__isna"] = X[c].isna().astype(float); continue
        miss = X[c].isna().mean()
        if 0.001 < miss < 0.999: out[c + "__isna"] = X[c].isna().astype(float)
        if is_numeric_dtype(X[c]): out[c] = X[c].astype(float)
        else:
            out[c] = X[c].astype("category") if cats is None else pd.Categorical(X[c], categories=cats[c])
    F = pd.DataFrame(out)
    nunq = F.nunique(dropna=False)
    return F

t0 = time.perf_counter(); F = featurize(df); T["featurize"] = time.perf_counter() - t0
print("features:", F.shape)
groups = pd.util.hash_pandas_object(df, index=False).values
res = {}
def run_cv(splitter, name, use_groups):
    oof = np.zeros((len(F), len(classes))); t0 = time.perf_counter()
    split = splitter.split(F, y, groups if use_groups else None)
    for tr, va in split:
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.08, num_leaves=63, class_weight="balanced",
                               num_threads=2, verbose=-1, random_state=0, min_child_samples=5)
        m.fit(F.iloc[tr], y[tr])
        oof[va] = m.predict_proba(F.iloc[va])
    dt = time.perf_counter() - t0
    p = oof.argmax(1)
    r = dict(macro_f1=f1_score(y, p, average="macro"), bal_acc=balanced_accuracy_score(y, p), seconds=dt)
    res[name] = r; print(name, r, flush=True); return oof
oof_g = run_cv(StratifiedGroupKFold(NFOLD, shuffle=True, random_state=0), "sgkf_dupgroups", True)
oof_s = run_cv(StratifiedKFold(NFOLD, shuffle=True, random_state=0), "skf_plain", False)
# OOF per-class scaling (coordinate ascent)
t0 = time.perf_counter()
w = np.ones(len(classes)); best = f1_score(y, (oof_g*w).argmax(1), average="macro")
grid = np.exp(np.linspace(-2, 2, 17))
for it in range(2):
    for k in range(len(classes)):
        for g in grid:
            w2 = w.copy(); w2[k] = g
            s = f1_score(y, (oof_g*w2).argmax(1), average="macro")
            if s > best + 1e-6: best, w = s, w2
res["class_scaling_on_sgkf"] = dict(macro_f1=best, seconds=time.perf_counter() - t0)
print("scaling", res["class_scaling_on_sgkf"])
# Per-class f1
pc = f1_score(y, (oof_g*w).argmax(1), average=None)
res["per_class_f1"] = dict(zip(classes.tolist(), np.round(pc, 3).tolist()))
t0 = time.perf_counter()
m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.08, num_leaves=63, class_weight="balanced",
                       num_threads=2, verbose=-1, random_state=0, min_child_samples=5).fit(F, y)
T["refit_full"] = time.perf_counter() - t0
cats = {c: F[c].cat.categories for c in F.columns if str(F[c].dtype) == "category"}
t0 = time.perf_counter(); Ft = featurize(te, cats); Ft = Ft[F.columns]
pred = classes[(m.predict_proba(Ft) * w).argmax(1)]; T["predict_test"] = time.perf_counter() - t0
res["test_pred_dist_top5"] = pd.Series(pred).value_counts().head(5).to_dict()
res["timings"] = T
json.dump(res, open(sys.argv[3], "w"), indent=2, default=float)
print(json.dumps(T, indent=1))
