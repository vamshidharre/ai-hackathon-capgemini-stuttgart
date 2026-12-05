"""Runtime benchmark: read + profile + features + 5-fold LightGBM. Usage: python -I runtime_bench.py TRAIN TEST OUT.json [threads...]"""
import sys, time, json, resource, hashlib, csv, io
t0 = time.perf_counter()
import numpy as np, pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
import lightgbm as lgb
T = {"imports_s": time.perf_counter() - t0}
train_p, test_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
threads_list = [int(x) for x in sys.argv[4:]] or [2, 4]
def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

# sniff
t = time.perf_counter()
with open(train_p, "r", encoding="utf-8-sig", newline="") as f: head = f.read(65536)
dialect = csv.Sniffer().sniff(head, delimiters=",;\t|"); T["sniff_s"] = time.perf_counter() - t; T["sep"] = dialect.delimiter

t = time.perf_counter(); df = pd.read_csv(train_p, sep=dialect.delimiter, low_memory=False); T["read_train_s"] = time.perf_counter() - t
t = time.perf_counter(); te = pd.read_csv(test_p, low_memory=False); T["read_test_s"] = time.perf_counter() - t
T["df_mem_mb"] = df.memory_usage(deep=True).sum() / 2**20
T["rss_after_read_mb"] = rss_mb()

# profile (realistic prototype)
t = time.perf_counter()
target = "contact"; prof = {}
n = len(df)
date_cols = []
for c in df.columns:
    s = df[c]; nn = s.notna().sum(); nu = s.nunique(dropna=True)
    info = {"missing": float(1 - nn / n), "n_unique": int(nu), "numeric": bool(is_numeric_dtype(s))}
    if not info["numeric"] and nn:
        smp = s.dropna().astype(str).head(500)
        dt = pd.to_datetime(smp, errors="coerce", format="ISO8601")
        info["date_parse_rate"] = float(dt.notna().mean())
        if info["date_parse_rate"] > 0.95 and c != target: date_cols.append(c)
        info["top_freq"] = float(s.value_counts(normalize=True).iloc[0])
    prof[c] = info
feat_cols = [c for c in df.columns if c != target]
row_hash = pd.util.hash_pandas_object(df[feat_cols].drop(columns=["row_id"]), index=False)
T["n_dup_rows"] = int(row_hash.duplicated().sum())
vc = df[target].value_counts()
T["profile_s"] = time.perf_counter() - t
T["profile_json_bytes"] = len(json.dumps(prof))

# features
t = time.perf_counter()
def featurize(d):
    X = d.drop(columns=[c for c in ["row_id", target] if c in d.columns]).copy()
    days = {}
    for c in date_cols:
        dt = pd.to_datetime(X[c], errors="coerce", format="ISO8601")
        days[c] = (dt - pd.Timestamp("1970-01-01")).dt.days.astype("float32")
        X[c] = days[c]
    dl = list(days)
    for i in range(len(dl)):
        for j in range(i + 1, len(dl)):
            X[f"{dl[i]}__minus__{dl[j]}"] = days[dl[i]] - days[dl[j]]
    for c in X.columns:
        if not is_numeric_dtype(X[c]): X[c] = X[c].astype("category")
    return X
X = featurize(df); y_raw = df[target]
classes = sorted(y_raw.unique()); y = y_raw.map({c: i for i, c in enumerate(classes)}).to_numpy()
cats = [c for c in X.columns if str(X[c].dtype) == "category"]
T["featurize_s"] = time.perf_counter() - t; T["n_features"] = X.shape[1]
T["rss_after_features_mb"] = rss_mb()

groups = row_hash.to_numpy()
t = time.perf_counter(); folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups)); T["sgkf_split_s"] = time.perf_counter() - t
t = time.perf_counter(); list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)); T["skf_split_s"] = time.perf_counter() - t

res = {}
for th in threads_list:
    oof = np.zeros((n, len(classes)), dtype="float32"); fold_t = []
    for k, (tr, va) in enumerate(folds):
        tt = time.perf_counter()
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, class_weight="balanced", num_threads=th, random_state=42, verbose=-1)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va]); fold_t.append(time.perf_counter() - tt)
    pred = oof.argmax(1)
    res[f"threads_{th}"] = {"fold_s": [round(v, 2) for v in fold_t], "total_s": round(sum(fold_t), 2),
                             "macro_f1": round(f1_score(y, pred, average="macro"), 4), "bal_acc": round(balanced_accuracy_score(y, pred), 4)}
    print(th, res[f"threads_{th}"], flush=True)
T["cv"] = res
# predict latency on test
Xt = featurize(te)
for c in cats: Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
t = time.perf_counter(); m.predict_proba(Xt); T["predict_test_15944_s"] = time.perf_counter() - t
t = time.perf_counter(); m.predict_proba(Xt.head(1)); T["predict_1row_s"] = time.perf_counter() - t
import joblib, os
t = time.perf_counter(); joblib.dump(m, out_p + ".joblib", compress=3); T["dump_s"] = time.perf_counter() - t
T["model_mb"] = os.path.getsize(out_p + ".joblib") / 2**20
T["peak_rss_mb"] = rss_mb(); T["wall_total_s"] = time.perf_counter() - t0
json.dump(T, open(out_p, "w"), indent=1, default=float); print(json.dumps({k: v for k, v in T.items() if k != "cv"}, indent=1, default=float))
