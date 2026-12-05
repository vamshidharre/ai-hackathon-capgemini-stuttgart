"""Build a realistic compact profile.json (what the Strategist sees). Demo-only profiler."""
import json, sys, time, re
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import f1_score

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

def kind_of(s: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(s):
        u = s.dropna().unique()
        return "binary" if len(u) <= 2 else "numeric"
    v = s.dropna().astype(str)
    if len(v) and v.head(200).map(lambda x: bool(DATE_RE.match(x))).mean() > 0.95:
        return "date"
    return "categorical"

def single_feature_power(x: pd.Series, y: pd.Series, kind: str) -> float:
    """macro-F1 of a depth-3 tree on this single column (leakage / usefulness signal)."""
    if kind == "date":
        x = pd.to_datetime(x, errors="coerce").astype("int64", errors="ignore")
        x = pd.Series(np.where(pd.isna(x), -1, x), index=y.index).astype(float)
    elif kind == "categorical":
        x = x.astype("category").cat.codes.astype(float)
    else:
        x = x.astype(float).fillna(-1e9)
    X = x.to_numpy().reshape(-1, 1)
    clf = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0)
    pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0))
    return round(float(f1_score(y, pred, average="macro")), 3)

def profile(path: str, target: str, sample: int = 20000) -> dict:
    t0 = time.time()
    df = pd.read_csv(path)
    n = len(df)
    y = df[target].astype(str)
    samp = df.sample(min(sample, n), random_state=0)
    ys = samp[target].astype(str)
    feats = [c for c in df.columns if c != target]
    dup_rows = int(df.duplicated(subset=feats if "row_id" not in feats else [c for c in feats if c != "row_id"]).sum())
    cols = []
    for c in feats:
        s = df[c]
        k = kind_of(s)
        nun = int(s.nunique(dropna=True))
        miss = round(float(s.isna().mean()) * 100, 1)
        top = s.astype(str).value_counts(dropna=True).head(3)
        top_share = round(float(top.iloc[0]) / n * 100, 2) if len(top) else 0.0
        d = {"name": c, "kind": k, "missing_pct": miss, "n_unique": nun,
             "unique_ratio": round(nun / n, 4), "top_share_pct": top_share}
        if k in ("categorical", "binary") and nun <= 6:
            d["top_values"] = [str(v) for v in top.index[:3]]
        elif k == "categorical":
            d["example_values"] = [str(v) for v in top.index[:2]]
        if k == "numeric":
            q = s.quantile([0, .5, 1]).tolist()
            d["min_med_max"] = [round(float(v), 2) for v in q]
        if k == "date":
            v = s.dropna().astype(str)
            d["range"] = [v.min(), v.max()]
            top_date = v.value_counts().head(1)
            if len(top_date) and top_date.index[0] >= "2090":
                d["sentinel"] = {"value": top_date.index[0], "share_pct": round(top_date.iloc[0] / n * 100, 1)}
        flags = []
        if nun / n > 0.95: flags.append("id_like")
        if top_share >= 99.9: flags.append("near_constant")
        if miss >= 90: flags.append("mostly_missing")
        if k == "categorical" and nun > 100: flags.append("high_cardinality")
        if flags: d["flags"] = flags
        d["single_feature_macro_f1"] = single_feature_power(samp[c], ys, k)
        cols.append(d)
    vc = y.value_counts()
    prof = {
        "dataset": {"file": path.split("/")[-1], "n_rows": n, "n_features": len(feats),
                    "duplicate_feature_rows": dup_rows, "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 1)},
        "target": {"name": target, "task": "multiclass" if vc.size > 2 else "binary",
                   "n_classes": int(vc.size), "class_counts": {k: int(v) for k, v in vc.items()},
                   "imbalance_ratio": round(float(vc.iloc[0] / vc.iloc[-1]), 1),
                   "min_class_count": int(vc.iloc[-1])},
        "columns": cols,
        "baselines": {"majority_macro_f1": round(1 / vc.size * (2 * (vc.iloc[0] / n) / (1 + vc.iloc[0] / n)), 3)},
        "budget": {"time_budget_s": 900, "n_cpus": 4},
        "profiling_seconds": None,
    }
    num = [c["name"] for c in cols if c["kind"] == "numeric"]
    groups = []
    if len(num) > 1:
        cm = samp[num].corr(method="spearman").abs()
        seen = set()
        for a in num:
            if a in seen: continue
            g = [b for b in num if b != a and cm.loc[a, b] >= 0.99]
            if g:
                groups.append([a] + g); seen.update(g); seen.add(a)
    prof["redundant_groups"] = groups
    prof["profiling_seconds"] = round(time.time() - t0, 1)
    return prof

if __name__ == "__main__":
    p = profile(sys.argv[1], sys.argv[2])
    out = sys.argv[3]
    with open(out, "w") as f:
        json.dump(p, f, separators=(",", ":"))
    print("written", out, "seconds", p["profiling_seconds"])
