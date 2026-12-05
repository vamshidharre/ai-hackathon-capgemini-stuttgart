"""Estimate size of a compact profile.json for the case data (proxy for strategist prompt tokens)."""
import sys, json, time
import pandas as pd
from pandas.api.types import is_numeric_dtype
t0 = time.perf_counter()
df = pd.read_csv(sys.argv[1], low_memory=False); target = "contact"
cols = []
for c in df.columns:
    if c == target: continue
    s = df[c]; nn = s.dropna()
    t = "numeric" if is_numeric_dtype(s) else ("date" if nn.astype(str).head(200).str.match(r"^\d{4}-\d{2}-\d{2}$").mean() > .9 else "categorical")
    if t == "numeric" and s.nunique() <= 2: t = "binary"
    nu = int(s.nunique()); top = float(s.value_counts(normalize=True, dropna=False).iloc[0])
    flags = []
    if nu / len(s) > .95: flags.append("id_like")
    if top > .999: flags.append("near_constant")
    if s.isna().mean() > .9: flags.append("high_missing")
    d = {"name": c, "type": t, "missing": round(float(s.isna().mean()), 4), "n_unique": nu, "top_frac": round(top, 4), "flags": flags}
    if t == "numeric": d["range"] = [round(float(nn.min()), 2), round(float(nn.max()), 2)]
    if t in ("categorical",) and nu <= 30: d["examples"] = [str(v)[:16] for v in nn.unique()[:3]]
    cols.append(d)
prof = {"n_rows": len(df), "target": {"name": target, "n_classes": int(df[target].nunique()),
        "class_counts": df[target].value_counts().to_dict()}, "n_duplicate_feature_rows": int(df.drop(columns=["row_id", target]).duplicated().sum()), "columns": cols}
s = json.dumps(prof, separators=(",", ":"))
print("chars", len(s), "approx_tokens", len(s) // 4, "seconds", round(time.perf_counter() - t0, 2))
