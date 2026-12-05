"""Scaling: LGBM fit time vs rows / classes / early stopping; read+profile time on 4x data."""
import sys, time, json, resource
import numpy as np, pandas as pd
sys.path.insert(0, "/tmp/claude-0/s/740109407822/scratchpad/work/engineering/skeleton")
from automl.features import FeatureBuilder
from automl.profiler import profile_dataframe
from automl.io_utils import read_csv_robust
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from pathlib import Path
R = {}
train_p = Path(sys.argv[1]); out = sys.argv[2]
t = time.perf_counter(); L = read_csv_robust(train_p); R["read_robust_s"] = time.perf_counter() - t
df = L.df
t = time.perf_counter(); prof = profile_dataframe(df, "contact", "row_id", dataset_name="case", file_sha256="x", sep=",", encoding="utf-8"); R["profile_skeleton_s"] = time.perf_counter() - t
R["profile_json_kb"] = len(prof.model_dump_json()) / 1024; R["profile_compact_json_kb"] = len(json.dumps(prof.compact(), separators=(",", ":"))) / 1024
dates = [c.name for c in prof.columns if c.kind.value == "datetime"]
drop = [c.name for c in prof.columns if c.kind.value in ("identifier", "constant") or "near_constant" in c.flags]
R["dates"] = dates; R["drop"] = drop
X = df.drop(columns=["contact"]); y_raw = df["contact"].astype(str)
labels = sorted(y_raw.unique()); y = y_raw.map({l: i for i, l in enumerate(labels)}).to_numpy()
t = time.perf_counter(); fb = FeatureBuilder(drop_columns=drop, date_columns=dates).fit(X); XF = fb.transform(X); R["featurebuilder_fit_transform_s"] = time.perf_counter() - t
R["n_features_out"] = XF.shape[1]
Xtr, Xva, ytr, yva = train_test_split(XF, y, test_size=0.2, stratify=y, random_state=0)
def fit(Xa, ya, trees, th, **kw):
    t = time.perf_counter(); m = lgb.LGBMClassifier(n_estimators=trees, learning_rate=0.05, num_leaves=63, class_weight="balanced", num_threads=th, random_state=0, verbose=-1, **kw); m.fit(Xa, ya); return m, time.perf_counter() - t
sc = {}
for n in (12800, 25600, 51242):
    m, s = fit(Xtr.iloc[:n], ytr[:n], 100, 2); sc[f"rows{n}_100trees_16cls_2t"] = round(s, 2)
yb = (ytr == labels.index("CONTACT_09")).astype(int)
m, s = fit(Xtr, yb, 100, 2); sc["rows51242_100trees_binary_2t"] = round(s, 2)
m, s = fit(Xtr, ytr, 100, 4); sc["rows51242_100trees_16cls_4t"] = round(s, 2)
m, s = fit(Xtr, ytr, 100, 1); sc["rows51242_100trees_16cls_1t"] = round(s, 2)
R["scaling"] = sc
# early stopping with lr 0.1
t = time.perf_counter()
m = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.1, num_leaves=31, class_weight="balanced", num_threads=2, random_state=0, verbose=-1)
m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(30, verbose=False)])
R["early_stop"] = {"s": round(time.perf_counter() - t, 2), "best_iter": int(m.best_iteration_), "macro_f1": round(f1_score(yva, m.predict(Xva), average="macro"), 4)}
# 4x data read + profile
big = Path(out).with_suffix(".big.csv")
pd.concat([df] * 4, ignore_index=True).to_csv(big, index=False)
t = time.perf_counter(); Lb = read_csv_robust(big); R["read_256k_s"] = time.perf_counter() - t
t = time.perf_counter(); profile_dataframe(Lb.df, "contact", None, dataset_name="big", file_sha256="x", sep=",", encoding="utf-8"); R["profile_256k_s"] = time.perf_counter() - t
R["df_256k_mem_mb"] = Lb.df.memory_usage(deep=True).sum() / 2**20
big.unlink()
R["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
json.dump(R, open(out, "w"), indent=1, default=str); print(json.dumps(R, indent=1, default=str))
