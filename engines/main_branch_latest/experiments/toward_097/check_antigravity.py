"""Rerun Antigravity's LightGBM/HistGB setup under its random split and under our grouped split."""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO))
from orchestrator.tools.cross_validate import grouped_splits

table = pd.read_csv(REPO / "data/train.csv", low_memory=False)
# our folds, built exactly as orchestrator/main.py does
_, grouped = grouped_splits(table.drop(columns="contact"), table["contact"].astype("string").astype(str), "row_id", "full")

# Antigravity's preprocessing (run_benchmark.py load_data)
DATE_COLS = ["catalog_approval_date", "compliance_check_date", "store_delivery_date", "agreement_start_date",
             "agreement_end_date", "sku_activation_date", "listing_effective_date", "wave_lock_date"]
y = LabelEncoder().fit_transform(table["contact"].astype(str))
X = table.drop(columns=["row_id", "contact"]).copy()
for c in DATE_COLS:
    X[c] = (pd.to_datetime(X[c], errors="coerce") - pd.Timestamp("1970-01-01")).dt.days.astype("float64")
num = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
cat = [c for c in X if c not in num]
X_nat = X.copy()
for c in cat:
    X_nat[c] = X_nat[c].astype(str).fillna("__MISSING__").astype("category")
high = [c for c in cat if X[c].nunique(dropna=True) > 255]
low = [c for c in cat if c not in high]

def lgbm(params=None):
    return lambda tr, va: LGBMClassifier(class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1, **(params or {})).fit(X_nat.iloc[tr], y[tr]).predict(X_nat.iloc[va])

def hgb(tr, va):
    a, b = X.iloc[tr].copy(), X.iloc[va].copy()
    if high:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        a[high] = enc.fit_transform(a[high].astype(str)); b[high] = enc.transform(b[high].astype(str))
    for c in low:
        a[c] = a[c].astype(str).astype("category"); b[c] = b[c].astype(str).astype("category")
    return HistGradientBoostingClassifier(class_weight="balanced", categorical_features="from_dtype", random_state=42).fit(a, y[tr]).predict(b)

def score(fn, splits):
    t = time.perf_counter()
    f = [f1_score(y[va], fn(tr, va), average="macro", zero_division=0) for tr, va in splits]
    return f, time.perf_counter() - t

def tuned_params(splits):  # Antigravity's search: 10 random trials, picked on fold 0 of the same split
    tr0, va0 = splits[0]
    dist = {"n_estimators": [200, 300, 400, 600], "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "num_leaves": [31, 63, 95, 127], "min_child_samples": [10, 20, 40], "subsample": [0.8, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0], "reg_alpha": [0.0, 0.1, 1.0], "reg_lambda": [0.0, 1.0, 5.0]}
    best = (-1, None)
    for p in ParameterSampler(dist, n_iter=10, random_state=42):
        s = f1_score(y[va0], lgbm(p)(tr0, va0), average="macro", zero_division=0)
        best = max(best, (s, p), key=lambda x: x[0])
    return best[1]

random_splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))
results = {}
for split_name, splits in [("random (Antigravity)", random_splits), ("grouped (ours)", grouped)]:
    params = tuned_params(splits)
    for name, fn in [("LGBM balanced default", lgbm()), ("LGBM balanced tuned", lgbm(params)), ("HistGB balanced", hgb)]:
        f, sec = score(fn, splits)
        results[f"{split_name} | {name}"] = f
        print(f"{split_name:22s} | {name:22s} | {np.mean(f):.4f} ± {np.std(f, ddof=1):.4f} | {sec:5.1f}s | folds {[round(v, 4) for v in f]}", flush=True)
    print(f"   tuned params on {split_name}: {params}", flush=True)
json.dump(results, open(Path(__file__).with_name("check_antigravity.json"), "w"), indent=1)
