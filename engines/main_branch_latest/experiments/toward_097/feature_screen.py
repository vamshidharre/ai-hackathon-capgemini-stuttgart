"""Screen candidate features with a fast balanced LightGBM on our grouped folds (paired per fold)."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1]); sys.path.insert(0, str(REPO))
from orchestrator.tools.cross_validate import grouped_splits

t = pd.read_csv(REPO / "data/train.csv", low_memory=False)
_, splits = grouped_splits(t.drop(columns="contact"), t["contact"].astype("string").astype(str), "row_id", "full")
y = LabelEncoder().fit_transform(t["contact"].astype(str))
DATES = ["catalog_approval_date", "compliance_check_date", "store_delivery_date", "agreement_start_date",
         "agreement_end_date", "sku_activation_date", "listing_effective_date", "wave_lock_date"]
base = t.drop(columns=["row_id", "contact", "onboarding_mode_code", "buyer_review_code", "catalog_source_channel"]).copy()
d = {c: pd.to_datetime(t[c], errors="coerce") for c in DATES}
for c in DATES:
    base[c] = (d[c] - pd.Timestamp("1970-01-01")).dt.days.astype("float64")

def cats(X):
    X = X.copy()
    for c in X:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(str).astype("category")
    return X

extra = {
    "office_eq_dc": pd.DataFrame({"office_eq_dc": (t.buying_office_id == t.distribution_center_id).astype(int)}),
    "qty_ratios": pd.DataFrame({"total_per_order": t.total_replenishment_qty / t.wave_order_qty.replace(0, np.nan),
                                "order_per_pack": t.wave_order_qty / t.units_per_pack.replace(0, np.nan)}),
    "evergreen": pd.DataFrame({"evergreen": (t.agreement_end_date == "2099-12-31").astype(int)}),
    "date_diffs": pd.DataFrame({f"{c}_minus_delivery": (d[c] - d["store_delivery_date"]).dt.days
                                for c in DATES if c != "store_delivery_date"}),
    "freq_enc": pd.DataFrame({f"{c}_count": t[c].map(t[c].value_counts()) for c in ["distributor_id", "assortment_wave_id"]}),
    "dist_x_cat": pd.DataFrame({"dist_x_cat": t.distributor_id + "|" + t.product_category_id}),
}

def run(X):
    X = cats(X)
    return np.array([f1_score(y[va], LGBMClassifier(class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1)
                              .fit(X.iloc[tr], y[tr]).predict(X.iloc[va]), average="macro") for tr, va in splits])

if __name__ == "__main__":
    ref = run(base)
    print(f"{'base':14s} {ref.mean():.4f}  folds {np.round(ref, 4).tolist()}", flush=True)
    for name, e in extra.items():
        s = run(pd.concat([base, e], axis=1))
        print(f"{name:14s} {s.mean():.4f}  delta {s.mean() - ref.mean():+.4f}  folds won {(s > ref).sum()}/5", flush=True)
    s = run(pd.concat([base, *extra.values()], axis=1))
    print(f"{'all':14s} {s.mean():.4f}  delta {s.mean() - ref.mean():+.4f}  folds won {(s > ref).sum()}/5", flush=True)
