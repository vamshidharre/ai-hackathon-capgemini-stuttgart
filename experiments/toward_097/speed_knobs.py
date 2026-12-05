"""Speed knobs from an outside suggestion: colsample 0.7, max_bin 127, high-cardinality IDs as integer codes.

Usage: python experiments/toward_097/speed_knobs.py <repo>
Grouped folds and fast prep from feature_screen.py; LightGBM/HistGB at the pipeline's settings.
"""
import time, warnings
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")
import feature_screen as fs

y, splits, X = fs.y, fs.splits, fs.cats(fs.base)
high = [c for c in X if str(X[c].dtype) == "category" and X[c].nunique() > 200]  # distributor_id, assortment_wave_id
X_codes = X.copy()
X_codes[high] = OrdinalEncoder().fit_transform(X[high].astype(str))
LGBM = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=5, class_weight="balanced",
            n_jobs=-1, verbose=-1, random_state=0)

def run(name, make, data):
    t0 = time.perf_counter()
    f = [f1_score(y[va], make().fit(data.iloc[tr], y[tr]).predict(data.iloc[va]), average="macro") for tr, va in splits]
    print(f"{name:52s} F1 {np.mean(f):.4f}  {time.perf_counter() - t0:6.1f}s  folds {np.round(f, 4).tolist()}", flush=True)

def hgb_data():
    d = X.copy()
    big = [c for c in X if str(X[c].dtype) == "category" and X[c].nunique() > 255]
    d[big] = OrdinalEncoder().fit_transform(X[big].astype(str))
    return d

print("high-cardinality columns:", high, flush=True)
run("LightGBM pipeline settings", lambda: LGBMClassifier(**LGBM), X)
run("LightGBM + IDs as integer codes", lambda: LGBMClassifier(**LGBM), X_codes)
run("LightGBM + colsample 0.7 + max_bin 127", lambda: LGBMClassifier(**LGBM, colsample_bytree=0.7, max_bin=127), X)
run("LightGBM + all three", lambda: LGBMClassifier(**LGBM, colsample_bytree=0.7, max_bin=127), X_codes)
H = dict(class_weight="balanced", max_iter=300, learning_rate=0.1, early_stopping=False, random_state=0, categorical_features="from_dtype")
Xh = hgb_data()
run("HistGB pipeline settings", lambda: HistGradientBoostingClassifier(**H), Xh)
Xh127 = X.copy()
big127 = [c for c in X if str(X[c].dtype) == "category" and X[c].nunique() > 127]  # max_bins 127 cannot hold them as categories
Xh127[big127] = OrdinalEncoder().fit_transform(X[big127].astype(str))
run("HistGB + max_bins 127 + max_features 0.7", lambda: HistGradientBoostingClassifier(**H, max_bins=127, max_features=0.7), Xh127)
