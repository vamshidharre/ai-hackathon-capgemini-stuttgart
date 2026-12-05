"""Why does LightGBM (class_weight=None) collapse? Single fold, track valid multi_logloss per iteration."""
import sys, os, time, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import load, folds
from features import AutoFeaturizer, FEATURE_SETS
from postproc import macro_f1_fast
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

df, y_raw = load(); le = LabelEncoder(); y = le.fit_transform(y_raw); K = len(le.classes_)
fz = AutoFeaturizer(**FEATURE_SETS["d_freq"]).fit(df); X = fz.transform(df)
tr, va = folds(df, y)[0]
base = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, num_threads=2, verbose=-1, random_state=0)
variants = {
    "none_default": dict(),
    "none_lr0.02": dict(learning_rate=0.02),
    "none_minhess1": dict(min_child_weight=1.0),
    "none_maxdelta": dict(max_delta_step=2.0),
    "none_nocat": dict(_nocat=True),
    "balanced": dict(class_weight="balanced"),
    "balanced_minhess1": dict(class_weight="balanced", min_child_weight=1.0),
    "balanced_nocat": dict(class_weight="balanced", _nocat=True),
}
sel = sys.argv[1:] or list(variants)
for name in sel:
    p = dict(base); v = dict(variants[name]); nocat = v.pop("_nocat", False); p.update(v)
    t = time.time()
    m = lgb.LGBMClassifier(**p)
    rec = {}
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], eval_metric="multi_logloss",
          categorical_feature=("auto" if nocat else fz.categorical_indices_), callbacks=[lgb.record_evaluation(rec)])
    ll = rec["valid_0"]["multi_logloss"]
    P = m.predict_proba(X.iloc[va])
    f1 = macro_f1_fast(y[va], P.argmax(1), K)
    # f1 at intermediate iterations
    mid = {it: round(macro_f1_fast(y[va], m.predict_proba(X.iloc[va], num_iteration=it).argmax(1), K), 4) for it in (25, 50, 100, 200)}
    print(name, json.dumps(dict(f1=round(f1, 4), secs=round(time.time() - t, 1),
          ll_at=[round(ll[i], 3) for i in (0, 9, 24, 49, 99, 199, len(ll) - 1)], ll_min=round(min(ll), 4),
          ll_argmin=int(np.argmin(ll)), nan=bool(np.isnan(ll).any()), f1_at_iter=mid)), flush=True)
