"""Run one (feature_set, model) config under duplicate-aware StratifiedGroupKFold(5); save OOF probs."""
import argparse, json, time, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import AutoFeaturizer, FEATURE_SETS

DATA = "/tmp/claude-0/s/740109407822/scratchpad/data/data/train.csv"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
os.makedirs(OUT, exist_ok=True)


def load():
    df = pd.read_csv(DATA)
    y_raw = df.pop("contact")
    df = df.drop(columns=["row_id"])
    return df, y_raw


def dup_groups(df):
    return pd.util.hash_pandas_object(df, index=False).values


def folds(df, y, k=5, seed=42):
    g = dup_groups(df)
    return list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(df, y, g))


def make_model(name, fz, params, n_classes):
    p = dict(params)
    if name == "lgbm":
        import lightgbm as lgb
        d = dict(n_estimators=200, learning_rate=0.1, num_leaves=31, class_weight="balanced",
                 num_threads=2, verbose=-1, random_state=0)
        d.update(p)
        return lgb.LGBMClassifier(**d), "lgbm"
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        card = fz.categorical_cardinality_
        cat = [fz.feature_names_out_.index(c) for c in fz.cat_cols_ if card[c] <= 250]
        mask = np.zeros(len(fz.feature_names_out_), bool); mask[cat] = True
        d = dict(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, class_weight="balanced",
                 categorical_features=mask if mask.any() else None, early_stopping=False, random_state=0)
        d.update(p)
        return HistGradientBoostingClassifier(**d), "plain"
    if name == "et":
        from sklearn.ensemble import ExtraTreesClassifier
        d = dict(n_estimators=200, min_samples_leaf=1, max_features=0.5, class_weight="balanced_subsample", n_jobs=2, random_state=0)
        d.update(p)
        return ExtraTreesClassifier(**d), "fillna"
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        d = dict(n_estimators=200, max_features="sqrt", class_weight="balanced_subsample", n_jobs=2, random_state=0)
        d.update(p)
        return RandomForestClassifier(**d), "fillna"
    if name == "lr":
        from sklearn.linear_model import LogisticRegression
        d = dict(C=1.0, class_weight="balanced", max_iter=300)
        d.update(p)
        return LogisticRegression(**d), "onehot"
    if name == "xgb":
        import xgboost as xgb
        d = dict(n_estimators=200, learning_rate=0.1, max_depth=6, tree_method="hist", n_jobs=2,
                 random_state=0, max_bin=256)
        d.update(p)
        return xgb.XGBClassifier(**d), "xgb"
    raise ValueError(name)


def prep(kind, fz, Xtr, Xva):
    if kind in ("plain", "lgbm", "xgb"):
        return Xtr, Xva
    if kind == "fillna":
        return Xtr.fillna(-999), Xva.fillna(-999)
    if kind == "onehot":
        from sklearn.preprocessing import OneHotEncoder, StandardScaler, QuantileTransformer
        cat = [c for c in fz.cat_cols_ if fz.categorical_cardinality_[c] <= 400]
        num = [c for c in Xtr.columns if c not in fz.cat_cols_]
        ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=True)
        qt = QuantileTransformer(n_quantiles=200, output_distribution="normal")
        from scipy import sparse
        def f(X, fit):
            A = ohe.fit_transform(X[cat].fillna(-1)) if fit else ohe.transform(X[cat].fillna(-1))
            N = X[num].copy()
            ind = N.isna().astype("float32").values
            N = N.fillna(N.median() if fit else med)
            B = qt.fit_transform(N) if fit else qt.transform(N)
            return sparse.hstack([A, sparse.csr_matrix(B), sparse.csr_matrix(ind)]).tocsr()
        med = Xtr[num].median()
        return f(Xtr, True), f(Xva, False)
    raise ValueError(kind)


def scores(y, pred):
    return dict(macro_f1=f1_score(y, pred, average="macro"), bal_acc=balanced_accuracy_score(y, pred),
                acc=accuracy_score(y, pred))


def run(fs, model, params, tag, seed=42, nfolds=5):
    df, y_raw = load()
    le = LabelEncoder(); y = le.fit_transform(y_raw); K = len(le.classes_)
    t0 = time.time()
    fz = AutoFeaturizer(**FEATURE_SETS[fs]).fit(df)
    X = fz.transform(df)
    t_feat = time.time() - t0
    oof = np.zeros((len(df), K), np.float32)
    fold_times = []; fold_scores = []
    for i, (tr, va) in enumerate(folds(df, y, seed=seed)[:nfolds]):
        t1 = time.time()
        prm = dict(params); cwp = prm.pop("cw_power", None)
        if cwp is not None:
            prm["class_weight"] = None
        m, kind = make_model(model, fz, prm, K)
        Xtr, Xva = prep(kind, fz, X.iloc[tr], X.iloc[va])
        fit_kw = {}
        if kind == "lgbm":
            fit_kw["categorical_feature"] = fz.categorical_indices_
        if kind == "xgb":
            fit_kw["sample_weight"] = compute_sample_weight("balanced", y[tr])
        if cwp is not None:
            fit_kw["sample_weight"] = compute_sample_weight("balanced", y[tr]) ** cwp
        m.fit(Xtr, y[tr], **fit_kw)
        oof[va] = m.predict_proba(Xva)
        fold_times.append(time.time() - t1)
        fold_scores.append(scores(y[va], oof[va].argmax(1)))
        print(f"fold {i} {fold_scores[-1]['macro_f1']:.4f} {fold_times[-1]:.1f}s", flush=True)
    mask = oof.sum(1) > 0
    res = dict(tag=tag, fs=fs, model=model, params=params, n_features=X.shape[1],
               feat_time=t_feat, fit_time=sum(fold_times), fold_times=fold_times,
               fold_macro_f1=[f["macro_f1"] for f in fold_scores],
               **scores(y[mask], oof[mask].argmax(1)))
    np.savez_compressed(os.path.join(OUT, f"{tag}.npz"), oof=oof, y=y)
    json.dump(res, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("fold_times",)}, default=float))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs", default="d_freq"); ap.add_argument("--model", default="lgbm")
    ap.add_argument("--params", default="{}"); ap.add_argument("--tag", default=None)
    ap.add_argument("--nfolds", type=int, default=5)
    a = ap.parse_args()
    run(a.fs, a.model, json.loads(a.params), a.tag or f"{a.fs}__{a.model}", nfolds=a.nfolds)
