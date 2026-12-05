"""Three-model ensemble outside the pipeline: HistGB + HistGB with a target-encoded SKU key + XGBoost.

Usage (from the repo root; needs `pip install xgboost` on top of requirements.txt):
    python experiments/final_push/ensemble3.py cv [fold_seed]      # grouped 5-fold scores vs the current blend; fold_seed 0 = the pipeline's folds
    python experiments/final_push/ensemble3.py predict <out.csv>   # fit on all of train.csv, write predictions for test_features.csv

Data prep is the fast prep of experiments/toward_097/feature_screen.py: dates as days since 1970, text columns as
categories, the three near-constant columns dropped. The SKU key is distributor_id + listing_effective_date; its
target encoding is cross-fitted inside each training set (sklearn TargetEncoder), so no label leaks into validation.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, TargetEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
DATES = ["catalog_approval_date", "compliance_check_date", "store_delivery_date", "agreement_start_date",
         "agreement_end_date", "sku_activation_date", "listing_effective_date", "wave_lock_date"]
DROPPED = ["onboarding_mode_code", "buyer_review_code", "catalog_source_channel"]
SKU_KEY = ["distributor_id", "listing_effective_date"]
THREADS = 4


def prepare(table):
    """Return model features and the SKU key column for a raw table."""
    features = table.drop(columns=["row_id", "contact", *DROPPED], errors="ignore").copy()
    for column in DATES:
        features[column] = (pd.to_datetime(table[column], errors="coerce") - pd.Timestamp("1970-01-01")).dt.days.astype("float64")
    for column in features:
        if not pd.api.types.is_numeric_dtype(features[column]):
            features[column] = features[column].astype(str)
    key = table[SKU_KEY].fillna("NA").astype(str).agg("|".join, axis=1).to_frame("sku_key")
    return features, key


def as_categories(train, other):
    """Text columns become categories fitted on the training rows; unseen values become missing."""
    train, other = train.copy(), other.copy()
    for column in train:
        if not pd.api.types.is_numeric_dtype(train[column]):
            train[column] = train[column].astype("category")
            other[column] = pd.Categorical(other[column], categories=train[column].cat.categories)
    return train, other


def hgb_frames(train, other):
    """HistGB takes at most 255 categories per column, so wider columns are ordinal-encoded."""
    wide = [c for c in train if str(train[c].dtype) == "category" and train[c].nunique() > 255]
    if wide:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        train, other = train.copy(), other.copy()
        train[wide] = encoder.fit_transform(train[wide].astype(str))
        other[wide] = encoder.transform(other[wide].astype(str))
    return train, other


def new_hgb():
    return HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, learning_rate=0.1,
                                          early_stopping=False, random_state=0, categorical_features="from_dtype")


def member_probabilities(train, train_key, labels, other, other_key, with_lightgbm=False):
    """Fit the three members on (train, labels) and return their class probabilities for `other`.

    `with_lightgbm` also fits the pipeline's LightGBM, only to score the current blend on the same folds.
    """
    train, other = as_categories(train, other)
    hgb_train, hgb_other = hgb_frames(train, other)
    result = {"hgb": new_hgb().fit(hgb_train, labels).predict_proba(hgb_other)}

    encoder = TargetEncoder(target_type="multiclass", cv=5, random_state=0)
    encoded_train = encoder.fit_transform(train_key, labels)  # cross-fitted on the training rows
    encoded_other = encoder.transform(other_key)
    names = [f"sku_te_{i}" for i in range(encoded_train.shape[1])]
    te_train = pd.concat([hgb_train, pd.DataFrame(encoded_train, index=hgb_train.index, columns=names)], axis=1)
    te_other = pd.concat([hgb_other, pd.DataFrame(encoded_other, index=hgb_other.index, columns=names)], axis=1)
    result["hgb_sku"] = new_hgb().fit(te_train, labels).predict_proba(te_other)

    xgb = XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=6, tree_method="hist", enable_categorical=True,
                        max_cat_to_onehot=1, n_jobs=THREADS, random_state=0)
    xgb.fit(train, labels, sample_weight=compute_sample_weight("balanced", labels))
    result["xgb"] = xgb.predict_proba(other)
    if with_lightgbm:  # orchestrator/config.py LIGHTGBM_PARAMS
        lightgbm = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=5,
                                  class_weight="balanced", n_jobs=THREADS, verbose=-1, random_state=0)
        result["lightgbm"] = lightgbm.fit(train, labels).predict_proba(other)
    return result


def main():
    mode = sys.argv[1]
    table = pd.read_csv(REPO / "data/train.csv", low_memory=False)
    encoder = LabelEncoder()
    labels = encoder.fit_transform(table["contact"].astype(str))
    features, key = prepare(table)
    started = time.perf_counter()

    if mode == "cv":
        fold_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        groups = pd.util.hash_pandas_object(table.drop(columns=["row_id", "contact"]), index=False).to_numpy()
        splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=fold_seed).split(table, labels, groups))
        oof = {name: np.zeros((len(labels), len(encoder.classes_))) for name in ("hgb", "hgb_sku", "xgb", "lightgbm")}
        for train, valid in splits:
            fold = member_probabilities(features.iloc[train], key.iloc[train], labels[train],
                                        features.iloc[valid], key.iloc[valid], with_lightgbm=True)
            for name in oof:
                oof[name][valid] = fold[name]
        oof["blend_now"] = (oof["lightgbm"] + oof["hgb"]) / 2  # the pipeline's current default
        oof["ensemble3"] = (oof["hgb"] + oof["hgb_sku"] + oof["xgb"]) / 3
        fold_scores = {}
        for name, probabilities in oof.items():
            predicted = probabilities.argmax(axis=1)
            scores = [f1_score(labels[v], predicted[v], average="macro") for _, v in splits]
            balanced = np.mean([balanced_accuracy_score(labels[v], predicted[v]) for _, v in splits])
            fold_scores[name] = np.array(scores)
            print(f"{name:10s} macro-F1 {np.mean(scores):.4f} ± {np.std(scores, ddof=1):.4f}  balanced acc {balanced:.4f}  "
                  f"folds {np.round(scores, 4).tolist()}", flush=True)
        won = int((fold_scores["ensemble3"] > fold_scores["blend_now"]).sum())
        print(f"ensemble3 beats blend_now on {won}/5 folds", flush=True)
    elif mode == "predict":
        out = Path(sys.argv[2])
        test = pd.read_csv(REPO / "data/test_features.csv", low_memory=False)
        test_features, test_key = prepare(test)
        members = member_probabilities(features, key, labels, test_features[features.columns], test_key)
        probabilities = (members["hgb"] + members["hgb_sku"] + members["xgb"]) / 3
        predictions = pd.DataFrame({"row_id": test["row_id"], "contact": encoder.classes_[probabilities.argmax(axis=1)]})
        if len(predictions) != len(test) or predictions["row_id"].duplicated().any() or predictions["contact"].isna().any():
            raise ValueError("Predictions do not cover every test row exactly once")
        predictions.to_csv(out, index=False)
        for name, member in members.items():
            agreement = (member.argmax(axis=1) == probabilities.argmax(axis=1)).mean()
            print(f"{name:8s} agrees with the ensemble on {agreement:.2%} of test rows", flush=True)
        print(f"Wrote {len(predictions):,} predictions to {out}", flush=True)
    else:
        raise SystemExit(__doc__)
    print(f"Done in {time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
