"""Train all estimators on identical splits of duplicate feature groups."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from automl_runtime.models import BalancedXGB, SeedAverage
from automl_runtime.preprocessing import PrepareFeatures, category_codes
from orchestrator.config import (
    BLEND_SEEDS, CV_FOLDS, HGB_PARAMS, LIGHTGBM_PARAMS, SEED, SEEDED_SUBSAMPLE, XGB_PARAMS,
)
from baseline.baseline_model import build_pipeline as build_official_tree
from orchestrator.tools.evaluate import classification_scores, reference_plan, summarize_scores


def build_hgb(plan, profile, params, features=None):
    categories = [name for name, spec in plan["columns"].items() if spec["transform"] == "categorical"]
    native_mask = [profile["columns"][name]["cardinality"] <= 254 for name in categories]
    other_count = sum(spec["transform"] not in {"drop", "categorical"} for spec in plan["columns"].values())
    for name, item in plan.get("derived", {}).items():
        if item["transform"] != "combine":
            other_count += 1
            continue
        # A combination is categorical: native when it has few enough levels, ordinal codes otherwise.
        categories.append(name)
        levels = features.groupby(item["arguments"], observed=True).ngroups if features is not None else 255
        native_mask.append(levels <= 254)
    encoding = ColumnTransformer(
        [("categories", FunctionTransformer(category_codes), categories)],
        remainder="passthrough",
    )
    return Pipeline([
        ("encoding", encoding),
        ("classifier", HistGradientBoostingClassifier(
            **params, categorical_features=(*native_mask, *([False] * other_count)),
        )),
    ])


def build_model(plan, model_spec, features=None, profile=None):
    transforms = {column: spec["transform"] for column, spec in plan["columns"].items()}
    steps = [("features", PrepareFeatures(transforms, plan.get("derived")))]
    family = model_spec["family"]
    if family == "lightgbm":
        classifier = LGBMClassifier(**model_spec["params"])
    elif family == "hist_gradient_boosting":
        classifier = build_hgb(plan, profile, model_spec["params"], features)
    elif family == "blend":
        classifier = VotingClassifier([
            ("lightgbm", LGBMClassifier(**LIGHTGBM_PARAMS)),
            ("hgb", build_hgb(plan, profile, HGB_PARAMS, features)),
        ], voting="soft")
    elif family == "seeded_blend":
        seeded_lightgbm = LGBMClassifier(**{
            **LIGHTGBM_PARAMS, "subsample": SEEDED_SUBSAMPLE, "subsample_freq": 1,
            "colsample_bytree": SEEDED_SUBSAMPLE,
        })
        seeded_xgboost = BalancedXGB(**XGB_PARAMS, subsample=SEEDED_SUBSAMPLE, colsample_bytree=SEEDED_SUBSAMPLE)
        classifier = VotingClassifier([
            ("lightgbm", SeedAverage(seeded_lightgbm, BLEND_SEEDS)),
            ("hgb", build_hgb(plan, profile, HGB_PARAMS, features)),
            ("xgboost", SeedAverage(seeded_xgboost, BLEND_SEEDS)),
        ], voting="soft")
    elif family == "decision_tree":
        prepared = steps[0][1].fit_transform(features)
        return Pipeline([*steps, *build_official_tree(prepared).steps])
    elif family == "dummy":
        classifier = DummyClassifier(strategy="most_frequent")
    else:
        category_encoding = Pipeline([
            ("codes", FunctionTransformer(category_codes)),
            ("missing", SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True)),
        ])
        steps.append(("encoding", ColumnTransformer(
            [("categories", category_encoding, make_column_selector(dtype_include="category"))],
            remainder=SimpleImputer(strategy="constant", fill_value=-1),
        )))
        classifier = DecisionTreeClassifier(**model_spec["params"])
    return Pipeline([*steps, ("classifier", classifier)])


def grouped_splits(features, labels, identifier, mode):
    group_features = features.drop(columns=identifier) if identifier is not None else features
    groups = pd.util.hash_pandas_object(group_features, index=False)
    train_support = labels.value_counts()
    n_splits = min(CV_FOLDS, int(train_support.min()), groups.nunique())
    if n_splits < 2:
        raise ValueError("Grouped validation requires at least two splits")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    splits = list(splitter.split(features, labels, groups))
    if mode == "demo":
        splits = splits[:1]
    return n_splits, splits


def cross_validate(features, labels, profile, plan, model_spec, mode, baseline_scores=None, comparisons=(), folds=None):
    identifier = plan["id_column"]
    train_support = labels.value_counts()
    n_splits, splits = folds or grouped_splits(features, labels, identifier, mode)
    candidate = model_spec["family"]
    models = {
        spec["family"]: build_model(plan, spec, features, profile) for spec in (model_spec, *comparisons)
    }
    if baseline_scores is None:
        baseline_plan = reference_plan(profile, identifier, plan.get("excluded_leakage"))
        for name in ("dummy", "decision_tree"):
            models[name] = build_model(baseline_plan, {"family": name}, features)
    metrics = {
        "mode": mode,
        "splitter": "StratifiedGroupKFold",
        "n_splits": n_splits,
        "folds_evaluated": len(splits),
        "candidate": candidate,
        "candidate_imbalance": model_spec["imbalance"],
        "models": {},
    }
    validation_indices = np.sort(np.concatenate([test for _, test in splits]))
    demo_models, oof_tables = {}, {}
    probability_columns = [f"probability:{label}" for label in sorted(train_support.index)]
    for name, model in models.items():
        out_of_fold = np.empty(len(labels), dtype=object)
        fold_scores, oof_folds = [], []
        for fold, (train, validation) in enumerate(splits, start=1):
            estimator = clone(model).fit(features.iloc[train], labels.iloc[train])
            validation_features = features.iloc[validation]
            truth = labels.iloc[validation]
            probabilities = estimator.predict_proba(validation_features)
            classes = estimator.classes_
            predictions = classes[probabilities.argmax(axis=1)]
            details = pd.DataFrame(
                probabilities, index=truth.index, columns=[f"probability:{label}" for label in classes],
            ).reindex(columns=probability_columns, fill_value=0.0)
            details.insert(0, "predicted", predictions)
            details.insert(0, "actual", truth)
            details.insert(0, "fold", fold)
            oof_folds.append(details)
            if mode == "demo":
                demo_models[name] = estimator
            out_of_fold[validation] = predictions
            fold_scores.append(classification_scores(truth, predictions))
        metrics["models"][name] = summarize_scores(
            fold_scores, labels.iloc[validation_indices], out_of_fold[validation_indices], train_support,
        )
        oof_tables[name] = pd.concat(oof_folds).sort_index()
    if baseline_scores is not None:
        metrics["models"].update(baseline_scores)
    if comparisons:
        # The blend uses these same two fitted estimators on each fold.
        blend = oof_tables["lightgbm"].copy()
        blend[probability_columns] = (blend[probability_columns]
                                      + oof_tables["hist_gradient_boosting"][probability_columns]) / 2
        blend["predicted"] = np.asarray(sorted(train_support.index))[blend[probability_columns].to_numpy().argmax(axis=1)]
        fold_scores = [classification_scores(table["actual"], table["predicted"]) for _, table in blend.groupby("fold")]
        metrics["models"]["blend"] = summarize_scores(fold_scores, blend["actual"], blend["predicted"], train_support)
    return metrics, demo_models, oof_tables
