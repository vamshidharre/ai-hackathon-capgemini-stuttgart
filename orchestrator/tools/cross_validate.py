"""Train all estimators on identical splits of duplicate feature groups."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from automl_runtime.preprocessing import PrepareFeatures
from orchestrator.config import CV_FOLDS, SEED
from baseline.baseline_model import build_pipeline as build_official_tree
from orchestrator.tools.evaluate import classification_scores, reference_plan, summarize_scores


def build_model(plan, model_spec, features=None):
    transforms = {column: spec["transform"] for column, spec in plan["columns"].items()}
    steps = [("features", PrepareFeatures(transforms, plan.get("derived")))]
    family = model_spec["family"]
    if family == "lightgbm":
        classifier = LGBMClassifier(**model_spec["params"])
    elif family == "decision_tree":
        prepared = steps[0][1].fit_transform(features)
        return Pipeline([*steps, *build_official_tree(prepared).steps])
    elif family == "dummy":
        classifier = DummyClassifier(strategy="most_frequent")
    else:
        steps.append(("encoding", ColumnTransformer(
            [("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                           encoded_missing_value=-1), make_column_selector(dtype_include="category"))],
            remainder=SimpleImputer(strategy="constant", fill_value=-1),
        )))
        estimator = HistGradientBoostingClassifier if family == "hist_gradient_boosting" else DecisionTreeClassifier
        classifier = estimator(**model_spec["params"])
    return Pipeline([*steps, ("classifier", classifier)])


def cross_validate(features, labels, profile, plan, model_spec, mode, baseline_scores=None):
    identifier = plan["id_column"]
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

    candidate = model_spec["family"]
    models = {candidate: build_model(plan, model_spec, features)}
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
    return metrics, demo_models, oof_tables
