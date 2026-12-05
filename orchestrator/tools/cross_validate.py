"""Train all estimators on identical splits of duplicate feature groups."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from automl_runtime.preprocessing import PrepareFeatures
from orchestrator.config import CV_FOLDS, SEED
from orchestrator.tools.evaluate import baseline_models, classification_scores, summarize_scores


def build_model(plan, model_spec):
    transforms = {column: spec["transform"] for column, spec in plan["columns"].items()}
    return Pipeline([
        ("features", PrepareFeatures(transforms, plan.get("derived"))),
        ("classifier", LGBMClassifier(**model_spec["params"])),
    ])


def cross_validate(features, labels, profile, plan, model_spec, mode):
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

    baseline_features, baselines = baseline_models(features, profile, identifier)
    models = {
        "lightgbm": (build_model(plan, model_spec), features),
        **{name: (model, baseline_features) for name, model in baselines.items()},
    }
    metrics = {
        "mode": mode,
        "splitter": "StratifiedGroupKFold",
        "n_splits": n_splits,
        "folds_evaluated": len(splits),
        "models": {},
    }
    validation_indices = np.sort(np.concatenate([test for _, test in splits]))
    demo_model = None
    oof_folds = []
    probability_columns = [f"probability:{label}" for label in sorted(train_support.index)]
    for name, (model, model_features) in models.items():
        out_of_fold = np.empty(len(labels), dtype=object)
        fold_scores = []
        for fold, (train, validation) in enumerate(splits, start=1):
            estimator = clone(model).fit(model_features.iloc[train], labels.iloc[train])
            validation_features = model_features.iloc[validation]
            truth = labels.iloc[validation]
            if name == "lightgbm":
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
                    demo_model = estimator
            else:
                predictions = estimator.predict(validation_features)
            out_of_fold[validation] = predictions
            fold_scores.append(classification_scores(truth, predictions))
        metrics["models"][name] = summarize_scores(
            fold_scores, labels.iloc[validation_indices], out_of_fold[validation_indices], train_support,
        )
    oof = pd.concat(oof_folds).sort_index()
    return metrics, demo_model, oof
