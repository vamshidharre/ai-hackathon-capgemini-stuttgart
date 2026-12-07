"""Duplicate-grouped cross-validation, Optuna tuning, 1-fold profiler guard, and post-hoc threshold tuning."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from automl_runtime.postprocessing import (
    DampedWeightEstimator,
    PostHocDecisionClassifier,
    SafeHGBClassifier,
    fit_decision_rule_lofo,
    string_object_matrix,
)
from automl_runtime.preprocessing import PrepareFeatures, category_codes
from baseline.baseline_model import build_pipeline as build_official_tree
from orchestrator.config import (
    CV_FOLDS,
    HGB_PARAMS,
    LIGHTGBM_PARAMS,
    LOGREG_PARAMS,
    MIN_GATE_SUPPORT,
    OPTUNA_DEFAULT_TIMEOUT,
    SEED,
)
from orchestrator.tools.evaluate import (
    bbc_cv_estimate,
    classification_scores,
    reference_plan,
    summarize_scores,
)


def build_logreg(params: dict) -> Pipeline:
    cat_pipe = Pipeline([
        ("to_str", FunctionTransformer(string_object_matrix)),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)),
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler(with_mean=False)),
    ])
    pre = ColumnTransformer([
        ("cat", cat_pipe, make_column_selector(dtype_include="category")),
        ("num", num_pipe, make_column_selector(dtype_exclude="category")),
    ])
    return Pipeline([
        ("encoding", pre),
        ("logreg", LogisticRegression(**params)),
    ])


def build_model(plan: dict, model_spec: dict, features=None, profile=None) -> Pipeline:
    transforms = {column: spec["transform"] for column, spec in plan["columns"].items()}
    steps = [("features", PrepareFeatures(transforms, plan.get("derived")))]
    family = model_spec["family"]
    imbalance = model_spec.get("imbalance", "balanced")

    # Scale thread count down on tiny tables to avoid OpenMP spin-wait overhead
    small_table = features is not None and len(features) < 2000
    if family == "lightgbm":
        params = dict(model_spec["params"])
        if small_table:
            params["n_jobs"] = min(int(params.get("n_jobs") or 2), 2)
        if imbalance == "sqrt_balanced":
            params["class_weight"] = None
            classifier = DampedWeightEstimator(LGBMClassifier(**params))
        else:
            classifier = LGBMClassifier(**params)
    elif family == "hist_gradient_boosting":
        hgb = SafeHGBClassifier(model_spec["params"])
        classifier = DampedWeightEstimator(hgb) if imbalance == "sqrt_balanced" else hgb
    elif family == "blend":
        lgbm_p = dict(model_spec.get("lgbm_params") or LIGHTGBM_PARAMS)
        hgb_p = dict(model_spec.get("hgb_params") or HGB_PARAMS)
        if small_table:
            lgbm_p["n_jobs"] = min(int(lgbm_p.get("n_jobs") or 2), 2)
            hgb_p["max_iter"] = min(int(hgb_p.get("max_iter", 300)), 150)
        if imbalance == "none":
            lgbm_p["class_weight"] = None
            hgb_p["class_weight"] = None
            lgbm_est = LGBMClassifier(**lgbm_p)
            hgb_est = SafeHGBClassifier(hgb_p)
        elif imbalance == "sqrt_balanced":
            lgbm_p["class_weight"] = None
            hgb_p["class_weight"] = None
            lgbm_est = DampedWeightEstimator(LGBMClassifier(**lgbm_p))
            hgb_est = DampedWeightEstimator(SafeHGBClassifier(hgb_p))
        else:
            lgbm_p["class_weight"] = "balanced"
            hgb_p["class_weight"] = "balanced"
            lgbm_est = LGBMClassifier(**lgbm_p)
            hgb_est = SafeHGBClassifier(hgb_p)
        classifier = VotingClassifier([("lightgbm", lgbm_est), ("hgb", hgb_est)], voting="soft")
    elif family == "logistic_regression":
        lr_p = dict(LOGREG_PARAMS)
        lr_p.update(model_spec.get("params") or {})
        if imbalance == "sqrt_balanced":
            lr_p["class_weight"] = None
            classifier = DampedWeightEstimator(build_logreg(lr_p))
        else:
            lr_p["class_weight"] = "balanced" if imbalance == "balanced" else None
            classifier = build_logreg(lr_p)
    elif family == "decision_tree":
        prepared = steps[0][1].fit_transform(features)
        return Pipeline([*steps, *build_official_tree(prepared).steps])
    elif family == "dummy":
        return DummyClassifier(strategy="most_frequent")
    else:
        category_encoding = Pipeline([
            ("codes", FunctionTransformer(category_codes)),
            ("missing", SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True)),
        ])
        steps.append(("encoding", ColumnTransformer(
            [("categories", category_encoding, make_column_selector(dtype_include="category"))],
            remainder=SimpleImputer(strategy="constant", fill_value=-1),
        )))
        dt_p = dict(model_spec["params"])
        if imbalance == "sqrt_balanced":
            dt_p["class_weight"] = None
            classifier = DampedWeightEstimator(DecisionTreeClassifier(**dt_p))
        else:
            classifier = DecisionTreeClassifier(**dt_p)
    return Pipeline([*steps, ("classifier", classifier)])


def feature_row_groups(features: pd.DataFrame, identifier: str | None) -> pd.Series:
    group_features = features.drop(columns=identifier) if identifier is not None and identifier in features else features
    if group_features.shape[1] == 0:
        return pd.Series(np.arange(len(features)), index=features.index)
    return pd.util.hash_pandas_object(group_features, index=False)


def grouped_splits(features: pd.DataFrame, labels: pd.Series, identifier: str | None, mode: str):
    """Duplicate-grouped StratifiedGroupKFold preserving k=CV_FOLDS on larger tables even with 2-4 row rare classes."""
    groups = feature_row_groups(features, identifier)
    train_support = labels.value_counts()
    max_possible = min(CV_FOLDS, int(groups.nunique()))
    if len(labels) >= 250 and int(train_support.min()) >= 2 and max_possible >= CV_FOLDS:
        candidate_k = CV_FOLDS
    else:
        candidate_k = min(max_possible, int(train_support.min()))

    if candidate_k < 2:
        raise ValueError("Grouped validation requires at least two splits")

    for k in range(candidate_k, 1, -1):
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
        splits = list(splitter.split(features, labels, groups))
        if all(labels.iloc[tr].nunique() >= 2 and len(va) > 0 for tr, va in splits):
            if mode == "demo":
                splits = splits[:1]
            return k, splits
    raise ValueError("Unable to construct valid duplicate-grouped cross-validation splits")


def guard_profiler_plan(
    features: pd.DataFrame,
    labels: pd.Series,
    llm_plan: dict,
    det_plan: dict,
    identifier: str | None,
    max_drop: float = 0.005,
) -> tuple[dict, dict | None]:
    """1-fold empirical rollback guard: revert noisy LLM feature overrides while keeping leakage drops."""
    if llm_plan.get("agent") != "llm":
        return llm_plan, None
    same_cols = llm_plan["columns"] == det_plan["columns"]
    same_derived = (llm_plan.get("derived") or {}) == (det_plan.get("derived") or {})
    if same_cols and same_derived:
        return llm_plan, None

    _, one_fold = grouped_splits(features, labels, identifier, "demo")
    tr, va = one_fold[0]
    probe_spec = {
        "family": "lightgbm",
        "imbalance": "balanced",
        "params": {**LIGHTGBM_PARAMS, "n_estimators": 100, "learning_rate": 0.08},
    }
    present = sorted(set(labels.iloc[va]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        det_est = build_model(det_plan, probe_spec).fit(features.iloc[tr], labels.iloc[tr])
        llm_est = build_model(llm_plan, probe_spec).fit(features.iloc[tr], labels.iloc[tr])
    det_f1 = float(f1_score(labels.iloc[va], det_est.predict(features.iloc[va]), labels=present, average="macro", zero_division=0))
    llm_f1 = float(f1_score(labels.iloc[va], llm_est.predict(features.iloc[va]), labels=present, average="macro", zero_division=0))
    delta = llm_f1 - det_f1
    guard_info = {"probe_det_macro_f1": round(det_f1, 4), "probe_llm_macro_f1": round(llm_f1, 4), "delta": round(delta, 4)}
    if delta < -max_drop:
        reverted = {
            **det_plan,
            "agent": "llm",
            "suspected_leakage": llm_plan.get("suspected_leakage", []),
            "excluded_leakage": llm_plan.get("excluded_leakage", {}),
            "rejected": [
                *llm_plan.get("rejected", []),
                f"1-fold guard reverted feature overrides ({llm_f1:.4f} vs deterministic {det_f1:.4f})",
            ],
        }
        guard_info["reverted"] = True
        return reverted, guard_info
    guard_info["reverted"] = False
    return llm_plan, guard_info


def tune_lightgbm_optuna(
    features: pd.DataFrame,
    labels: pd.Series,
    plan: dict,
    base_params: dict,
    imbalance: str,
    timeout_seconds: int = OPTUNA_DEFAULT_TIMEOUT,
) -> tuple[dict, dict]:
    """Optional time-bounded Optuna TPE tuning strictly inside an inner split of the training set."""
    try:
        import optuna
    except ImportError:
        return base_params, {"tuned": False, "reason": "optuna not installed"}

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _, inner = grouped_splits(features, labels, plan.get("id_column"), "demo")
    tr, va = inner[0]
    X_tr, y_tr = features.iloc[tr], labels.iloc[tr]
    X_va, y_va = features.iloc[va], labels.iloc[va]
    present = sorted(set(y_va))

    base_spec = {"family": "lightgbm", "imbalance": imbalance, "params": dict(base_params)}
    base_est = build_model(plan, base_spec).fit(X_tr, y_tr)
    base_score = float(f1_score(y_va, base_est.predict(X_va), labels=present, average="macro", zero_division=0))

    def objective(trial) -> float:
        cand_params = {
            **base_params,
            "num_leaves": trial.suggest_int("num_leaves", 15, 95),
            "min_child_samples": trial.suggest_int("min_child_samples", 3, 40),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        est = build_model(plan, {"family": "lightgbm", "imbalance": imbalance, "params": cand_params}).fit(X_tr, y_tr)
        return float(f1_score(y_va, est.predict(X_va), labels=present, average="macro", zero_division=0))

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=8, timeout=timeout_seconds)

    if study.best_value > base_score + 0.002:
        tuned = {**base_params, **study.best_params, "subsample_freq": 1}
        return tuned, {
            "tuned": True,
            "trials": len(study.trials),
            "base_macro_f1": round(base_score, 4),
            "best_macro_f1": round(float(study.best_value), 4),
        }
    return base_params, {
        "tuned": False,
        "trials": len(study.trials),
        "base_macro_f1": round(base_score, 4),
        "best_macro_f1": round(float(study.best_value), 4),
    }


def cross_validate(
    features: pd.DataFrame,
    labels: pd.Series,
    profile: dict,
    plan: dict,
    model_spec: dict,
    mode: str,
    baseline_scores: dict | None = None,
    comparisons: tuple = (),
    folds=None,
):
    identifier = plan["id_column"]
    train_support = labels.value_counts()
    n_splits, splits = folds or grouped_splits(features, labels, identifier, mode)
    groups = feature_row_groups(features, identifier)
    candidate = model_spec["family"]

    effective_spec = dict(model_spec)
    tuning_summary = None
    if effective_spec.get("tune") and mode == "full" and candidate in {"lightgbm", "blend"}:
        base_lgbm = dict(effective_spec["params"] if candidate == "lightgbm" else LIGHTGBM_PARAMS)
        tuned_p, tuning_summary = tune_lightgbm_optuna(
            features, labels, plan, base_lgbm, effective_spec.get("imbalance", "balanced"),
        )
        if candidate == "lightgbm":
            effective_spec["params"] = tuned_p
        else:
            effective_spec["lgbm_params"] = tuned_p

    models = {
        spec["family"]: build_model(plan, spec, features, profile) for spec in (effective_spec, *comparisons)
    }
    if baseline_scores is None:
        baseline_plan = reference_plan(profile, identifier, plan.get("excluded_leakage"))
        for name in ("dummy", "decision_tree"):
            models[name] = build_model(baseline_plan, {"family": name}, features)

    metrics: dict = {
        "mode": mode,
        "splitter": "StratifiedGroupKFold",
        "n_splits": n_splits,
        "folds_evaluated": len(splits),
        "candidate": candidate,
        "candidate_imbalance": effective_spec.get("imbalance", "balanced"),
        "models": {},
    }
    if tuning_summary is not None:
        metrics["optuna"] = tuning_summary

    validation_indices = np.sort(np.concatenate([test for _, test in splits]))
    sorted_classes = np.asarray(sorted(train_support.index))
    demo_models, oof_tables, oof_preds_for_bbc = {}, {}, {}
    probability_columns = [f"probability:{label}" for label in sorted_classes]

    for name, model in models.items():
        out_of_fold = np.empty(len(labels), dtype=object)
        fold_scores, oof_folds = [], []
        for fold, (train, validation) in enumerate(splits, start=1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    from threadpoolctl import threadpool_limits
                    with threadpool_limits(limits=4):
                        estimator = clone(model).fit(features.iloc[train], labels.iloc[train])
                        validation_features = features.iloc[validation]
                        probabilities = estimator.predict_proba(validation_features)
                except ImportError:
                    estimator = clone(model).fit(features.iloc[train], labels.iloc[train])
                    validation_features = features.iloc[validation]
                    probabilities = estimator.predict_proba(validation_features)
            truth = labels.iloc[validation]
            classes = estimator.classes_
            predictions = classes[probabilities.argmax(axis=1)]
            details = pd.DataFrame(
                probabilities,
                index=truth.index,
                columns=[f"probability:{label}" for label in classes],
            ).reindex(columns=probability_columns, fill_value=0.0)
            details.insert(0, "predicted", predictions)
            details.insert(0, "actual", truth)
            details.insert(0, "fold", fold)
            oof_folds.append(details)
            if mode == "demo":
                demo_models[name] = estimator
            out_of_fold[validation] = predictions
            fold_scores.append(classification_scores(truth, predictions))

        oof_df = pd.concat(oof_folds).sort_index()
        oof_tables[name] = oof_df
        oof_preds_for_bbc[name] = out_of_fold[validation_indices]
        metrics["models"][name] = summarize_scores(
            fold_scores,
            labels.iloc[validation_indices],
            out_of_fold[validation_indices],
            train_support,
            prob_df=oof_df,
        )

    # Optional LOFO post-hoc temperature + class-multiplier threshold tuning
    decision_rule = None
    if effective_spec.get("threshold_tuning") and candidate in oof_tables:
        cand_oof = oof_tables[candidate]
        probs = cand_oof[probability_columns].to_numpy(dtype=np.float64)
        rule = fit_decision_rule_lofo(
            probs,
            cand_oof["actual"].to_numpy(),
            cand_oof["fold"].to_numpy(dtype=np.int64),
            sorted_classes,
            min_support=MIN_GATE_SUPPORT,
        )
        decision_rule = {k: v for k, v in rule.items() if k != "lofo_predictions"}
        metrics["threshold_tuning"] = decision_rule
        if rule["adopted"] and "lofo_predictions" in rule:
            cand_oof = cand_oof.copy()
            cand_oof["predicted"] = rule["lofo_predictions"]
            oof_tables[candidate] = cand_oof
            oof_preds_for_bbc[candidate] = cand_oof["predicted"].to_numpy()
            fold_scores = [
                classification_scores(tbl["actual"], tbl["predicted"])
                for _, tbl in cand_oof.groupby("fold", sort=True)
            ]
            metrics["models"][candidate] = summarize_scores(
                fold_scores, cand_oof["actual"], cand_oof["predicted"], train_support, prob_df=cand_oof,
            )
            if mode == "demo" and candidate in demo_models:
                demo_models[candidate] = PostHocDecisionClassifier.from_prefitted(
                    demo_models[candidate],
                    temperature=rule["temperature"],
                    multipliers=rule["multipliers"],
                )

    if baseline_scores is not None:
        metrics["models"].update(baseline_scores)

    if comparisons:
        blend = oof_tables["lightgbm"].copy()
        blend[probability_columns] = (
            blend[probability_columns] + oof_tables["hist_gradient_boosting"][probability_columns]
        ) / 2.0
        blend["predicted"] = sorted_classes[blend[probability_columns].to_numpy().argmax(axis=1)]
        fold_scores = [
            classification_scores(table["actual"], table["predicted"])
            for _, table in blend.groupby("fold", sort=True)
        ]
        metrics["models"]["blend"] = summarize_scores(
            fold_scores, blend["actual"], blend["predicted"], train_support, prob_df=blend,
        )
        oof_preds_for_bbc["blend"] = blend["predicted"].to_numpy()

    bbc = bbc_cv_estimate(
        labels.iloc[validation_indices],
        oof_preds_for_bbc,
        groups=groups.iloc[validation_indices].to_numpy(),
    )
    if bbc:
        metrics["bbc_cv"] = bbc
    effective_spec["decision_rule"] = decision_rule
    return metrics, demo_models, oof_tables
