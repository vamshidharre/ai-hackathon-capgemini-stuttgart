"""Short Optuna study for LightGBM: tune on CV fold 0 (holdout), early stopping, fixed timeout."""
import sys, os, time, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import load, folds, OUT
from features import AutoFeaturizer, FEATURE_SETS
from postproc import macro_f1_fast
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb, optuna

timeout = int(sys.argv[1]) if len(sys.argv) > 1 else 300
df, y_raw = load(); le = LabelEncoder(); y = le.fit_transform(y_raw); K = len(le.classes_)
fz = AutoFeaturizer(**FEATURE_SETS["d_freq"]).fit(df); X = fz.transform(df)
tr, va = folds(df, y)[0]
Xtr, Xva, ytr, yva = X.iloc[tr], X.iloc[va], y[tr], y[va]


def fit_eval(p):
    t = time.time()
    m = lgb.LGBMClassifier(n_estimators=1000, class_weight="balanced", num_threads=2, verbose=-1, random_state=0,
                           subsample_freq=1, **p)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], categorical_feature=fz.categorical_indices_,
          callbacks=[lgb.early_stopping(30, verbose=False)])
    f1 = macro_f1_fast(yva, m.predict_proba(Xva).argmax(1), K)
    return f1, m.best_iteration_, time.time() - t


def objective(trial):
    p = dict(
        learning_rate=trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
        num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 3, 100, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        max_bin=trial.suggest_categorical("max_bin", [63, 127, 255]),
    )
    f1, it, secs = fit_eval(p)
    trial.set_user_attr("best_iter", it); trial.set_user_attr("secs", secs)
    print(f"trial {trial.number} f1={f1:.4f} it={it} {secs:.1f}s {json.dumps(p)}", flush=True)
    return f1


t0 = time.time()
base_f1, base_it, base_secs = fit_eval(dict(learning_rate=0.1, num_leaves=31))
print(f"baseline(lr0.1,leaves31,ES) f1={base_f1:.4f} it={base_it} {base_secs:.1f}s", flush=True)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
study.enqueue_trial(dict(learning_rate=0.1, num_leaves=31, min_child_samples=20, colsample_bytree=1.0,
                         subsample=1.0, reg_lambda=1e-3, max_bin=255))
optuna.logging.set_verbosity(optuna.logging.WARNING)
study.optimize(objective, timeout=timeout)
bt = study.best_trial
print("BEST", json.dumps(dict(f1=bt.value, params=bt.params, best_iter=bt.user_attrs["best_iter"],
      n_trials=len(study.trials), total_secs=time.time() - t0)), flush=True)
json.dump(dict(params=bt.params, best_iter=bt.user_attrs["best_iter"], f1=bt.value),
          open(os.path.join(OUT, "optuna_best.json"), "w"))
