"""Prototype driver: dataset -> (simple) model -> packaged project -> isolated pytest -> official scorer.
Stands in for profiler/strategist/trainer; the point is to prove the PACKAGER contract."""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from automl_runtime import AutoFeatures, AutoMLModel
from automl.packager import build_project
from benchmarks.testbed import load

EVALUATE = Path("/tmp/claude-0/s/740109407822/scratchpad/data/baseline/evaluate.py")


def scores(y, p, labels):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    cm = confusion_matrix(y, p, labels=labels)
    fp = cm.sum(0) - np.diag(cm); tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    return {"macro_f1": f1_score(y, p, average="macro"), "balanced_accuracy": balanced_accuracy_score(y, p),
            "weighted_f1": f1_score(y, p, average="weighted"), "accuracy": accuracy_score(y, p),
            "per_class": {str(c): {"precision": pr[i], "recall": rc[i], "f1": f1[i], "support": int(sup[i])} for i, c in enumerate(labels)},
            "fpr": {str(c): float(fp[i] / (fp[i] + tn[i])) for i, c in enumerate(labels)}}


def make_pipe(n):
    small = n < 2000
    est = LGBMClassifier(n_estimators=200 if small else 400, learning_rate=0.05, num_leaves=15 if small else 63,
                         min_child_samples=5 if small else 20, class_weight="balanced", num_threads=2,
                         verbose=-1, random_state=42, deterministic=True, force_row_wise=True)
    return Pipeline([("features", AutoFeatures()), ("model", est)])


def main(name, out_root):
    t0 = time.perf_counter()
    ds = load(name)
    df = pd.read_csv(ds.train_csv, dtype=str, keep_default_na=True)
    test = pd.read_csv(ds.test_csv, dtype=str, keep_default_na=True)
    y = df[ds.target].astype(str); X = df.drop(columns=[ds.target] + ([ds.id_column] if ds.id_column else []))
    labels = sorted(y.unique())
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    pipe = make_pipe(len(df)).fit(Xtr, ytr); m = scores(yva, pipe.predict(Xva), labels)
    feats = AutoFeatures().fit(Xtr)
    dt = DecisionTreeClassifier(max_depth=20, random_state=42).fit(np.nan_to_num(feats.transform(Xtr), nan=-999), ytr)
    base = [{"name": "dummy_most_frequent", "macro_f1": f1_score(yva, DummyClassifier().fit(Xtr, ytr).predict(Xva), average="macro")},
            {"name": "decision_tree_d20", "macro_f1": f1_score(yva, dt.predict(np.nan_to_num(feats.transform(Xva), nan=-999)), average="macro")}]
    t_cv = time.perf_counter() - t0
    full = make_pipe(len(df)).fit(X, y)
    model = AutoMLModel(full, full.classes_, list(full.named_steps["features"].kinds_), target=ds.target,
                        id_column=ds.id_column, ignored_columns=list(full.named_steps['features'].dropped_), metadata={"dataset": name})
    t_train = time.perf_counter() - t0
    vc = y.value_counts()
    metrics = {
        "schema_version": "1.0", "dataset": name, "task_type": "binary" if len(labels) == 2 else "multiclass",
        "target": ds.target, "classes": labels, "primary_metric": "macro_f1",
        "cv": {"scheme": "stratified_holdout_20pct (prototype)", "n_splits": 1, **{k: float(m[k]) for k in ["macro_f1", "balanced_accuracy", "weighted_f1", "accuracy"]}},
        "per_class": m["per_class"], "fpr": m["fpr"], "baselines": base,
        "model_summary": "LightGBM(class_weight=balanced) on AutoFeatures",
        "data": {"n_rows": len(df), "n_columns": df.shape[1], "n_duplicate_rows": int(X.duplicated().sum()), "class_counts": {str(k): int(v) for k, v in vc.items()}},
        "runtime": {"total_s": t_train, "cv_s": t_cv}, "llm": {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "fallback_used": True, "provider": None},
        "decisions": [{"agent": "policy", "decision": "default strategy", "reason": "prototype run without LLM"}],
        "limitations": [], "seed": 42, "python_version": sys.version.split()[0],
    }
    rep = build_project(model, Path(out_root) / name, metrics=metrics, train_df=df, test_df=test,
                        run_info={"run_id": f"proto-{name}"})
    rep.update({"dataset": name, "holdout_macro_f1": round(m["macro_f1"], 4), "holdout_bal_acc": round(m["balanced_accuracy"], 4),
                "dt_macro_f1": round(base[1]["macro_f1"], 4), "dummy_macro_f1": round(base[0]["macro_f1"], 4),
                "train_s": round(t_train, 1), "total_s": round(time.perf_counter() - t0, 1)})
    if ds.labels_csv:  # score submission with the OFFICIAL stdlib scorer (columns renamed to row_id,contact)
        sub = pd.read_csv(Path(rep["out_dir"]) / "submission.csv", dtype=str)
        lab = pd.read_csv(ds.labels_csv, dtype=str)
        tmp = Path(rep["out_dir"]).parent / f".{name}_eval"; tmp.mkdir(exist_ok=True)
        sub.set_axis(["row_id", "contact"], axis=1).to_csv(tmp / "pred.csv", index=False)
        lab.set_axis(["row_id", "contact"], axis=1).to_csv(tmp / "true.csv", index=False)
        r = subprocess.run([sys.executable, "-I", str(EVALUATE), "--y-true", str(tmp / "true.csv"), "--y-pred", str(tmp / "pred.csv"), "--json-out", str(tmp / "m.json")], capture_output=True, text=True)
        rep["official_test_metrics"] = json.loads((tmp / "m.json").read_text()) if r.returncode == 0 else r.stderr[-500:]
    print(json.dumps({k: v for k, v in rep.items() if k != "versions"}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--out", default=str(ROOT / "out"))
    a = ap.parse_args(); main(a.name, a.out)
