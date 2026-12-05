"""Our model evaluated EXACTLY like the organiser's baseline/baseline_model.py: stratified random 80/20 split,
random_state=42, macro-F1 / balanced accuracy / weighted-F1 / accuracy on the 20 % (duplicates NOT excluded).
Measured 2026-12-05: ours mean(P2,P1) macro-F1 0.9655, bal.acc 0.9683, acc 0.9959 vs organiser DecisionTree 0.9467 / 0.9326 / 0.9880.
    python scripts/score_like_baseline.py      (repo root, data in ./data)
"""
import sys, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from automl_runtime import AutoFeatures
from automl import trainer
df = pd.read_csv("data/data/train.csv", dtype=str, keep_default_na=True)
y_raw = df["contact"].astype(str); X = df.drop(columns=["row_id", "contact"])
X_tr, X_va, y_tr, y_va = train_test_split(X, y_raw, test_size=0.20, stratify=y_raw, random_state=42)
labels = sorted(y_raw.unique()); idx = {l: i for i, l in enumerate(labels)}
ytr, yva = y_tr.map(idx).to_numpy(), y_va.map(idx).to_numpy()
drops = ("onboarding_mode_code", "buyer_review_code", "catalog_source_channel", "units_per_pack")  # our profiler's hard drops
f = AutoFeatures(drop_columns=drops).fit(X_tr); A, B = f.transform(X_tr), f.transform(X_va)
def rep(name, p):
    print(f"{name:42s} macro-F1={f1_score(yva, p, average='macro'):.4f}  bal.acc={balanced_accuracy_score(yva, p):.4f}  "
          f"weighted-F1={f1_score(yva, p, average='weighted'):.4f}  acc={accuracy_score(yva, p):.4f}", flush=True)
t = time.perf_counter()
p2 = trainer.fit_estimator("lgbm_p2", A, ytr, 42, 4); p1 = trainer.fit_estimator("lgbm_p1", A, ytr, 42, 4)
P2, P1 = p2.predict_proba(B), p1.predict_proba(B)
rep("Ours: mean(P2, P1)  [our final model]", ((P2 + P1) / 2).argmax(1))
rep("Ours: P2 alone", P2.argmax(1)); rep("Ours: P1 alone", P1.argmax(1))
print(f"(training both on 80 %: {time.perf_counter()-t:.0f} s)")
# their DecisionTree, on our features, for reference on the same split
dt = DecisionTreeClassifier(max_depth=20, random_state=42).fit(A, ytr)
rep("DecisionTree(depth 20) on our features", dt.predict(B))
