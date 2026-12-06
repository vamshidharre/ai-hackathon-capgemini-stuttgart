"""How representative are the duplicate-grouped folds of the organisers' test split? No training.

Usage: python experiments/toward_999/test_mix_check.py <repo> <run id with oof_predictions.csv>
The organisers describe a "group-aware" split by SKU-wave. Rows that share assortment_wave_id, sku_activation_date,
wave_order_qty and packaging_revision_no ("SKU-wave key") were mostly kept on one side of train/test. Our folds only keep
exact duplicate rows together, so a validation row usually has SKU-wave mates in its training folds; a test row usually has not.
"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score

REPO, RUN = Path(sys.argv[1]), sys.argv[2]
KEY = ["assortment_wave_id", "sku_activation_date", "wave_order_qty", "packaging_revision_no"]
t = pd.read_csv(REPO / "data/train.csv", low_memory=False); x = pd.read_csv(REPO / "data/test_features.csv", low_memory=False)
o = pd.read_csv(REPO / "runs" / RUN / "oof_predictions.csv").set_index("source_index").sort_index()
kt = pd.util.hash_pandas_object(t[KEY].astype("string"), index=False); kx = pd.util.hash_pandas_object(x[KEY].astype("string"), index=False)
test_seen = float(kx.isin(set(kt)).mean())
seen = pd.Series(False, index=t.index)
for k in sorted(o.fold.unique()):
    va = (o.fold == k).to_numpy(); seen[va] = kt[va].isin(set(kt[~va])).to_numpy()
err = (o.actual != o.predicted).to_numpy()
print(f"test rows whose SKU-wave key occurs in train: {test_seen:.3f}")
print(f"validation rows whose SKU-wave key occurs in their training folds: {seen.mean():.3f}")
for name, m in [("key seen in training folds", seen.to_numpy()), ("key NOT seen", ~seen.to_numpy())]:
    print(f"{name}: {int(m.sum()):,} rows, {int(err[m].sum())} errors, accuracy {1 - err[m].mean():.4f}, "
          f"macro-F1 {f1_score(o.actual[m], o.predicted[m], average='macro'):.4f}")
w = pd.Series(seen.map({True: test_seen / seen.mean(), False: (1 - test_seen) / (1 - seen.mean())}).to_numpy())
acc = float((w * ~err).sum() / w.sum())
f1 = float(f1_score(o.actual, o.predicted, average="macro", sample_weight=w.to_numpy()))
print(f"re-weighted to the test mix: accuracy about {acc:.4f}, macro-F1 about {f1:.3f} (estimate, test labels are hidden)")
