"""Single-column leakage probe: for each column, predict target by per-value majority learned on a 50% split,
score balanced accuracy on the other 50% (unseen values -> global majority). High score from ONE column = suspected leak."""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
path, target = sys.argv[1], sys.argv[2]
t = time.perf_counter()
df = pd.read_csv(path, dtype=str)
y = df.pop(target); rng = np.random.default_rng(0); m = rng.random(len(df)) < 0.5
maj = y[m].mode()[0]; res = {}
for c in df.columns:
    x = df[c].fillna("<NA>")
    if x[m].nunique() > 0.5 * m.sum():       # near-unique -> identifier, skip (handled by id detection)
        res[c] = None; continue
    lut = pd.DataFrame({"x": x[m], "y": y[m]}).groupby("x")["y"].agg(lambda s: s.mode()[0])
    pred = x[~m].map(lut).fillna(maj)
    res[c] = round(balanced_accuracy_score(y[~m], pred), 3)
top = sorted(((v, k) for k, v in res.items() if v is not None), reverse=True)[:4]
print(path.split("/")[-2], "top single-column bal.acc:", top, f"({time.perf_counter()-t:.1f}s)")
