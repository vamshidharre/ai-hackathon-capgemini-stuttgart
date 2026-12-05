"""Nested test of per-class probability scaling on saved OOF probabilities (macro-F1)."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

o = pd.read_csv(sys.argv[1])
cols = [c for c in o.columns if c.startswith("probability:")]
classes = np.array([c.split(":", 1)[1] for c in cols])
P = o[cols].to_numpy()
y = o["actual"].to_numpy()
folds = o["fold"].to_numpy()

def macro(mask, w):
    return f1_score(y[mask], classes[(P[mask] * w).argmax(1)], average="macro", labels=classes, zero_division=0)

def fit_weights(mask, rounds=3):
    w = np.ones(len(classes))
    grid = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8]
    for _ in range(rounds):  # coordinate ascent on log-weights
        for k in range(len(classes)):
            best = (macro(mask, w), w[k])
            for g in grid:
                w2 = w.copy(); w2[k] = g
                s = macro(mask, w2)
                if s > best[0] + 1e-9: best = (s, g)
            w[k] = best[1]
    return w

base, tuned = [], []
for f in sorted(set(folds)):
    te = folds == f
    w = fit_weights(~te)
    base.append(macro(te, np.ones(len(classes))))
    tuned.append(macro(te, w))
    print(f"fold {f}: base {base[-1]:.4f} -> scaled {tuned[-1]:.4f}", flush=True)
print(f"mean base {np.mean(base):.4f}  scaled {np.mean(tuned):.4f}  folds improved {sum(t > b for t, b in zip(tuned, base))}/5")
