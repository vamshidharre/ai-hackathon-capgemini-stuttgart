"""Single-column leak scan: how well does ONE column predict the target on its own?

Lookup-table classifier per column (category / 50 quantile bins -> majority class learned on 80 %, scored on
20 %, macro-F1). A column with macro-F1 >= LEAK_F1 is a suspected leak and is hard-dropped by the policy.
~0.1 s per column on 64k rows. Generic; no column names involved.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

LEAK_F1 = 0.90
LEAK_MARGIN = 0.20      # ... and at least this far ahead of the second-best single column
MIN_ROWS_FOR_DROP = 500  # below this the 20 % hold-out is too small for an automatic hard drop
N_BINS = 50
MAX_ROWS = 100_000


def _bucket(s: pd.Series, n_bins: int = N_BINS) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() >= 0.98 and num.nunique() > n_bins:
        try:
            return pd.qcut(num, n_bins, duplicates="drop").astype(str).fillna("__nan__")
        except ValueError:
            pass
    return s.astype(str).fillna("__nan__")


def single_feature_scan(df: pd.DataFrame, target: str, exclude: list[str], seed: int = 42) -> dict[str, float]:
    y = df[target].astype(str)
    keep = y.notna()
    d = df.loc[keep]
    if len(d) > MAX_ROWS:
        d = d.sample(MAX_ROWS, random_state=seed)
    y = d[target].astype(str)
    vc = y.value_counts()
    strat = y if vc.min() >= 2 else None
    tr, va = train_test_split(np.arange(len(d)), test_size=0.2, stratify=strat, random_state=seed)
    major = vc.index[0]
    out: dict[str, float] = {}
    for c in d.columns:
        if c == target or c in exclude:
            continue
        b = _bucket(d[c], max(5, min(N_BINS, len(tr) // 20))).to_numpy()
        lut = pd.DataFrame({"b": b[tr], "y": y.to_numpy()[tr]}).groupby("b")["y"].agg(lambda s: s.value_counts().index[0])
        pred = pd.Series(b[va]).map(lut).fillna(major).to_numpy()
        out[c] = round(float(f1_score(y.to_numpy()[va], pred, average="macro", zero_division=0)), 4)
    return out
