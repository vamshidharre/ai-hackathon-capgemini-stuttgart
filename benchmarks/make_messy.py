"""Deterministic 'messy' tabular classification dataset generator (offline, no deps beyond numpy/pandas).

    python -m benchmarks.make_messy --out DIR [--rows 4000] [--seed 0] [--with-leak]
writes DIR/train.csv, DIR/test_features.csv, DIR/test_labels.csv (row ids keep a string prefix).

What it exercises (each line = one thing the AutoML pipeline must survive without code changes):
  record_uuid      unique string id                     -> must be detected as identifier & dropped
  plant_code       numeric-looking codes '007','012'    -> must stay categorical (leading zeros)
  zip_like         5-digit ints, pure noise, high card  -> numeric, harmless
  amount           float, 20% missing, 1% '?' garbage   -> numeric with coercion + missing flag
  qty              int
  order_date       ISO 'YYYY-MM-DD'                      -> date
  ship_date        German 'DD.MM.YYYY', sentinel 31.12.2099 -> date with non-ISO format + sentinel
  region           categorical, inconsistent case/whitespace
  is_priority      'yes'/'no'/'Y'/'N'/missing            -> categorical bool-ish
  constant_col     single value                          -> dropped (constant)
  mostly_missing   97% missing; presence is informative  -> missing flag carries signal
  free_text        random 3-word strings, ~all unique    -> high-card categorical (noise)
  leak_col         (--with-leak) = target 98% of time    -> profiler/strategist must flag leakage
  label (target)   string labels w/ spaces, unicode, '/', 2 rare classes (~0.8%, ~0.4%)
  ~4% exact duplicate rows
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["Class A", "class-b", "Typ Ü", "x/y route", "rare one", "rare two"]
PRIORS = np.array([0.55, 0.25, 0.12, 0.068, 0.008, 0.004])
WORDS = "alpha beta gamma delta omega sigma kappa lambda zeta theta iota rho".split()


def make_messy(n_rows: int = 4000, seed: int = 0, with_leak: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    k = len(LABELS)
    y = rng.choice(k, size=n_rows, p=PRIORS / PRIORS.sum())
    codes = [f"{i:03d}" for i in (7, 12, 33, 105, 210, 404, 512, 999)]
    # class-conditional distributions (learnable but overlapping)
    code_pref = rng.dirichlet(np.ones(len(codes)) * 0.6, size=k)
    plant = np.array([rng.choice(codes, p=code_pref[c]) for c in y], dtype=object)
    amount = rng.lognormal(mean=3 + 0.5 * y, sigma=0.6)
    lead = rng.normal(loc=5 + 4 * (y % 3) + 10 * (y == 4), scale=2.5).clip(0).round()
    order = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 1000, n_rows), unit="D")
    ship = order + pd.to_timedelta(lead, unit="D")
    region_base = np.array(["North", "South", "East", "West"])
    region = region_base[(y + rng.integers(0, 2, n_rows)) % 4].astype(object)
    region = np.where(rng.random(n_rows) < 0.1, np.char.lower(region.astype(str)) + " ", region)
    prio = np.where(y == 5, "Y", np.where(rng.random(n_rows) < 0.3 + 0.1 * y, "yes", "no")).astype(object)
    prio[rng.random(n_rows) < 0.05] = "N"
    df = pd.DataFrame({
        "record_uuid": [f"rec-{i:06d}-{rng.integers(0, 16**4):04x}" for i in range(n_rows)],
        "plant_code": plant,
        "zip_like": rng.integers(10000, 99999, n_rows),
        "amount": amount.round(2).astype(object),
        "qty": rng.poisson(3 + y, n_rows),
        "order_date": order.strftime("%Y-%m-%d"),
        "ship_date": ship.strftime("%d.%m.%Y"),
        "region": region,
        "is_priority": prio,
        "constant_col": "A",
        "mostly_missing": np.where((y == 3) & (rng.random(n_rows) < 0.4), "flag", None),
        "free_text": [" ".join(rng.choice(WORDS, 3)) + f" #{rng.integers(1e6)}" for _ in range(n_rows)],
    })
    df.loc[rng.random(n_rows) < 0.20, "amount"] = None
    df.loc[rng.random(n_rows) < 0.01, "amount"] = "?"
    df.loc[rng.random(n_rows) < 0.02, "ship_date"] = "31.12.2099"
    df.loc[rng.random(n_rows) < 0.05, "is_priority"] = None
    if with_leak:
        df["leak_col"] = np.where(rng.random(n_rows) < 0.98, np.array(LABELS, dtype=object)[y], "?")
    df["label"] = np.array(LABELS, dtype=object)[y]
    dup = df.sample(frac=0.04, random_state=seed).assign(record_uuid=lambda d: d.record_uuid + "-dup")
    return pd.concat([df, dup], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def write_split(out: Path, n_rows=4000, seed=0, with_leak=False, test_frac=0.2, with_post=False):
    """with_post: adds `final_assigned_team`, a POST-OUTCOME field (filled in after routing, 85 % agrees with the
    label). It is present in train but empty in test (unknown at prediction time). Its single-column score is far
    below the statistical leak threshold, so only its NAME reveals it -> demo for the strategist agent."""
    df = make_messy(n_rows, seed, with_leak)
    if with_post:
        rng0 = np.random.default_rng(seed + 7)
        team = {lab: f"TEAM-{i:02d}" for i, lab in enumerate(LABELS)}
        rnd = np.array([f"TEAM-{i:02d}" for i in rng0.integers(0, len(LABELS), len(df))], dtype=object)
        df.insert(len(df.columns) - 1, "final_assigned_team",
                  np.where(rng0.random(len(df)) < 0.85, df["label"].map(team).to_numpy(), rnd))
    rng = np.random.default_rng(seed + 1)
    is_test = np.zeros(len(df), bool)
    for _, idx in df.groupby("label").indices.items():  # stratified split, >=1 test row per class
        n = max(1, int(round(len(idx) * test_frac)))
        is_test[rng.choice(idx, n, replace=False)] = True
    out.mkdir(parents=True, exist_ok=True)
    df[~is_test].to_csv(out / "train.csv", index=False)
    test_x = df[is_test].drop(columns=["label"])
    if with_post:
        test_x["final_assigned_team"] = None        # not known yet when the prediction is needed
    test_x.to_csv(out / "test_features.csv", index=False)
    df.loc[is_test, ["record_uuid", "label"]].to_csv(out / "test_labels.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-leak", action="store_true")
    a = ap.parse_args()
    d = write_split(a.out, a.rows, a.seed, a.with_leak)
    print(d.shape, d["label"].value_counts().to_dict())
