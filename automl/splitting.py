"""CV grouping that mimics how the hidden test set was split (IMPLEMENTATION_PLAN.md D6, §4.2 splitting).

* detect_split_signature(): finds a small column combination ("entity key") whose values were kept on one side
  of the train/test split. Generic: compares how often test rows share a key with train (actual) against a
  simulated random split of the training data (random). On the case data it finds
  wave + sku_activation_date + order_qty + packaging_revision (73 % of test rows are new entities).
* choose_groups(): signature groups if found, else duplicate-row hash groups, else none.
* extra_estimates(): optional second CV pass with duplicate-aware groups (cheapest preset) and a test-mix
  estimate (OOF re-weighted to the test's seen/unseen entity mix). Reporting only, never used for selection.
"""
from __future__ import annotations

import itertools
import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

MAX_CANDIDATE_COLS = 25
MAX_KEY_COLS = 6


def row_hash_groups(X: pd.DataFrame) -> np.ndarray:
    return pd.factorize(pd.util.hash_pandas_object(X, index=False))[0]


def _codes(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> dict[str, np.ndarray]:
    al = pd.concat([train[cols], test[cols]], ignore_index=True)
    return {c: pd.factorize(al[c].astype(str))[0].astype(np.int64) for c in cols}


def _key(codes: dict[str, np.ndarray], cols) -> np.ndarray:
    k = np.zeros(len(next(iter(codes.values()))), dtype=np.int64)
    for c in cols:
        k = pd.factorize(k * (codes[c].max() + 2) + codes[c])[0].astype(np.int64)
    return k


def _overlap(k: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float(np.isin(k[b], np.unique(k[a])).mean()) if len(b) else 0.0


def detect_split_signature(train_X: pd.DataFrame, test_X: pd.DataFrame, y: np.ndarray, exclude: list[str],
                           seed: int = 42, time_limit_s: float = 30.0) -> dict:
    t0 = time.perf_counter()
    cols = [c for c in train_X.columns if c in test_X.columns and c not in set(exclude)]
    n_tr, n_te = len(train_X), len(test_X)
    if not cols or n_te < 20 or n_tr < 100:
        return {"found": False, "reason": "not enough data/columns"}
    codes = _codes(train_X, test_X, cols)
    card = {c: int(codes[c].max() + 1) for c in cols}
    n_all = n_tr + n_te
    cand = [c for c in cols if 10 <= card[c] <= 0.5 * n_all]
    cand = sorted(cand, key=lambda c: -card[c])[:MAX_CANDIDATE_COLS]
    if not cand:
        return {"found": False, "reason": "no candidate columns"}
    TR, TE = np.arange(n_tr), np.arange(n_tr, n_all)
    share = min(0.5, max(0.05, n_te / n_all))
    strat = y if np.bincount(y).min() >= 2 else None
    rtr, rva = train_test_split(TR, test_size=share, stratify=strat, random_state=seed)

    def measure(cmb):
        k = _key(codes, cmb)
        act, rnd = _overlap(k, TR, TE), _overlap(k, rtr, rva)
        return rnd - act, act, rnd

    best = None
    for r in (1, 2, 3):
        for cmb in itertools.combinations(cand, r):
            g, act, rnd = measure(cmb)
            if best is None or g > best[0]:
                best = (g, act, rnd, list(cmb))
            if time.perf_counter() - t0 > time_limit_s:
                break
    gap, act, rnd, key = best
    while len(key) < MAX_KEY_COLS and time.perf_counter() - t0 < time_limit_s:   # greedy extension
        ratio = act / rnd if rnd else 1.0
        trial = [(measure(key + [c]), c) for c in cand if c not in key]
        if not trial:
            break
        (g2, a2, r2), c2 = max(trial, key=lambda t: t[0][2] and (1 - t[0][1] / t[0][2]))
        if r2 and a2 / r2 < 0.9 * ratio:
            gap, act, rnd, key = g2, a2, r2, key + [c2]
        else:
            break
    out = {"key": key, "test_overlap": round(act, 3), "random_overlap": round(rnd, 3),
           "ratio": round(act / rnd, 3) if rnd else None, "gap": round(gap, 3),
           "seconds": round(time.perf_counter() - t0, 1)}
    if not (rnd >= 0.3 and rnd > 0 and act / rnd <= 0.6 and gap >= 0.15):
        return {"found": False, "reason": "no column set separates train/test better than a random split", **out}
    k = _key(codes, key)
    groups = pd.factorize(k[:n_tr])[0]
    sizes = np.bincount(groups)
    if (sizes == 1).sum() >= 0.9 * len(sizes):
        return {"found": False, "reason": "key groups are >= 90 % singletons", **out}
    exact = row_hash_groups(pd.concat([train_X[cols], test_X[cols]], ignore_index=True))
    exact_seen = np.isin(exact[TE], np.unique(exact[TR]))
    key_seen = np.isin(k[TE], np.unique(k[TR]))
    out["test_strata"] = {"exact_seen": round(float(exact_seen.mean()), 3),
                          "key_seen": round(float((key_seen & ~exact_seen).mean()), 3),
                          "unseen": round(float((~key_seen).mean()), 3)}
    out["found"] = True
    out["_groups"] = groups
    out["_key_codes"] = k
    return out


def choose_groups(X: pd.DataFrame, y: np.ndarray, test: pd.DataFrame | None, profile, exclude: list) -> tuple:
    """Returns (groups or None, info). info is JSON-safe (private arrays removed)."""
    exclude = [c for c in exclude if c]
    feat = [c for c in X.columns if c not in set(exclude)]
    info: dict = {"scheme": "none"}
    if test is not None:
        sig = detect_split_signature(X[feat], test, y, exclude=[], seed=42)
        info["signature"] = {k: v for k, v in sig.items() if not k.startswith("_")}
        if sig.get("found"):
            info["scheme"] = "split_signature"
            info["_key_codes"] = sig["_key_codes"]
            return sig["_groups"], info
    if profile.n_duplicate_feature_rows > 0:
        info["scheme"] = "row_hash"
        return row_hash_groups(X[feat]), info
    return None, info


def extra_estimates(data, result, art, test: pd.DataFrame | None, split_info: dict, budget, seed: int, n_jobs: int,
                    log: Callable[..., None] = lambda *a, **k: None) -> dict:
    """dup-aware CV of the cheapest preset + test-mix estimate, only if the main CV used signature groups and
    the remaining budget allows it. Returns JSON-safe fields for metrics.json."""
    from . import trainer
    from .budget import pick_threads
    from .evaluator import compute_metrics
    out: dict = {}
    key_codes = split_info.pop("_key_codes", None)
    if split_info.get("scheme") != "split_signature":
        out["dup_aware_macro_f1"] = round(result.oof_metrics.macro_f1, 4)
        return out
    p2 = next((c for c in result.candidates if c.model.startswith("lgbm_p2") and c.status == "ok"), None)
    est = (p2.fit_seconds if p2 else result.train_seconds / 3) * 1.1
    if budget.remaining_for("train") < 2 * est + 30:
        log("budget", name="dup_aware_pass", decision="skip", est_s=round(est), left_s=round(budget.remaining()))
        out["dup_aware_macro_f1"] = None
        return out
    X, y, K = data.X, data.y, len(data.labels)
    feat = [c for c in X.columns if c != data.id_column]
    d2 = trainer.TrainData(X=X, y=y, labels=data.labels, groups=row_hash_groups(X[feat]), target=data.target,
                           id_column=data.id_column, group_scheme="row_hash")
    splits, _ = trainer.make_splits(d2, result.n_splits, seed)
    threads = pick_threads(n_jobs)
    fit = lambda A, b: trainer.fit_estimator("lgbm_p2", A, b, seed, threads)  # noqa: E731
    oof, _, secs = trainer.cv_oof(fit, art.Xf, y, splits, K)
    m = compute_metrics(y, oof.argmax(1), with_confusion=False)
    out["dup_aware_macro_f1"] = round(m.macro_f1, 4)
    out["dup_aware_balanced_accuracy"] = round(m.balanced_accuracy, 4)
    out["dup_aware_model"] = "lgbm_p2"
    log("metric", name="dup_aware_pass", macro_f1=out["dup_aware_macro_f1"], seconds=round(sum(secs), 1))
    strata = (split_info.get("signature") or {}).get("test_strata")
    if strata and key_codes is not None:
        n = len(y)
        k_tr = key_codes[:n]
        seen = np.zeros(n, dtype=bool)
        for tr, va in splits:
            seen[va] = np.isin(k_tr[va], np.unique(k_tr[tr]))
        p_seen = strata["exact_seen"] + strata["key_seen"]
        w = np.where(seen, p_seen / max(seen.mean(), 1e-9), (1 - p_seen) / max((~seen).mean(), 1e-9))
        pred = oof.argmax(1)
        out["test_mix_estimate"] = {
            "macro_f1": round(float(f1_score(y, pred, average="macro", sample_weight=w, zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, pred, sample_weight=w)), 4),
            "note": "estimate: dup-aware OOF of lgbm_p2 re-weighted to the test share of seen/unseen entities",
        }
    return out
