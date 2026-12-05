"""Per-class probability scaling + OOF ensembling, evaluated honestly (nested over CV folds)."""
import sys, os, json, itertools, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import load, folds, OUT
from sklearn.preprocessing import LabelEncoder


def macro_f1_fast(y, pred, K):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    present = (cm.sum(1) + cm.sum(0)) > 0
    return f1[present].mean()


def bal_acc_fast(y, pred, K):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    return rec[cm.sum(1) > 0].mean()


def fit_class_scaling(P, y, K, grid=None, passes=3):
    """Coordinate ascent on log-grid multipliers w_k to maximise macro-F1 of argmax(P * w)."""
    grid = np.exp(np.linspace(np.log(0.2), np.log(5.0), 21)) if grid is None else grid
    w = np.ones(K); logP = np.log(np.clip(P, 1e-12, None))
    best = macro_f1_fast(y, (logP + np.log(w)).argmax(1), K)
    for _ in range(passes):
        improved = False
        for k in range(K):
            cur = w[k]
            for g in grid:
                w[k] = g
                s = macro_f1_fast(y, (logP + np.log(w)).argmax(1), K)
                if s > best + 1e-9:
                    best, cur, improved = s, g, True
            w[k] = cur
        if not improved:
            break
    return w, best


def nested_eval_scaling(P, y, K, fold_list):
    pred = np.zeros(len(y), int)
    for tr, va in fold_list:
        w, _ = fit_class_scaling(P[tr], y[tr], K)
        pred[va] = (P[va] * w).argmax(1)
    return macro_f1_fast(y, pred, K), bal_acc_fast(y, pred, K)


def fit_ens_weights(Ps, y, K, step=0.1):
    best, bw = -1, None
    m = len(Ps)
    for combo in itertools.product(np.arange(0, 1 + 1e-9, step), repeat=m - 1):
        if sum(combo) > 1 + 1e-9:
            continue
        wts = list(combo) + [1 - sum(combo)]
        P = sum(w * p for w, p in zip(wts, Ps))
        s = macro_f1_fast(y, P.argmax(1), K)
        if s > best:
            best, bw = s, wts
    return np.array(bw), best


if __name__ == "__main__":
    tags = sys.argv[1:]
    df, y_raw = load(); le = LabelEncoder(); y = le.fit_transform(y_raw); K = len(le.classes_)
    fl = folds(df, y)
    Ps = [np.load(os.path.join(OUT, f"{t}.npz"))["oof"].astype(np.float64) for t in tags]
    res = {}
    for t, P in zip(tags, Ps):
        t0 = time.time()
        base = (macro_f1_fast(y, P.argmax(1), K), bal_acc_fast(y, P.argmax(1), K))
        w, insample = fit_class_scaling(P, y, K)
        nested = nested_eval_scaling(P, y, K, fl)
        res[t] = dict(base_f1=base[0], base_ba=base[1], scaled_insample_f1=insample,
                      scaled_nested_f1=nested[0], scaled_nested_ba=nested[1], secs=time.time() - t0,
                      w=np.round(w, 2).tolist())
        print(t, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[t].items()}), flush=True)
    if len(Ps) >= 2:
        for r in range(2, len(Ps) + 1):
            for idx in itertools.combinations(range(len(Ps)), r):
                sub = [Ps[i] for i in idx]; name = "+".join(tags[i] for i in idx)
                Pm = sum(sub) / len(sub)
                avg = macro_f1_fast(y, Pm.argmax(1), K)
                # nested: weights + scaling fitted on 4 folds, applied to the 5th
                pred_w = np.zeros(len(y), int); pred_ws = np.zeros(len(y), int); pred_as = np.zeros(len(y), int)
                for tr, va in fl:
                    bw, _ = fit_ens_weights([p[tr] for p in sub], y[tr], K)
                    Pw = sum(w * p for w, p in zip(bw, sub))
                    pred_w[va] = Pw[va].argmax(1)
                    ws, _ = fit_class_scaling(Pw[tr], y[tr], K)
                    pred_ws[va] = (Pw[va] * ws).argmax(1)
                    wa, _ = fit_class_scaling(Pm[tr], y[tr], K)
                    pred_as[va] = (Pm[va] * wa).argmax(1)
                out = dict(avg_f1=avg, avg_ba=bal_acc_fast(y, Pm.argmax(1), K),
                           avg_scaled_nested_f1=macro_f1_fast(y, pred_as, K),
                           avg_scaled_nested_ba=bal_acc_fast(y, pred_as, K),
                           weighted_nested_f1=macro_f1_fast(y, pred_w, K),
                           weighted_scaled_nested_f1=macro_f1_fast(y, pred_ws, K),
                           weighted_scaled_nested_ba=bal_acc_fast(y, pred_ws, K))
                print("ENS", name, json.dumps({k: round(v, 4) for k, v in out.items()}), flush=True)
