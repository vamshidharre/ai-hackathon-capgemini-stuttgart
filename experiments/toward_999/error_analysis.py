"""Step 2 of the accuracy push: error analysis of a run's out-of-fold predictions, WITHOUT training any model.

Usage: python experiments/toward_999/error_analysis.py <repo> <run id with oof_predictions.csv>

1. Error count, confusion pairs, errors per fold.
2. For the largest confusions: which single columns / date gaps separate the two classes (balanced accuracy of a
   per-value majority lookup between the two classes, fitted on the other folds and scored on the held-out fold).
3. Twins: for every error row, training rows of its fold (= rows of the other four folds) that agree on
   distributor_id, assortment_wave_id, product_category_id, buying_office_id and all date columns.
   A twin with a different label is evidence the row is not learnable from these columns (noise).
"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO, RUN = Path(sys.argv[1]), sys.argv[2]
t = pd.read_csv(REPO / "data/train.csv", low_memory=False)
o = pd.read_csv(REPO / "runs" / RUN / "oof_predictions.csv").set_index("source_index").sort_index()
assert len(o) == len(t)
t["fold"], t["pred"] = o["fold"].to_numpy(), o["predicted"].to_numpy()
t["err"] = t["contact"] != t["pred"]
short = lambda s: s.replace("CONTACT_", "")
print(f"rows {len(t):,}  errors {int(t.err.sum())}  accuracy {1 - t.err.mean():.5f}")
print("errors per fold:", t.groupby("fold").err.sum().to_dict())
pairs = t[t.err].groupby(["contact", "pred"]).size().sort_values(ascending=False)
print("top confusions (actual->predicted):", {f"{short(a)}->{short(b)}": int(n) for (a, b), n in pairs.head(12).items()})

DATES = [c for c in t.columns if c.endswith("_date")]
days = {c: (pd.to_datetime(t[c], errors="coerce") - pd.Timestamp("1970-01-01")).dt.days for c in DATES}
F = t.drop(columns=["row_id", "contact", "fold", "pred", "err"]).copy()
for a, b in itertools.combinations(DATES, 2):
    F[f"{a}-{b}"] = days[a] - days[b]
for c in DATES:
    F[c] = days[c]

def lookup_bal_acc(col, mask, y):
    """Leave-fold-out majority lookup on one column between two classes; unseen values -> overall majority."""
    v = F.loc[mask, col].astype("string").fillna("<NA>").to_numpy(); f = t.loc[mask, "fold"].to_numpy()
    pred = np.empty(len(v), dtype=object)
    for k in np.unique(f):
        tr, va = f != k, f == k
        tab = pd.crosstab(v[tr], y[tr]); best = tab.idxmax(axis=1); default = pd.Series(y[tr]).mode()[0]
        pred[va] = pd.Series(v[va]).map(best).fillna(default).to_numpy()
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))

print("\n== what separates the confused classes (single column / date gap, leave-fold-out lookup, balanced acc.)")
for (a, b), n in pairs.head(6).items():
    mask = t.contact.isin([a, b]).to_numpy(); y = t.loc[mask, "contact"].to_numpy()
    scores = sorted(((lookup_bal_acc(c, mask, y), c) for c in F.columns), reverse=True)[:5]
    print(f"{short(a)}->{short(b)} ({n} errors; class sizes {int((y == a).sum())}/{int((y == b).sum())}): "
          + "; ".join(f"{c} {s:.3f}" for s, c in scores))

KEY = ["distributor_id", "assortment_wave_id", "product_category_id", "buying_office_id", *DATES]
k = pd.util.hash_pandas_object(t[KEY].astype("string").fillna("<NA>"), index=False).to_numpy()
t["key"] = k
by_key = {key: g for key, g in t.groupby("key")[["fold", "contact"]]}
rows = []
for i, r in t[t.err].iterrows():
    tw = by_key[r.key]; tw = tw[tw.fold != r.fold]
    same, diff = int((tw.contact == r.contact).sum()), int((tw.contact != r.contact).sum())
    maj = tw.contact.mode()[0] if len(tw) else None
    rows.append({"same": same, "diff": diff, "twin_majority_is_actual": maj == r.contact if maj else None,
                 "twin_majority_is_pred": maj == r.pred if maj else None, "pair": f"{short(r.contact)}->{short(r.pred)}"})
e = pd.DataFrame(rows, index=t.index[t.err])
cat = np.select([(e.same == 0) & (e["diff"] == 0), (e.same > 0) & (e["diff"] == 0), (e.same == 0) & (e["diff"] > 0)],
                ["no twin in training", "twins agree with the true label", "twins ONLY with another label"],
                "twins with both labels")
e["cat"] = cat
print("\n== twins of the error rows in their training folds (same distributor, wave, category, office, all dates)")
print(e.cat.value_counts().to_dict())
mixed = e[e.cat == "twins with both labels"]
print("mixed twins: twin majority = true label:", int(mixed.twin_majority_is_actual.sum()),
      "| twin majority = another label:", int((~mixed.twin_majority_is_actual.astype(bool)).sum()))
conflict = e[(e.cat == "twins ONLY with another label") | ((e.cat == "twins with both labels") & ~e.twin_majority_is_actual.astype(bool))]
print("of the conflicting ones, model predicted the twins' majority label:", int(conflict.twin_majority_is_pred.sum()), "of", len(conflict))
noise = len(conflict)
print(f"\nNOISE (twins contradict the true label): {noise}  |  rest (no twin or twins support the label): {len(e) - noise}")
print("by confusion pair (noise / total):", {p: f"{int(conflict.pair.eq(p).sum())}/{int(e.pair.eq(p).sum())}" for p in e.pair.value_counts().head(8).index})

# how often does the whole table contradict itself on this key? (label purity of the key, all rows)
g = t.groupby("key").contact.agg(["size", "nunique"])
print(f"\nkey groups: {len(g):,}; groups with >1 label: {int((g['nunique'] > 1).sum())} covering {int(g.loc[g['nunique'] > 1, 'size'].sum()):,} rows")
# leave-fold-out lookup on the key alone: how many rows would a pure memoriser of the key get wrong?
pred = pd.Series(index=t.index, dtype=object)
for kf in sorted(t.fold.unique()):
    tr = t[t.fold != kf]; best = tr.groupby("key").contact.agg(lambda s: s.mode()[0])
    pred[t.fold == kf] = t.loc[t.fold == kf, "key"].map(best)
seen = pred.notna()
print(f"key seen in training folds: {int(seen.sum()):,} rows; key-lookup wrong on {int((pred[seen] != t.contact[seen]).sum())} of them; "
      f"model wrong on {int(t.err[seen].sum())} of them; model wrong on unseen keys: {int(t.err[~seen].sum())} of {int((~seen).sum()):,}")
e.to_csv(REPO / "runs" / RUN / "error_twins.csv")

# --- looser neighbourhoods for the errors without an exact twin: is the true label even present nearby?
print("\n== looser neighbourhoods of ALL error rows (training folds only)")
LOOSE = {"K1 distributor+wave+category+office": ["distributor_id", "assortment_wave_id", "product_category_id", "buying_office_id"],
         "K2 distributor+wave": ["distributor_id", "assortment_wave_id"],
         "K3 distributor+category+office": ["distributor_id", "product_category_id", "buying_office_id"]}
summary = {}
for name, cols in LOOSE.items():
    kk = pd.util.hash_pandas_object(t[cols].astype("string").fillna("<NA>"), index=False).to_numpy()
    groups = {key: g for key, g in t.assign(kk=kk).groupby("kk")[["fold", "contact"]]}
    out = []
    for i, r in t[t.err].iterrows():
        g = groups[kk[i]]; g = g[g.fold != r.fold]
        n = len(g); share_true = float((g.contact == r.contact).mean()) if n else np.nan
        share_pred = float((g.contact == r.pred).mean()) if n else np.nan
        out.append((n, share_true, share_pred))
    d = pd.DataFrame(out, columns=["n", "share_true", "share_pred"], index=t.index[t.err])
    cls = np.select([d.n == 0, d.share_true == 0, d.share_true < 0.5], ["no neighbour", "true label ABSENT nearby", "true label is a minority nearby"],
                    "true label is the majority nearby")
    summary[name] = cls
    print(name, pd.Series(cls).value_counts().to_dict(), "| median neighbours:", int(d.n.median()),
          "| median share of predicted label nearby:", round(float(d.share_pred.median()), 3))
e["k1"], e["k2"] = summary["K1 distributor+wave+category+office"], summary["K2 distributor+wave"]
hard = (e.cat.isin(["twins ONLY with another label"])) | (e.k2 == "true label ABSENT nearby")
print(f"\nerrors where the true label never occurs for the same distributor+wave in training, or exact twins contradict: {int(hard.sum())}")
print("errors where the true label is at least present for the same distributor+wave:", int((~hard).sum()),
      "(of these, minority:", int((e.k2[~hard] == "true label is a minority nearby").sum()),
      ", majority:", int((e.k2[~hard] == "true label is the majority nearby").sum()), ", no neighbour:", int((e.k2[~hard] == "no neighbour").sum()), ")")
# margin of the errors: how confident was the model?
P = o[[c for c in o.columns if c.startswith("probability:")]]
top = P.max(axis=1); true_p = pd.Series([P.at[i, f"probability:{a}"] for i, a in zip(o.index, o.actual)], index=o.index)
err = o.actual != o.predicted
print("model confidence on errors: predicted-label prob median", round(float(top[err].median()), 3),
      "| true-label prob median", round(float(true_p[err].median()), 4),
      "| errors with true-label prob < 0.05:", int((true_p[err] < 0.05).sum()), "| with true-label prob > 0.3:", int((true_p[err] > 0.3).sum()))
print("per-class errors (actual):", t[t.err].contact.map(short).value_counts().to_dict())
print("per-class errors (predicted):", t[t.err].pred.map(short).value_counts().to_dict())
e.to_csv(REPO / "runs" / RUN / "error_twins.csv")
