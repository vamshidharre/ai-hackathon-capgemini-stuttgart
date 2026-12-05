"""Prototype of automl/profiler.py -- generic, no column names hardcoded."""
import sys, json, re, time, hashlib
import numpy as np, pandas as pd

DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?$')
ID_NAME_RE = re.compile(r'(^|_)(id|uuid|guid|key|index|idx|row|record)(_|$)|^row_?id$', re.I)
TARGET_NAME_RE = re.compile(r'^(target|label|labels|class|y|outcome|category|contact|response)$', re.I)

def _is_stringlike(s): return s.dtype.kind in 'OUT' or str(s.dtype) in ('str', 'string', 'category')

def detect_target(train, test, given=None):
    if given: return given, 'given'
    if test is not None:
        only = [c for c in train.columns if c not in set(test.columns)]
        if len(only) == 1: return only[0], 'only_column_missing_in_test'
    cands = [c for c in train.columns if TARGET_NAME_RE.match(c)]
    if len(cands) == 1: return cands[0], 'name_match'
    last = train.columns[-1]
    n = train[last].nunique()
    if 2 <= n <= max(50, int(np.sqrt(len(train)))): return last, 'last_column_low_cardinality'
    raise ValueError('cannot detect target; pass --target')

def profile(train_path, test_path=None, target=None, max_rows_rules=None):
    t0 = time.time()
    tr = pd.read_csv(train_path); te = pd.read_csv(test_path) if test_path else None
    target, how = detect_target(tr, te, target)
    y = tr[target].astype(str)
    feats = [c for c in tr.columns if c != target]
    n = len(tr)
    vc = y.value_counts()
    cols = {}
    hashes = {}
    for c in feats:
        s = tr[c]; nn = s.dropna()
        miss = float(s.isna().mean()); nun = int(nn.nunique())
        top_share = float(s.astype(object).fillna('__NA__').value_counts(normalize=True).iloc[0])
        minority_rows = int(round((1 - top_share) * n))
        kind = 'numeric'
        if _is_stringlike(s):
            samp = nn.astype(str).head(500)
            if len(samp) and samp.str.match(DATE_RE).mean() > 0.95: kind = 'date'
            else: kind = 'categorical'
        elif nun <= 2: kind = 'binary'
        e = dict(kind=kind, missing=round(miss, 4), n_unique=nun, top_share=round(top_share, 4))
        flags = []
        uniq_ratio = nun / max(1, len(nn))
        # ID detection
        if kind in ('categorical', 'numeric') and uniq_ratio > 0.98 and miss < 0.01 and \
           (kind == 'categorical' or ID_NAME_RE.search(c) or (s.is_monotonic_increasing)):
            flags.append('id')
        if te is not None and c in te and kind == 'categorical' and nun > 50:
            unseen = float((~te[c].dropna().isin(set(nn))).mean()); e['test_unseen'] = round(unseen, 3)
            if unseen > 0.99: flags.append('id')
        if nun <= 1 and miss == 0: flags.append('constant')
        elif minority_rows < max(10, int(0.0002 * n)): flags.append('near_constant')
        if miss >= 0.5 and 'near_constant' not in flags: flags.append('high_missing')
        if kind == 'date':
            d = pd.to_datetime(nn, errors='coerce')
            e['min'] = str(d.min().date()); e['max'] = str(d.max().date())
            sent = [str(v.date()) for v, k in d.value_counts().items() if (v.year >= 2090 or v.year <= 1901) and k / n > 0.001]
            if sent: e['sentinels'] = sent; e['sentinel_share'] = round(float(d.isin(pd.to_datetime(sent)).sum() / n), 4)
        if kind == 'categorical':
            e['top'] = [str(v) for v in nn.value_counts().index[:3]]
            if nun > 50: flags.append('high_cardinality')
        if kind == 'numeric':
            e['min'] = float(nn.min()) if len(nn) else None; e['max'] = float(nn.max()) if len(nn) else None
        e['flags'] = flags
        cols[c] = e
        hashes.setdefault(hashlib.md5(pd.util.hash_pandas_object(s.astype(str), index=False).values.tobytes()).hexdigest(), []).append(c)
    dup_cols = [g for g in hashes.values() if len(g) > 1]
    for g in dup_cols:
        for c in g[1:]: cols[c]['flags'].append('duplicate_of:' + g[0])
    # near-identical column pairs (same dtype family, equality >= 0.95)
    near_eq = []
    byk = {}
    for c, e in cols.items(): byk.setdefault((e['kind'], tr[c].nunique() > 0), []).append(c)
    for k, cs in byk.items():
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a, b = tr[cs[i]], tr[cs[j]]
                if cols[cs[j]]['flags'] and any(f.startswith('duplicate_of') for f in cols[cs[j]]['flags']): continue
                eq = float((a.astype(str) == b.astype(str)).mean())
                if 0.95 <= eq < 1.0: near_eq.append([cs[i], cs[j], round(eq, 4)])
    # duplicates / conflicts
    use = [c for c in feats if 'id' not in cols[c]['flags']]
    rh = pd.util.hash_pandas_object(tr[use].astype(str), index=False)
    nuniq_lab = y.groupby(rh.values).nunique()
    dup = dict(dup_rows=int(rh.duplicated(keep=False).sum()), dup_share=round(float(rh.duplicated(keep=False).mean()), 4),
               unique_rows=int(rh.nunique()), conflict_groups=int((nuniq_lab > 1).sum()),
               conflict_rows=int(rh.isin(nuniq_lab[nuniq_lab > 1].index).sum()))
    if te is not None:
        th = pd.util.hash_pandas_object(te[use].astype(str), index=False)
        dup['test_rows_in_train'] = int(th.isin(set(rh)).sum()); dup['test_rows_in_train_share'] = round(float(th.isin(set(rh)).mean()), 4)
    min_c = int(vc.min())
    n_splits = 5 if min_c >= 5 else max(2, min(5, min_c))
    prof = dict(
        schema_version='1.0',
        dataset=dict(n_rows=n, n_cols=len(tr.columns), n_test_rows=(len(te) if te is not None else None), memory_mb=round(tr.memory_usage(deep=True).sum() / 2**20, 1)),
        target=dict(name=target, detected_by=how, task='binary' if len(vc) == 2 else 'multiclass', n_classes=int(len(vc)),
                    class_counts={k: int(v) for k, v in vc.items()}, majority_share=round(float(vc.iloc[0] / n), 4),
                    imbalance_ratio=round(float(vc.iloc[0] / vc.iloc[-1]), 1), min_class_count=min_c,
                    classes_below_n_splits=[k for k, v in vc.items() if v < n_splits]),
        columns=cols,
        column_relations=dict(duplicate_columns=dup_cols, near_identical_pairs=near_eq),
        duplicates=dup,
        cv=dict(n_splits=n_splits, scheme='stratified_group_kfold', group='feature_row_hash'),
        drop_candidates=sorted([c for c, e in cols.items() if any(f in ('id', 'constant', 'near_constant') or f.startswith('duplicate_of') for f in e['flags'])]),
        runtime_s=None)
    prof['runtime_s'] = round(time.time() - t0, 2)
    return prof

if __name__ == '__main__':
    p = profile(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    s = json.dumps(p, separators=(',', ':'))
    open(sys.argv[3] if len(sys.argv) > 3 else 'profile.json', 'w').write(json.dumps(p, indent=1))
    print('chars', len(s), 'approx tokens', len(s) // 4, 'runtime', p['runtime_s'])
