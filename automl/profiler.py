"""Deterministic data profiler -> Profile (compact, LLM-safe: no raw rows)."""
from __future__ import annotations

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .contracts import ColumnKind, ColumnProfile, Profile, TargetProfile

DATE_PARSE_MIN = 0.95
NEAR_CONST = 0.999
HIGH_CARD_ABS = 1000
TEXT_MEAN_LEN = 30
SENTINEL_DATES = ("2099-12-31", "9999-12-31", "1900-01-01", "1970-01-01")


def as_numeric(s: pd.Series) -> pd.Series | None:
    """CSVs are read with dtype=str: a column is numeric if >= 98 % of non-null values parse as numbers
    and no value has a leading zero ('007' stays categorical, same rule as automl_runtime.AutoFeatures)."""
    if is_numeric_dtype(s) or is_bool_dtype(s):
        return s.astype("float64")
    nn = s.dropna().astype(str).str.strip()
    if nn.empty:
        return None
    num = pd.to_numeric(nn, errors="coerce")
    if num.notna().mean() < 0.98 or nn.str.match(r"^0\d+$").any():
        return None
    return pd.to_numeric(s, errors="coerce")


def infer_kind(s: pd.Series, n_rows: int) -> tuple[ColumnKind, dict]:
    """Return kind + extras. Never uses `dtype == object` (pandas 3 has 'str' dtype)."""
    num = as_numeric(s)
    if num is not None:
        s = num
    nn = s.dropna()
    nu = int(nn.nunique())
    extras: dict = {}
    if nu == 0 or (nu == 1 and len(nn) == len(s)):
        return ColumnKind.constant, extras          # one value and no missing cells
    if nu == 1:
        return ColumnKind.binary, extras            # value vs. missing: the missingness itself can carry signal
    if is_bool_dtype(s) or nu == 2:
        return ColumnKind.binary, extras
    if is_numeric_dtype(s):
        # only integer-valued, monotone, all-unique columns are ids; floats are never dropped for uniqueness
        is_int = bool((nn == nn.round()).all())
        if is_int and nu == len(nn) and nu > 0.99 * n_rows and (nn.is_monotonic_increasing or nn.is_monotonic_decreasing):
            return ColumnKind.identifier, extras
        return ColumnKind.numeric, extras
    smp = nn.astype(str).sample(min(len(nn), 500), random_state=0)
    parsed = pd.to_datetime(smp, errors="coerce", format="mixed")
    rate = float(parsed.notna().mean())
    extras["date_parse_rate"] = rate
    if rate >= DATE_PARSE_MIN:
        extras["sentinel_values"] = [v for v in SENTINEL_DATES if (nn.astype(str).str[:10] == v).any()]
        return ColumnKind.datetime, extras
    mean_len = float(smp.str.len().mean())
    extras["mean_str_len"] = mean_len
    if nu > 0.99 * len(nn):
        return ColumnKind.identifier, extras
    if mean_len > TEXT_MEAN_LEN and nu > HIGH_CARD_ABS:
        return ColumnKind.text, extras
    return ColumnKind.categorical, extras


def profile_dataframe(df: pd.DataFrame, target: str, id_col: str | None, *, dataset_name: str,
                      file_sha256: str, sep: str, encoding: str,
                      test: pd.DataFrame | None = None) -> Profile:
    """Pure function. ~0.5-2 s for 64k x 39 (see bench)."""
    n = len(df)
    y = df[target]
    n_missing_target = int(y.isna().sum())
    vc = y.dropna().astype(str).value_counts()
    if len(vc) < 2:
        from .io_utils import InputError
        raise InputError(f"target {target!r} has {len(vc)} class(es); need >= 2")
    tp = TargetProfile(
        name=target, task="binary" if len(vc) == 2 else "multiclass", n_classes=len(vc),
        class_counts={str(k): int(v) for k, v in vc.items()},
        imbalance_ratio=float(vc.iloc[0] / vc.iloc[-1]), min_class_count=int(vc.iloc[-1]),
        missing_target_rows=n_missing_target,
    )
    cols: list[ColumnProfile] = []
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        kind, extras = infer_kind(s, n)
        if c == id_col:
            kind = ColumnKind.identifier
        nn = int(s.notna().sum())
        nu = int(s.nunique(dropna=True))
        vc_all = s.value_counts(dropna=False)
        top = float(vc_all.iloc[0] / n) if n else 1.0
        minority_rows = int(n - vc_all.iloc[0]) if n else 0
        flags = []
        # near-constant = fewer than max(10, 0.02 %) rows differ from the top value (NaN counts as a value);
        # a share rule (>99.9 %) would drop a 40-row column that holds 2 of 31 rows of a rare class
        if kind != ColumnKind.constant and minority_rows < max(10, 0.0002 * n):
            flags.append("near_constant")
        if kind == ColumnKind.categorical and nu > HIGH_CARD_ABS:
            flags.append("high_cardinality")
        unseen = None
        if test is not None and c in test.columns and kind in (ColumnKind.categorical, ColumnKind.binary):
            tv = test[c].dropna()
            unseen = float((~tv.isin(set(s.dropna().unique()))).mean()) if len(tv) else 0.0
        cols.append(ColumnProfile(
            name=c, kind=kind, dtype=str(s.dtype), missing_frac=1 - nn / n if n else 0.0,
            n_unique=nu, unique_frac=nu / max(1, nn), top_value_frac=top,
            date_parse_rate=extras.get("date_parse_rate"), sentinel_values=extras.get("sentinel_values", []),
            mean_str_len=extras.get("mean_str_len"), unseen_in_test_frac=unseen, flags=flags,
        ))
    # identical columns (same values row by row) -> later copy is redundant
    seen: dict[int, str] = {}
    for c in cols:
        if c.kind == ColumnKind.constant or c.name == id_col:
            continue
        hv = int(pd.util.hash_pandas_object(df[c.name].astype(str), index=False).sum())
        if hv in seen and df[c.name].astype(str).equals(df[seen[hv]].astype(str)):
            c.flags.append(f"duplicate_of:{seen[hv]}")
        else:
            seen.setdefault(hv, c.name)
    from .leakage import LEAK_F1, LEAK_MARGIN, MIN_ROWS_FOR_DROP, single_feature_scan
    skip = [c.name for c in cols if c.kind in (ColumnKind.identifier, ColumnKind.constant)]
    scan = single_feature_scan(df, target, exclude=[id_col, *skip] if id_col else skip)
    ranked = sorted(scan.values(), reverse=True)
    second = ranked[1] if len(ranked) > 1 else 0.0
    for c in cols:
        if c.name in scan:
            c.target_assoc = scan[c.name]
            # leak = ONE column alone is near-perfect AND far ahead of every other column; several strong
            # columns (iris petals) are just an easy dataset -> only flagged for the LLM, never hard-dropped
            if (scan[c.name] >= LEAK_F1 and scan[c.name] == ranked[0] and scan[c.name] - second >= LEAK_MARGIN
                    and n >= MIN_ROWS_FOR_DROP):
                c.flags.append("leak_suspect")
            elif scan[c.name] >= LEAK_F1:
                c.flags.append("strong_single_feature")
    feat = [c for c in df.columns if c not in (target, id_col)]
    h = pd.util.hash_pandas_object(df[feat], index=False)
    dup_mask = h.duplicated(keep=False)
    conflicting = int((df.loc[dup_mask].groupby(h[dup_mask])[target].nunique() > 1).sum()) if dup_mask.any() else 0
    n_test_in_train = None
    if test is not None and set(feat) <= set(test.columns):
        n_test_in_train = int(pd.util.hash_pandas_object(test[feat], index=False).isin(set(h)).sum())
    return Profile(
        dataset_name=dataset_name, n_rows=n, n_cols=df.shape[1], file_sha256=file_sha256, sep=sep,
        encoding=encoding, target=tp, id_column=id_col, columns=cols,
        n_duplicate_feature_rows=int(h.duplicated().sum()), n_conflicting_duplicate_groups=conflicting,
        n_test_rows=None if test is None else len(test), n_test_rows_in_train=n_test_in_train,
        memory_mb=float(df.memory_usage(deep=True).sum() / 2**20),
    )
