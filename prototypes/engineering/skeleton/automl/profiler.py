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


def infer_kind(s: pd.Series, n_rows: int) -> tuple[ColumnKind, dict]:
    """Return kind + extras. Never uses `dtype == object` (pandas 3 has 'str' dtype)."""
    nn = s.dropna()
    nu = int(nn.nunique())
    extras: dict = {}
    if nu <= 1:
        return ColumnKind.constant, extras
    if is_bool_dtype(s) or nu == 2:
        return ColumnKind.binary, extras
    if is_numeric_dtype(s):
        if pd.api.types.is_integer_dtype(s) and nu == len(nn) and nu > 0.99 * n_rows:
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
        top = float(s.value_counts(normalize=True, dropna=False).iloc[0]) if n else 1.0
        flags = []
        if top >= NEAR_CONST and kind != ColumnKind.constant:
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
