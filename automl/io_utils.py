"""Robust CSV loading + target / id detection. Pure functions, no logging side effects."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")   # latin-1 never fails -> last resort
TARGET_NAME_HINTS = ("target", "label", "class", "y", "outcome", "contact", "churn", "default")
ID_NAME_HINTS = ("id", "row_id", "index", "uuid", "key")


class InputError(ValueError):
    """User/data problem -> CLI exit code 3."""


@dataclass
class LoadedCSV:
    df: pd.DataFrame
    sep: str
    encoding: str


def sniff_sep(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def read_csv_robust(path: Path, max_rows: int | None = None) -> LoadedCSV:
    if not path.is_file():
        raise InputError(f"file not found: {path}")
    if path.stat().st_size == 0:
        raise InputError(f"file is empty: {path}")
    last_err: Exception | None = None
    for enc in ENCODINGS:
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                sample = f.read(65536)
            sep = sniff_sep(sample)
            df = pd.read_csv(path, sep=sep, encoding=enc, dtype=str, keep_default_na=True, nrows=max_rows)
            df.columns = [str(c).strip() for c in df.columns]
            if df.shape[1] < 2:
                raise InputError(f"only {df.shape[1]} column(s) parsed (sep={sep!r}); need features + target")
            if df.columns.duplicated().any():
                df.columns = _dedupe(list(df.columns))
            return LoadedCSV(df=df, sep=sep, encoding=enc)
        except UnicodeDecodeError as e:
            last_err = e
            continue
        except pd.errors.ParserError as e:
            raise InputError(f"CSV parse error in {path}: {e}") from e
    raise InputError(f"could not decode {path}: {last_err}")


def _dedupe(cols: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for c in cols:
        seen[c] = seen.get(c, 0) + 1
        out.append(c if seen[c] == 1 else f"{c}__{seen[c]}")
    return out


def detect_target(train: pd.DataFrame, test: pd.DataFrame | None, explicit: str | None) -> str:
    """explicit > (column in train but not in test) > name hint > last column. Must have 2..200 classes."""
    if explicit:
        if explicit not in train.columns:
            raise InputError(f"target {explicit!r} not in columns: {list(train.columns)[:20]}...")
        return explicit
    if test is not None:
        diff = [c for c in train.columns if c not in set(test.columns)]
        if len(diff) == 1:
            return diff[0]
    lower = {c.lower(): c for c in train.columns}
    for h in TARGET_NAME_HINTS:
        if h in lower:
            return lower[h]
    return train.columns[-1]


def detect_id(df: pd.DataFrame, target: str, explicit: str | None) -> str | None:
    if explicit:
        return explicit if explicit in df.columns else None
    for c in df.columns:
        if c == target:
            continue
        lc = c.lower()
        if (lc in ID_NAME_HINTS or lc.endswith("_id") and lc.startswith("row")) and df[c].is_unique:
            return c
    for c in df.columns[:3]:
        if c != target and df[c].is_unique and not pd.api.types.is_float_dtype(df[c]):
            return c
    return None
