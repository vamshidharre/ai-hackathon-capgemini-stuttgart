"""Offline reusability test bed. Every loader returns the SAME contract:
    Dataset(name, train_csv, test_csv, labels_csv|None, target, id_column|None)
CSV files are written once to datasets/<name>/ so the pipeline is exercised through
exactly the same path as a user's CSV (read with dtype=str)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets as skd
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks" / "datasets"          # generated CSVs (gitignored)
CASE_DIR = REPO / "data" / "data"                 # case package (symlink or unzipped, gitignored)


@dataclass
class Dataset:
    name: str
    train_csv: Path
    test_csv: Path
    labels_csv: Path | None
    target: str
    id_column: str | None


def _from_sklearn(name: str, loader, label_names=True, add_id=False, seed=0) -> Dataset:
    out = ROOT / name
    b = loader(as_frame=True)
    df = b.frame.copy()
    tgt = "target"
    if label_names:
        df[tgt] = np.asarray(b.target_names)[df[tgt].to_numpy()]
    if add_id:
        df.insert(0, "sample_id", [f"S{i:05d}" for i in range(len(df))])
    tr, te = train_test_split(df, test_size=0.2, stratify=df[tgt], random_state=seed)
    out.mkdir(parents=True, exist_ok=True)
    tr.to_csv(out / "train.csv", index=False)
    te.drop(columns=[tgt]).to_csv(out / "test_features.csv", index=False)
    idc = "sample_id" if add_id else None
    if idc:
        te[[idc, tgt]].to_csv(out / "test_labels.csv", index=False)
    return Dataset(name, out / "train.csv", out / "test_features.csv",
                   out / "test_labels.csv" if idc else None, tgt, idc)


def load(name: str) -> Dataset:
    if name == "case":
        return Dataset("case", CASE_DIR / "train.csv", CASE_DIR / "test_features.csv", None, "contact", "row_id")
    if name == "breast_cancer":   # binary, all numeric, no id column -> row_index path
        return _from_sklearn(name, skd.load_breast_cancer)
    if name == "wine":            # 3 classes, 178 rows (tiny), numeric, with id
        return _from_sklearn(name, skd.load_wine, add_id=True)
    if name == "iris":
        return _from_sklearn(name, skd.load_iris, add_id=True)
    if name == "digits":          # 10 classes, 64 numeric cols, int labels (not strings)
        return _from_sklearn(name, skd.load_digits, label_names=False, add_id=True)
    if name in ("messy", "messy_leak", "messy_post"):
        from benchmarks.make_messy import write_split
        out = ROOT / name
        write_split(out, 4000, {"messy": 0, "messy_leak": 1, "messy_post": 2}[name], name == "messy_leak",
                    with_post=name == "messy_post")
        return Dataset(name, out / "train.csv", out / "test_features.csv", out / "test_labels.csv",
                       "label", "record_uuid")
    raise KeyError(name)
