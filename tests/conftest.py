import numpy as np
import pandas as pd
import pytest


def make_messy(n: int = 600, seed: int = 0, n_classes: int = 4) -> pd.DataFrame:
    """Mixed types, ISO dates + sentinel, id col, constant col, 20% NaN, rare class, string labels."""
    rng = np.random.default_rng(seed)
    num = rng.normal(size=n)
    cat = rng.choice(["a", "b", "c", "ü-umlaut"], size=n)
    d1 = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D")
    d2 = d1 + pd.to_timedelta(rng.integers(0, 60, n), unit="D")
    score = num + (cat == "a") * 1.5 + ((d2 - d1).days > 30) * 1.0
    y = np.digitize(score, np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1]))
    labels = np.array([f"CLASS {i}/x" for i in range(n_classes)])[y]
    labels[:6] = "RARE"  # rare class with 6 rows
    df = pd.DataFrame({
        "row_id": [f"R{i:05d}" for i in range(n)], "num": num, "cat": cat,
        "start_date": d1.strftime("%Y-%m-%d"), "end_date": d2.strftime("%Y-%m-%d"),
        "const": 1, "noise": rng.integers(0, 3, n), "label": labels,
    })
    df.loc[rng.random(n) < 0.2, "num"] = np.nan
    df.loc[rng.random(n) < 0.2, "cat"] = np.nan
    df.loc[:9, "end_date"] = "2099-12-31"
    return df


@pytest.fixture
def messy_csv(tmp_path):
    df = make_messy()
    p = tmp_path / "messy.csv"
    df.to_csv(p, index=False)
    test = df.drop(columns=["label"]).tail(50)
    pt = tmp_path / "messy_test.csv"
    test.to_csv(pt, index=False)
    return p, pt
