"""Generate the reproducible synthetic AutoML reusability fixture."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261205
ROWS = 3000
DUPLICATES = 150
MISSING_LABELS = 30


def make_gauntlet():
    rng = np.random.default_rng(SEED)
    original_rows = ROWS - DUPLICATES
    category_code = rng.choice([11, 24, 91, 137], original_rows)
    quantity = rng.integers(1, 21, original_rows)
    delay_days = rng.integers(0, 9, original_rows)
    odds = -2.6 + 0.21 * delay_days + 0.06 * quantity + 1.6 * (category_code == 24)
    returned = rng.random(original_rows) < 1 / (1 + np.exp(-odds))
    dates = pd.Series(pd.Timestamp("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 450, original_rows), unit="D",
    ))
    has_refund = rng.random(original_rows) < np.where(returned, 0.86, 0.16)
    refunds = dates + pd.to_timedelta(delay_days + rng.integers(3, 25, original_rows), unit="D")
    sku_numbers = np.resize(rng.permutation(1200), original_rows)
    rng.shuffle(sku_numbers)
    notes = [
        f"{'Late delivery' if delay >= 5 else 'Routine delivery'} requested via {channel}."
        for delay, channel in zip(delay_days, rng.choice(["store", "phone", "app", "email"], original_rows))
    ]
    base = pd.DataFrame({
        "order_placed_date": dates.dt.strftime("%Y-%m-%d"),
        "promised_delivery_date": (dates + pd.to_timedelta(delay_days + 2, unit="D")).dt.strftime("%Y-%m-%d"),
        "customer_note": notes,
        "catalog_variant": [f"ITEM-{index:04}" for index in sku_numbers],
        "fulfillment_channel_code": category_code,
        "units_ordered": quantity,
        "market_marker": "fixed-market",
        "refund_issued_date": refunds.dt.strftime("%Y-%m-%d").where(has_refund),
        "order_returned": np.where(returned, "returned", "kept"),
    })
    rare = rng.choice(original_rows, 3, replace=False)
    base.loc[rare, "order_returned"] = "manual_review"
    eligible = base.index.difference(rare)
    missing = rng.choice(eligible, MISSING_LABELS, replace=False)
    base.loc[missing, "order_returned"] = None
    duplicate_from = rng.choice(eligible.difference(missing), DUPLICATES, replace=False)
    fixture = pd.concat([base, base.loc[duplicate_from]], ignore_index=True)
    fixture = fixture.iloc[rng.permutation(ROWS)].reset_index(drop=True)
    fixture.insert(0, "record_key", [f"ORDER-{index:05}" for index in range(ROWS)])
    return fixture


def main():
    fixture = make_gauntlet()
    destination = ROOT / "tests" / "data" / "gauntlet.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fixture.to_csv(destination, index=False)
    binary = fixture[fixture["order_returned"].isin(["kept", "returned"])]
    leak_auc = roc_auc_score(binary["order_returned"].eq("returned"), binary["refund_issued_date"].notna())
    duplicates = fixture.drop(columns=["record_key", "order_returned"]).duplicated().sum()
    print(f"{len(fixture):,} rows, {fixture['catalog_variant'].nunique():,} variants, "
          f"{int(duplicates)} duplicate feature rows, {fixture['order_returned'].isna().sum()} missing labels, "
          f"leak AUC {leak_auc:.4f}")
    print(fixture["order_returned"].value_counts().to_dict())


if __name__ == "__main__":
    main()
