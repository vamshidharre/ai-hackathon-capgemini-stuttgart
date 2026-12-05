"""Split-signature detection and fold construction."""
import numpy as np
import pandas as pd

from automl import splitting, trainer


def _entity_data(n_entities=400, rows_per=5, seed=0):
    rng = np.random.default_rng(seed)
    ent = np.repeat(np.arange(n_entities), rows_per)
    df = pd.DataFrame({
        "store": (ent % 20).astype(str), "sku": (ent // 20).astype(str),        # entity = (store, sku)
        "noise_a": rng.integers(0, 50, len(ent)).astype(str), "noise_b": rng.normal(size=len(ent)).round(2).astype(str),
        "x": rng.normal(size=len(ent)).astype(str)})
    y = (ent % 3).astype(int)
    return df, y, ent


def test_detects_entity_key_of_grouped_split():
    df, y, ent = _entity_data()
    test_ent = np.random.default_rng(1).choice(np.unique(ent), 80, replace=False)
    te = np.isin(ent, test_ent)
    sig = splitting.detect_split_signature(df[~te].reset_index(drop=True), df[te].reset_index(drop=True), y[~te],
                                           exclude=[])
    assert sig["found"], sig
    assert set(sig["key"]) >= {"store", "sku"}


def test_random_split_is_not_mistaken_for_grouped():
    df, y, _ = _entity_data()
    te = np.random.default_rng(2).random(len(df)) < 0.2
    sig = splitting.detect_split_signature(df[~te].reset_index(drop=True), df[te].reset_index(drop=True), y[~te],
                                           exclude=[])
    assert not sig["found"]


def test_group_kfold_keeps_groups_together_and_all_classes_in_train():
    df, y, ent = _entity_data()
    data = trainer.TrainData(X=df, y=y, labels=["a", "b", "c"], groups=ent, group_scheme="entity")
    splits, scheme = trainer.make_splits(data, 5, 42)
    assert "StratifiedGroupKFold" in scheme
    for tr, va in splits:
        assert not set(ent[tr]) & set(ent[va])
        assert set(y[tr]) == {0, 1, 2}


def test_row_hash_groups_duplicates():
    df = pd.DataFrame({"a": ["1", "1", "2"], "b": ["x", "x", "y"]})
    g = splitting.row_hash_groups(df)
    assert g[0] == g[1] != g[2]
