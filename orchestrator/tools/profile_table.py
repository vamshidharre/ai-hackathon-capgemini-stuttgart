"""Summarize a tabular CSV locally without persisting raw cell values."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype, is_numeric_dtype
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from automl_runtime.preprocessing import parse_dates

POST_OUTCOME_NAME_RE = re.compile(
    r"(?:^|_)(?:refund|chargeback|payout|cancel_reason|cancellation_reason|"
    r"post_outcome|after_outcome|resolution_code|resolved_date|actual_return|leak(?:ed|age)?)(?:_|$)",
    re.IGNORECASE,
)
CODE_NAME_RE = re.compile(r"(?:_id|_code|_type|_cat|_mode|_status|zip|postal)$", re.IGNORECASE)
TARGET_HINTS = ("target", "label", "class", "outcome", "y", "contact", "churn", "returned", "order_returned")


def infer_target_column(table: pd.DataFrame, test_table: pd.DataFrame | None = None) -> str | None:
    """Deterministically infer target column when --target is omitted."""
    if test_table is not None:
        diff = [col for col in table.columns if col not in test_table.columns]
        if len(diff) == 1:
            return diff[0]
    lower_map = {str(col).lower(): col for col in table.columns}
    for hint in TARGET_HINTS:
        if hint in lower_map:
            return lower_map[hint]
    last = table.columns[-1]
    nunique = table[last].dropna().nunique()
    if 2 <= nunique <= max(50, int(0.05 * len(table))):
        return last
    return None


def _single_column_leak_scores(table: pd.DataFrame, target: str, feature_cols: list[str]) -> dict[str, float]:
    """Fast train-only depth-3 stump probe to surface suspiciously dominant single columns."""
    labels = table[target].astype("string")
    valid = labels.notna() & labels.str.strip().ne("").fillna(False)
    y = labels.loc[valid]
    if len(y) < 300 or y.nunique() < 2 or not feature_cols:
        return {}
    if len(y) > 1500:
        rng = np.random.RandomState(0)
        take = rng.choice(len(y), size=1500, replace=False)
        sub_idx = y.index[take]
        y = y.loc[sub_idx]
    else:
        sub_idx = y.index
    vc = y.value_counts()
    keep_cls = vc[vc >= 2].index
    y = y.loc[y.isin(keep_cls)].astype(str)
    if len(y) < 100 or y.nunique() < 2:
        return {}

    n_splits = min(2, int(y.value_counts().min()))
    if n_splits < 2:
        return {}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    splits = list(skf.split(np.zeros(len(y)), y))
    present_labels = sorted(y.unique())
    scores: dict[str, float] = {}

    for col in feature_cols:
        s = table.loc[y.index, col]
        if s.isna().all():
            continue
        if is_numeric_dtype(s):
            x_num = pd.to_numeric(s, errors="coerce").fillna(-999999.0).to_numpy().reshape(-1, 1)
            x_isna = s.isna().astype(float).to_numpy().reshape(-1, 1)
            X_col = np.hstack([x_num, x_isna])
        else:
            codes = s.astype("string").astype("category").cat.codes.to_numpy().reshape(-1, 1)
            x_isna = s.isna().astype(float).to_numpy().reshape(-1, 1)
            X_col = np.hstack([codes, x_isna])
        oof = np.empty(len(y), dtype=object)
        for tr, va in splits:
            clf = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0)
            clf.fit(X_col[tr], y.iloc[tr])
            oof[va] = clf.predict(X_col[va])
        scores[col] = round(float(f1_score(y, oof, labels=present_labels, average="macro", zero_division=0)), 4)
    return scores


def profile_table(
    table: pd.DataFrame,
    target: str | None,
    *,
    test_table: pd.DataFrame | None = None,
    dictionary: str = "",
) -> dict:
    """Compute privacy-safe column profiles, duplicate counts, and leakage diagnostics."""
    profile: dict = {"rows": len(table), "target": target, "columns": {}}
    iter_df = table if target is None or target not in table else table.drop(columns=target)

    id_candidate = None
    for column in iter_df.columns:
        series = table[column]
        counts = series.value_counts(dropna=True)
        observed = int(counts.sum())
        cardinality = len(counts)
        textual = not is_numeric_dtype(series)
        date_fraction = 0.0
        sentinel_count = 0
        mean_words = 0.0
        median_len = 0.0

        if textual and observed:
            dates = parse_dates(series)
            date_fraction = float(dates.notna().sum() / observed)
            if date_fraction >= 0.95:
                sentinel_count = int((dates.dt.year.ge(2090) | dates.dt.year.le(1901)).sum())
            elif cardinality > 25:
                sample_str = series.dropna().astype("string").head(1000)
                lengths = sample_str.str.len()
                median_len = float(lengths.median()) if len(lengths) else 0.0
                mean_words = float(sample_str.str.split().str.len().mean()) if len(sample_str) else 0.0

        is_date = date_fraction >= 0.95
        is_free_text = (
            textual
            and not is_date
            and observed > 0
            and (cardinality / observed > 0.20)
            and (median_len >= 30.0 or mean_words >= 3.5)
        )
        is_int_code = (
            not textual
            and is_integer_dtype(series.dropna()) if observed and not textual else False
        ) and (2 < cardinality <= 30) and bool(CODE_NAME_RE.search(str(column)))

        top_fraction = float(counts.iloc[0] / len(series)) if observed and len(series) else 0.0
        unique_per_row = cardinality == len(series) and len(series) > 1 and not is_free_text
        if unique_per_row and id_candidate is None:
            id_candidate = column

        test_all_missing = False
        if test_table is not None and column in test_table.columns and len(test_table) > 0 and observed > 0:
            if (observed / max(len(series), 1)) >= 0.05 and int(test_table[column].notna().sum()) == 0:
                test_all_missing = True

        profile["columns"][column] = {
            "dtype": str(series.dtype),
            "missing_percent": 100.0 * (len(series) - observed) / max(len(series), 1),
            "cardinality": cardinality,
            "near_constant": top_fraction >= 0.9999,
            "unique_per_row": unique_per_row,
            "textual": textual,
            "is_free_text": is_free_text,
            "is_integer_code": is_int_code,
            "date_parse_fraction": date_fraction,
            "is_date": is_date,
            "far_future_dates": sentinel_count,
            "test_all_missing": test_all_missing,
            "lexical_leak_hint": bool(POST_OUTCOME_NAME_RE.search(str(column))),
        }

    # Exact & conflicting feature-duplicate diagnostics (excluding row identifier)
    feat_cols = [c for c in iter_df.columns if c != id_candidate]
    if feat_cols and len(table) > 1:
        row_hashes = pd.util.hash_pandas_object(iter_df[feat_cols], index=False)
        unique_feature_rows = int(row_hashes.nunique())
        exact_dup_rows = int(len(table) - unique_feature_rows)
        conflicting_groups = 0
        if target is not None and target in table.columns and exact_dup_rows > 0:
            grp_labels = table.groupby(row_hashes, sort=False)[target].nunique(dropna=True)
            conflicting_groups = int((grp_labels > 1).sum())
        profile["duplicates"] = {
            "unique_feature_rows": unique_feature_rows,
            "duplicate_feature_rows": exact_dup_rows,
            "conflicting_label_groups": conflicting_groups,
        }
    else:
        profile["duplicates"] = {
            "unique_feature_rows": len(table),
            "duplicate_feature_rows": 0,
            "conflicting_label_groups": 0,
        }

    if target is None or target not in table.columns:
        return profile

    raw_target = table[target].astype("string")
    missing_mask = raw_target.isna() | raw_target.str.strip().eq("").fillna(True)
    valid_counts = [int(count) for count in raw_target.loc[~missing_mask].value_counts()]
    profile["class_balance"] = {
        "classes": len(valid_counts),
        "counts_descending": valid_counts,
        "missing": int(missing_mask.sum()),
    }

    # Statistical + lexical + schema leakage screening
    candidate_cols = [
        c for c, info in profile["columns"].items()
        if not info["unique_per_row"] and not info["near_constant"] and info["cardinality"] > 0
    ]
    stump_scores = _single_column_leak_scores(table, target, candidate_cols)
    sorted_stumps = sorted(stump_scores.items(), key=lambda kv: kv[1], reverse=True)
    second_best = sorted_stumps[1][1] if len(sorted_stumps) >= 2 else 0.0
    stat_leaks: dict[str, str] = {}
    if sorted_stumps and len(table) >= 400:
        top_col, top_score = sorted_stumps[0]
        if top_score >= 0.94 and (top_score - second_best) >= 0.22:
            stat_leaks[top_col] = f"Single-column stump Macro-F1 {top_score:.3f} dominates next column ({second_best:.3f})"

    leakage_signals: dict[str, str] = {}
    dict_lower = dictionary.lower()
    for col, info in profile["columns"].items():
        info["univariate_macro_f1"] = stump_scores.get(col, 0.0)
        if info["test_all_missing"]:
            leakage_signals[col] = "Column is populated in train but 100% missing in test CSV (post-outcome unavailable at inference)"
        elif col in stat_leaks:
            leakage_signals[col] = stat_leaks[col]
        elif info["lexical_leak_hint"]:
            leakage_signals[col] = "Column name matches post-outcome event pattern (refund/chargeback/resolution/leak)"
        elif dict_lower and col.lower() in dict_lower:
            # Check dictionary line describing this column for explicit post-outcome phrasing
            for line in dictionary.splitlines():
                low = line.lower()
                if col.lower() in low and any(
                    phrase in low for phrase in ("after return", "downstream of", "post-outcome", "recorded after outcome")
                ):
                    leakage_signals[col] = "Data dictionary identifies column as downstream/post-outcome"
                    break

    profile["leakage_signals"] = leakage_signals
    return profile
