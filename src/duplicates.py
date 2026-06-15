"""Duplicate feature-pattern analysis for the phishing dataset."""

from typing import Dict

import pandas as pd

from .load_data import FEATURE_NAMES


def feature_pattern_key(frame: pd.DataFrame) -> pd.Series:
    """Stable identifier for identical feature vectors."""
    return frame[FEATURE_NAMES].astype(str).agg("|".join, axis=1)


def duplicate_summary(frame: pd.DataFrame) -> Dict[str, int]:
    """Summarize duplicate rows, repeated groups, and label conflicts."""
    keys = feature_pattern_key(frame)
    group_sizes = keys.value_counts()
    repeated_mask = keys.map(group_sizes) > 1

    label_variants = frame.groupby(keys)["is_phishing"].nunique()
    conflicting_patterns = label_variants[label_variants > 1]

    return {
        "total_rows": len(frame),
        "duplicate_occurrences": int(frame.duplicated(subset=FEATURE_NAMES).sum()),
        "unique_patterns": int(group_sizes.shape[0]),
        "repeated_patterns": int((group_sizes > 1).sum()),
        "rows_in_repeated_groups": int(repeated_mask.sum()),
        "conflicting_patterns": int(conflicting_patterns.shape[0]),
        "rows_in_conflicting_patterns": int(keys.isin(conflicting_patterns.index).sum()),
    }


def feature_pattern_key_from_features(x: pd.DataFrame) -> pd.Series:
    """Group identifier when only the feature matrix is available."""
    return x.astype(str).agg("|".join, axis=1)


def conflicting_patterns_table(frame: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Return repeated patterns whose rows disagree on the phishing label."""
    keys = feature_pattern_key(frame)
    grouped = frame.groupby(keys)["is_phishing"].agg(["count", "nunique", "min", "max"])
    conflicts = grouped[grouped["nunique"] > 1].sort_values("count", ascending=False)
    conflicts = conflicts.rename(
        columns={
            "count": "rows",
            "nunique": "distinct_labels",
            "min": "min_label",
            "max": "max_label",
        }
    )
    return conflicts.head(top_n)
