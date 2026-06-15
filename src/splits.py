"""Train/test splitting strategies including group-aware partitions."""

from typing import Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .duplicates import feature_pattern_key
from .load_data import FEATURE_NAMES
from .preprocessing import split_features_target


def source_split(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 12,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Match the reference notebook: unstratified 80/20 split, random_state=12."""
    x, y = split_features_target(frame)
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def stratified_split(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified split preserving phishing prevalence."""
    x, y = split_features_target(frame)
    return train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )


def deduplicated_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the first occurrence of each feature pattern."""
    return frame.drop_duplicates(subset=FEATURE_NAMES, keep="first").reset_index(drop=True)


def group_aware_split(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Ensure identical feature vectors stay in the same partition."""
    x, y = split_features_target(frame)
    groups = feature_pattern_key(frame)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(x, y, groups=groups))
    return x.iloc[train_idx], x.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
