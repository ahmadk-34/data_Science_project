"""Feature preprocessing for phishing website classification."""

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .load_data import FEATURE_NAMES


def split_features_target(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix X and binary target y (1 = phishing)."""
    x = frame[FEATURE_NAMES].copy()
    y = frame["is_phishing"].copy()
    return x, y


def build_preprocessor() -> ColumnTransformer:
    """Scale ordinal {-1,0,1} features; values already numeric."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric, FEATURE_NAMES)],
        remainder="drop",
    )


def train_test_split_data(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split preserving class balance."""
    x, y = split_features_target(frame)
    return train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
