"""Feature preprocessing for phishing website classification."""

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .load_data import FEATURE_NAMES


def split_features_target(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix X and binary target y (1 = phishing)."""
    x = frame[FEATURE_NAMES].copy()
    y = frame["is_phishing"].copy()
    return x, y


def build_preprocessor(scale: bool = True, one_hot: bool = False) -> ColumnTransformer:
    """Build preprocessing for ordinal or one-hot encoded features."""
    if one_hot:
        encoder = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
    else:
        steps = [("imputer", SimpleImputer(strategy="most_frequent"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        encoder = Pipeline(steps=steps)

    return ColumnTransformer(
        transformers=[("features", encoder, FEATURE_NAMES)],
        remainder="drop",
    )


def preprocessor_for_model(model_name: str, encoding: str = "ordinal") -> ColumnTransformer:
    """Model-specific preprocessing: scale only when needed."""
    one_hot = encoding == "onehot"
    if model_name == "Logistic Regression":
        return build_preprocessor(scale=True, one_hot=one_hot)
    return build_preprocessor(scale=False, one_hot=one_hot)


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
