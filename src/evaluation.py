"""Model evaluation helpers with cybersecurity-oriented metrics."""

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Compute standard classification metrics for phishing detection."""
    metrics: dict[str, float] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metrics


def metrics_to_frame(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Convert nested metric dict to a comparison DataFrame."""
    return pd.DataFrame(results).T.sort_values("f1", ascending=False)


def confusion_breakdown(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Return TN, FP, FN, TP for binary phishing detection."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def error_analysis_frame(
    x_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return misclassified examples for qualitative error analysis."""
    errors = x_test.copy()
    errors["true_label"] = y_true
    errors["pred_label"] = y_pred
    errors = errors[errors["true_label"] != errors["pred_label"]]
    return errors.head(top_n)
