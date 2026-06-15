"""Model evaluation helpers with cybersecurity-oriented metrics."""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    positive_label: int = 1,
) -> Dict[str, float]:
    """Compute classification metrics for a chosen positive class."""
    metrics: Dict[str, float] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, pos_label=positive_label, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, pos_label=positive_label, zero_division=0
        ),
        "f1": f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
        "f2": fbeta_score(
            y_true, y_pred, beta=2, pos_label=positive_label, zero_division=0
        ),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        metrics["pr_auc"] = average_precision_score(y_true, y_proba)
    return metrics


def metrics_to_frame(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert nested metric dict to a comparison DataFrame."""
    return pd.DataFrame(results).T.sort_values("f1", ascending=False)


def confusion_breakdown(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    """Return TN, FP, FN, TP for binary phishing detection."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def precision_at_prevalence(
    recall: float,
    specificity: float,
    target_prevalence: float,
) -> float:
    """Positive predictive value when deployment prevalence differs from training."""
    sensitivity = recall
    false_positive_rate = 1.0 - specificity
    numerator = sensitivity * target_prevalence
    denominator = numerator + false_positive_rate * (1.0 - target_prevalence)
    return numerator / denominator if denominator > 0 else 0.0


def threshold_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Sweep decision thresholds and report operational metrics."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)

    rows = []
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        metrics = classification_metrics(y_true, y_pred, y_proba)
        rows.append(
            {
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "f2": metrics["f2"],
                **confusion_breakdown(y_true, y_pred),
            }
        )
    return pd.DataFrame(rows)


def error_profile(
    x_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Quantitative comparison of correct vs incorrect predictions."""
    analysis = x_test.copy()
    analysis["true_label"] = y_true
    analysis["pred_label"] = y_pred
    analysis["correct"] = analysis["true_label"] == analysis["pred_label"]
    analysis["neutral_count"] = (analysis[x_test.columns] == 0).sum(axis=1)
    if y_proba is not None:
        analysis["confidence"] = y_proba

    summary = (
        analysis.groupby("correct")
        .agg(
            count=("correct", "size"),
            mean_neutral=("neutral_count", "mean"),
            std_neutral=("neutral_count", "std"),
        )
        .reset_index()
    )
    return summary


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
