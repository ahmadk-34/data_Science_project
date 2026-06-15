"""Experiment runners: source reproduction and corrected evaluations."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .duplicates import feature_pattern_key_from_features
from .load_data import FEATURE_NAMES
from .evaluation import (
    classification_metrics,
    confusion_breakdown,
    metrics_to_frame,
    precision_at_prevalence,
    threshold_analysis,
)
from .preprocessing import preprocessor_for_model
from .splits import deduplicated_frame, group_aware_split, source_split, stratified_split

RANDOM_STATE = 42
SOURCE_RANDOM_STATE = 12


def reproduce_source_xgboost(frame: pd.DataFrame) -> Dict[str, float]:
    """
    Reproduce the reference notebook protocol:
    - original labels: 1=legitimate, -1=phishing
    - unstratified 80/20 split, random_state=12
    - XGBClassifier(learning_rate=0.4, max_depth=7)
    """
    x = frame[FEATURE_NAMES].copy()
    y_original = frame["Result"].values  # 1 legitimate, -1 phishing

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    x_train, x_test, y_train, y_test = train_test_split(
        x, y_original, test_size=0.2, random_state=SOURCE_RANDOM_STATE
    )

    label_encoder = LabelEncoder()
    label_encoder.fit([-1, 1])
    y_train_enc = label_encoder.transform(y_train)
    y_test_enc = label_encoder.transform(y_test)

    model = XGBClassifier(learning_rate=0.4, max_depth=7, eval_metric="logloss")
    model.fit(x_train, y_train_enc)
    y_pred_enc = model.predict(x_test)
    y_pred = label_encoder.inverse_transform(y_pred_enc)
    y_proba_legit = model.predict_proba(x_test)[:, list(label_encoder.classes_).index(1)]

    # Source-style metrics: positive class = 1 (legitimate)
    source_metrics = classification_metrics(
        y_test, y_pred, positive_label=1
    )
    source_metrics["accuracy"] = (y_pred == y_test).mean()

    # Source ROC-AUC flaw: hard labels instead of scores
    try:
        source_metrics["roc_auc_hard_labels"] = float(
            __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(
                y_test, y_pred
            )
        )
    except ValueError:
        source_metrics["roc_auc_hard_labels"] = float("nan")

    # Correct ROC-AUC for phishing detection (remap -1 -> 1 phishing)
    y_phish_test = (y_test == -1).astype(int)
    phishing_class_idx = list(label_encoder.classes_).index(-1)
    y_proba_phish = model.predict_proba(x_test)[:, phishing_class_idx]
    corrected = classification_metrics(y_phish_test, (y_pred == -1).astype(int), y_proba_phish)

    return {
        "source_accuracy": source_metrics["accuracy"],
        "source_precision_legit_positive": source_metrics["precision"],
        "source_recall_legit_positive": source_metrics["recall"],
        "source_f1_legit_positive": source_metrics["f1"],
        "source_roc_auc_hard_labels": source_metrics.get("roc_auc_hard_labels"),
        "corrected_phishing_precision": corrected["precision"],
        "corrected_phishing_recall": corrected["recall"],
        "corrected_phishing_f1": corrected["f1"],
        "corrected_phishing_roc_auc": corrected.get("roc_auc"),
        "corrected_phishing_pr_auc": corrected.get("pr_auc"),
    }


def _model_registry(y_train: pd.Series) -> Dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate_split(
    frame: pd.DataFrame,
    split_name: str,
    split_fn,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train all models on a given split strategy."""
    x_train, x_test, y_train, y_test = split_fn(frame)
    holdout: Dict[str, Dict[str, float]] = {}
    cv_rows: List[Dict] = []

    groups = feature_pattern_key_from_features(x_train)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    for name, estimator in _model_registry(y_train).items():
        prep = preprocessor_for_model(name)
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        cv_scores = cross_validate(
            pipe,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            groups=groups,
            n_jobs=-1,
        )
        for metric in scoring:
            cv_rows.append(
                {
                    "split": split_name,
                    "model": name,
                    "metric": metric,
                    "cv_mean": cv_scores[f"test_{metric}"].mean(),
                    "cv_std": cv_scores[f"test_{metric}"].std(),
                }
            )

        pipe.fit(x_train, y_train)
        y_pred = pipe.predict(x_test)
        y_proba = pipe.predict_proba(x_test)[:, 1]
        holdout[name] = classification_metrics(y_test, y_pred, y_proba)

        breakdown = confusion_breakdown(y_test, y_pred)
        breakdown.update({"split": split_name, "model": name})
        pd.DataFrame([breakdown])

    holdout_df = metrics_to_frame(holdout)
    holdout_df["split"] = split_name
    cv_df = pd.DataFrame(cv_rows)
    cv_df["split"] = split_name
    return holdout_df, cv_df


def run_split_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare random, stratified, deduplicated, and group-aware splits."""
    strategies = {
        "source_random": lambda f: source_split(f, random_state=SOURCE_RANDOM_STATE),
        "stratified": stratified_split,
        "deduplicated": lambda f: stratified_split(deduplicated_frame(f)),
        "group_aware": group_aware_split,
    }

    holdout_frames = []
    cv_frames = []
    for name, fn in strategies.items():
        holdout_df, cv_df = evaluate_split(frame, name, fn)
        holdout_frames.append(holdout_df)
        cv_frames.append(cv_df)

    holdout_all = pd.concat(holdout_frames)
    cv_all = pd.concat(cv_frames)
    return holdout_all, cv_all


def encoding_ablation(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare ordinal vs one-hot encoding for logistic regression."""
    x_train, x_test, y_train, y_test = stratified_split(frame)
    rows = []
    for encoding in ("ordinal", "onehot"):
        prep = preprocessor_for_model("Logistic Regression", encoding=encoding)
        pipe = Pipeline(
            [
                ("prep", prep),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        pipe.fit(x_train, y_train)
        y_pred = pipe.predict(x_test)
        y_proba = pipe.predict_proba(x_test)[:, 1]
        metrics = classification_metrics(y_test, y_pred, y_proba)
        metrics["encoding"] = encoding
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("encoding")


def scaling_ablation(frame: pd.DataFrame) -> pd.DataFrame:
    """Show effect of scaling on logistic regression only."""
    x_train, x_test, y_train, y_test = stratified_split(frame)
    rows = []
    for scale in (False, True):
        from .preprocessing import build_preprocessor

        prep = build_preprocessor(scale=scale, one_hot=False)
        pipe = Pipeline(
            [
                ("prep", prep),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        pipe.fit(x_train, y_train)
        y_pred = pipe.predict(x_test)
        y_proba = pipe.predict_proba(x_test)[:, 1]
        metrics = classification_metrics(y_test, y_pred, y_proba)
        metrics["scaled"] = scale
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("scaled")


def operational_analysis(
    frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Threshold sweep and realistic-prevalence precision for best model."""
    x_train, x_test, y_train, y_test = group_aware_split(frame)
    prep = preprocessor_for_model("XGBoost")
    pipe = Pipeline(
        [
            ("prep", prep),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train)
    y_proba = pipe.predict_proba(x_test)[:, 1]
    thresholds = threshold_analysis(y_test.values, y_proba)

    y_pred_default = (y_proba >= 0.5).astype(int)
    holdout = classification_metrics(y_test, y_pred_default, y_proba)
    breakdown = confusion_breakdown(y_test.values, y_pred_default)
    specificity = breakdown["tn"] / (breakdown["tn"] + breakdown["fp"])

    prevalence_rows = []
    for prev in [0.01, 0.05, 0.10, 0.443]:
        prevalence_rows.append(
            {
                "assumed_prevalence": prev,
                "adjusted_precision": precision_at_prevalence(
                    holdout["recall"], specificity, prev
                ),
            }
        )
    return thresholds, pd.DataFrame(prevalence_rows)
