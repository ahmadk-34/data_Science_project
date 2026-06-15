"""Experiment runners: source reproduction and corrected evaluations."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .duplicates import feature_pattern_key_from_features, resolve_conflicts
from .evaluation import (
    bootstrap_metric_ci,
    classification_metrics,
    confusion_breakdown,
    metrics_to_frame,
    precision_at_prevalence,
    select_threshold_on_validation,
    threshold_analysis,
)
from .load_data import FEATURE_NAMES
from .preprocessing import preprocessor_for_model
from .splits import (
    group_aware_split,
    source_split,
    split_prevalence_report,
    stratified_split,
    train_val_test_split,
)

RANDOM_STATE = 42
SOURCE_RANDOM_STATE = 12
GROUP_SEEDS = [11, 22, 33, 44, 55]


def reproduce_source_xgboost(frame: pd.DataFrame) -> Dict[str, float]:
    """Reproduce reference notebook: random_state=12, XGB(0.4, 7)."""
    x = frame[FEATURE_NAMES].copy()
    y_original = frame["Result"].values

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    x_train, x_test, y_train, y_test = train_test_split(
        x, y_original, test_size=0.2, random_state=SOURCE_RANDOM_STATE
    )

    label_encoder = LabelEncoder()
    label_encoder.fit([-1, 1])
    y_train_enc = label_encoder.transform(y_train)

    model = XGBClassifier(learning_rate=0.4, max_depth=7, eval_metric="logloss")
    model.fit(x_train, y_train_enc)
    y_pred = label_encoder.inverse_transform(model.predict(x_test))

    source_metrics = classification_metrics(y_test, y_pred, positive_label=1)
    source_metrics["accuracy"] = float((y_pred == y_test).mean())

    from sklearn.metrics import roc_auc_score

    source_metrics["roc_auc_hard_labels"] = float(roc_auc_score(y_test, y_pred))

    y_phish_test = (y_test == -1).astype(int)
    phishing_idx = list(label_encoder.classes_).index(-1)
    y_proba_phish = model.predict_proba(x_test)[:, phishing_idx]
    corrected = classification_metrics(
        y_phish_test, (y_pred == -1).astype(int), y_proba_phish
    )

    return {
        "source_accuracy": source_metrics["accuracy"],
        "source_precision_legit_positive": source_metrics["precision"],
        "source_recall_legit_positive": source_metrics["recall"],
        "source_f1_legit_positive": source_metrics["f1"],
        "source_roc_auc_hard_labels": source_metrics["roc_auc_hard_labels"],
        "corrected_phishing_precision": corrected["precision"],
        "corrected_phishing_recall": corrected["recall"],
        "corrected_phishing_f1": corrected["f1"],
        "corrected_phishing_roc_auc": corrected.get("roc_auc", float("nan")),
        "corrected_phishing_pr_auc": corrected.get("pr_auc", float("nan")),
    }


def _model_registry() -> Dict:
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


def _train_xgboost_holdout(x_train, x_test, y_train, y_test) -> Dict[str, float]:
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
    y_pred = pipe.predict(x_test)
    y_proba = pipe.predict_proba(x_test)[:, 1]
    return classification_metrics(y_test, y_pred, y_proba)


def repeated_group_aware_evaluation(frame: pd.DataFrame) -> pd.DataFrame:
    """Repeat group-aware hold-outs and StratifiedGroupKFold across seeds."""
    rows: List[Dict] = []

    for seed in GROUP_SEEDS:
        x_tr, x_te, y_tr, y_te = group_aware_split(frame, random_state=seed)
        metrics = _train_xgboost_holdout(x_tr, x_te, y_tr, y_te)
        prev = split_prevalence_report(x_tr, y_tr, x_te, y_te)
        rows.append(
            {
                "method": "group_holdout",
                "seed": seed,
                "f1": metrics["f1"],
                "recall": metrics["recall"],
                "precision": metrics["precision"],
                **prev.to_dict(),
            }
        )

    x_train, x_test, y_train, y_test = stratified_split(frame)
    groups = feature_pattern_key_from_features(x_train)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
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
    cv_scores = cross_validate(
        pipe, x_train, y_train, cv=cv, scoring=["f1", "recall", "precision"], groups=groups
    )
    rows.append(
        {
            "method": "stratified_group_cv",
            "seed": RANDOM_STATE,
            "f1": cv_scores["test_f1"].mean(),
            "f1_std": cv_scores["test_f1"].std(),
            "recall": cv_scores["test_recall"].mean(),
            "precision": cv_scores["test_precision"].mean(),
        }
    )

    for seed in GROUP_SEEDS:
        x_tr, x_te, y_tr, y_te = source_split(frame, random_state=seed)
        metrics = _train_xgboost_holdout(x_tr, x_te, y_tr, y_te)
        rows.append(
            {
                "method": "source_random_holdout",
                "seed": seed,
                "f1": metrics["f1"],
                "recall": metrics["recall"],
                "precision": metrics["precision"],
            }
        )

    return pd.DataFrame(rows)


def conflict_resolution_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare deduplication / conflict-resolution strategies."""
    rows = []
    for strategy in ("keep_first", "majority", "drop_conflicts"):
        cleaned = resolve_conflicts(frame, strategy)
        x_tr, x_te, y_tr, y_te = group_aware_split(cleaned)
        metrics = _train_xgboost_holdout(x_tr, x_te, y_tr, y_te)
        metrics["strategy"] = strategy
        metrics["rows_after_cleaning"] = len(cleaned)
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("strategy")


def evaluate_split(frame: pd.DataFrame, split_name: str, split_fn) -> Tuple[pd.DataFrame, pd.DataFrame]:
    x_train, x_test, y_train, y_test = split_fn(frame)
    holdout: Dict[str, Dict[str, float]] = {}
    cv_rows: List[Dict] = []
    groups = feature_pattern_key_from_features(x_train)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    for name, estimator in _model_registry().items():
        pipe = Pipeline([("prep", preprocessor_for_model(name)), ("model", estimator)])
        cv_scores = cross_validate(
            pipe, x_train, y_train, cv=cv, scoring=scoring, groups=groups, n_jobs=-1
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

    holdout_df = metrics_to_frame(holdout)
    holdout_df["split"] = split_name
    return holdout_df, pd.DataFrame(cv_rows)


def run_split_comparison(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    strategies = {
        "source_random": lambda f: source_split(f, random_state=SOURCE_RANDOM_STATE),
        "stratified": stratified_split,
        "deduplicated_keep_first": lambda f: stratified_split(
            resolve_conflicts(f, "keep_first")
        ),
        "deduplicated_drop_conflicts": lambda f: stratified_split(
            resolve_conflicts(f, "drop_conflicts")
        ),
        "group_aware": group_aware_split,
    }
    holdout_frames, cv_frames = [], []
    for name, fn in strategies.items():
        h, c = evaluate_split(frame, name, fn)
        holdout_frames.append(h)
        cv_frames.append(c)
    return pd.concat(holdout_frames), pd.concat(cv_frames)


def encoding_ablation(frame: pd.DataFrame) -> pd.DataFrame:
    x_train, x_test, y_train, y_test = stratified_split(frame)
    rows = []
    for encoding in ("ordinal", "onehot"):
        pipe = Pipeline(
            [
                ("prep", preprocessor_for_model("Logistic Regression", encoding=encoding)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        )
        pipe.fit(x_train, y_train)
        metrics = classification_metrics(y_test, pipe.predict(x_test), pipe.predict_proba(x_test)[:, 1])
        metrics["encoding"] = encoding
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("encoding")


def scaling_ablation(frame: pd.DataFrame) -> pd.DataFrame:
    from .preprocessing import build_preprocessor

    x_train, x_test, y_train, y_test = stratified_split(frame)
    rows = []
    for scale in (False, True):
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(scale=scale, one_hot=False)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        )
        pipe.fit(x_train, y_train)
        metrics = classification_metrics(y_test, pipe.predict(x_test), pipe.predict_proba(x_test)[:, 1])
        metrics["scaled"] = scale
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("scaled")


def operational_analysis(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Train/val/test with threshold chosen on validation only.
    Test threshold sweep is descriptive; frozen threshold comes from validation.
    """
    x_train, x_val, x_test, y_train, y_val, y_test = train_val_test_split(frame)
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
    val_proba = pipe.predict_proba(x_val)[:, 1]
    test_proba = pipe.predict_proba(x_test)[:, 1]

    best_threshold = select_threshold_on_validation(y_val.values, val_proba, objective="f2")
    y_pred_test = (test_proba >= best_threshold).astype(int)

    val_sweep = threshold_analysis(y_val.values, val_proba)
    test_sweep = threshold_analysis(y_test.values, test_proba)

    holdout = classification_metrics(y_test, y_pred_test, test_proba)
    breakdown = confusion_breakdown(y_test.values, y_pred_test)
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

    f1_mean, f1_lo, f1_hi = bootstrap_metric_ci(
        y_test.values,
        y_pred_test,
        lambda yt, yp: classification_metrics(yt, yp)["f1"],
    )
    meta = {
        "validation_selected_threshold": best_threshold,
        "test_f1_bootstrap_mean": f1_mean,
        "test_f1_ci_low": f1_lo,
        "test_f1_ci_high": f1_hi,
        "assumption": "TPR and FPR fixed when prevalence changes (Bayes projection)",
    }
    return val_sweep, test_sweep, pd.DataFrame(prevalence_rows), meta


def summarize_repeated_f1(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated hold-out F1 for random vs group-aware splits."""
    repeated = repeated_group_aware_evaluation(frame)
    rows = []
    for method, label in (
        ("source_random_holdout", "source_random"),
        ("group_holdout", "group_aware"),
    ):
        subset = repeated[repeated["method"] == method]["f1"]
        rows.append(
            {
                "split_type": label,
                "f1_mean": subset.mean(),
                "f1_std": subset.std(),
                "f1_min": subset.min(),
                "f1_max": subset.max(),
                "n_repeats": len(subset),
            }
        )
    cv_row = repeated[repeated["method"] == "stratified_group_cv"].iloc[0]
    rows.append(
        {
            "split_type": "stratified_group_cv",
            "f1_mean": cv_row["f1"],
            "f1_std": cv_row.get("f1_std", float("nan")),
            "f1_min": float("nan"),
            "f1_max": float("nan"),
            "n_repeats": 5,
        }
    )
    return pd.DataFrame(rows)
