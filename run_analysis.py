#!/usr/bin/env python3
"""Run full phishing detection pipeline and save artifacts for the report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from src.evaluation import classification_metrics, confusion_breakdown, metrics_to_frame
from src.load_data import FEATURE_NAMES, load_phishing_arff
from src.preprocessing import build_preprocessor, train_test_split_data

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "phishing_websites.arff"
RESULTS_DIR = PROJECT_ROOT / "results"


def save_class_balance(frame: pd.DataFrame) -> None:
    counts = frame["is_phishing"].value_counts().rename({0: "Legitimate", 1: "Phishing"})
    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot(kind="bar", color=["#2ecc71", "#e74c3c"], ax=ax)
    ax.set_title("Class Distribution (UCI Phishing Websites)")
    ax.set_ylabel("Count")
    ax.set_xlabel("Class")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "class_balance.png", dpi=150)
    plt.close(fig)


def save_feature_distributions(frame: pd.DataFrame) -> None:
    fig, axes = plt.subplots(6, 5, figsize=(18, 14))
    axes = axes.ravel()
    for idx, feature in enumerate(FEATURE_NAMES):
        sns.countplot(data=frame, x=feature, hue="is_phishing", ax=axes[idx])
        axes[idx].set_title(feature, fontsize=8)
        axes[idx].legend_.remove()
    plt.suptitle("Feature value counts by class (-1=suspicious, 0=neutral, 1=benign coding)")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "feature_distributions.png", dpi=120)
    plt.close(fig)


def correlation_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Pearson, Spearman, Kendall vs target."""
    rows = []
    y = frame["is_phishing"]
    for feature in FEATURE_NAMES:
        x = frame[feature]
        rows.append(
            {
                "feature": feature,
                "pearson": x.corr(y, method="pearson"),
                "spearman": spearmanr(x, y).statistic,
                "kendall": kendalltau(x, y).statistic,
            }
        )
    corr_df = pd.DataFrame(rows).sort_values("spearman", key=abs, ascending=False)
    corr_df.to_csv(RESULTS_DIR / "correlation_with_target.csv", index=False)

    top = corr_df.head(12)
    fig, ax = plt.subplots(figsize=(10, 6))
    x_pos = np.arange(len(top))
    width = 0.25
    ax.bar(x_pos - width, top["pearson"], width, label="Pearson")
    ax.bar(x_pos, top["spearman"], width, label="Spearman")
    ax.bar(x_pos + width, top["kendall"], width, label="Kendall")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(top["feature"], rotation=45, ha="right")
    ax.set_title("Correlation with phishing label (top 12 features)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "correlation_top_features.png", dpi=150)
    plt.close(fig)
    return corr_df


def redundancy_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag highly correlated feature pairs (|r| > 0.8)."""
    corr = frame[FEATURE_NAMES].corr(method="spearman")
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = corr.iloc[i, j]
            if abs(value) >= 0.8:
                pairs.append({"feature_a": cols[i], "feature_b": cols[j], "spearman_r": value})
    pair_df = pd.DataFrame(pairs).sort_values("spearman_r", key=abs, ascending=False)
    pair_df.to_csv(RESULTS_DIR / "redundant_feature_pairs.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Spearman correlation matrix (feature redundancy)")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "correlation_heatmap.png", dpi=120)
    plt.close(fig)
    return pair_df


def mutual_information(frame: pd.DataFrame) -> pd.DataFrame:
    mi = mutual_info_classif(
        frame[FEATURE_NAMES],
        frame["is_phishing"],
        random_state=RANDOM_STATE,
    )
    mi_df = (
        pd.DataFrame({"feature": FEATURE_NAMES, "mutual_info": mi})
        .sort_values("mutual_info", ascending=False)
    )
    mi_df.to_csv(RESULTS_DIR / "mutual_information.csv", index=False)
    return mi_df


def train_models(x_train, x_test, y_train, y_test) -> pd.DataFrame:
    preprocessor = build_preprocessor()
    models = {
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
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    holdout: dict[str, dict[str, float]] = {}
    cv_rows = []

    for name, estimator in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        cv_scores = cross_validate(pipe, x_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        for metric in scoring:
            cv_rows.append(
                {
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
        breakdown["model"] = name
        pd.DataFrame([breakdown]).to_csv(
            RESULTS_DIR / f"confusion_{name.replace(' ', '_').lower()}.csv",
            index=False,
        )

    metrics_df = metrics_to_frame(holdout)
    metrics_df.to_csv(RESULTS_DIR / "holdout_metrics.csv")
    pd.DataFrame(cv_rows).to_csv(RESULTS_DIR / "cv_metrics.csv", index=False)
    return metrics_df


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_phishing_arff(DATA_PATH)
    frame.to_csv(RESULTS_DIR / "dataset_overview.csv", index=False)

    summary = {
        "rows": len(frame),
        "columns": len(frame.columns),
        "phishing_rate": frame["is_phishing"].mean(),
        "missing_values": int(frame[FEATURE_NAMES].isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated(subset=FEATURE_NAMES).sum()),
    }
    pd.Series(summary).to_csv(RESULTS_DIR / "data_summary.csv")

    save_class_balance(frame)
    save_feature_distributions(frame)
    correlation_analysis(frame)
    redundancy_analysis(frame)
    mutual_information(frame)

    x_train, x_test, y_train, y_test = train_test_split_data(frame, random_state=RANDOM_STATE)
    metrics_df = train_models(x_train, x_test, y_train, y_test)
    print(metrics_df.round(4))
    print(f"\nArtifacts saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
