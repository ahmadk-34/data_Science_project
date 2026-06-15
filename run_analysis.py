#!/usr/bin/env python3
"""Run full phishing detection pipeline and save artifacts for the report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kendalltau, spearmanr
from sklearn.feature_selection import mutual_info_classif

from src.duplicates import conflicting_patterns_table, duplicate_summary
from src.evaluation import (
    error_profile,
    error_profile_by_outcome,
    neutral_feature_significance_test,
)
from src.experiments import (
    conflict_resolution_comparison,
    encoding_ablation,
    operational_analysis,
    reproduce_source_xgboost,
    repeated_group_aware_evaluation,
    run_split_comparison,
    scaling_ablation,
    summarize_repeated_f1,
)
from src.load_data import FEATURE_NAMES, load_phishing_arff
from src.preprocessing import train_test_split_data
from src.splits import group_aware_split, stratified_split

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
    plt.suptitle("Feature value counts by class (-1=suspicious, 0=neutral, 1=benign)")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "feature_distributions.png", dpi=120)
    plt.close(fig)


def correlation_analysis(frame: pd.DataFrame) -> pd.DataFrame:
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


def column_profile(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURE_NAMES:
        values = frame[feature]
        rows.append(
            {
                "feature": feature,
                "n_unique": values.nunique(),
                "mode": values.mode().iloc[0],
                "mode_coverage": (values == values.mode().iloc[0]).mean(),
            }
        )
    profile = pd.DataFrame(rows)
    profile.to_csv(RESULTS_DIR / "column_profile.csv", index=False)
    return profile


def mutual_information(frame: pd.DataFrame) -> pd.DataFrame:
    mi = mutual_info_classif(
        frame[FEATURE_NAMES],
        frame["is_phishing"],
        random_state=RANDOM_STATE,
    )
    mi_df = pd.DataFrame({"feature": FEATURE_NAMES, "mutual_info": mi}).sort_values(
        "mutual_info", ascending=False
    )
    mi_df.to_csv(RESULTS_DIR / "mutual_information.csv", index=False)
    return mi_df


def save_error_analysis(frame: pd.DataFrame) -> None:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline

    from src.preprocessing import preprocessor_for_model

    x_train, x_test, y_train, y_test = group_aware_split(frame)
    pipe = Pipeline(
        [
            ("prep", preprocessor_for_model("Random Forest")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train)
    y_pred = pipe.predict(x_test)
    y_proba = pipe.predict_proba(x_test)[:, 1]

    profile = error_profile(x_test, y_test.values, y_pred, y_proba)
    profile.to_csv(RESULTS_DIR / "error_profile.csv", index=False)

    by_outcome = error_profile_by_outcome(x_test, y_test.values, y_pred, y_proba)
    by_outcome.to_csv(RESULTS_DIR / "error_profile_by_outcome.csv", index=False)

    sig = neutral_feature_significance_test(x_test, y_test.values, y_pred)
    pd.Series(sig).to_csv(RESULTS_DIR / "neutral_feature_significance.csv")

    analysis = x_test.copy()
    analysis["true_label"] = y_test.values
    analysis["pred_label"] = y_pred
    analysis["neutral_count"] = (analysis[FEATURE_NAMES] == 0).sum(axis=1)
    fp = analysis[(analysis["true_label"] == 0) & (analysis["pred_label"] == 1)].copy()
    fn = analysis[(analysis["true_label"] == 1) & (analysis["pred_label"] == 0)].copy()
    fp["error_type"] = "false_positive"
    fn["error_type"] = "false_negative"
    pd.concat([fp, fn]).head(20).to_csv(RESULTS_DIR / "error_examples.csv", index=False)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_phishing_arff(DATA_PATH)

    dup = duplicate_summary(frame)
    pd.Series(dup).to_csv(RESULTS_DIR / "duplicate_summary.csv")
    conflicting_patterns_table(frame).to_csv(RESULTS_DIR / "conflicting_patterns.csv")

    summary = {
        **dup,
        "phishing_rate": frame["is_phishing"].mean(),
        "missing_values": int(frame[FEATURE_NAMES].isna().sum().sum()),
    }
    pd.Series(summary).to_csv(RESULTS_DIR / "data_summary.csv")

    save_class_balance(frame)
    save_feature_distributions(frame)
    correlation_analysis(frame)
    redundancy_analysis(frame)
    column_profile(frame)
    mutual_information(frame)

    source_metrics = reproduce_source_xgboost(frame)
    pd.Series(source_metrics).to_csv(RESULTS_DIR / "source_reproduction.csv")
    print("Source reproduction:", source_metrics)

    holdout_all, cv_all = run_split_comparison(frame)
    holdout_all.to_csv(RESULTS_DIR / "split_comparison_holdout.csv")
    cv_all.to_csv(RESULTS_DIR / "split_comparison_cv.csv")

    encoding_ablation(frame).to_csv(RESULTS_DIR / "encoding_ablation.csv")
    scaling_ablation(frame).to_csv(RESULTS_DIR / "scaling_ablation.csv")

    repeated_group_aware_evaluation(frame).to_csv(
        RESULTS_DIR / "repeated_group_evaluation.csv", index=False
    )
    conflict_resolution_comparison(frame).to_csv(
        RESULTS_DIR / "conflict_resolution_comparison.csv"
    )

    val_sweep, test_sweep, prevalence, op_meta = operational_analysis(frame)
    val_sweep.to_csv(RESULTS_DIR / "threshold_analysis_validation.csv", index=False)
    test_sweep.to_csv(RESULTS_DIR / "threshold_analysis_test_descriptive.csv", index=False)
    prevalence.to_csv(RESULTS_DIR / "prevalence_precision.csv", index=False)
    pd.Series(op_meta).to_csv(RESULTS_DIR / "operational_threshold_meta.csv")
    summarize_repeated_f1(frame).to_csv(RESULTS_DIR / "repeated_f1_summary.csv", index=False)

    save_error_analysis(frame)

    best = holdout_all.reset_index().query("split == 'group_aware'").sort_values(
        "f1", ascending=False
    )
    print("\nGroup-aware holdout (top models):")
    print(best.head(5).to_string(index=False))
    print(f"\nArtifacts saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
