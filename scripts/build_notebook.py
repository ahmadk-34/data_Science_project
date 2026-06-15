#!/usr/bin/env python3
"""Generate the full analysis notebook required for submission."""

import json
from pathlib import Path


def md(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text: str):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": text,
        "outputs": [],
        "execution_count": None,
    }


cells = [
    md(
        "# Phishing Website Detection — Critical Reproduction Study\n\n"
        "**Course:** Data Science in Cyber | **Source:** "
        "[TanayBhadula/phishing-website-detection](https://github.com/TanayBhadula/phishing-website-detection)"
    ),
    code(
        "import sys\nfrom pathlib import Path\n\n"
        "import matplotlib.pyplot as plt\nimport numpy as np\nimport pandas as pd\n"
        "import seaborn as sns\nfrom scipy.stats import kendalltau, spearmanr\n\n"
        "PROJECT_ROOT = Path('..').resolve()\n"
        "sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "from src.duplicates import duplicate_summary, conflicting_patterns_table, resolve_conflicts\n"
        "from src.evaluation import neutral_feature_significance_test, error_profile_by_outcome\n"
        "from src.experiments import (\n"
        "    reproduce_source_xgboost, run_split_comparison, encoding_ablation,\n"
        "    scaling_ablation, operational_analysis, repeated_group_aware_evaluation,\n"
        "    conflict_resolution_comparison,\n"
        ")\n"
        "from src.load_data import FEATURE_NAMES, TARGET_NAME, load_phishing_arff\n"
        "from src.splits import group_aware_split, split_prevalence_report\n\n"
        "sns.set_theme(style='whitegrid')\n"
        "DATA_PATH = PROJECT_ROOT / 'data' / 'phishing_websites.arff'\n"
        "df = load_phishing_arff(DATA_PATH)\n"
        "print('Shape:', df.shape)\ndf.head()"
    ),
    md("## 1. Data loading, inspection, and data quality"),
    code(
        "print('Columns:', df.columns.tolist())\n"
        "print('\\nDtypes:\\n', df[FEATURE_NAMES].dtypes.value_counts())\n"
        "print('\\nMissing values per feature:')\n"
        "missing = df[FEATURE_NAMES].isna().sum()\n"
        "print(missing[missing > 0] if missing.any() else 'None')\n"
        "print('\\nDuplicate feature rows:', df.duplicated(subset=FEATURE_NAMES).sum())"
    ),
    code(
        "profile = []\n"
        "for col in FEATURE_NAMES:\n"
        "    vals = df[col]\n"
        "    profile.append({\n"
        "        'feature': col, 'n_unique': vals.nunique(),\n"
        "        'mode': vals.mode().iloc[0],\n"
        "        'mode_coverage': (vals == vals.mode().iloc[0]).mean(),\n"
        "    })\n"
        "pd.DataFrame(profile).sort_values('n_unique')"
    ),
    md(
        "**Column/index sanity:** Features are ordinal {-1,0,1} heuristics from Abdelhamid et al. (2014). "
        "No temporal index exists — this is a static snapshot, so time-series EDA is not applicable."
    ),
    md("## 2. Exploratory Data Analysis"),
    code(
        "fig, ax = plt.subplots(figsize=(6,4))\n"
        "counts = df['is_phishing'].map({0:'Legitimate',1:'Phishing'}).value_counts()\n"
        "sns.barplot(x=counts.index, y=counts.values, palette=['#2ecc71','#e74c3c'], ax=ax)\n"
        "ax.set_title('Class balance (~44% phishing — higher than production streams)')\n"
        "plt.tight_layout(); plt.show()"
    ),
    code(
        "fig, axes = plt.subplots(2, 3, figsize=(12,6))\n"
        "for ax, feat in zip(axes.ravel(), FEATURE_NAMES[:6]):\n"
        "  sns.countplot(data=df, x=feat, hue='is_phishing', ax=ax)\n"
        "  ax.set_title(feat, fontsize=9)\n"
        "  ax.legend_.remove()\n"
        "plt.suptitle('Feature distributions (sample)')\n"
        "plt.tight_layout(); plt.show()"
    ),
    code(
        "melted = df[FEATURE_NAMES[:8]].melt()\n"
        "fig, ax = plt.subplots(figsize=(10,4))\n"
        "sns.boxplot(data=melted, x='variable', y='value', ax=ax)\n"
        "ax.set_title('Outlier view: discrete {-1,0,1} values (not continuous outliers)')\n"
        "plt.xticks(rotation=45); plt.tight_layout(); plt.show()"
    ),
    code("pd.crosstab(df['SSLfinal_State'], df['is_phishing'], normalize='index').round(3)"),
    code(
        "corr_rows = []\n"
        "y = df['is_phishing']\n"
        "for feat in FEATURE_NAMES:\n"
        "    x = df[feat]\n"
        "    corr_rows.append({\n"
        "        'feature': feat,\n"
        "        'pearson': x.corr(y),\n"
        "        'spearman': spearmanr(x,y).statistic,\n"
        "        'kendall': kendalltau(x,y).statistic,\n"
        "    })\n"
        "corr_df = pd.DataFrame(corr_rows).sort_values('spearman', key=abs, ascending=False)\n"
        "corr_df.head(10)"
    ),
    code(
        "spearman = df[FEATURE_NAMES].corr(method='spearman')\n"
        "plt.figure(figsize=(10,8))\n"
        "sns.heatmap(spearman, cmap='coolwarm', center=0)\n"
        "plt.title('Spearman correlation matrix')\n"
        "plt.tight_layout(); plt.show()"
    ),
    md(
        "**Correlation choice:** Spearman is preferred for discrete ordinal features; Kendall for rank ties. "
        "Large |ρ| (e.g., SSLfinal_State) is practically meaningful for phishing, not only statistically significant."
    ),
    md("## 3. Duplicate and conflicting-label analysis"),
    code("pd.Series(duplicate_summary(df)).to_frame('count')"),
    code("conflicting_patterns_table(df).head(10)"),
    md("## 4. Exact source reproduction"),
    code("pd.Series(reproduce_source_xgboost(df))"),
    md(
        "Source uses `random_state=12`, unstratified split, `XGBClassifier(learning_rate=0.4, max_depth=7)`. "
        "Its precision/recall default to **legitimate=positive**. Hard-label ROC-AUC is computable but "
        "collapses ranking to one operating point."
    ),
    md("## 5. Split comparison, group-aware repetition, conflict resolution"),
    code("holdout, cv = run_split_comparison(df)\nholdout.reset_index()"),
    code("repeated_group_aware_evaluation(df)"),
    code("conflict_resolution_comparison(df)"),
    md("## 6. Feature engineering ablations"),
    code("encoding_ablation(df)"),
    code("scaling_ablation(df)"),
    md("## 7. Threshold (validation) and prevalence projection"),
    code("test_sweep, prevalence, meta = operational_analysis(df)\nmeta"),
    code("prevalence"),
    code("test_sweep.head(8)"),
    md(
        "**Threshold policy:** operating threshold is selected on the **validation** partition (max F2). "
        "The test sweep above is descriptive only. Prevalence-adjusted precision assumes fixed TPR/FPR "
        "(Bayes projection), not empirical deployment drift."
    ),
    md("## 8. Error analysis with statistical test"),
    code(
        "from sklearn.ensemble import RandomForestClassifier\n"
        "from sklearn.pipeline import Pipeline\n"
        "from src.preprocessing import preprocessor_for_model\n\n"
        "x_tr, x_te, y_tr, y_te = group_aware_split(df)\n"
        "pipe = Pipeline([\n"
        "  ('prep', preprocessor_for_model('Random Forest')),\n"
        "  ('model', RandomForestClassifier(n_estimators=200, max_depth=12,\n"
        "    class_weight='balanced_subsample', random_state=42, n_jobs=-1)),\n"
        "])\n"
        "pipe.fit(x_tr, y_tr)\n"
        "pred = pipe.predict(x_te)\n"
        "proba = pipe.predict_proba(x_te)[:,1]\n"
        "pd.Series(neutral_feature_significance_test(x_te, y_te.values, pred))"
    ),
    code("error_profile_by_outcome(x_te, y_te.values, pred, proba)"),
    md("## 9. Optional: regenerate CSV artifacts"),
    code("import sys\n!{sys.executable} ../run_analysis.py"),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9.0"},
    },
    "cells": cells,
}

out = Path(__file__).resolve().parents[1] / "notebooks" / "analysis.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"Wrote {out}")
