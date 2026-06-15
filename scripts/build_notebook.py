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
        "import seaborn as sns\nfrom scipy.stats import kendalltau, spearmanr\n"
        "from sklearn.feature_selection import mutual_info_classif\n\n"
        "PROJECT_ROOT = Path('..').resolve()\n"
        "sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "from src.duplicates import duplicate_summary, conflicting_patterns_table\n"
        "from src.evaluation import neutral_feature_significance_test, error_profile_by_outcome\n"
        "from src.experiments import (\n"
        "    reproduce_source_xgboost, run_split_comparison, encoding_ablation,\n"
        "    scaling_ablation, operational_analysis, repeated_group_aware_evaluation,\n"
        "    conflict_resolution_comparison, summarize_repeated_f1,\n"
        ")\n"
        "from src.load_data import FEATURE_NAMES, load_phishing_arff\n"
        "from src.splits import group_aware_split\n\n"
        "sns.set_theme(style='whitegrid')\n"
        "DATA_PATH = PROJECT_ROOT / 'data' / 'phishing_websites.arff'\n"
        "df = load_phishing_arff(DATA_PATH)\n"
        "print('Shape:', df.shape)\ndf.head()"
    ),
    md("## 1. Data loading, inspection, and data quality"),
    code(
        "print('Columns:', df.columns.tolist())\n"
        "print('\\nIndex type:', type(df.index), '| Row index meaningful?', False)\n"
        "print('\\nDtypes:\\n', df[FEATURE_NAMES].dtypes.value_counts())\n"
        "missing = df[FEATURE_NAMES].isna().sum()\n"
        "print('\\nMissing values:', 'None' if not missing.any() else missing[missing>0].to_dict())\n"
        "print('Duplicate feature rows:', df.duplicated(subset=FEATURE_NAMES).sum())"
    ),
    code(
        "profile = pd.DataFrame([{\n"
        "    'feature': c, 'n_unique': df[c].nunique(),\n"
        "    'mode': df[c].mode().iloc[0],\n"
        "    'mode_coverage': (df[c]==df[c].mode().iloc[0]).mean(),\n"
        "} for c in FEATURE_NAMES]).sort_values('n_unique')\nprofile"
    ),
    md(
        "**Temporal note:** No timestamp column exists. EDA is cross-sectional only.\n\n"
        "**Prevalence note:** ~44% phishing is far above typical URL-stream prevalence, "
        "so accuracy can overstate deployment usefulness."
    ),
    md("## 2. Exploratory Data Analysis (required workflow)"),
    code(
        "fig, ax = plt.subplots(figsize=(6,4))\n"
        "counts = df['is_phishing'].map({0:'Legitimate',1:'Phishing'}).value_counts()\n"
        "sns.barplot(x=counts.index, y=counts.values, palette=['#2ecc71','#e74c3c'], ax=ax)\n"
        "ax.set_title('Class balance')\nplt.tight_layout(); plt.show()"
    ),
    code(
        "fig, axes = plt.subplots(2, 3, figsize=(12,6))\n"
        "for ax, feat in zip(axes.ravel(), FEATURE_NAMES[:6]):\n"
        "    sns.countplot(data=df, x=feat, hue='is_phishing', ax=ax)\n"
        "    ax.set_title(feat, fontsize=9); ax.legend_.remove()\n"
        "plt.suptitle('Feature distributions (sample of 6/30)')\nplt.tight_layout(); plt.show()"
    ),
    code(
        "melted = df[FEATURE_NAMES[:8]].melt()\n"
        "fig, ax = plt.subplots(figsize=(10,4))\n"
        "sns.boxplot(data=melted, x='variable', y='value', ax=ax)\n"
        "ax.set_title('Outliers: discrete {-1,0,1} coding (not continuous tails)')\n"
        "plt.xticks(rotation=45); plt.tight_layout(); plt.show()"
    ),
    code("pd.crosstab(df['SSLfinal_State'], df['is_phishing'], normalize='index').round(3)"),
    code(
        "corr_rows = []\n"
        "y = df['is_phishing']\n"
        "for feat in FEATURE_NAMES:\n"
        "    x = df[feat]\n"
        "    corr_rows.append({'feature': feat, 'pearson': x.corr(y),\n"
        "        'spearman': spearmanr(x,y).statistic, 'kendall': kendalltau(x,y).statistic})\n"
        "corr_df = pd.DataFrame(corr_rows).sort_values('spearman', key=abs, ascending=False)\n"
        "corr_df.head(10)"
    ),
    code(
        "spearman = df[FEATURE_NAMES].corr(method='spearman')\n"
        "plt.figure(figsize=(10,8)); sns.heatmap(spearman, cmap='coolwarm', center=0)\n"
        "plt.title('Spearman correlation matrix'); plt.tight_layout(); plt.show()\n"
        "pairs = []\n"
        "cols = spearman.columns\n"
        "for i in range(len(cols)):\n"
        "    for j in range(i+1, len(cols)):\n"
        "        if abs(spearman.iloc[i,j]) >= 0.8:\n"
        "            pairs.append((cols[i], cols[j], spearman.iloc[i,j]))\n"
        "pd.DataFrame(pairs, columns=['a','b','spearman_r']).sort_values('spearman_r', key=abs, ascending=False)"
    ),
    code(
        "mi = mutual_info_classif(df[FEATURE_NAMES], df['is_phishing'], random_state=42)\n"
        "pd.DataFrame({'feature': FEATURE_NAMES, 'mutual_info': mi}).sort_values('mutual_info', ascending=False).head(10)"
    ),
    md(
        "**Correlation methodology:** Pearson assumes linearity; Spearman captures monotonic "
        "ordinal relationships (preferred here); Kendall is robust with ties. "
        "SSLfinal_State and URL_of_Anchor show practically large associations with phishing risk."
    ),
    md("## 3. Duplicate and conflicting-label analysis"),
    code("pd.Series(duplicate_summary(df)).to_frame('count')"),
    code("conflicting_patterns_table(df).head(10)"),
    md("## 4. Exact source reproduction"),
    code("pd.Series(reproduce_source_xgboost(df))"),
    md(
        "Source: `random_state=12`, unstratified split, `XGB(learning_rate=0.4, max_depth=7)`. "
        "Default sklearn metrics use **legitimate=positive**. Hard-label ROC-AUC is computable "
        "but does not evaluate ranking across thresholds."
    ),
    md("## 5. Split comparison with repeated group-aware evaluation"),
    code("holdout, cv = run_split_comparison(df)\nholdout.reset_index()"),
    code("summarize_repeated_f1(df)"),
    code("repeated_group_aware_evaluation(df)"),
    code("conflict_resolution_comparison(df)"),
    md(
        "**Leakage note:** F1 drop under group-aware splits is consistent across seeds but also "
        "reflects changing test prevalence/composition — not leakage alone."
    ),
    md("## 6. Feature engineering ablations"),
    code("encoding_ablation(df)"),
    code("scaling_ablation(df)"),
    md("## 7. Threshold selection (validation) and prevalence projection"),
    code("val_sweep, test_sweep, prevalence, meta = operational_analysis(df)\nmeta"),
    code(
        "best_t = meta['validation_selected_threshold']\n"
        "print('Threshold selected on VALIDATION:', best_t)\n"
        "val_sweep.loc[val_sweep['threshold']==best_t]"
    ),
    code(
        "print('Descriptive TEST sweep (not used to pick threshold):')\n"
        "test_sweep.head(8)"
    ),
    code("prevalence"),
    md(
        "**Threshold policy:** final threshold chosen on validation (max F2). "
        "Test sweep is descriptive only. Prevalence-adjusted precision assumes fixed TPR/FPR."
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
        "pred = pipe.predict(x_te); proba = pipe.predict_proba(x_te)[:,1]\n"
        "stats = pd.Series(neutral_feature_significance_test(x_te, y_te.values, pred))\n"
        "stats"
    ),
    md(
        "**Mann-Whitney U** (incorrect > correct neutral-feature count): report U, p-value, "
        "Cohen's d, and 95% CI for mean difference. This supports the descriptive gap "
        "between 3.01 and 3.60 neutral features."
    ),
    code("error_profile_by_outcome(x_te, y_te.values, pred, proba)"),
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
