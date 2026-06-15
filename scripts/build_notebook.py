#!/usr/bin/env python3
"""Generate the analysis notebook from project modules."""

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
        "# Phishing Website Detection — Reproducibility and Critical Evaluation\n\n"
        "**Course:** Data Science in Cyber | **Source:** "
        "[TanayBhadula/phishing-website-detection](https://github.com/TanayBhadula/phishing-website-detection)"
    ),
    code(
        "import sys\nfrom pathlib import Path\nimport pandas as pd\n"
        "PROJECT_ROOT = Path('..').resolve()\n"
        "sys.path.insert(0, str(PROJECT_ROOT))\n"
        "from src.load_data import FEATURE_NAMES, load_phishing_arff\n"
        "from src.duplicates import duplicate_summary, conflicting_patterns_table\n"
        "from src.experiments import reproduce_source_xgboost, run_split_comparison\n"
        "from src.experiments import encoding_ablation, scaling_ablation, operational_analysis\n"
        "DATA_PATH = PROJECT_ROOT / 'data' / 'phishing_websites.arff'\n"
        "df = load_phishing_arff(DATA_PATH)\nprint(df.shape)\ndf.head()"
    ),
    md("## 1. Data loading and duplicate analysis"),
    code(
        "dup = duplicate_summary(df)\n"
        "pd.Series(dup).to_frame('count')"
    ),
    code("conflicting_patterns_table(df).head(10)"),
    md(
        "**Interpretation:** `duplicate_occurrences` counts rows after the first copy of each pattern. "
        "`rows_in_repeated_groups` counts every row that belongs to a non-unique pattern. "
        "Conflicting labels cap the achievable accuracy."
    ),
    md("## 2. Exact source reproduction"),
    code("source = reproduce_source_xgboost(df)\npd.Series(source)"),
    md(
        "The source notebook uses `random_state=12`, an unstratified 80/20 split, and "
        "`XGBClassifier(learning_rate=0.4, max_depth=7)`. Its precision/recall use label `1` "
        "(legitimate) as the positive class. ROC-AUC on hard labels is methodologically incorrect."
    ),
    md("## 3. Corrected split comparison"),
    code("holdout, cv = run_split_comparison(df)\nholdout.reset_index().head(12)"),
    md("## 4. Encoding and scaling ablations (logistic regression)"),
    code("encoding_ablation(df)"),
    code("scaling_ablation(df)"),
    md("## 5. Threshold and prevalence analysis"),
    code("thresholds, prevalence = operational_analysis(df)\nthresholds.head(10)"),
    code("prevalence"),
    md("## 6. Run full pipeline for artifacts"),
    code("!python ../run_analysis.py"),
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
