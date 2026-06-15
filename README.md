# Data Science in Cyber — Final Project

Critical reproduction and evaluation of **phishing website detection** using the UCI Phishing Websites dataset.

## Selected Source

| Item | Link |
|------|------|
| **Article / tutorial** | [Phishing Website Detection (GitHub README & project description)](https://github.com/TanayBhadula/phishing-website-detection) |
| **Original paper** | Abdelhamid, Ayesh & Thabtah (2014), *Phishing detection based Associative Classification data mining*, Expert Systems with Applications |
| **Original dataset** | [UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) |
| **Reference implementation** | [TanayBhadula/phishing-website-detection](https://github.com/TanayBhadula/phishing-website-detection) |

The reference project trains Decision Tree, Random Forest, XGBoost, SVM, and a stacking ensemble on the same UCI dataset and reports **~97.4% test accuracy** for XGBoost.

## Problem

Classify websites as **phishing** or **legitimate** using 30 hand-crafted URL/HTML features. False negatives (missed phishing) expose users to credential theft; false positives block legitimate business sites.

## Repository Structure

```
data_Science_project/
├── data/phishing_websites.arff      # UCI training data
├── notebooks/analysis.ipynb         # Main executable notebook
├── src/                             # Reusable modules
├── results/                         # Figures and metric tables
├── report/project_report.md         # Full written report (export to PDF)
├── run_analysis.py                  # Pipeline script
├── requirements.txt
└── README.md
```

## Setup

```bash
cd data_Science_project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Execution

**Option A — Notebook (recommended for submission):**

```bash
jupyter notebook notebooks/analysis.ipynb
```

**Option B — Script:**

```bash
python3 run_analysis.py
```

Outputs are written to `results/`.

## Dataset

- **Source:** UCI Machine Learning Repository — Phishing Websites
- **Size:** 11,055 labeled websites
- **Features:** 30 ordinal attributes coded as `-1` (phishy), `0` (suspicious), `1` (legitimate)
- **Target:** `Result` — mapped to `is_phishing` (1 = phishing, 0 = legitimate)

## Author

Individual course project — Data Science in Cyber, University of Haifa.

**Submission deadline:** Friday, July 10, 2026, 23:59.
