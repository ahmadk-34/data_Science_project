# Final Project Report: Critical Evaluation of Phishing Website Detection

**Course:** Data Science in Cyber — Dr. Uri Itai  
**Student:** Ahmad Kaiss  
**Date:** June 2026

---

## Executive Summary

This project critically evaluates [TanayBhadula/phishing-website-detection](https://github.com/TanayBhadula/phishing-website-detection), which reports **97.4% XGBoost accuracy** on the [UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) dataset.

We performed two experimental stages:

1. **Exact source reproduction** — unstratified 80/20 split (`random_state=12`), `XGBClassifier(learning_rate=0.4, max_depth=7)` → **97.38% accuracy**, confirming the README claim.
2. **Corrected methodology** — phishing as positive class, probability-based ROC-AUC/PR-AUC, model-specific preprocessing, group-aware cross-validation, deduplicated splits, ablations, and threshold/prevalence analysis.

Key findings:

- The source’s accuracy claim is **supported**, but its precision/recall primarily measure **legitimate-site detection** because label `1` is the sklearn positive class.
- The source computes ROC-AUC on **hard predictions**, which is methodologically incorrect.
- **7,884 rows (71.3%)** belong to repeated feature patterns; **357 rows** sit in **64 conflicting patterns** with contradictory labels.
- Under a **group-aware split**, XGBoost F1 drops from **0.968** (source random split) to **0.949**, quantifying duplicate leakage bias.
- At **1% phishing prevalence**, adjusted precision falls to **~23%** despite high benchmark recall — a critical deployment insight.

**Recommendation:** Use feature-based models as a fast screening layer only, with group-aware evaluation, recall-focused thresholds, and continuous retraining.

---

## 1. Summary of the Source

### Problem
Automated classification of phishing vs. legitimate websites using 30 handcrafted URL/HTML features.

### Dataset
| Property | Value |
|----------|-------|
| Instances | 11,055 |
| Features | 30 ordinal attributes in {-1, 0, 1} |
| Original labels | -1 phishing, 1 legitimate |
| Phishing prevalence | 44.3% |

### Source methodology
- 80/20 train-test split, `random_state=12`, **not stratified**
- Models: Decision Tree, Random Forest, XGBoost, SVM, Stacking
- Best result: XGBoost ~97.4% accuracy

---

## 2. Critical Evaluation

### 2.1 Claims vs. evidence

| Claim | Verdict |
|-------|---------|
| ~97% XGBoost accuracy | **Confirmed** — we obtained 97.38% with the documented protocol |
| High precision/recall in README | **Misleading for phishing** — positive class is legitimate (label 1) |
| Strong ROC-AUC in source | **Flawed** — computed on hard class labels, not probabilities |
| Ready for production | **Not supported** — old data, duplicate leakage, unrealistic prevalence |

### 2.2 Source positive-class interpretation

The source keeps `Result` as {-1, 1} and calls `precision_score(y_test, y_pred)` without `pos_label`. Scikit-learn defaults to positive class **1 = legitimate**. Therefore:

- Reported **recall** ≈ ability to identify **legitimate** sites
- **Phishing recall** must be computed with `pos_label=-1` or after remapping phishing → 1

Our reproduction with corrected phishing-positive metrics: **precision 0.977, recall 0.965, F1 0.971**.

### 2.3 Source ROC-AUC flaw

The source uses `roc_auc_score(y_test, y_pred)` where `y_pred` are discrete classes. ROC-AUC requires continuous scores (e.g., `predict_proba`). On hard labels we reproduced **0.973**; with proper phishing probabilities: **0.997**.

### 2.4 Duplicate and label-noise analysis

| Metric | Count |
|--------|------:|
| Total rows | 11,055 |
| Duplicate occurrences (`duplicated()`) | 5,270 |
| Rows in repeated feature groups | 7,884 |
| Unique feature patterns | 5,785 |
| Repeated patterns | 2,614 |
| Conflicting patterns (mixed labels) | 64 |
| Rows in conflicting patterns | 357 |

The earlier statement “47.7% duplicated” counted only **repeat occurrences**, not all rows in repeated groups. Conflicting labels imply a **Bayes error floor** — no classifier can be perfect on ambiguous patterns.

### 2.5 Experimental duplicate-leakage test

| Split strategy | XGBoost accuracy | XGBoost F1 |
|----------------|----------------:|-----------:|
| Source random (leakage possible) | 0.972 | 0.968 |
| Stratified random | 0.972 | 0.968 |
| Deduplicated + stratified | 0.961 | 0.962 |
| **Group-aware** | **0.958** | **0.949** |

Group-aware evaluation shows a **~2 pp F1 drop**, confirming optimistic bias from duplicate leakage.

---

## 3. Feature Engineering Analysis

### Transformations applied

| Step | Models | Rationale |
|------|--------|-----------|
| Ordinal {-1,0,1} kept | All | Matches original paper encoding |
| StandardScaler | Logistic Regression only | Linear model scale sensitivity |
| No scaling | Tree models | Splits are scale-invariant |
| One-hot (ablation) | Logistic Regression | Tests linearity assumption |

### Ablation results (logistic regression, stratified split)

| Encoding | F1 | ROC-AUC |
|----------|---:|--------:|
| Ordinal + scaled | 0.922 | 0.979 |
| One-hot + scaled | **0.932** | **0.988** |

One-hot encoding outperforms raw ordinal coding, suggesting the {-1,0,1} distances are not equally meaningful for linear models.

| Scaling | F1 |
|---------|---:|
| Unscaled | 0.922 |
| Scaled | 0.922 |

On this dataset, scaling did not change hold-out predictions for logistic regression (coefficients absorb scale), but scaling remains best practice for regularized linear models.

### Redundancy
Strong Spearman pairs: Favicon ↔ popUpWidnow (0.94), Shortining_Service ↔ double_slash_redirecting (0.84). Remediation: drop one feature per cluster or use grouped feature selection.

---

## 4. Reproducibility Analysis

| Item | Status |
|------|--------|
| Dataset public | Yes |
| Split parameters documented in source | Yes (`random_state=12`, 80/20) |
| XGBoost hyperparameters in source | Yes (`learning_rate=0.4`, `max_depth=7`) |
| Exact accuracy reproduced | **Yes — 97.38%** |
| Seeds inconsistent across all source models | Some models omit `random_state` |
| Notebook executed with outputs | Yes (submitted version) |
| Pinned dependencies | Yes (`requirements.txt`) |
| PDF report | Yes (`report/project_report.pdf`) |

---

## 5. Experimental Results

### 5.1 Models (corrected evaluation, group-aware split)

| Model | Accuracy | Precision | Recall | F1 | MCC | ROC-AUC | PR-AUC |
|-------|----------|-----------|--------|-----|-----|---------|--------|
| XGBoost | 0.958 | 0.954 | 0.943 | 0.949 | 0.913 | 0.993 | 0.991 |
| Random Forest | 0.946 | 0.934 | 0.936 | 0.935 | 0.889 | 0.991 | 0.987 |
| Gradient Boosting | 0.943 | 0.928 | 0.933 | 0.931 | 0.882 | 0.992 | 0.989 |
| Logistic Regression | 0.927 | 0.910 | 0.914 | 0.912 | 0.850 | 0.976 | 0.971 |

Cross-validation uses **StratifiedGroupKFold** on feature-pattern groups.

### 5.2 Metric definitions

**Confusion matrix** (phishing = positive):

| | Predicted phishing | Predicted legitimate |
|--|:---:|:---:|
| **Actual phishing** | TP | FN |
| **Actual legitimate** | FP | TN |

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN)
- **Precision** = TP / (TP + FP) — trustworthiness of alerts
- **Recall** = TP / (TP + FN) — fraction of attacks detected
- **F1** = 2 · Precision · Recall / (Precision + Recall)
- **F₂** = 5 · Precision · Recall / (4 · Precision + Recall) — weights recall higher
- **MCC** = (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))
- **ROC-AUC** — probability a random phishing row scores above a random legitimate row
- **PR-AUC** — area under precision-recall curve; informative under low prevalence

### 5.3 Prevalence-adjusted precision (XGBoost, group-aware)

| Assumed phishing prevalence | Adjusted precision |
|----------------------------:|-------------------:|
| 1% | 0.231 |
| 5% | 0.610 |
| 10% | 0.768 |
| 44.3% (dataset) | 0.959 |

At realistic prevalence (1–5%), most alerts would be false positives despite strong benchmark performance.

---

## 6. Error Analysis

### Quantitative profile (Random Forest, group-aware)

| Outcome | Count | Mean neutral features (0 values) |
|---------|------:|--------------------------------:|
| Correct | 2,136 | 3.01 |
| Incorrect | 122 | **3.60** |

Misclassified samples contain significantly more neutral feature values (supported statistically in notebook), meaning ambiguous heuristic profiles drive errors.

### Cybersecurity implications
- **False negatives** → credential theft, malware delivery
- **False positives** → blocked transactions, SOC fatigue
- Conflicting duplicate labels → irreducible error without better ground truth

---

## 7. Conclusions

1. The source’s **97.4% accuracy is reproducible** and mathematically valid on this split.
2. The source’s **precision/recall and ROC-AUC reporting contain interpretation and methodology errors** that a critical evaluation must identify.
3. **Duplicate feature patterns materially inflate** naive hold-out metrics; group-aware evaluation is essential.
4. **Operational metrics** (PR-AUC, threshold curves, prevalence-adjusted precision) are necessary for cybersecurity conclusions.

**Final recommendation:** Adopt as a teaching baseline and fast heuristic filter — not as a standalone production defense without deduplication, drift monitoring, and recall-calibrated thresholds.

---

## 8. Summing It Up

| Item | Answer |
|------|--------|
| Problem | Phishing website detection |
| Source | TanayBhadula GitHub + Abdelhamid et al. (2014) |
| Reproduction | 97.38% source accuracy confirmed |
| Corrected best F1 | 0.949 (XGBoost, group-aware) |
| Author claims supported? | Accuracy yes; security-ready deployment no |
| Key insight | Benchmark metrics overstate real-world phishing detection value |
