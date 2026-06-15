# Final Project Report: Critical Evaluation of Phishing Website Detection

**Course:** Data Science in Cyber — Dr. Uri Itai  
**Student:** Ahmad Kaiss  
**Date:** June 2026

---

## Executive Summary

This project critically evaluates [TanayBhadula/phishing-website-detection](https://github.com/TanayBhadula/phishing-website-detection), which reports **~97.4% XGBoost accuracy** on the UCI Phishing Websites dataset.

**Stage 1 — Exact reproduction:** `random_state=12`, unstratified 80/20 split, `XGBClassifier(learning_rate=0.4, max_depth=7)` → **97.38% accuracy**.

**Stage 2 — Corrected evaluation:** phishing-positive metrics, probability-based ROC-AUC/PR-AUC, model-specific preprocessing, repeated group-aware hold-outs, conflict-resolution strategies, validation-based thresholding, and prevalence projection with stated assumptions.

**Key findings:**
- Source accuracy claim is **confirmed**.
- Source precision/recall (default positive class = legitimate) are **not phishing-detection metrics**.
- Hard-label ROC-AUC is **computable but not a ranking-based evaluation**.
- Group-aware XGBoost F1: **0.945–0.958** across 5 seeds vs **0.961–0.966** for source-style random splits — leakage contributes to optimism, but split composition also varies.
- Mann-Whitney test: incorrect predictions have more neutral features (p ≈ 2.5×10⁻⁷, Cohen's d ≈ 0.50).
- At 1% phishing prevalence, projected precision ≈ **23%** (assuming fixed TPR/FPR).

The source README describes a demo web app and mentions a possible browser extension. It does **not** explicitly claim production readiness; deployment risk is our **interpretation**, not a direct author claim.

---

## 1. Summary of the Source

Phishing website classification using 30 handcrafted URL/HTML features from the UCI dataset (11,055 rows). The reference trains multiple models and reports best XGBoost accuracy near 97.4%.

---

## 2. Critical Evaluation

### 2.1 Positive-class interpretation

Source labels: `1 = legitimate`, `-1 = phishing`. Default sklearn precision/recall treat **legitimate** as positive. Phishing-oriented metrics require remapping or `pos_label=-1`.

| Metric | Source (legit positive) | Corrected (phishing positive) |
|--------|----------------------:|------------------------------:|
| Precision | 0.971 | 0.977 |
| Recall | 0.981 | 0.965 |
| F1 | 0.976 | 0.971 |

### 2.2 ROC-AUC on hard labels

`roc_auc_score(y_test, y_pred_hard)` is mathematically defined but uses only one operating point per class, so it does **not** measure full ranking behavior. Proper evaluation uses `predict_proba` → **ROC-AUC 0.997**.

### 2.3 Duplicate and conflicting labels

| Statistic | Value |
|-----------|------:|
| Duplicate occurrences (`duplicated()`) | 5,270 |
| Rows in repeated groups | 7,884 |
| Conflicting patterns | 64 |
| Rows in conflicting patterns | 357 |

**Conflict-resolution strategies** (group-aware split, XGBoost):

| Strategy | Rows | F1 |
|----------|-----:|---:|
| keep_first | 5,785 | 0.955 |
| majority vote | 5,785 | 0.955 |
| drop_conflicts | 10,698 | 0.968 |

Keeping the first row is arbitrary for conflicting patterns; dropping ambiguous groups is the cleanest for supervised learning.

### 2.4 Repeated group-aware evaluation (XGBoost F1)

| Method | F1 (range / mean) |
|--------|-------------------|
| Source random hold-out (5 seeds) | 0.961 – 0.966 |
| Group hold-out (5 seeds) | 0.945 – 0.958 |
| StratifiedGroupKFold (5 folds) | 0.949 ± 0.005 |

The F1 decrease is **consistent but not solely attributable to leakage** — test-set prevalence and group composition also shift between splits.

### 2.5 Deployment interpretation (not an explicit source claim)

The source provides a Flask demo. We infer — not quote — that benchmark accuracy does not imply safe unsupervised deployment without prevalence calibration, drift monitoring, and threshold tuning.

---

## 3. Feature Engineering

- **Ordinal vs one-hot (logistic regression):** one-hot improves F1 (0.922 → 0.932) — equal spacing of {-1,0,1} is not justified for linear models.
- **Scaling ablation:** no change in hold-out predictions for this dataset; scaling retained as linear-model best practice.
- **Tree models:** no scaling applied.
- **Modern features not in dataset:** URL entropy, homoglyphs, CT log age, DNS reputation, redirect depth, page-text similarity — would be needed for contemporary phishing.

---

## 4. Reproducibility

Exact source settings reproduced (97.38% accuracy). Dependencies pinned. PDF report and executed notebook included. Five automated tests cover duplicate summaries, group isolation, and metrics.

---

## 5. Experimental Results

### 5.1 Metric definitions

- **Accuracy** = (TP+TN) / N  
- **Precision** = TP / (TP+FP)  
- **Recall** = TP / (TP+FN)  
- **F1** = 2PR / (P+R)  
- **F₂** = 5PR / (4P+R)  
- **MCC** = (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))  
- **ROC-AUC** — ranking quality across thresholds  
- **PR-AUC** — important under low prevalence  

### 5.2 Threshold methodology

1. Group-aware **train / validation / test** split  
2. Select threshold on **validation** (max F2) → **0.05**  
3. Evaluate **once** on test → F1 bootstrap mean **0.896** [0.880, 0.908]  
4. Test-set threshold sweep is **descriptive only**

### 5.3 Prevalence projection (assumes fixed TPR/FPR)

| Prevalence | Projected precision |
|------------|-------------------:|
| 1% | 0.231 |
| 5% | 0.610 |
| 10% | 0.768 |
| 44.3% | 0.959 |

---

## 6. Error Analysis

### Mann-Whitney U test (neutral-feature count)

| Group | Mean neutral features |
|-------|---------------------:|
| Correct | 3.01 |
| Incorrect | 3.60 |

U = 164525, **p = 2.54×10⁻⁷**, Cohen's d = **0.50**, 95% CI for difference: [0.39, 0.79].

Separate FP/FN/TN/TP profiles are in `results/error_profile_by_outcome.csv`.

---

## 7. Conclusions

1. Source accuracy claim: **supported**.  
2. Source metric interpretation: **flawed for phishing**.  
3. Duplicate leakage: **real**, quantified with repeated group splits.  
4. Conflicting labels: require explicit handling — not naive `keep_first`.  
5. Operational value: requires validation thresholds and prevalence-aware interpretation.

**Recommendation:** Baseline heuristic filter yes; standalone production defense no.

---

## 8. Summing It Up

| Item | Answer |
|------|--------|
| Problem | Phishing website detection |
| Reproduction | 97.38% source accuracy |
| Corrected group-aware F1 | 0.945–0.958 (repeated seeds) |
| Author accuracy supported? | Yes |
| Production-ready (explicit claim)? | No — inferred only |
| Main insight | Benchmark metrics overstate deployment performance |
