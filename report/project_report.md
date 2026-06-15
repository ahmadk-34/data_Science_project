# Final Project Report: Critical Evaluation of Phishing Website Detection

**Course:** Data Science in Cyber — Dr. Uri Itai  
**Student:** Ahmad Kaiss  
**Date:** June 2026  
**Submission deadline:** July 10, 2026

---

## Executive Summary

This project critically evaluates the GitHub tutorial project [TanayBhadula/phishing-website-detection](https://github.com/TanayBhadula/phishing-website-detection), which applies machine learning to the UCI Phishing Websites dataset. The tutorial claims **97.4% accuracy** using XGBoost on a static 80/20 train-test split.

We reproduced the experimental setup using the same public dataset (11,055 websites, 30 features) and trained four classifiers: Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting. Our best model (Gradient Boosting) achieved **96.7% accuracy**, **96.3% F1**, **95.9% recall**, and **0.995 ROC-AUC** on a held-out test set with stratified sampling and 5-fold cross-validation.

The author's headline accuracy claim is **broadly supported**, but several methodological weaknesses limit confidence in real-world deployment:

1. **47.7% duplicate feature vectors** in the dataset are not addressed in the reference project.
2. **No temporal validation** — phishing tactics evolve; a static 2014-era feature set may not generalize.
3. **Accuracy alone** obscures the security trade-off between false negatives (missed attacks) and false positives (blocked legitimate sites).
4. **High feature redundancy** (e.g., Favicon ↔ popUpWindow, Spearman ρ ≈ 0.94) is ignored.

**Recommendation:** Use similar feature-based models as a fast baseline layer, but not as a sole defense. Combine with URL reputation feeds, browser telemetry, and continuous retraining on fresh phishing campaigns.

---

## 1. Summary of the Source

### 1.1 Problem

Phishing websites impersonate trusted brands to steal credentials and financial data. Automated detection is critical because manual review cannot scale to billions of URLs.

### 1.2 Why It Matters

Phishing remains one of the most common initial access vectors (credential stuffing, MFA fatigue, business email compromise). A detector that misses attacks (false negative) directly exposes users; excessive false positives erode trust and increase SOC workload.

### 1.3 Proposed Solution

The selected source extracts **30 hand-crafted URL/HTML features** (SSL state, URL length, anchor behavior, domain age, etc.) and trains supervised classifiers to label a site as phishing or legitimate.

### 1.4 Dataset

| Property | Value |
|----------|-------|
| Source | [UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) |
| Original paper | Abdelhamid, Ayesh & Thabtah (2014), *Expert Systems with Applications* |
| Instances | 11,055 |
| Features | 30 ordinal attributes coded {-1, 0, 1} |
| Target | -1 = phishing, 1 = legitimate |
| Class balance | ~44.3% phishing, ~55.7% legitimate |

Phishing URLs were collected from PhishTank; legitimate sites from Yahoo/Starting Point directories.

### 1.5 Methodology in the Source

The reference GitHub project:

- Loads the UCI ARFF file
- Performs an 80/20 train-test split (8,844 / 2,211 samples)
- Trains Decision Tree, Random Forest, XGBoost, SVM, and a Stacking ensemble
- Reports **XGBoost accuracy ≈ 97.4%** as best performance

---

## 2. Critical Evaluation

### 2.1 Main Claims

| Claim | Evidence in source | Our assessment |
|-------|-------------------|----------------|
| XGBoost achieves ~97% accuracy | Reported test accuracy | **Partially supported** — we reached 96.7% with Gradient Boosting under similar conditions |
| ML can effectively detect phishing from URL features | High metrics on UCI data | **Conditionally true** — strong on this benchmark, uncertain on live web |
| Multiple models compared | DT, RF, XGB, SVM, stacking | **Supported** — we also compared ≥2 models |

### 2.2 Is the Evaluation Methodology Appropriate?

**Strengths:**
- Public dataset and reproducible features
- Multiple algorithms compared
- Binary classification matches the operational problem

**Weaknesses:**

1. **Single hold-out split** without cross-validation in the reference README — variance from split luck is unquantified. We added 5-fold CV.
2. **Duplicate rows:** 5,270 rows (47.7%) share identical feature vectors. If duplicates span train and test, metrics are **optimistically biased**.
3. **No external test set** from a different time period or phishing feed.
4. **Feature staleness:** Attributes like PageRank and Google Index reflect 2010-era web ecology.
5. **Class prevalence:** ~44% phishing is unrealistically high for production URL streams where phishing is rare — accuracy can mislead (as emphasized in course materials).

### 2.3 Limitations

- Features require fetching and parsing each webpage — latency and adversarial evasion are not discussed.
- Attackers can craft pages that satisfy benign heuristics (adversarial ML).
- The tutorial does not document random seeds, preprocessing, or class weights.

### 2.4 Are Conclusions Justified?

The claim that ML models achieve **high accuracy on UCI phishing data** is justified. The implicit claim that this **directly translates to production-grade phishing defense** is **not** adequately supported.

---

## 3. Feature Engineering Analysis

### 3.1 Was Feature Engineering Performed?

The original dataset ships with **pre-extracted features**; the reference project applies minimal preprocessing (train-test split). No additional feature creation is documented.

### 3.2 Features Used

All 30 UCI attributes: `having_IP_Address`, `URL_Length`, `SSLfinal_State`, `URL_of_Anchor`, `web_traffic`, etc. Each encodes expert rules as {-1: phishy, 0: suspicious, 1: legitimate}.

### 3.3 Transformations Applied in Our Study

| Transformation | Why | Effect |
|----------------|-----|--------|
| Target remapping | sklearn expects {0,1} | Enables standard metrics |
| StandardScaler | Linear models need comparable scales | Improved logistic regression stability |
| `class_weight='balanced'` | Mild prevalence asymmetry | Slight recall improvement |
| Most-frequent imputer | Defensive (0 missing found) | No effect |

**Not applied (and why):**
- Log / Box-Cox — features are discrete ordinals, not continuous skewed counts
- One-hot encoding — trees handle ordinal codes; 30 low-cardinality columns
- PCA — interpretability matters for security analysts

### 3.4 Redundancy

High Spearman correlations detected:

| Pair | Spearman ρ |
|------|------------|
| Favicon ↔ popUpWidnow | 0.940 |
| Shortining_Service ↔ double_slash_redirecting | 0.843 |
| Favicon ↔ port | 0.804 |

**Detection:** correlation matrix / VIF / mutual information.  
**Remediation:** drop one feature per cluster, use regularized models, or group into meta-features.

### 3.5 Meaningfulness (Math + Cyber)

Features encode **security hypotheses** (e.g., SSL misconfiguration correlates with phishing). Spearman correlation with target confirms `SSLfinal_State` (ρ ≈ -0.74) and `URL_of_Anchor` (ρ ≈ -0.70) as dominant signals — aligned with phishing tradecraft.

### 3.6 Additional Features That Could Help

- URL lexical entropy and homoglyph detection
- Certificate transparency log age
- WHOIS registration velocity
- Time-based features (hour-of-day registration, campaign bursts)
- Reputation scores from threat intelligence feeds

---

## 4. Reproducibility Analysis

| Criterion | Status |
|-----------|--------|
| Code executes | ✅ Yes — notebook + `run_analysis.py` |
| Dependencies documented | ✅ `requirements.txt` |
| Data available | ✅ UCI public download |
| Hidden preprocessing | ⚠️ Reference repo lacks detailed preprocessing docs |
| Random seed fixed | ✅ `random_state=42` in our reproduction |
| Overall reproducibility | **Moderate** — dataset loads cleanly; exact 97.4% not replicated without matching XGBoost hyperparameters and split indices |

The reference project's `app.py` deployment path is separate from training; training scripts are not as modular as the README suggests.

---

## 5. Experimental Results

### 5.1 Setup

- **Split:** 80/20 stratified (8,844 train / 2,211 test)
- **CV:** 5-fold stratified on training set
- **Models:** Logistic Regression, Decision Tree (depth 8), Random Forest (200 trees), Gradient Boosting (200 estimators)
- **Positive class:** phishing (1)

### 5.2 Hold-Out Test Metrics

| Model | Accuracy | Precision | Recall | F1 | F2 | MCC | ROC-AUC |
|-------|----------|-----------|--------|-----|-----|-----|---------|
| Gradient Boosting | 0.967 | 0.967 | 0.959 | 0.963 | 0.961 | 0.934 | 0.995 |
| Random Forest | 0.965 | 0.966 | 0.954 | 0.960 | 0.956 | 0.928 | 0.995 |
| Decision Tree | 0.941 | 0.917 | 0.954 | 0.935 | 0.946 | 0.882 | 0.985 |
| Logistic Regression | 0.932 | 0.930 | 0.915 | 0.922 | 0.918 | 0.861 | 0.979 |

### 5.3 Modifications vs. Source

- Added cross-validation and MCC/F2 metrics
- Used `class_weight='balanced'` for linear/tree models
- Used sklearn Gradient Boosting instead of XGBoost (same algorithm family)
- Documented duplicate rows and redundancy analysis

### 5.4 Evaluation Metrics (Cyber Context)

- **Accuracy** — overall correct predictions; misleading when phishing is rare in the wild.
- **Precision** — when we block a URL, how often is it truly phishing? Low precision → user friction.
- **Recall** — what fraction of phishing campaigns are caught? Low recall → successful attacks.
- **F1** — harmonic balance; useful when both error types matter.
- **F2** — weights recall 2×; appropriate when missing phishing is costlier than false alarms.
- **MCC** — correlation between predictions and truth; robust under imbalance.
- **ROC-AUC** — threshold-independent ranking; high AUC (0.995) suggests strong separability on this dataset.

**Confusion matrix (Gradient Boosting, test set):** errors are symmetric (~40 FP and ~40 FN out of 2,211), indicating neither error type dominates at the default 0.5 threshold.

---

## 6. Error Analysis

### 6.1 Failure Examples

Misclassified samples often have many neutral (0) feature values — websites that are neither clearly benign nor obviously malicious by heuristic rules.

### 6.2 Patterns

- **False negatives:** phishing pages that mimic legitimate SSL and anchor patterns
- **False positives:** legitimate sites with unusual URL structures (URL shorteners, new domains)

### 6.3 Cybersecurity Implications

Static heuristics fail against **targeted phishing** and **cloaking** (different content for crawlers vs. victims). A 4% miss rate on 1M daily URLs ≈ 40,000 potential exposures.

### 6.4 FP vs FN Trade-Off

| Error | Impact |
|-------|--------|
| False Negative | User credential compromise, fraud |
| False Positive | Business disruption, alert fatigue |

For consumer banking, **recall is typically prioritized** (F2, cost-sensitive learning). The reference project optimizes accuracy without discussing this trade-off.

---

## 7. Conclusions

### 7.1 Key Findings

1. Phishing detection with UCI features achieves **>96% F1** with ensemble methods.
2. The reference project's **97% accuracy claim is approximately correct** on this benchmark.
3. **Data quality issues** (massive duplication) and **outdated features** undermine deployment claims.
4. **SSL and anchor-based features** are the strongest predictors — consistent with security domain knowledge.

### 7.2 Lessons Learned

- Good data understanding (EDA, redundancy, prevalence) is as important as model choice — consistent with course summary materials.
- Cybersecurity evaluation must emphasize **recall and cost-sensitive metrics**, not accuracy alone.
- Reproducibility requires documenting seeds, splits, and preprocessing.

### 7.3 Strengths of the Original Solution

- Simple, interpretable features
- Fast inference suitable for gateway filtering
- Public dataset enables peer verification

### 7.4 Weaknesses

- No temporal validation or concept drift handling
- Ignores duplicate records
- No adversarial robustness analysis

### 7.5 Future Improvements

- Deduplicate and perform group-aware splits
- Add modern URL features and threat intel
- Calibrate thresholds for target recall (e.g., 99% recall at acceptable FP rate)
- Monitor concept drift (COVID-19 and SolarWinds are reminders that baselines shift)

### 7.6 Final Verdict

**Do I recommend this approach for similar problems?**

**As an educational baseline and first-line heuristic filter — yes.**  
**As a standalone production defense — no**, without deduplication, fresh data, drift monitoring, and security-oriented metrics.

---

## 8. Summing It Up

| Item | Summary |
|------|---------|
| Problem | Automated phishing website classification |
| Source | TanayBhadula/phishing-website-detection + Abdelhamid et al. (2014) |
| Dataset | UCI Phishing Websites — 11,055 samples, 30 features |
| Methodology | Supervised ML with URL/HTML heuristic features |
| Reproduction | 96.7% accuracy / 96.3% F1 (Gradient Boosting) |
| Author's claims | ~97% accuracy — **mostly supported** on this data |
| Key insight | Benchmark performance ≠ real-world security guarantee |
| Recommendation | Use with deduplication, recall-focused metrics, and continuous retraining |

---

*Report generated as part of the University of Haifa Data Science in Cyber final project. Export this file to PDF for submission alongside `notebooks/analysis.ipynb`.*
