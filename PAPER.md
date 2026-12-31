# Do Model and Imbalance Conclusions Change Under Chronological and Cost-Sensitive Evaluation? A Leakage-Safe Re-Evaluation of Credit Card Fraud Detection

**Author:** Tamojit Das  
**Repository:** Credit-Card-Fraud-Detection (`master` branch)  
**Prior Report:** Tamojit Das (2019), `doi:10.13140/RG.2.2.22851.35361/1` (author's own prior report)

---

## Abstract

Evaluations of credit card fraud detection commonly rely on random train/test splits, synthetic oversampling applied before splitting, and threshold-free ranking metrics such as PR-AUC. This study re-evaluates an earlier 2019 project (Das, 2019) to test a focused empirical question: *do conclusions about which model and class-imbalance strategy is best change between random and chronological evaluation, and between PR-AUC and monetary cost?* Using the deduplicated ULB credit card dataset (283,726 transactions; 473 frauds after removing 1,081 exact duplicates), six models (`isolation_forest`, `logreg_weighted`, `random_forest`, `xgb_plain`, `xgb_smote`, and `xgb_weighted`) are compared across a single chronological 60/20/20 split, five stratified random 60/20/20 splits, and five expanding-window rolling-origin chronological folds, with all scalers, resamplers, and cost-minimizing alert thresholds fitted without touching test data. Model rankings depend strongly on both the split protocol and the evaluation metric. On random splits, `xgb_plain` achieves the highest mean PR-AUC (0.8501), whereas `random_forest` leads on the chronological split (0.8137) and rolling-origin folds (0.7781). On monetary cost at an assumed 5 EUR review cost per alert, `logreg_weighted` achieves the lowest mean cost on random splits (2,711.32 EUR vs. 11,576.17 EUR with no model) and rolling-origin folds (2,522.01 EUR), despite having the lowest PR-AUC among supervised models. On the chronological split, `xgb_weighted` has the lowest cost (2,953.27 EUR vs. 7,727.67 EUR with no model), while `xgb_plain` falls to fifth (3,955.10 EUR). Among the five supervised models, Kendall's tau is negative between chronological and random cost rankings (τ = -0.6000, p = 0.2333) and near zero between random PR-AUC and cost rankings (τ = 0.0000, p = 1.0000). Paired bootstrap intervals indicate that differences among supervised models are often statistically inconclusive on the 74-fraud chronological test set. By contrast, an intentionally leaky baseline applying SMOTE before splitting inflates `xgb_smote` PR-AUC from 0.8405 (leakage-safe random) and 0.7695 (leakage-safe chronological) to 0.9992.

---

## 1. Introduction

Public tutorials and student projects on credit card fraud detection frequently achieve near-perfect precision, recall, and F1 scores on the widely used ULB dataset. In my own 2019 report (Das, 2019), exploratory notebooks adapted from public Kaggle kernels were used to demonstrate basic classification workflows without a unified, leakage-safe benchmark. That earlier report did not enforce chronological splitting, did not isolate scaling and resampling inside training folds, did not deduplicate exact repeated rows, and did not evaluate alert thresholds against monetary error costs.

This re-evaluation replaces those exploratory comparisons with a single, reproducible pipeline (`fraud_pipeline.py`) and extended experiments (`experiments.py`). It asks one narrow empirical question: **do conclusions about which model and imbalance strategy performs best change between random and chronological evaluation, and between PR-AUC and monetary cost?**

Rather than proposing a new classifier or claiming novelty, this study documents a transparent replication and stress test on a standard public benchmark, reporting inconclusive paired comparisons and negative findings alongside rank shifts.

---

## 2. Related Work

Prior work has established both the risks of unrealistic fraud evaluation and the broader prevalence of data leakage in machine learning:

- **Realistic fraud modeling:** Dal Pozzolo et al. (2018) formalized practical constraints in credit card fraud detection—including class imbalance, non-stationarity, verification latency, and alert-budget trade-offs—and warned against unrealistic evaluation assumptions.
- **Cost-sensitive fraud evaluation:** Bahnsen et al. (2016) emphasized that standard accuracy and ranking metrics ignore transaction-specific financial losses and proposed example-dependent cost evaluation alongside periodic timestamp modeling.
- **Data leakage in fraud benchmarks:** Hayat and Magnier (2025) are the closest prior work to this study. They systematically critique credit card fraud detection papers for applying resampling techniques such as SMOTE before splitting, omitting temporal validation, and emphasizing recall over precision.
- **General ML reproducibility:** Kapoor and Narayanan (2023) documented how preprocessing and split leakage inflate reported performance across machine-learning-based science.
- **Imbalanced-learning methods and metrics:** Chawla et al. (2002) introduced SMOTE for synthetic minority oversampling. Saito and Rehmsmeier (2015) showed why Precision-Recall curves are more informative than ROC curves under severe class imbalance. Lundberg and Lee (2017) introduced SHAP for additive feature attribution.
- **Prior self-citation:** Das (2019) presented an initial exploratory study on the same dataset. Everything reported here—deduplication, automated leakage unit tests, chronological and rolling-origin splits, validation-tuned cost thresholds, paired bootstrap intervals, Kendall's tau rank comparisons, SHAP inspection, and the explicitly labelled leaky baseline—is new in this version. No text from the 2019 report is reused.

This study differs from Hayat and Magnier (2025) in scope rather than claiming a new methodological contribution: it provides a compact, fully scripted comparison focused specifically on how *model and imbalance-method rankings* shift between PR-AUC and example-dependent monetary cost across random, chronological, and rolling-origin splits on the ULB dataset, paired with unit tests verifying leakage isolation.

---

## 3. Data

The experiments use the public ULB Machine Learning Group credit card transaction dataset (`creditcard.csv`), containing European cardholder transactions over roughly two days in September 2013 (284,807 raw rows; 492 frauds).

- **Deduplication:** Removing exact duplicate rows leaves **283,726 rows** and **473 frauds** (1,081 exact duplicate rows removed; overall prevalence ≈ 0.167%).
- **Features:** Only row-wise transforms are applied so no statistics cross split boundaries: the 28 anonymized PCA components (`V1`–`V28`), `log_amount = log1p(Amount)`, and periodic encodings `cycle_sin` and `cycle_cos` of `Time mod 86,400`.
- **Known dataset limitations:** Because `V1`–`V28` were produced by ULB via PCA before publication, how that PCA transformation was fitted is unknown to the author. `Time` measures seconds elapsed since the first transaction rather than absolute clock time.

---

## 4. Method

All experiments are implemented in [fraud_pipeline.py](fraud_pipeline.py) and [experiments.py](experiments.py), with automated leakage checks in [tests/test_fraud_pipeline.py](tests/test_fraud_pipeline.py) (6/6 `unittest` checks passing: strict timestamp separation including ties, disjoint random splits, spy verification that `StandardScaler` and `SMOTE` see only training rows, brute-force verification of cost-threshold tie handling, and invariance of selected thresholds to mutated test amounts).

### 4.1 Evaluation Protocols

1. **Chronological split (60/20/20):** Transactions are sorted stably by `Time` and partitioned using the 60th and 80th percentile timestamps with strict inequalities (`<= a`, `(a, b]`, `> b`) so no timestamp overlaps across splits. The chronological test set contains **74 frauds** (prevalence 0.00130; total fraud amount 7,727.67 EUR).
2. **Stratified random splits (60/20/20, 5 seeds):** Repeated stratified splits (`seed = 0..4`) provide a baseline reflecting common practice. Each random test set contains **95 frauds** (mean total fraud amount 11,576.17 EUR).
3. **Rolling-origin chronological evaluation (5 expanding folds):** Using quantile boundaries at 0.4, 0.5, 0.6, 0.7, 0.8, and 0.9 of `Time`, each fold trains on all earlier transactions, validates on the next block, and tests on the subsequent future block with strictly non-overlapping timestamps (mean test frauds = **42.2**).

### 4.2 Models and Imbalance Strategies

Six models are evaluated using fixed hyperparameters:
- `logreg_weighted`: `StandardScaler` + `LogisticRegression(class_weight="balanced", max_iter=2000)`
- `random_forest`: `RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample")`
- `xgb_plain`: `XGBClassifier` (`n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr"`)
- `xgb_weighted`: same XGBoost configuration with `scale_pos_weight = n_neg / n_pos` computed from training labels only
- `xgb_smote`: `imblearn.pipeline.Pipeline` with `StandardScaler` → `SMOTE(sampling_strategy=0.1)` → `XGBClassifier` (resampling runs during training fit only)
- `isolation_forest`: `IsolationForest(n_estimators=200)` fitted strictly on normal training rows (`Class == 0`)

### 4.3 Metrics, Cost Thresholding, and Uncertainty

Ranking performance is measured with **PR-AUC** (`average_precision_score`) and **Precision@100**. Operational performance is measured using an assumed example-dependent monetary cost:

$$\text{Cost} = \sum_{i \in \text{FN}} \text{Amount}_i + c_{\text{review}} \cdot (\text{TP} + \text{FP})$$

where $c_{\text{review}} \in \{1, 5, 10, 25\}$ EUR per triggered alert (5 EUR is the primary assumption). For every model and review cost, the alert threshold is chosen exclusively on the **validation** set to minimize cost (handling score ties at the last index of each tied group, and returning `∞` if alerting never improves on doing nothing). That threshold is then applied once to the test set.

- **Per-model CIs:** 1,000 IID bootstrap replicates on the test set (`fraud_pipeline.py`). For random splits, `summary.csv` reports the mean of per-seed CIs (not a pooled CI).
- **Pairwise differences:** 1,000 **paired** bootstrap replicates sharing the same resampled row indices across all models on both the chronological split and random split seed 0 (`results/paired_bootstrap.csv`).
- **Rank agreement:** Kendall's $\tau$ (`scipy.stats.kendalltau`) across all 6 models and across the 5 supervised models (`results/kendall_tau.csv`).
- **Leaky baseline:** An explicitly labelled comparison (`LEAKY_smote_before_split_xgb`) fits `StandardScaler` and `SMOTE(sampling_strategy=0.1)` on the entire dataset before a 60/20/20 stratified split and evaluates on the resampled test split at threshold 0.5 (`results/leaky_baseline.csv`).

---

## 5. Results

All numbers below are taken directly from files in `results/`.

### 5.1 Main Comparison: Chronological vs. Random Splits (5 EUR Review Cost)

Source: `results/summary.csv`.

| Protocol | Model | Test Frauds | PR-AUC | 95% CI (mean per-seed for random) | Precision | Recall | F1 | P@100 | Alerts | Cost (EUR) | No-Model Cost (EUR) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chronological | `isolation_forest` | 74.0 | 0.0381 | [0.0270, 0.0542] | 0.0488 | 0.5541 | 0.0897 | 0.010 | 840.0 | 7,621.75 | 7,727.67 |
| chronological | `logreg_weighted` | 74.0 | 0.7445 | [0.6294, 0.8607] | 0.9600 | 0.6486 | 0.7742 | 0.590 | 50.0 | 3,315.73 | 7,727.67 |
| chronological | `random_forest` | 74.0 | **0.8137** | [0.7206, 0.8917] | 0.8615 | 0.7568 | 0.8058 | 0.590 | 65.0 | 2,963.27 | 7,727.67 |
| chronological | `xgb_plain` | 74.0 | 0.7924 | [0.6965, 0.8842] | 0.9455 | 0.7027 | 0.8062 | 0.590 | 55.0 | 3,955.10 | 7,727.67 |
| chronological | `xgb_smote` | 74.0 | 0.7695 | [0.6710, 0.8590] | 0.7746 | 0.7432 | 0.7586 | 0.560 | 71.0 | 2,994.03 | 7,727.67 |
| chronological | `xgb_weighted` | 74.0 | 0.7920 | [0.6956, 0.8777] | 0.8889 | 0.7568 | 0.8175 | 0.570 | 63.0 | **2,953.27** | 7,727.67 |
| random (5 seeds) | `isolation_forest` | 95.0 | 0.1313 | [0.0894, 0.1993] | 0.1128 | 0.5095 | 0.1807 | 0.226 | 464.2 | 7,839.34 | 11,576.17 |
| random (5 seeds) | `logreg_weighted` | 95.0 | 0.7377 | [0.6361, 0.8349] | 0.6647 | 0.7958 | 0.7073 | 0.752 | 124.6 | **2,711.32** | 11,576.17 |
| random (5 seeds) | `random_forest` | 95.0 | 0.8397 | [0.7635, 0.9103] | 0.8335 | 0.7789 | 0.7854 | 0.798 | 96.8 | 3,976.24 | 11,576.17 |
| random (5 seeds) | `xgb_plain` | 95.0 | **0.8501** | [0.7788, 0.9154] | 0.9016 | 0.7958 | 0.8363 | 0.796 | 87.2 | 3,087.80 | 11,576.17 |
| random (5 seeds) | `xgb_smote` | 95.0 | 0.8405 | [0.7673, 0.9060] | 0.7962 | 0.8126 | 0.7807 | 0.782 | 111.2 | 3,242.02 | 11,576.17 |
| random (5 seeds) | `xgb_weighted` | 95.0 | 0.8443 | [0.7714, 0.9108] | 0.8521 | 0.7937 | 0.8130 | 0.792 | 91.6 | 3,349.36 | 11,576.17 |

*Figure:* ![Precision-Recall Curves](figures/pr_curves.png)

Three patterns stand out:
1. **Top PR-AUC shifts across protocols:** `xgb_plain` leads under random splits (0.8501), while `random_forest` leads under chronological splitting (0.8137).
2. **Lowest cost disagrees with highest PR-AUC:** Under random splits, `logreg_weighted` has the lowest mean cost (2,711.32 EUR) despite having the second-lowest PR-AUC (0.7377). Under chronological splitting, `xgb_weighted` (2,953.27 EUR), `random_forest` (2,963.27 EUR), and `xgb_smote` (2,994.03 EUR) are tightly grouped, while `xgb_plain` drops to fifth (3,955.10 EUR).
3. **Unsupervised drop under time ordering:** `isolation_forest` PR-AUC falls from 0.1313 (random) to 0.0381 (chronological), where its 5 EUR cost (7,621.75 EUR) saves only 105.92 EUR relative to no model (7,727.67 EUR).

### 5.2 Cost Sensitivity (1, 5, 10, and 25 EUR per Alert)

Source: `results/cost_sensitivity_summary.csv` and `figures/cost_vs_review_cost.png`.

- Under **chronological** splits, `xgb_weighted` achieves the lowest total cost at every tested review cost: 2,309.73 EUR (1 EUR), 2,953.27 EUR (5 EUR), 3,268.27 EUR (10 EUR), and 4,213.27 EUR (25 EUR), compared to the no-model cost of 7,727.67 EUR. At 10 and 25 EUR, `isolation_forest` optimally sets threshold `∞` (0 alerts, matching the no-model cost).
- Under **random** splits (5-seed mean), the lowest-cost model changes with review cost: `xgb_smote` leads at 1 EUR (2,185.46 EUR), while `logreg_weighted` leads at 5 EUR (2,711.32 EUR), 10 EUR (3,426.02 EUR), and 25 EUR (5,002.36 EUR). At 25 EUR, `isolation_forest` incurs *higher* mean cost (11,885.56 EUR) than raising no alerts at all (11,576.17 EUR).

*Figure:* ![Cost vs Review Cost](figures/cost_vs_review_cost.png)

### 5.3 Rolling-Origin Chronological Evaluation

Source: `results/rolling_origin_summary.csv` (5 expanding folds, mean `test_frauds` = 42.2).

| Model | PR-AUC | Precision | Recall | F1 | Cost at 5 EUR (EUR) |
|---|---:|---:|---:|---:|---:|
| `isolation_forest` | 0.1031 | 0.0987 | 0.3575 | 0.1363 | 5,330.59 |
| `logreg_weighted` | 0.7249 | 0.6084 | 0.7163 | 0.6016 | **2,522.01** |
| `random_forest` | **0.7781** | 0.6445 | 0.7587 | 0.6275 | 2,831.04 |
| `xgb_plain` | 0.7615 | 0.7734 | 0.7251 | 0.7001 | 2,612.12 |
| `xgb_smote` | 0.7572 | 0.7057 | 0.7179 | 0.6914 | 2,612.17 |
| `xgb_weighted` | 0.7654 | 0.5993 | 0.7540 | 0.5972 | 2,919.66 |

Rolling-origin PR-AUC agrees closely with the single chronological split (`random_forest` first at 0.7781; `xgb_weighted` second at 0.7654), while `logreg_weighted` again achieves the lowest mean cost (2,522.01 EUR).

### 5.4 Rank Agreement (Kendall's τ)

Source: `results/kendall_tau.csv` and `figures/ranking_changes.png`.

| Comparison | All 6 Models (τ, p) | Supervised 5 Models (τ, p) |
|---|---|---|
| `chrono_pr_auc` vs. `rolling_pr_auc` | **0.8667** (0.0167) | 0.8000 (0.0833) |
| `chrono_pr_auc` vs. `random_pr_auc` | 0.6000 (0.1361) | 0.4000 (0.4833) |
| `chrono_neg_cost_5` vs. `random_neg_cost_5` | -0.0667 (1.0000) | -0.6000 (0.2333) |
| `chrono_pr_auc` vs. `chrono_neg_cost_5` | 0.4667 (0.2722) | 0.2000 (0.8167) |
| `random_pr_auc` vs. `random_neg_cost_5` | 0.3333 (0.4694) | 0.0000 (1.0000) |
| `rolling_pr_auc` vs. `rolling_neg_cost_5` | -0.0667 (1.0000) | -0.6000 (0.2333) |
| `chrono_pr_auc` vs. `chrono_neg_cost_1` | 0.2000 (0.7194) | -0.2000 (0.8167) |

*Figure:* ![Ranking Changes](figures/ranking_changes.png)

Because only 5 or 6 models are ranked, statistical power is low: only `chrono_pr_auc` vs. `rolling_pr_auc` across all 6 models reaches `p < 0.05`. The negative and near-zero point estimates between PR-AUC and cost (and between random and chronological cost rankings) should therefore be read as descriptive evidence of rank instability on this benchmark rather than universal laws.

### 5.5 Paired Bootstrap Differences

Source: `results/paired_bootstrap.csv` (1,000 paired replicates at 5 EUR review cost).

- On the **chronological** test set, every supervised model outperforms `isolation_forest` with 95% CIs strictly excluding zero on both PR-AUC and cost.
- Among the **5 supervised models** on the chronological test set, most pairwise cost intervals include zero—reflecting the small number of frauds (74) and high variance in transaction amounts. For example, `random_forest` vs. `xgb_plain` is inconclusive on both PR-AUC (`+0.0213 [-0.0052, +0.0485]`) and cost (`-991.83 [-3,041.11, +47.74]`). Only two supervised pairs exclude zero on *both* metrics chronologically: `random_forest` vs. `xgb_smote` (`ΔPR-AUC = +0.0442 [+0.0133, +0.0783]`, `ΔCost = -30.76 [-60.00, -6.52]`) and `xgb_smote` vs. `xgb_weighted` (`ΔPR-AUC = -0.0225 [-0.0466, -0.0029]`, `ΔCost = +40.76 [+15.00, +75.00]`).

### 5.6 Leakage Inflation Check

Source: `results/leaky_baseline.csv`.

| Label | Test Frauds | Test Prevalence | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| `LEAKY_smote_before_split_xgb` | 5,665 | 0.09091 | **0.9992** | 0.9939 | 0.9700 | 0.9818 |
| `SAFE_random_xgb_smote` | 95 | 0.00167 | 0.8405 | 0.7962 | 0.8126 | 0.7807 |
| `SAFE_chronological_xgb_smote` | 74 | 0.00130 | 0.7695 | 0.7746 | 0.7432 | 0.7586 |

Applying `StandardScaler` and `SMOTE` before splitting inflates `xgb_smote` PR-AUC by **+0.1587** relative to leakage-safe random evaluation and **+0.2297** relative to leakage-safe chronological evaluation, while simultaneously inflating test prevalence 54-fold (from 0.00167 to 0.09091).

### 5.7 Feature Attribution (SHAP)

For the best tree model on chronological PR-AUC (`random_forest`), SHAP values (`TreeExplainer`) were computed on all 74 chronological test frauds plus 1,000 sampled normal test transactions ([figures/shap_summary.png](figures/shap_summary.png)). Predictions are driven primarily by the anonymized PCA components `V12`, `V14`, `V4`, `V11`, `V17`, `V10`, `V3`, and `V16`. Because these components lack domain semantics, SHAP confirms which numeric directions the model relies on but cannot establish causal fraud behavior.

*Figure:* ![SHAP Summary](figures/shap_summary.png)

---

## 6. Limitations

- **Short time span:** The dataset covers only about two days, so seasonal drift, evolving fraud tactics, and realistic label-verification delay cannot be studied.
- **Opaque PCA preprocessing:** `V1`–`V28` are precomputed PCA components whose fitting procedure (and potential leakage prior to release) cannot be audited.
- **Few frauds per test split:** Only 74 frauds appear in the chronological test set and 42.2 on average in rolling-origin folds. Because transaction amounts are heavy-tailed, a single missed high-value fraud can move total cost by hundreds or thousands of EUR, producing wide intervals.
- **Assumed cost model:** Review costs of 1, 5, 10, and 25 EUR are assumptions rather than bank-calibrated figures; customer friction, chargeback fees, and investigation capacity constraints are omitted.
- **IID bootstrap:** Both per-model and paired bootstrap intervals ignore temporal autocorrelation across nearby transactions.
- **Small number of models:** Kendall's $\tau$ over 5 or 6 models has low statistical power.
- **No hyperparameter tuning:** Models use fixed reasonable defaults rather than nested time-aware tuning, which could shift relative rankings.

---

## 7. Conclusion

On the deduplicated ULB credit card dataset, *how* you evaluate changes *what* you conclude. Switching from stratified random splits to chronological evaluation drops `isolation_forest` to near no-model performance and changes the top PR-AUC model from `xgb_plain` (0.8501) to `random_forest` (0.8137). Switching from PR-AUC to monetary cost changes the winner again—favoring `logreg_weighted` on random splits (2,711.32 EUR) and rolling-origin folds (2,522.01 EUR), and `xgb_weighted` on the chronological split (2,953.27 EUR). At the same time, paired bootstrap intervals show that many pairwise differences among supervised models are statistically inconclusive given only 74 chronological test frauds. Finally, resampling with SMOTE before splitting produces a dramatic, artificial jump in PR-AUC (0.9992 vs. 0.7695–0.8405), reinforcing prior warnings against pre-split preprocessing. Future work on longer, non-anonymized transaction logs with verified label delays is needed to determine whether these rank shifts generalize beyond a two-day benchmark.

---

## References

1. Bahnsen, A. C., Aouada, D., Stojanovic, A., & Ottersten, B. (2016). Feature engineering strategies for credit card fraud detection. *Expert Systems with Applications*. `doi:10.1016/j.eswa.2015.12.030`.
2. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357. `doi:10.1613/jair.953`.
3. Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., & Bontempi, G. (2018). Credit card fraud detection: A realistic modeling and a novel learning strategy. *IEEE Transactions on Neural Networks and Learning Systems*, 29(8), 3784–3797. `doi:10.1109/TNNLS.2017.2736643`.
4. Das, T. (2019). *Credit Card Fraud Detection Using Machine Learning With Python*. ResearchGate. `doi:10.13140/RG.2.2.22851.35361/1`. *(Author's own prior report — Tamojit Das.)*
5. Hayat, K., & Magnier, B. (2025). Data leakage and deceptive performance: A critical examination of credit card fraud detection methodologies. *Mathematics*, 13(16), 2563. `doi:10.3390/math13162563`.
6. Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*. `doi:10.1016/j.patter.2023.100804`.
7. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS)*.
8. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*. `doi:10.1371/journal.pone.0118432`.
