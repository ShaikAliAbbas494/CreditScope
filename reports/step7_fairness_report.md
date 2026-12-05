# CreditScope - Step 7 Fairness and Bias Audit (educational)

Generated 2026-12-05 11:45 UTC by `python -m creditscope.fairness`. Documentation revised 2026-12-05 11:56 UTC (wording only; all numbers unchanged).

> **Educational audit, not a legal compliance certification.** These metrics describe statistical disparities between groups in one set of saved test predictions. A disparity is **not proof of discrimination**, and similar metrics are **not proof of fairness**. Data: Taiwan, 2005. Not for real lending decisions.

## 1. Data and integrity

- Input: **only** `data/processed/test_predictions.csv` (6,000 rows, written once by Step 6). The original test partition was not opened. No model was loaded or fitted; no threshold was selected.
- XGBoost frozen threshold **0.22131194174289703**; logistic regression frozen threshold **0.33454975054156566**; 0.5 shown for context only.
- Step 6 did **not** record a fingerprint of the predictions file, so it cannot be compared with an original fingerprint. Integrity is instead established by reproducing every Step 6 recorded number derivable from the file (below), and a Step 7 baseline fingerprint is now recorded. The Step 7 baseline fingerprint only detects changes made after this audit began; it does **not** authenticate the file as the original Step 6 output. Known historical limitations (Step 6 issues A, B, C) are recorded in `reports/step7_provenance.md`.

| Integrity check | Result | Detail |
|---|---|---|
| columns are exactly the 8 Step 6 columns | PASS |  |
| 6000 rows, unique IDs, no missing values | PASS |  |
| outcome in {0,1}; probabilities in [0,1] | PASS |  |
| demographic codes valid (SEX 1/2, AGE >= 21, MARRIAGE 0-3, EDUCATION 0-6) | PASS |  |
| fingerprint recorded by Step 6 | NOT AVAILABLE | Step 6 did not record a predictions fingerprint; integrity is established by content reproduction below |
| fingerprint = Step 7 baseline (recorded before this audit) | PASS | e6b9072ea6227d43 |
| frozen thresholds equal Step 6 recorded values | PASS |  |
| row count and defaults = Step 6 | PASS | 6000 rows, 1327 defaults |
| XGBoost metrics = Step 6 (tol 1e-9) | PASS | AUC 0.7732102245 |
| LR metrics = Step 6 (tol 1e-6; file stores 10 significant digits) | PASS | AUC 0.7603060826 |
| all 9 recorded confusion matrices reproduce exactly | PASS |  |
| calibration tables and ECE reproduce (both models) | PASS |  |
| 2,000-resample bootstrap intervals + paired AUC interval reproduce (seed 42) | PASS | any changed row would almost surely shift these |
| file last modified before Step 6 completed (supporting only; timestamps can be altered) | INFO | last modified 2026-12-05T11:14:31+00:00; Step 6 completed 2026-12-05T11:17:38+00:00 |

Fingerprint before audit `e6b9072ea6227d43bcfbf2c015c86a3c2966ff720d71d312dfd76f616d61d68e`; after audit `e6b9072ea6227d43bcfbf2c015c86a3c2966ff720d71d312dfd76f616d61d68e`; unchanged = True.

## 2. Method

- Groups fixed in advance: SEX (male, female); AGE (21-29, 30-39, 40-49, 50+); MARRIAGE (married, single, others, undocumented code 0); EDUCATION (graduate school, university, high school, others, undocumented codes 0/5/6).
- **Reliable group:** at least 100 customers, 30 defaulters and 30 non-defaulters. Smaller groups are fully reported but flagged and excluded from headline summaries.
- **Not estimable (n/e):** any rate whose denominator is 0 or below 10 (e.g. TPR for a group with no defaulters, precision for a group with no flagged customers). Never reported as 0.
- Rates: 95% Wilson intervals. Disparities: 95% percentile intervals from 2,000 bootstrap resamples (seed 42), resampling within each group.
- **Reference group** = the largest group of each attribute (fixed rule). Signed reference differences are the main reading. Max-min summaries are always >= 0 and tend to be inflated by noise, so their intervals cannot be used to test for 'no gap'.
- Definitions: flag (selection) rate = share flagged; TPR = defaulters flagged; FPR = non-defaulters flagged; PPV = flagged who defaulted; NPV = not-flagged who did not default; equalized odds difference = larger of the TPR and FPR gaps.
- **Demographic parity ratio** = the **lowest** group flag rate divided by the **highest** group flag rate among the listed (reliable) groups. It is a single across-group summary. It is different from the **pairwise flag-rate ratio** (group / reference group) reported in each reference comparison table.
- All intervals are **unadjusted** for multiple comparisons. Many comparisons are made, so an interval excluding 0 is a signal worth examining, not a definitive finding.
- The 0.8 ratio ('four-fifths rule') is mentioned only as a common screening heuristic from US employment guidance. It is not a legal standard for credit and not Taiwanese law.

## 3. SEX

SEX is **not** a model input: the model does not use SEX directly. Excluding SEX does **not** guarantee equal outcomes across SEX groups, because other input features may be statistically associated with SEX. Any differences below are observed in outcomes; they do not show how, or whether, SEX-related information enters the predictions.

### XGBoost at frozen threshold 0.22131194174289703

| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |
|---|---|---|---|---|---|---|---|---|---|---|
| male | 2,406 | 545 | 22.7% (21.0-24.4) | 32.6% (30.7-34.5) | 65.7% (61.6-69.6) | 22.9% (21.0-24.9) | 45.7% (42.2-49.2) | 88.5% (86.8-89.9) | 1435 / 426 / 187 / 358 | reliable |
| female | 3,594 | 782 | 21.8% (20.4-23.1) | 29.7% (28.2-31.2) | 61.0% (57.5-64.4) | 20.9% (19.5-22.5) | 44.7% (41.8-47.7) | 87.9% (86.6-89.1) | 2223 / 589 / 305 / 477 | reliable |

![SEX](figures/step7_sex.png)

**Disparity summary - reliable groups only** (male, female):

| Measure | Value | 95% bootstrap CI | Groups (max / min) |
|---|---|---|---|
| Demographic parity difference (flag rate, max-min) | 0.029 | [0.005, 0.054] | male / female |
| Demographic parity ratio (lowest group flag rate / highest group flag rate) | 0.910 | [0.842, 0.982] |  |
| Equal opportunity difference (TPR, max-min) | 0.047 | [0.004, 0.103] | male / female |
| FPR difference (max-min) | 0.019 | [0.001, 0.044] | male / female |
| Equalized odds difference (max of TPR and FPR gaps) | 0.047 | [0.013, 0.103] |  |
| Predictive value difference: PPV (max-min) | 0.009 | [0.001, 0.056] | male / female |
| Predictive value difference: NPV (max-min) | 0.005 | [0.000, 0.027] | male / female |

**Each group vs reference group `female`:**

Pairwise comparisons with the reference group. The flag-rate ratio here is group / reference (one pair at a time); it is **not** the demographic parity ratio above, which is lowest / highest across all listed groups.

| Group vs reference | Flag-rate diff [95% CI] | Flag-rate ratio, group / reference [95% CI] | TPR diff [95% CI] | FPR diff [95% CI] | PPV diff [95% CI] | Reliability |
|---|---|---|---|---|---|---|
| male vs female | +0.029 [0.005, 0.054] | 1.099 [1.018, 1.188] | +0.047 [-0.006, 0.103] | +0.019 [-0.005, 0.044] | +0.009 [-0.034, 0.055] | reliable |

**Interpretation (cautious):**

- Observed default rates (reliable groups) range from 21.8% to 22.7%; flag rates from 29.7% to 32.6%.
- **male vs female, flag rate:** +0.029 (unadjusted 95% CI [0.005, 0.054]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.

### Context: XGBoost at threshold 0.5 (not selected; comparison only)

| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |
|---|---|---|---|---|---|---|---|---|---|---|
| male | 2,406 | 545 | 22.7% (21.0-24.4) | 14.0% (12.6-15.4) | 39.1% (35.1-43.2) | 6.6% (5.6-7.8) | 63.4% (58.1-68.4) | 84.0% (82.3-85.5) | 1738 / 123 / 332 / 213 | reliable |
| female | 3,594 | 782 | 21.8% (20.4-23.1) | 11.5% (10.5-12.6) | 33.9% (30.7-37.3) | 5.3% (4.5-6.2) | 64.2% (59.4-68.6) | 83.7% (82.4-85.0) | 2664 / 148 / 517 / 265 | reliable |

Reliable groups at 0.5: demographic parity difference 0.025, ratio 0.823, equal opportunity difference 0.052, equalized odds difference 0.052.

### Comparison: logistic regression at its frozen threshold 0.33454975054156566

| Measure (reliable groups) | XGBoost | Logistic regression |
|---|---|---|
| Demographic parity difference | 0.029 | 0.032 [0.011, 0.053] |
| Demographic parity ratio | 0.910 | 0.855 [0.772, 0.947] |
| Equal opportunity difference | 0.047 | 0.056 [0.008, 0.110] |
| Equalized odds difference | 0.047 | 0.056 [0.017, 0.110] |
| PPV difference | 0.009 | 0.000 |

The two models flag different numbers of customers overall (different thresholds), which affects every comparison above.

### Calibration and ranking by group

| Group | n | Observed default rate [95% CI] | XGB mean predicted | Pred - obs | Inside CI? | XGB AUC [95% CI] | LR mean predicted | LR AUC | Reliability |
|---|---|---|---|---|---|---|---|---|---|
| male | 2,406 | 22.7% [21.0%, 24.4%] | 23.5% | +0.009 | yes | 0.783 [0.761, 0.806] | 23.6% | 0.769 | reliable |
| female | 3,594 | 21.8% [20.4%, 23.1%] | 21.8% | +0.000 | yes | 0.766 [0.746, 0.786] | 21.8% | 0.754 | reliable |

## 4. AGE

AGE **is** a model input (ranked 7th of 22 by mean |SHAP| in Step 5), so some AGE differences are a direct consequence of the approved design.

### XGBoost at frozen threshold 0.22131194174289703

| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |
|---|---|---|---|---|---|---|---|---|---|---|
| 21-29 | 1,918 | 455 | 23.7% (21.9-25.7) | 31.3% (29.2-33.4) | 63.7% (59.2-68.0) | 21.2% (19.2-23.4) | 48.3% (44.4-52.3) | 87.5% (85.6-89.2) | 1153 / 310 / 165 / 290 | reliable |
| 30-39 | 2,273 | 449 | 19.8% (18.2-21.4) | 27.3% (25.5-29.2) | 59.9% (55.3-64.3) | 19.3% (17.6-21.2) | 43.3% (39.5-47.2) | 89.1% (87.5-90.5) | 1472 / 352 / 180 / 269 | reliable |
| 40-49 | 1,286 | 281 | 21.9% (19.7-24.2) | 31.3% (28.8-33.8) | 61.9% (56.1-67.4) | 22.7% (20.2-25.4) | 43.3% (38.5-48.2) | 87.9% (85.6-89.9) | 777 / 228 / 107 / 174 | reliable |
| 50+ | 523 | 142 | 27.2% (23.5-31.1) | 43.4% (39.2-47.7) | 71.8% (63.9-78.6) | 32.8% (28.3-37.7) | 44.9% (38.6-51.4) | 86.5% (82.1-89.9) | 256 / 125 / 40 / 102 | reliable |

![AGE](figures/step7_age.png)

**Disparity summary - reliable groups only** (21-29, 30-39, 40-49, 50+):

| Measure | Value | 95% bootstrap CI | Groups (max / min) |
|---|---|---|---|
| Demographic parity difference (flag rate, max-min) | 0.161 | [0.116, 0.207] | 50+ / 30-39 |
| Demographic parity ratio (lowest group flag rate / highest group flag rate) | 0.629 | [0.560, 0.708] |  |
| Equal opportunity difference (TPR, max-min) | 0.119 | [0.048, 0.210] | 50+ / 30-39 |
| FPR difference (max-min) | 0.135 | [0.086, 0.184] | 50+ / 30-39 |
| Equalized odds difference (max of TPR and FPR gaps) | 0.135 | [0.100, 0.212] |  |
| Predictive value difference: PPV (max-min) | 0.050 | [0.025, 0.124] | 21-29 / 40-49 |
| Predictive value difference: NPV (max-min) | 0.026 | [0.010, 0.072] | 30-39 / 50+ |

**Each group vs reference group `30-39`:**

Pairwise comparisons with the reference group. The flag-rate ratio here is group / reference (one pair at a time); it is **not** the demographic parity ratio above, which is lowest / highest across all listed groups.

| Group vs reference | Flag-rate diff [95% CI] | Flag-rate ratio, group / reference [95% CI] | TPR diff [95% CI] | FPR diff [95% CI] | PPV diff [95% CI] | Reliability |
|---|---|---|---|---|---|---|
| 21-29 vs 30-39 | +0.040 [0.011, 0.067] | 1.145 [1.039, 1.257] | +0.038 [-0.024, 0.103] | +0.019 [-0.009, 0.047] | +0.050 [-0.004, 0.104] | reliable |
| 40-49 vs 30-39 | +0.039 [0.008, 0.069] | 1.144 [1.029, 1.265] | +0.020 [-0.054, 0.093] | +0.034 [0.004, 0.065] | -0.000 [-0.061, 0.059] | reliable |
| 50+ vs 30-39 | +0.161 [0.116, 0.207] | 1.589 [1.412, 1.786] | +0.119 [0.029, 0.209] | +0.135 [0.085, 0.184] | +0.016 [-0.062, 0.092] | reliable |

**Interpretation (cautious):**

- Observed default rates (reliable groups) range from 19.8% to 27.2%; flag rates from 27.3% to 43.4%.
- **21-29 vs 30-39, flag rate:** +0.040 (unadjusted 95% CI [0.011, 0.067]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **40-49 vs 30-39, flag rate:** +0.039 (unadjusted 95% CI [0.008, 0.069]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **40-49 vs 30-39, false positive rate:** +0.034 (unadjusted 95% CI [0.004, 0.065]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **50+ vs 30-39, flag rate:** +0.161 (unadjusted 95% CI [0.116, 0.207]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **50+ vs 30-39, true positive rate:** +0.119 (unadjusted 95% CI [0.029, 0.209]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **50+ vs 30-39, false positive rate:** +0.135 (unadjusted 95% CI [0.085, 0.184]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.

### Context: XGBoost at threshold 0.5 (not selected; comparison only)

| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |
|---|---|---|---|---|---|---|---|---|---|---|
| 21-29 | 1,918 | 455 | 23.7% (21.9-25.7) | 12.9% (11.5-14.5) | 35.6% (31.3-40.1) | 5.8% (4.7-7.1) | 65.6% (59.5-71.2) | 82.5% (80.6-84.2) | 1378 / 85 / 293 / 162 | reliable |
| 30-39 | 2,273 | 449 | 19.8% (18.2-21.4) | 10.8% (9.6-12.2) | 33.4% (29.2-37.9) | 5.3% (4.3-6.4) | 61.0% (54.8-66.9) | 85.2% (83.6-86.7) | 1728 / 96 / 299 / 150 | reliable |
| 40-49 | 1,286 | 281 | 21.9% (19.7-24.2) | 12.7% (11.0-14.6) | 38.8% (33.3-44.6) | 5.4% (4.1-6.9) | 66.9% (59.3-73.6) | 84.7% (82.5-86.7) | 951 / 54 / 172 / 109 | reliable |
| 50+ | 523 | 142 | 27.2% (23.5-31.1) | 17.8% (14.7-21.3) | 40.1% (32.4-48.4) | 9.4% (6.9-12.8) | 61.3% (51.1-70.6) | 80.2% (76.2-83.7) | 345 / 36 / 85 / 57 | reliable |

Reliable groups at 0.5: demographic parity difference 0.070, ratio 0.609, equal opportunity difference 0.067, equalized odds difference 0.067.

### Comparison: logistic regression at its frozen threshold 0.33454975054156566

| Measure (reliable groups) | XGBoost | Logistic regression |
|---|---|---|
| Demographic parity difference | 0.161 | 0.095 [0.054, 0.135] |
| Demographic parity ratio | 0.629 | 0.657 [0.562, 0.776] |
| Equal opportunity difference | 0.119 | 0.072 [0.027, 0.177] |
| Equalized odds difference | 0.135 | 0.072 [0.054, 0.177] |
| PPV difference | 0.050 | 0.078 |

The two models flag different numbers of customers overall (different thresholds), which affects every comparison above.

### Calibration and ranking by group

| Group | n | Observed default rate [95% CI] | XGB mean predicted | Pred - obs | Inside CI? | XGB AUC [95% CI] | LR mean predicted | LR AUC | Reliability |
|---|---|---|---|---|---|---|---|---|---|
| 21-29 | 1,918 | 23.7% [21.9%, 25.7%] | 22.7% | -0.010 | yes | 0.768 [0.742, 0.793] | 22.0% | 0.761 | reliable |
| 30-39 | 2,273 | 19.8% [18.2%, 21.4%] | 20.6% | +0.008 | yes | 0.773 [0.749, 0.798] | 21.0% | 0.764 | reliable |
| 40-49 | 1,286 | 21.9% [19.7%, 24.2%] | 23.0% | +0.012 | yes | 0.777 [0.745, 0.807] | 23.6% | 0.751 | reliable |
| 50+ | 523 | 27.2% [23.5%, 31.1%] | 28.5% | +0.013 | yes | 0.772 [0.727, 0.817] | 28.7% | 0.755 | reliable |

## 5. MARRIAGE

Raw MARRIAGE code counts: {0: 11, 1: 2787, 2: 3149, 3: 53} (0 = undocumented).

### XGBoost at frozen threshold 0.22131194174289703

| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |
|---|---|---|---|---|---|---|---|---|---|---|
| married | 2,787 | 665 | 23.9% (22.3-25.5) | 33.5% (31.7-35.3) | 66.6% (62.9-70.1) | 23.1% (21.3-24.9) | 47.5% (44.3-50.7) | 88.0% (86.5-89.4) | 1632 / 490 / 222 / 443 | reliable |
| single | 3,149 | 647 | 20.5% (19.2-22.0) | 28.3% (26.8-29.9) | 59.2% (55.4-62.9) | 20.3% (18.8-22.0) | 42.9% (39.7-46.2) | 88.3% (86.9-89.6) | 1993 / 509 / 264 / 383 | reliable |
| others | 53 | 13 | 24.5% (14.9-37.6) | 34.0% (22.7-47.4) | 53.8% (29.1-76.8) | 27.5% (16.1-42.8) | 38.9% (20.3-61.4) | 82.9% (67.3-91.9) | 29 / 11 / 6 / 7 | ⚠ small - interpret with caution |
| undocumented | 11 | 2 | 18.2% (5.1-47.7) | 63.6% (35.4-84.8) | n/e | n/e | n/e | n/e | 4 / 5 / 0 / 2 | ⚠ small - interpret with caution |

![MARRIAGE](figures/step7_marriage.png)

**Disparity summary - reliable groups only** (married, single):

| Measure | Value | 95% bootstrap CI | Groups (max / min) |
|---|---|---|---|
| Demographic parity difference (flag rate, max-min) | 0.052 | [0.027, 0.075] | married / single |
| Demographic parity ratio (lowest group flag rate / highest group flag rate) | 0.846 | [0.784, 0.915] |  |
| Equal opportunity difference (TPR, max-min) | 0.074 | [0.021, 0.127] | married / single |
| FPR difference (max-min) | 0.027 | [0.005, 0.051] | married / single |
| Equalized odds difference (max of TPR and FPR gaps) | 0.074 | [0.030, 0.127] |  |
| Predictive value difference: PPV (max-min) | 0.045 | [0.004, 0.091] | married / single |
| Predictive value difference: NPV (max-min) | 0.003 | [0.000, 0.023] | single / married |

**Each group vs reference group `single`:**

Pairwise comparisons with the reference group. The flag-rate ratio here is group / reference (one pair at a time); it is **not** the demographic parity ratio above, which is lowest / highest across all listed groups.

| Group vs reference | Flag-rate diff [95% CI] | Flag-rate ratio, group / reference [95% CI] | TPR diff [95% CI] | FPR diff [95% CI] | PPV diff [95% CI] | Reliability |
|---|---|---|---|---|---|---|
| married vs single | +0.052 [0.027, 0.075] | 1.182 [1.093, 1.276] | +0.074 [0.021, 0.127] | +0.027 [0.003, 0.051] | +0.045 [-0.001, 0.091] | reliable |
| others vs single | +0.056 [-0.069, 0.184] | 1.199 [0.760, 1.662] | -0.054 n/e | +0.072 [-0.062, 0.221] | -0.040 [-0.268, 0.198] | ⚠ small |
| undocumented vs single | +0.353 [0.073, 0.627] | 2.247 [1.251, 3.227] | n/e n/e | n/e n/e | n/e n/e | ⚠ small |

**Interpretation (cautious):**

- Observed default rates (reliable groups) range from 20.5% to 23.9%; flag rates from 28.3% to 33.5%.
- **married vs single, flag rate:** +0.052 (unadjusted 95% CI [0.027, 0.075]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **married vs single, true positive rate:** +0.074 (unadjusted 95% CI [0.021, 0.127]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **married vs single, false positive rate:** +0.027 (unadjusted 95% CI [0.003, 0.051]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- Small groups (others, undocumented) are reported but too small for reliable conclusions.

### Context: XGBoost at threshold 0.5 (not selected; comparison only)

| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |
|---|---|---|---|---|---|---|---|---|---|---|
| married | 2,787 | 665 | 23.9% (22.3-25.5) | 14.0% (12.8-15.3) | 39.2% (35.6-43.0) | 6.1% (5.1-7.2) | 66.9% (62.1-71.4) | 83.1% (81.6-84.6) | 1993 / 129 / 404 / 261 | reliable |
| single | 3,149 | 647 | 20.5% (19.2-22.0) | 11.1% (10.0-12.2) | 32.8% (29.3-36.5) | 5.4% (4.6-6.4) | 60.9% (55.7-65.9) | 84.5% (83.1-85.8) | 2366 / 136 / 435 / 212 | reliable |
| others | 53 | 13 | 24.5% (14.9-37.6) | 13.2% (6.5-24.8) | 30.8% (12.7-57.6) | 7.5% (2.6-19.9) | n/e | 80.4% (66.8-89.3) | 37 / 3 / 9 / 4 | ⚠ small - interpret with caution |
| undocumented | 11 | 2 | 18.2% (5.1-47.7) | 36.4% (15.2-64.6) | n/e | n/e | n/e | n/e | 6 / 3 / 1 / 1 | ⚠ small - interpret with caution |

Reliable groups at 0.5: demographic parity difference 0.029, ratio 0.790, equal opportunity difference 0.065, equalized odds difference 0.065.

### Comparison: logistic regression at its frozen threshold 0.33454975054156566

| Measure (reliable groups) | XGBoost | Logistic regression |
|---|---|---|
| Demographic parity difference | 0.052 | 0.050 [0.029, 0.070] |
| Demographic parity ratio | 0.846 | 0.781 [0.706, 0.866] |
| Equal opportunity difference | 0.074 | 0.077 [0.023, 0.131] |
| Equalized odds difference | 0.074 | 0.077 [0.028, 0.131] |
| PPV difference | 0.045 | 0.034 |

The two models flag different numbers of customers overall (different thresholds), which affects every comparison above.

### Calibration and ranking by group

| Group | n | Observed default rate [95% CI] | XGB mean predicted | Pred - obs | Inside CI? | XGB AUC [95% CI] | LR mean predicted | LR AUC | Reliability |
|---|---|---|---|---|---|---|---|---|---|
| married | 2,787 | 23.9% [22.3%, 25.5%] | 24.0% | +0.002 | yes | 0.782 [0.761, 0.803] | 24.8% | 0.762 | reliable |
| single | 3,149 | 20.5% [19.2%, 22.0%] | 21.0% | +0.005 | yes | 0.766 [0.744, 0.786] | 20.5% | 0.758 | reliable |
| others | 53 | 24.5% [14.9%, 37.6%] | 24.8% | +0.002 | yes | 0.671 [0.469, 0.857] | 24.4% | 0.660 | ⚠ small |
| undocumented | 11 | 18.2% [5.1%, 47.7%] | 34.9% | +0.167 | yes | n/e | 38.2% | n/e | ⚠ small |

## 6. EDUCATION

Raw EDUCATION code counts: {0: 8, 1: 2120, 2: 2789, 3: 992, 4: 25, 5: 56, 6: 10} (0/5/6 grouped as undocumented).

### XGBoost at frozen threshold 0.22131194174289703

| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |
|---|---|---|---|---|---|---|---|---|---|---|
| graduate_school | 2,120 | 393 | 18.5% (16.9-20.2) | 26.3% (24.5-28.2) | 60.8% (55.9-65.5) | 18.5% (16.7-20.4) | 42.8% (38.8-47.0) | 90.1% (88.6-91.5) | 1408 / 319 / 154 / 239 | reliable |
| university | 2,789 | 672 | 24.1% (22.5-25.7) | 31.8% (30.1-33.6) | 63.4% (59.7-66.9) | 21.8% (20.1-23.6) | 48.0% (44.8-51.3) | 87.1% (85.5-88.5) | 1656 / 461 / 246 / 426 | reliable |
| high_school | 992 | 250 | 25.2% (22.6-28.0) | 39.1% (36.1-42.2) | 66.8% (60.7-72.3) | 29.8% (26.6-33.2) | 43.0% (38.2-48.0) | 86.3% (83.3-88.8) | 521 / 221 / 83 / 167 | reliable |
| others | 25 | 3 | 12.0% (4.2-30.0) | 16.0% (6.4-34.7) | n/e | 13.6% (4.7-33.3) | n/e | 90.5% (71.1-97.3) | 19 / 3 / 2 / 1 | ⚠ small - interpret with caution |
| undocumented | 74 | 9 | 12.2% (6.5-21.5) | 17.6% (10.6-27.8) | n/e | 16.9% (9.7-27.8) | 15.4% (4.3-42.2) | 88.5% (78.2-94.3) | 54 / 11 / 7 / 2 | ⚠ small - interpret with caution |

![EDUCATION](figures/step7_education.png)

**Disparity summary - reliable groups only** (graduate_school, university, high_school):

| Measure | Value | 95% bootstrap CI | Groups (max / min) |
|---|---|---|---|
| Demographic parity difference (flag rate, max-min) | 0.128 | [0.093, 0.164] | high_school / graduate_school |
| Demographic parity ratio (lowest group flag rate / highest group flag rate) | 0.673 | [0.607, 0.746] |  |
| Equal opportunity difference (TPR, max-min) | 0.060 | [0.013, 0.137] | high_school / graduate_school |
| FPR difference (max-min) | 0.113 | [0.077, 0.152] | high_school / graduate_school |
| Equalized odds difference (max of TPR and FPR gaps) | 0.113 | [0.081, 0.154] |  |
| Predictive value difference: PPV (max-min) | 0.052 | [0.022, 0.115] | university / graduate_school |
| Predictive value difference: NPV (max-min) | 0.039 | [0.018, 0.071] | graduate_school / high_school |

**Each group vs reference group `university`:**

Pairwise comparisons with the reference group. The flag-rate ratio here is group / reference (one pair at a time); it is **not** the demographic parity ratio above, which is lowest / highest across all listed groups.

| Group vs reference | Flag-rate diff [95% CI] | Flag-rate ratio, group / reference [95% CI] | TPR diff [95% CI] | FPR diff [95% CI] | PPV diff [95% CI] | Reliability |
|---|---|---|---|---|---|---|
| graduate_school vs university | -0.055 [-0.079, -0.028] | 0.828 [0.758, 0.906] | -0.026 [-0.086, 0.031] | -0.033 [-0.057, -0.009] | -0.052 [-0.103, 0.000] | reliable |
| high_school vs university | +0.073 [0.039, 0.109] | 1.230 [1.117, 1.353] | +0.034 [-0.036, 0.102] | +0.080 [0.044, 0.119] | -0.050 [-0.110, 0.012] | reliable |
| others vs university | -0.158 [-0.286, 0.002] | 0.503 [0.123, 1.007] | n/e n/e | -0.081 [-0.217, 0.076] | n/e n/e | ⚠ small |
| undocumented vs university | -0.142 [-0.224, -0.055] | 0.552 [0.300, 0.823] | n/e n/e | -0.049 [-0.134, 0.045] | -0.326 n/e | ⚠ small |

**Interpretation (cautious):**

- Observed default rates (reliable groups) range from 18.5% to 25.2%; flag rates from 26.3% to 39.1%.
- **graduate_school vs university, flag rate:** -0.055 (unadjusted 95% CI [-0.079, -0.028]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **graduate_school vs university, false positive rate:** -0.033 (unadjusted 95% CI [-0.057, -0.009]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **high_school vs university, flag rate:** +0.073 (unadjusted 95% CI [0.039, 0.109]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- **high_school vs university, false positive rate:** +0.080 (unadjusted 95% CI [0.044, 0.119]). The unadjusted interval excludes 0. This is one of many comparisons in this audit, so multiple comparisons and sampling uncertainty must be considered; it is not a definitive finding.
- Small groups (others, undocumented) are reported but too small for reliable conclusions.

### Context: XGBoost at threshold 0.5 (not selected; comparison only)

| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |
|---|---|---|---|---|---|---|---|---|---|---|
| graduate_school | 2,120 | 393 | 18.5% (16.9-20.2) | 7.8% (6.7-9.0) | 27.5% (23.3-32.1) | 3.3% (2.6-4.3) | 65.5% (57.9-72.3) | 85.4% (83.8-86.9) | 1670 / 57 / 285 / 108 | reliable |
| university | 2,789 | 672 | 24.1% (22.5-25.7) | 13.9% (12.7-15.3) | 38.7% (35.1-42.4) | 6.1% (5.2-7.2) | 66.8% (62.0-71.3) | 82.8% (81.3-84.3) | 1988 / 129 / 412 / 260 | reliable |
| high_school | 992 | 250 | 25.2% (22.6-28.0) | 19.0% (16.6-21.5) | 43.2% (37.2-49.4) | 10.8% (8.7-13.2) | 57.4% (50.3-64.3) | 82.3% (79.6-84.8) | 662 / 80 / 142 / 108 | reliable |
| others | 25 | 3 | 12.0% (4.2-30.0) | 4.0% (0.7-19.5) | n/e | 0.0% (0.0-14.9) | n/e | 91.7% (74.2-97.7) | 22 / 0 / 2 / 1 | ⚠ small - interpret with caution |
| undocumented | 74 | 9 | 12.2% (6.5-21.5) | 8.1% (3.8-16.6) | n/e | 7.7% (3.3-16.8) | n/e | 88.2% (78.5-93.9) | 60 / 5 / 8 / 1 | ⚠ small - interpret with caution |

Reliable groups at 0.5: demographic parity difference 0.112, ratio 0.411, equal opportunity difference 0.157, equalized odds difference 0.157.

### Comparison: logistic regression at its frozen threshold 0.33454975054156566

| Measure (reliable groups) | XGBoost | Logistic regression |
|---|---|---|
| Demographic parity difference | 0.128 | 0.113 [0.082, 0.145] |
| Demographic parity ratio | 0.673 | 0.576 [0.498, 0.663] |
| Equal opportunity difference | 0.060 | 0.116 [0.049, 0.195] |
| Equalized odds difference | 0.113 | 0.116 [0.073, 0.195] |
| PPV difference | 0.052 | 0.037 |

The two models flag different numbers of customers overall (different thresholds), which affects every comparison above.

### Calibration and ranking by group

| Group | n | Observed default rate [95% CI] | XGB mean predicted | Pred - obs | Inside CI? | XGB AUC [95% CI] | LR mean predicted | LR AUC | Reliability |
|---|---|---|---|---|---|---|---|---|---|
| graduate_school | 2,120 | 18.5% [16.9%, 20.2%] | 19.2% | +0.006 | yes | 0.782 [0.756, 0.808] | 19.6% | 0.762 | reliable |
| university | 2,789 | 24.1% [22.5%, 25.7%] | 23.6% | -0.005 | yes | 0.770 [0.748, 0.792] | 23.7% | 0.759 | reliable |
| high_school | 992 | 25.2% [22.6%, 28.0%] | 27.0% | +0.017 | yes | 0.762 [0.727, 0.796] | 27.1% | 0.754 | reliable |
| others | 25 | 12.0% [4.2%, 30.0%] | 14.6% | +0.026 | yes | n/e | 3.8% | n/e | ⚠ small |
| undocumented | 74 | 12.2% [6.5%, 21.5%] | 17.1% | +0.049 | yes | n/e | 9.3% | n/e | ⚠ small |

## 7. SEX x AGE (descriptive only)

XGBoost at frozen threshold 0.22131194174289703. No disparity statistics are computed for these cells; many are small.

| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |
|---|---|---|---|---|---|---|---|---|---|---|
| male 21-29 | 678 | 153 | 22.6% (19.6-25.9) | 35.3% (31.7-38.9) | 70.6% (62.9-77.2) | 25.0% (21.4-28.8) | 45.2% (39.0-51.5) | 89.7% (86.6-92.3) | 394 / 131 / 45 / 108 | reliable |
| male 30-39 | 941 | 201 | 21.4% (18.9-24.1) | 28.7% (25.9-31.7) | 61.2% (54.3-67.7) | 19.9% (17.1-22.9) | 45.6% (39.7-51.5) | 88.4% (85.7-90.6) | 593 / 147 / 78 / 123 | reliable |
| male 40-49 | 523 | 116 | 22.2% (18.8-25.9) | 31.2% (27.3-35.3) | 61.2% (52.1-69.6) | 22.6% (18.8-26.9) | 43.6% (36.2-51.2) | 87.5% (83.7-90.5) | 315 / 92 / 45 / 71 | reliable |
| male 50+ | 264 | 75 | 28.4% (23.3-34.1) | 42.4% (36.6-48.5) | 74.7% (63.8-83.1) | 29.6% (23.6-36.5) | 50.0% (40.9-59.1) | 87.5% (81.3-91.8) | 133 / 56 / 19 / 56 | reliable |
| female 21-29 | 1,240 | 302 | 24.4% (22.0-26.8) | 29.1% (26.7-31.7) | 60.3% (54.7-65.6) | 19.1% (16.7-21.7) | 50.4% (45.3-55.5) | 86.3% (83.9-88.5) | 759 / 179 / 120 / 182 | reliable |
| female 30-39 | 1,332 | 248 | 18.6% (16.6-20.8) | 26.4% (24.1-28.8) | 58.9% (52.7-64.8) | 18.9% (16.7-21.4) | 41.6% (36.6-46.8) | 89.6% (87.5-91.4) | 879 / 205 / 102 / 146 | reliable |
| female 40-49 | 763 | 165 | 21.6% (18.8-24.7) | 31.3% (28.1-34.7) | 62.4% (54.8-69.5) | 22.7% (19.6-26.3) | 43.1% (37.0-49.4) | 88.2% (85.1-90.7) | 462 / 136 / 62 / 103 | reliable |
| female 50+ | 259 | 67 | 25.9% (20.9-31.5) | 44.4% (38.5-50.5) | 68.7% (56.8-78.5) | 35.9% (29.5-42.9) | 40.0% (31.5-49.1) | 85.4% (78.7-90.3) | 123 / 69 / 21 / 46 | reliable |

| Cell | Observed default rate | Mean predicted | Pred - obs |
|---|---|---|---|
| male 21-29 | 22.6% | 24.1% | +0.015 |
| male 30-39 | 21.4% | 21.7% | +0.004 |
| male 40-49 | 22.2% | 23.3% | +0.011 |
| male 50+ | 28.4% | 28.8% | +0.004 |
| female 21-29 | 24.4% | 22.0% | -0.024 |
| female 30-39 | 18.6% | 19.7% | +0.011 |
| female 40-49 | 21.6% | 22.8% | +0.012 |
| female 50+ | 25.9% | 28.2% | +0.023 |

![Group calibration](figures/step7_group_calibration.png)

## 8. Limitations and how to read this audit

1. **Statistical disparity is not proof of discrimination.** Differences can arise from different base rates, historical patterns in the data, unrecorded factors, or chance. Establishing discrimination requires legal and causal analysis that this audit does not perform.
2. **Similar metrics are not proof of fairness.** Groups can look similar on these metrics while differing on others, in sub-groups, or through proxies. This audit draws no overall fairness conclusion.
3. **Fairness definitions conflict.** When default rates differ between groups, a model cannot in general equalise flag rates, error rates (TPR/FPR) and calibration at the same time (Kleinberg et al. 2016; Chouldechova 2017). Which to prioritise is a policy and values decision.
4. **Excluding SEX does not guarantee equal group outcomes.** The model does not use SEX directly, but other input features may be statistically associated with SEX. Measuring such associations requires the model inputs, which the predictions file does not contain (the test partition cannot be reopened); a proxy analysis on training data is a possible future step.
5. **AGE is a model input**, so AGE differences partly reflect the approved design.
6. **Recent repayment status dominates the model (Step 6).** If groups differ in how often members were recently late, flag rates differ too. PAY_0 is not in the predictions file, so this cannot be decomposed here.
7. **Multiple comparisons.** Many intervals are reported; around 1 in 20 can exclude 0 by chance.
8. **Small groups** (flagged) give unstable estimates; 'not estimable' means the data cannot support a value, not that the value is zero.
9. **Single dataset and period** (Taiwan, 2005), an educational threshold, and an educational model. Results do not transfer to other populations or times.
10. **Not a legal compliance certification.** Legal requirements depend on jurisdiction and context.
