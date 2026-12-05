# CreditScope - Step 5 SHAP Explainability Report

Generated 2026-12-05 10:58 UTC by `python -m creditscope.explain`.

> **Educational prototype.** SHAP shows how this model uses each feature for its predictions. It does **not** show that any feature causes default, and it does not establish fairness. Not for real lending decisions.

## 1. Which model is explained

- Saved pipeline `models/creditscope_xgb_pipeline.joblib` stores **145 trees**; it predicts with the first **95** (`best_iteration + 1`).
- SHAP is computed on an **in-memory 95-tree copy** (`booster[0:95]`). The saved artifact is not modified (SHA-256 before = after: `4575557042f07cfd...`, unchanged = True).
- Data: the 1,000 validation rows from Step 4 (rebuilt with `train.validation_split`). The held-out test partition was not opened.

## 2. Verification (all must pass before any SHAP value is used)

| Check | Result | Value |
|---|---|---|
| 95-tree copy reproduces pipeline (log-odds) | PASS | max diff 0.00e+00 |
| 95-tree copy reproduces pipeline (probability) | PASS | max diff 0.00e+00 |
| All 145 stored trees give DIFFERENT predictions (check is sensitive) | PASS | max diff 0.1058 |
| Feature names/order of copy = 53 FEATURE_NAMES | PASS | |
| SHAP additivity in log-odds: base + sum(SHAP) = model log-odds | PASS | max error 1.20e-06 |
| Probability conversion: sigmoid(base + sum(SHAP)) = pipeline probability | PASS | max error 2.32e-07 |
| SHAP library = XGBoost native TreeSHAP (`pred_contribs`) | PASS | max diff 0.00e+00 |

Tolerances: 0.0001 (log-odds), 1e-05 (probability); XGBoost computes in float32. Base value (model's average starting point): -1.2656 log-odds = 0.220 probability.

## 3. How to read SHAP values

- Each customer starts at the **base value** (the model's average starting point).
- A **positive** SHAP value means the feature **raised** this customer's predicted risk above that starting point; a **negative** value means it **lowered** it.
- Values are in **log-odds** (the scale XGBoost adds up internally). They add up exactly to the model's log-odds output, which is then converted to a probability. Contributions do not add up on the probability scale, so the report shows log-odds plus the start and end probabilities.
- Engineered columns are summed back into the **22 raw features** (e.g. PAY_0 = its five columns). This is valid because SHAP values are additive.

## 4. Global feature importance (validation, n = 1,000)

Mean |SHAP| = average size of a feature's push, in either direction. "Raised %" / "lowered %" = share of customers for whom it pushed risk up / down.

| rank | feature | mean_abs_shap | share_pct | raised_pct | lowered_pct |
|---|---|---|---|---|---|
| 1 | PAY_0 | 0.6031 | 32.9 | 24.1 | 75.9 |
| 2 | LIMIT_BAL | 0.1594 | 8.7 | 50.6 | 49.4 |
| 3 | PAY_AMT3 | 0.1384 | 7.5 | 29.2 | 70.8 |
| 4 | PAY_AMT2 | 0.1291 | 7.0 | 53.3 | 46.7 |
| 5 | BILL_AMT2 | 0.0723 | 3.9 | 42.8 | 57.2 |
| 6 | PAY_2 | 0.0713 | 3.9 | 16.1 | 83.9 |
| 7 | AGE | 0.0705 | 3.8 | 37.3 | 62.7 |
| 8 | PAY_5 | 0.0671 | 3.7 | 9.8 | 90.2 |
| 9 | PAY_AMT6 | 0.0631 | 3.4 | 53.0 | 47.0 |
| 10 | BILL_AMT1 | 0.0589 | 3.2 | 41.0 | 59.0 |
| 11 | PAY_AMT5 | 0.0576 | 3.1 | 45.0 | 55.0 |
| 12 | PAY_AMT1 | 0.0506 | 2.8 | 33.9 | 66.1 |
| 13 | BILL_AMT6 | 0.0483 | 2.6 | 57.0 | 43.0 |
| 14 | PAY_3 | 0.0400 | 2.2 | 56.9 | 43.1 |
| 15 | PAY_6 | 0.0353 | 1.9 | 12.8 | 87.2 |
| 16 | PAY_AMT4 | 0.0304 | 1.7 | 60.2 | 39.8 |
| 17 | BILL_AMT4 | 0.0284 | 1.6 | 59.8 | 40.2 |
| 18 | PAY_4 | 0.0275 | 1.5 | 15.4 | 84.6 |
| 19 | MARRIAGE | 0.0274 | 1.5 | 45.9 | 54.1 |
| 20 | BILL_AMT3 | 0.0242 | 1.3 | 48.4 | 51.6 |
| 21 | BILL_AMT5 | 0.0183 | 1.0 | 43.4 | 56.6 |
| 22 | EDUCATION | 0.0118 | 0.6 | 48.1 | 51.9 |

![Summary bar, 22 features](figures/shap_summary_bar_grouped.png)

![Beeswarm, 22 features](figures/shap_beeswarm_grouped.png)

In the beeswarm, each dot is one customer; position = SHAP value; colour = the raw feature value (red high, blue low). For PAY columns colour follows the raw code, where -2/-1/0 are categories, not amounts.

### Top 15 engineered features

| rank | engineered_feature | mean_abs_shap |
|---|---|---|
| 1 | PAY_0_delay_months | 0.2971 |
| 2 | PAY_0_delayed | 0.2922 |
| 3 | LIMIT_BAL | 0.1594 |
| 4 | PAY_AMT3 | 0.1384 |
| 5 | PAY_AMT2 | 0.1291 |
| 6 | BILL_AMT2 | 0.0723 |
| 7 | AGE | 0.0705 |
| 8 | PAY_AMT6 | 0.0631 |
| 9 | PAY_2_delay_months | 0.0594 |
| 10 | BILL_AMT1 | 0.0589 |
| 11 | PAY_AMT5 | 0.0576 |
| 12 | PAY_AMT1 | 0.0506 |
| 13 | PAY_5_delay_months | 0.0503 |
| 14 | BILL_AMT6 | 0.0483 |
| 15 | PAY_0_code_0 | 0.0319 |

![Summary bar, engineered](figures/shap_summary_bar_engineered.png)

![Beeswarm, engineered](figures/shap_beeswarm_engineered.png)

### Notes on protected or sensitive attributes

- `SEX` is not a model input, so it has no SHAP value. That does **not** establish fairness; other features may act as proxies. Fairness is evaluated separately.
- `AGE` ranks **7** of 22 and `MARRIAGE` ranks **19** of 22 by mean |SHAP|. Both are model inputs by the approved design; their influence should be reviewed in the fairness step.

## 5. Local explanations (selected validation customers)

Selection rules are fixed in `explain.select_examples` (threshold 0.2213 = the educational F1 threshold from Step 4, not a lending policy).

### Customer ID 2561 - Required example (defaulted, low predicted risk)

Actual: **defaulted**. Predicted default probability **0.026** (not flagged at 0.2213). Started from the model average 0.220; final log-odds -3.632.

Factors that **raised** the model's estimate most:
- PAY_AMT5: amount paid May 2005 = NT$750 — raised the model's risk estimate (+0.026 log-odds)
- PAY_AMT4: amount paid Jun 2005 = NT$1,695 — raised the model's risk estimate (+0.010 log-odds)

Factors that **lowered** the model's estimate most:
- PAY_AMT2: amount paid Aug 2005 = NT$66,008 — lowered the model's risk estimate (-0.791 log-odds)
- PAY_0: repayment status Sep 2005 = -2 (undocumented code) — lowered the model's risk estimate (-0.522 log-odds)
- PAY_AMT3: amount paid Jul 2005 = NT$8,543 — lowered the model's risk estimate (-0.228 log-odds)
- LIMIT_BAL: credit limit = NT$310,000 — lowered the model's risk estimate (-0.167 log-odds)
- PAY_AMT1: amount paid Sep 2005 = NT$8,267 — lowered the model's risk estimate (-0.098 log-odds)

![Waterfall ID 2561](figures/shap_waterfall_ID2561.png)

**About this case:** the explanation shows which recorded patterns the model relied on to give a low estimate. It cannot tell us why this customer actually defaulted: the reason is not in the data. Cases like this are a known limitation of a model trained on six months of billing and repayment history.

### Customer ID 20722 - Most confident correct alarm (defaulted, highest risk)

Actual: **defaulted**. Predicted default probability **0.848** (flagged at 0.2213). Started from the model average 0.220; final log-odds +1.718.

Factors that **raised** the model's estimate most:
- PAY_0: repayment status Sep 2005 = 3 (3 months late) — raised the model's risk estimate (+1.648 log-odds)
- PAY_2: repayment status Aug 2005 = 2 (2 months late) — raised the model's risk estimate (+0.219 log-odds)
- PAY_AMT3: amount paid Jul 2005 = NT$0 — raised the model's risk estimate (+0.204 log-odds)
- PAY_6: repayment status Apr 2005 = 7 (7 months late) — raised the model's risk estimate (+0.141 log-odds)
- PAY_3: repayment status Jul 2005 = 2 (2 months late) — raised the model's risk estimate (+0.125 log-odds)

Factors that **lowered** the model's estimate most:
- BILL_AMT6: bill amount Apr 2005 = NT$2,400 — lowered the model's risk estimate (-0.033 log-odds)
- PAY_AMT4: amount paid Jun 2005 = NT$0 — lowered the model's risk estimate (-0.032 log-odds)
- EDUCATION: education code 2 (university) — lowered the model's risk estimate (-0.018 log-odds)
- MARRIAGE: marital-status code 2 (single) — lowered the model's risk estimate (-0.015 log-odds)

![Waterfall ID 20722](figures/shap_waterfall_ID20722.png)

### Customer ID 23360 - Most confident false alarm (did not default, highest risk)

Actual: **did not default**. Predicted default probability **0.804** (flagged at 0.2213). Started from the model average 0.220; final log-odds +1.411.

Factors that **raised** the model's estimate most:
- PAY_0: repayment status Sep 2005 = 2 (2 months late) — raised the model's risk estimate (+2.073 log-odds)
- PAY_5: repayment status May 2005 = 2 (2 months late) — raised the model's risk estimate (+0.363 log-odds)
- PAY_6: repayment status Apr 2005 = 2 (2 months late) — raised the model's risk estimate (+0.132 log-odds)
- PAY_3: repayment status Jul 2005 = 0 (undocumented code) — raised the model's risk estimate (+0.125 log-odds)
- PAY_AMT6: amount paid Apr 2005 = NT$0 — raised the model's risk estimate (+0.077 log-odds)

Factors that **lowered** the model's estimate most:
- LIMIT_BAL: credit limit = NT$300,000 — lowered the model's risk estimate (-0.114 log-odds)
- BILL_AMT1: bill amount Sep 2005 = NT$36,656 — lowered the model's risk estimate (-0.091 log-odds)
- PAY_AMT3: amount paid Jul 2005 = NT$1,446 — lowered the model's risk estimate (-0.073 log-odds)
- BILL_AMT2: bill amount Aug 2005 = NT$37,672 — lowered the model's risk estimate (-0.052 log-odds)
- EDUCATION: education code 3 (high school) — lowered the model's risk estimate (-0.020 log-odds)

![Waterfall ID 23360](figures/shap_waterfall_ID23360.png)

### Customer ID 11421 - Most confident miss (defaulted, lowest risk; excluding the required example)

Actual: **defaulted**. Predicted default probability **0.035** (not flagged at 0.2213). Started from the model average 0.220; final log-odds -3.328.

Factors that **raised** the model's estimate most:
- MARRIAGE: marital-status code 1 (married) — raised the model's risk estimate (+0.045 log-odds)
- BILL_AMT1: bill amount Sep 2005 = NT$198 — raised the model's risk estimate (+0.028 log-odds)

Factors that **lowered** the model's estimate most:
- PAY_AMT2: amount paid Aug 2005 = NT$22,993 — lowered the model's risk estimate (-0.747 log-odds)
- PAY_0: repayment status Sep 2005 = -2 (undocumented code) — lowered the model's risk estimate (-0.512 log-odds)
- LIMIT_BAL: credit limit = NT$230,000 — lowered the model's risk estimate (-0.161 log-odds)
- PAY_AMT1: amount paid Sep 2005 = NT$29,439 — lowered the model's risk estimate (-0.152 log-odds)
- PAY_AMT3: amount paid Jul 2005 = NT$6,167 — lowered the model's risk estimate (-0.111 log-odds)

![Waterfall ID 11421](figures/shap_waterfall_ID11421.png)

### Customer ID 25985 - Borderline (closest to the threshold)

Actual: **defaulted**. Predicted default probability **0.221** (flagged at 0.2213). Started from the model average 0.220; final log-odds -1.258.

Factors that **raised** the model's estimate most:
- PAY_5: repayment status May 2005 = 2 (2 months late) — raised the model's risk estimate (+0.355 log-odds)
- LIMIT_BAL: credit limit = NT$30,000 — raised the model's risk estimate (+0.124 log-odds)
- PAY_3: repayment status Jul 2005 = 2 (2 months late) — raised the model's risk estimate (+0.115 log-odds)
- PAY_AMT2: amount paid Aug 2005 = NT$0 — raised the model's risk estimate (+0.074 log-odds)
- AGE: age = 46 — raised the model's risk estimate (+0.053 log-odds)

Factors that **lowered** the model's estimate most:
- PAY_0: repayment status Sep 2005 = 0 (undocumented code) — lowered the model's risk estimate (-0.477 log-odds)
- PAY_AMT3: amount paid Jul 2005 = NT$5,800 — lowered the model's risk estimate (-0.131 log-odds)
- BILL_AMT2: bill amount Aug 2005 = NT$22,254 — lowered the model's risk estimate (-0.046 log-odds)
- BILL_AMT1: bill amount Sep 2005 = NT$19,495 — lowered the model's risk estimate (-0.041 log-odds)
- BILL_AMT5: bill amount May 2005 = NT$25,970 — lowered the model's risk estimate (-0.038 log-odds)

![Waterfall ID 25985](figures/shap_waterfall_ID25985.png)

## 6. Limitations

- **Not causal.** SHAP describes the model's use of features, not real-world cause and effect.
- **Correlated features share credit.** e.g. BILL_AMT1..6 move together; credit between them can be split somewhat arbitrarily. Grouped totals are more stable than individual months.
- **Tree-path-dependent TreeSHAP** uses the training data's tree paths as the reference; a different SHAP variant (interventional, with a background sample) would give somewhat different values.
- **Log-odds units**; contributions are not probability percentage points.
- **1,000 validation rows only**, which were also used for early stopping and threshold selection.
- **Undocumented codes** (PAY -2/0, EDUCATION 0/5/6, MARRIAGE 0): SHAP shows the model's use of them, but their real-world meaning is unconfirmed.
- Explanations are **adverse-action-style reasons** for learning purposes. They are not legally compliant notices.
