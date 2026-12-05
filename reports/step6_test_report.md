# CreditScope - Step 6 Final Holdout Test Evaluation

Generated 2026-12-05 11:16 UTC by `python -m creditscope.evaluate`.

> **Educational prototype, not for real lending decisions.** The test partition was used once. No model, feature, or threshold was changed using test results. Calibration slope/intercept and all error analyses are **descriptive diagnostics only**; they are never applied to either model.

## 1. Verification

### Preflight (before the test file was opened)

| Check | Result | Detail |
|---|---|---|
| fingerprint model unchanged | PASS | 4575557042f07cfd |
| fingerprint metadata unchanged | PASS | d6870312534bc748 |
| fingerprint train_sample_5000 unchanged | PASS | 6f99c00c441d4f50 |
| fingerprint train_full unchanged | PASS | 95504013156321df |
| no previous final evaluation (lock file absent) | PASS | step6.lock |
| test file present (existence only, not opened) | PASS |  |
| pipeline uses 95 trees; 145 stored | PASS | 95/145 |
| 95-tree copy reproduces pipeline on validation; 145 trees differ | PASS | max diff 0.0e+00 |
| XGBoost validation metrics = Step 4 metadata | PASS | roc_auc 0.753243 |
| XGBoost threshold recomputed; rounds to Step 4 value 0.2213 | PASS | 0.22131194174289703 |
| logistic regression reproduced on same 4,000 rows = Step 4 validation metrics | PASS | roc_auc 0.737423 |
| LR threshold recomputed; rounds to Step 4 value 0.3345 | PASS | 0.33454975054156566 |

### Test file and predictions

| Check | Result |
|---|---|
| SHA-256 matches split_report.md | PASS |
| rows = 6000 | PASS |
| columns = training partition columns (25) | PASS |
| IDs unique | PASS |
| file read once (bytes hashed = bytes parsed) | PASS |
| predictions use exactly 95 trees (copy = pipeline on test rows) | PASS |
| predictions saved before metrics | PASS |

Preregistration (`step6_preregistration.json`) SHA-256: `0bff719f515ee6e0b2d1bb24f759350fb781dbfd7a94608ed47bdc1aae1e2d01`.

## 2. Frozen settings

- XGBoost: saved pipeline, 95 effective trees, threshold **0.22131194174289703** (full precision, recomputed from Step 4 validation predictions).
- Logistic regression: re-fitted on the same 4,000 Step 4 fit rows (reproduced Step 4 validation metrics exactly); its validation-F1 threshold 0.33454975054156566.
- Intervals: 2000 bootstrap resamples, seed 42, 95% percentile.

Test partition: 6,000 rows, 1,327 defaults (22.12%).

## 3. Test metrics (threshold-free)

| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss |
|---|---|---|---|---|---|
| XGBoost | 0.7732 [0.7586, 0.7877] | 0.5387 [0.5094, 0.5678] | 0.4201 [0.3950, 0.4493] | 0.1376 [0.1321, 0.1435] | 0.4365 [0.4222, 0.4514] |
| Logistic regression | 0.7603 [0.7450, 0.7757] | 0.5186 [0.4890, 0.5496] | 0.3944 [0.3692, 0.4247] | 0.1406 [0.1347, 0.1466] | 0.4470 [0.4314, 0.4639] |
| Prior-rate baseline | 0.5000 | 0.2212 | 0.0000 | 0.1723 | 0.5284 |

Brackets = 95% bootstrap intervals. Higher is better for ROC-AUC, PR-AUC, KS; lower for Brier and log loss. The prior-rate row predicts the training default rate for everyone.

**XGBoost minus logistic regression, ROC-AUC:** +0.0129, 95% CI [0.0040, 0.0216]; XGBoost higher in 100% of resamples.

![ROC and PR curves](figures/step6_roc_pr_test.png)

## 4. XGBoost decisions

### At educational threshold 0.22131194174289703

Precision **0.4514**, recall **0.6292**, F1 **0.5257**, flagged 30.8%.

| | Predicted no default | Predicted default |
|---|---|---|
| **Actual no default** | TN = 3,658 | FP = 1,015 |
| **Actual default** | FN = 492 | TP = 835 |

### At threshold 0.5

Precision **0.6382**, recall **0.3602**, F1 **0.4605**, flagged 12.5%.

| | Predicted no default | Predicted default |
|---|---|---|
| **Actual no default** | TN = 4,402 | FP = 271 |
| **Actual default** | FN = 849 | TP = 478 |

### Trade-off at fixed context thresholds (reported only; not used to choose anything)

| Threshold | Precision | Recall | F1 | Flagged |
|---|---|---|---|---|
| 0.2 | 0.428 | 0.671 | 0.523 | 34.7% |
| 0.3 | 0.518 | 0.520 | 0.519 | 22.2% |
| 0.4 | 0.600 | 0.430 | 0.501 | 15.8% |
| 0.5 | 0.638 | 0.360 | 0.461 | 12.5% |
| 0.6 | 0.683 | 0.304 | 0.420 | 9.8% |

### Logistic regression decisions (for comparison)

| Threshold | Precision | Recall | F1 | Flagged | TN / FP / FN / TP |
|---|---|---|---|---|---|
| 0.33454975054156566 (its validation-F1) | 0.5253 | 0.4770 | 0.5000 | 20.1% | 4101 / 572 / 694 / 633 |
| 0.5 | 0.6276 | 0.3670 | 0.4631 | 12.9% | 4384 / 289 / 840 / 487 |

> The threshold is **educational**, chosen to maximise F1 on validation. A real lending policy would weigh the cost of each error type, regulation and a fairness review.

## 5. Calibration (descriptive)

| Model | ECE | Bins inside 95% CI | Largest bin gap | Slope | Intercept | Calibration-in-the-large |
|---|---|---|---|---|---|---|
| XGBoost | 0.0120 | 10/10 | 0.0301 | 0.944 | -0.086 | -0.0035 |
| Logistic regression | 0.0210 | 7/10 | 0.0803 | 0.862 | -0.181 | -0.0044 |

### XGBoost bins (equal-count, ~600 rows each)

| bin | n | mean_predicted | observed_rate | ci_low | ci_high | predicted_inside_ci |
|---|---|---|---|---|---|---|
| 1 | 600 | 0.047 | 0.053 | 0.038 | 0.074 | True |
| 2 | 600 | 0.075 | 0.063 | 0.046 | 0.086 | True |
| 3 | 600 | 0.095 | 0.103 | 0.081 | 0.130 | True |
| 4 | 600 | 0.114 | 0.115 | 0.092 | 0.143 | True |
| 5 | 600 | 0.136 | 0.130 | 0.105 | 0.159 | True |
| 6 | 600 | 0.162 | 0.175 | 0.147 | 0.207 | True |
| 7 | 600 | 0.200 | 0.198 | 0.168 | 0.232 | True |
| 8 | 600 | 0.271 | 0.285 | 0.250 | 0.322 | True |
| 9 | 600 | 0.437 | 0.407 | 0.368 | 0.446 | True |
| 10 | 600 | 0.710 | 0.682 | 0.643 | 0.718 | True |

![Calibration](figures/step6_calibration_test.png)

**Method.** Customers are sorted by predicted probability and cut into 10 equal-size bins. In each bin the average prediction is compared with the observed default rate (95% Wilson interval). ECE is the size-weighted average gap. Slope and intercept come from a two-parameter logistic fit of the outcome on the logit of the prediction (ideal: slope 1, intercept 0); calibration-in-the-large = observed rate minus mean prediction (ideal 0).

**These are descriptive diagnostics computed on test predictions. They were NOT used to recalibrate or modify either model.**

**Limitations.** ECE depends on the number and type of bins and is biased upward in small samples; with 10 bins, about one may fall outside its 95% interval by chance; slope/intercept summarise the whole range and can hide local miscalibration; one dataset and one period (Taiwan 2005), so calibration may not transfer to other populations or times; calibration within groups (SEX, AGE, MARRIAGE) is not assessed here.

## 6. Validation vs test

Validation (1,000 rows) was used for early stopping and threshold selection, so some optimism is expected. Test has 6,000 rows, so its intervals are narrower.

### XGBoost

| metric | validation | validation 95% CI | test | test 95% CI | test_minus_val | test_worse | test_inside_val_ci |
|---|---|---|---|---|---|---|---|
| roc_auc | 0.7532 | [0.7123, 0.7901] | 0.7732 | [0.7586, 0.7877] | +0.0200 | False | True |
| pr_auc | 0.5422 | [0.4733, 0.6059] | 0.5387 | [0.5094, 0.5678] | -0.0035 | True | True |
| ks | 0.3809 | [0.3251, 0.4585] | 0.4201 | [0.3950, 0.4493] | +0.0393 | False | True |
| brier | 0.1404 | [0.1259, 0.1553] | 0.1376 | [0.1321, 0.1435] | -0.0028 | False | True |
| log_loss | 0.4463 | [0.4092, 0.4851] | 0.4365 | [0.4222, 0.4514] | -0.0097 | False | True |

### Logistic regression

| metric | validation | validation 95% CI | test | test 95% CI | test_minus_val | test_worse | test_inside_val_ci |
|---|---|---|---|---|---|---|---|
| roc_auc | 0.7374 | [0.6983, 0.7738] | 0.7603 | [0.7450, 0.7757] | +0.0229 | False | True |
| pr_auc | 0.5305 | [0.4640, 0.5954] | 0.5186 | [0.4890, 0.5496] | -0.0119 | True | True |
| ks | 0.3638 | [0.3136, 0.4454] | 0.3944 | [0.3692, 0.4247] | +0.0306 | False | True |
| brier | 0.1412 | [0.1267, 0.1563] | 0.1406 | [0.1347, 0.1466] | -0.0007 | False | True |
| log_loss | 0.4527 | [0.4141, 0.4925] | 0.4470 | [0.4314, 0.4639] | -0.0057 | False | True |

### XGBoost decisions: validation vs test

| Threshold | Set | Precision | Recall | F1 | Flagged |
|---|---|---|---|---|---|
| 0.22131194174289703 | validation | 0.4332 | 0.6018 | 0.5038 | 30.7% |
| 0.22131194174289703 | test | 0.4514 | 0.6292 | 0.5257 | 30.8% |
| 0.5 | validation | 0.6667 | 0.3439 | 0.4537 | 11.4% |
| 0.5 | test | 0.6382 | 0.3602 | 0.4605 | 12.5% |

Validation AUC difference (XGBoost - LR): +0.0158, 95% CI [-0.0075, 0.0390].

## 7. Error analysis by September repayment status (descriptive)

XGBoost at threshold 0.22131194174289703. Recall = share of defaulters flagged; false-alarm rate = share of non-defaulters flagged.

| PAY_0 group | rows | defaults | default_rate | mean_predicted | flagged_pct | recall | missed_defaulters | false_alarm_rate |
|---|---|---|---|---|---|---|---|---|
| 1) -2 (undocumented) | 522 | 84 | 0.161 | 0.136 | 11.3 | 0.155 | 71 | 0.105 |
| 2) -1 (paid duly) | 1168 | 182 | 0.156 | 0.150 | 19.2 | 0.412 | 107 | 0.151 |
| 3) 0 (undocumented) | 2896 | 373 | 0.129 | 0.129 | 8.3 | 0.201 | 298 | 0.066 |
| 4) 1 month late | 768 | 250 | 0.326 | 0.372 | 88.5 | 0.936 | 16 | 0.861 |
| 5) 2+ months late | 646 | 438 | 0.678 | 0.686 | 100.0 | 1.000 | 0 | 1.000 |

## 8. Train/test profile overlap (descriptive)

Compared against the **full 24,000-row training partition**.

| Check | Count |
|---|---|
| Shared IDs | 0 |
| Shared raw 22-feature profiles | 0 |
| Shared engineered 53-feature profiles | 0 |
| Test rows whose engineered profile also occurs in train | 0 |
| Train rows whose engineered profile also occurs in test | 0 |

A non-zero engineered count would come from the EDUCATION 0/5/6 -> `undocumented` merge (distinct raw profiles becoming identical model inputs). It is reported, not corrected; the test set is not changed.

## 9. Final assessment

- **Ranking ability:** XGBoost test ROC-AUC 0.773 (95% CI [0.759, 0.788]), KS 0.420. Clearly better than random (0.5), but moderate: many defaulters and non-defaulters receive similar scores.
- **XGBoost vs logistic regression:** XGBoost is higher by +0.0129 ROC-AUC and the 95% CI [0.0040, 0.0216] excludes 0, so on this test set the advantage is statistically supported, though small in size.
- **Generalization:** every XGBoost test metric lies inside its validation 95% interval or is better; no evidence of a meaningful validation-to-test drop.
- **Decisions at the educational threshold 0.22131194174289703:** recall 0.629, precision 0.451, flagged 30.8% of customers. About 55% of flagged customers did not default, and 492 of 1,327 defaulters were missed.
- **Calibration (descriptive):** ECE 0.0120, 10/10 bins inside their 95% interval, slope 0.944, intercept -0.086. This is evidence about calibration on this dataset only, not a guarantee.
- **Known weakness (Step 5 blind spot):** among test customers with September status -2, 84 defaulted and the model flagged 15.5% of them (71 missed). The model leans heavily on the most recent repayment status.
- **Scope limits:** 2005 Taiwanese credit-card data; 22 features; trained on a 5,000-row sample; no hyperparameter search; fairness across SEX/AGE/MARRIAGE not yet evaluated (predictions saved for that step).
- **Status:** educational prototype. The threshold is educational, not a lending policy; explanations are adverse-action-style reasons, not legally compliant notices.

## 10. Files

- Preregistration: `reports/step6_preregistration.json` (written before the test file was read)
- Lock: `reports/step6.lock`
- Metrics (all numbers): `reports/step6_test_metrics.json`
- Predictions: `data/processed/test_predictions.csv` (not committed to Git)
- Figures: `reports/figures/step6_roc_pr_test.png`, `reports/figures/step6_calibration_test.png`
- Versions: Python 3.12.10, scikit-learn 1.9.1, xgboost 3.4.1
