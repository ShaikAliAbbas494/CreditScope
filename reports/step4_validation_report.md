# CreditScope - Step 4 Validation Report

Generated 2026-12-05 10:37 UTC by `python -m creditscope.train`.

> **Educational prototype.** The decision threshold below was chosen to maximise F1 on a validation set. It is an educational threshold, **not a real lending policy**: a real policy would weigh the business cost of each error type, regulatory requirements and fairness review.

## Data
- Source: `data/processed/train_sample_5000.csv` only (SHA-256 `6f99c00c441d4f50...`). The 6,000-row test partition was **not read**.
- Validation split: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, first fold = validation; identical model-input profiles kept on one side.

| Part | Rows | Defaults | Default rate |
|---|---|---|---|
| Sample (input) | 5,000 | 1,106 | 22.12% |
| Fit | 4,000 | 885 | 22.12% |
| Validation | 1,000 | 221 | 22.10% |

## Features
53 engineered features from 22 raw inputs (ID and SEX excluded; AGE and MARRIAGE included).

- PAY_0, PAY_2..PAY_6: `_code_-2`, `_code_-1`, `_code_0` (three separate statuses), `_delayed`, and `_delay_months` (= code 1-9 when delayed, otherwise **missing**, not 0).
- EDUCATION 0/5/6 and MARRIAGE 0 map to a separate `undocumented` category (assumption: their meaning is unknown, so they are not merged into `others`).
- Logistic regression only: missing `_delay_months` imputed with 0 inside its own pipeline (the status columns still distinguish -2/-1/0). XGBoost receives the missing values natively.

## Model comparison (validation set, threshold-free metrics)

| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss |
|---|---|---|---|---|---|
| Prior-rate baseline | 0.5000 | 0.2210 | 0.0000 | 0.1722 | 0.5282 |
| Logistic regression | 0.7374 | 0.5305 | 0.3638 | 0.1412 | 0.4527 |
| XGBoost | 0.7532 | 0.5422 | 0.3809 | 0.1404 | 0.4463 |

Higher is better for ROC-AUC, PR-AUC, KS; lower is better for Brier and log loss. A random ranking scores ROC-AUC 0.5 and PR-AUC ~0.22.

XGBoost: early stopping on validation log loss kept 95 trees (of max 1000).

**Caveat:** the validation set was also used for early stopping and threshold selection, so these numbers are slightly optimistic. With ~1,000 rows (~220 defaults) they also carry sampling noise. The unbiased estimate will come from the untouched test set later.

## Thresholds (XGBoost)

| Threshold | Precision | Recall | F1 | % flagged as default |
|---|---|---|---|---|
| 0.200 | 0.406 | 0.638 | 0.496 | 34.7% |
| 0.221 (F1-selected) | 0.433 | 0.602 | 0.504 | 30.7% |
| 0.300 | 0.507 | 0.484 | 0.495 | 21.1% |
| 0.400 | 0.597 | 0.403 | 0.481 | 14.9% |
| 0.500 (0.5) | 0.667 | 0.344 | 0.454 | 11.4% |
| 0.600 | 0.663 | 0.276 | 0.390 | 9.2% |

### Confusion matrix at F1-selected threshold 0.221

| | Predicted no default (0) | Predicted default (1) |
|---|---|---|
| **Actual no default (0)** | TN = 605 | FP = 174 |
| **Actual default (1)** | FN = 88 | TP = 133 |

### Confusion matrix at threshold 0.5

| | Predicted no default (0) | Predicted default (1) |
|---|---|---|
| **Actual no default (0)** | TN = 741 | FP = 38 |
| **Actual default (1)** | FN = 145 | TP = 76 |

### Logistic regression at its own F1-selected threshold

Threshold 0.335: precision 0.557, recall 0.466, F1 0.507.

## Calibration assessment (XGBoost, validation)

Equal-count bins of ~100 rows. If the probabilities were well calibrated, the mean predicted probability would sit close to the observed default rate in each bin.

| Bin | Rows | Mean predicted | Observed rate | 95% CI (Wilson) | Predicted inside CI? |
|---|---|---|---|---|---|
| 1 | 100 | 0.047 | 0.080 | 0.041-0.150 | yes |
| 2 | 100 | 0.075 | 0.040 | 0.016-0.098 | yes |
| 3 | 100 | 0.097 | 0.110 | 0.063-0.186 | yes |
| 4 | 100 | 0.116 | 0.110 | 0.063-0.186 | yes |
| 5 | 100 | 0.138 | 0.220 | 0.150-0.311 | no |
| 6 | 100 | 0.163 | 0.140 | 0.085-0.221 | yes |
| 7 | 100 | 0.198 | 0.220 | 0.150-0.311 | yes |
| 8 | 100 | 0.262 | 0.260 | 0.184-0.354 | yes |
| 9 | 100 | 0.412 | 0.360 | 0.273-0.458 | yes |
| 10 | 100 | 0.699 | 0.670 | 0.573-0.754 | yes |

Expected calibration error (ECE, equal-count bins): 0.0298. 9 of 10 bins have the mean prediction inside the observed rate's 95% interval.

**Interpretation:** 9/10 bins are consistent with calibration at the 95% level and the largest bin gap is 0.082. This is evidence about calibration on ~1,000 validation rows only; it is not proof that the probabilities are calibrated. It must be re-checked on the untouched test set before any probability is described as calibrated.

## Validation prediction examples (XGBoost, 8 rows, seed 42)

```
   ID  LIMIT_BAL  AGE  PAY_0  PAY_2  default payment next month  P(default) XGB  P(default) LR XGB decision @ selected correct?
 2399     130000   29      0      0                           0           0.104          0.130                 no flag      yes
 2561     310000   32     -2     -2                           1           0.026          0.069                 no flag       no
13068      50000   30      0      0                           0           0.297          0.154                    flag       no
13209      30000   34      0      0                           0           0.150          0.134                 no flag      yes
18712      70000   26      0      0                           0           0.116          0.126                 no flag      yes
20616     170000   30     -2     -1                           0           0.127          0.115                 no flag      yes
22971      80000   23      0      0                           0           0.104          0.107                 no flag      yes
25433     160000   28      0      0                           0           0.082          0.108                 no flag      yes
```

## Reproducibility
- Python 3.12.10, scikit-learn 1.9.1, xgboost 3.4.1
- XGBoost parameters: `{"objective": "binary:logistic", "n_estimators": 1000, "early_stopping_rounds": 50, "eval_metric": "logloss", "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "random_state": 42, "n_jobs": -1}`
- Model artifact: `models/creditscope_xgb_pipeline.joblib` (not committed to Git), metadata `models/creditscope_xgb_metadata.json`
