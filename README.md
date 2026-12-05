# CreditScope

**Explainable credit-default risk prediction with XGBoost and SHAP, a separate fairness audit,
and a local web dashboard.**

> **Educational prototype. Not for real lending decisions.** CreditScope is trained on a public
> credit-card dataset from Taiwan (2005). It is not a credit score, not a lending policy and not
> validated for any real-world use. Its decision threshold is an educational choice. SHAP values
> describe how the model uses its inputs; they do not show causes. The fairness audit reports
> statistical disparities; it does not certify the model as fair.

---

## Contents

1. [Overview](#overview)
2. [The problem](#the-problem)
3. [Key features](#key-features)
4. [Technology stack](#technology-stack)
5. [Architecture and data flow](#architecture-and-data-flow)
6. [Methodology](#methodology)
7. [Results](#results)
8. [SHAP explainability](#shap-explainability)
9. [Fairness audit](#fairness-audit)
10. [Project structure](#project-structure)
11. [Setup on Windows (PowerShell)](#setup-on-windows-powershell)
12. [Running the app locally](#running-the-app-locally)
13. [API reference](#api-reference)
14. [Example prediction workflow](#example-prediction-workflow)
15. [Tests](#tests)
16. [Dataset and attribution](#dataset-and-attribution)
17. [Privacy, security and data handling](#privacy-security-and-data-handling)
18. [Limitations and responsible use](#limitations-and-responsible-use)
19. [License](#license)

---

## Overview

CreditScope estimates the probability that a credit-card customer will default on next month's
payment, explains each estimate with SHAP, and audits how the model's decisions differ across
demographic groups. It was built step by step with strict evaluation discipline:

- the held-out test partition was used **once**, after every model setting had been frozen;
- validation results and final holdout test results are reported separately;
- the fairness audit uses only the saved test predictions;
- the web app serves the saved model, reports and figures read-only and recomputes nothing.

The project has two parts:

- **Python backend** (`src/creditscope`): the modelling pipeline (Steps 3-7) and a FastAPI
  service that loads the frozen model and serves predictions, explanations and saved results.
- **React frontend** (`frontend/`): a dashboard with five pages: Overview, Risk Prediction,
  Model Performance, Fairness & Bias, and Reports.

## The problem

Lenders estimate the risk that a borrower will fail to pay, then decide whom to review or flag.
A useful risk model must do three things:

1. **Rank risk well**: customers who later default should receive higher scores.
2. **Explain its outputs**: a person reviewing a score should see which inputs pushed it up or down.
3. **Be examined for group differences**: outcomes can differ across groups even when a
   protected attribute is not used as an input.

CreditScope addresses these three points on a public benchmark dataset, as a learning project.
It predicts the dataset's target, `default payment next month` (1 = default), from 22 customer
inputs: credit limit, education, marital status, age, six months of repayment status, bill
amounts and payment amounts (April-September 2005, in New Taiwan dollars).

## Key features

- **Leakage-safe data split**: identical input profiles are grouped so that they never land on
  both sides of a split (stratified, group-aware splitting).
- **Models compared on validation data**: a prior-rate baseline, logistic regression and XGBoost.
- **Frozen decision threshold** `0.22131194174289703`, chosen to maximise F1 on validation data.
  A customer is flagged when the predicted probability is **greater than or equal to** this value.
  Threshold 0.5 is shown for comparison only.
- **One-time final evaluation** with a preregistration file written before the test data was read
  and a lock file that refuses a second run. 95% bootstrap intervals for every metric.
- **Verified SHAP explanations**: each explanation must add up exactly to the model's output and
  agree with XGBoost's built-in TreeSHAP, or the request fails instead of returning it.
- **Fairness audit** across SEX, AGE, MARRIAGE and EDUCATION groups with confidence intervals,
  minimum group sizes and cautious wording.
- **Integrity checks at startup**: the API refuses to start unless the model, its metadata and
  the Step 6 and Step 7 metrics files match their recorded SHA-256 fingerprints. App data files
  are checked against `app_assets/manifest.json`.
- **Dashboard**: risk prediction form with input validation and training-range warnings, SHAP
  contribution chart, ROC / precision-recall / calibration charts, fairness charts with intervals,
  and the original reports and figures. Every chart has a "Show data table" option, and the
  interface has light and dark themes.

## Technology stack

| Area | Tools (versions used to build the project) |
|---|---|
| Language | Python 3.12 (required: `>=3.12,<3.13`) |
| Data | pandas 2.3, NumPy 2.5, xlrd 2.0 (reads the original `.xls`) |
| Modelling | XGBoost 3.4.1, scikit-learn 1.9.1 |
| Explainability | SHAP 0.54 (TreeSHAP), Matplotlib 3.11 (report figures) |
| API | FastAPI 0.165, Uvicorn 0.55, Pydantic 2.14, pydantic-settings |
| Backend tests | pytest 8.4, httpx |
| Frontend | React 19.3, React Router 7.18, TypeScript 6.0, Vite 8.4, Tailwind CSS 4.3 |
| Charts and content | Recharts 3.11, react-markdown 10.1 with remark-gfm, lucide-react icons |
| Frontend tests | Vitest 5.1, Testing Library, jsdom |
| Runtime | Node.js `>=22.12.0` (built with 22.17.0), npm |

Version ranges are in `requirements.txt` and `frontend/package.json` (exact versions in
`frontend/package-lock.json`). `requirements.txt` also lists MLflow, but the current code does not
use it.

## Architecture and data flow

### Modelling pipeline (already run; outputs are committed)

```
UCI .xls (data/raw/, not committed)
  |
  |  Step 3  split.py        group-aware stratified split
  v
24,000-row train partition ----------------------------> 6,000-row test partition
  |  5,000-row stratified sample (train partition only)        (not committed; opened once, in Step 6)
  v
  Step 4  train.py           4,000 fit rows / 1,000 validation rows
          -> models/creditscope_xgb_pipeline.joblib + metadata, Step 4 report
  Step 5  explain.py         SHAP on the 1,000 validation rows -> Step 5 report + figures
  Step 6  evaluate.py        one-time test evaluation -> Step 6 metrics + report,
                             data/processed/test_predictions.csv (not committed)
  Step 7  fairness.py        audit of the saved test predictions -> Step 7 metrics + report
  Step 8  build_app_assets.py  input ranges (fit rows), 5 example customers,
                             aggregated chart data -> app_assets/
```

### Web application (runtime)

```
Browser  --->  Vite dev server  127.0.0.1:5173
                 |  forwards /api/*
                 v
               FastAPI backend  127.0.0.1:8000
                 |  reads only, never writes
                 v
               models/       frozen XGBoost pipeline + metadata (SHA-256 checked before loading)
               reports/      Step 4-8 reports, Step 6/7 metrics, 16 figures
               app_assets/   input ranges, example customers, aggregated test-prediction summary
```

The running app never opens anything under `data/`. A backend test records every file the app
opens and fails if any of them is under `data/`.

## Methodology

### Data split (Step 3)

- 30,000 rows; no rows were removed. 70 rows are identical to another row in every column
  except `ID` (35 extra copies); all were kept.
- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, one fold as test:
  **24,000 train / 6,000 test** rows. Rows with identical values in all 22 model inputs share a
  group (84 groups with more than one row, 177 rows in total, at most 4 rows per group), so
  identical input profiles never appear in both partitions.
- A **5,000-row** sample, stratified by the target, was drawn from the train partition only.

### Features

- **22 raw inputs**: `LIMIT_BAL`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_0`, `PAY_2`-`PAY_6`,
  `BILL_AMT1`-`BILL_AMT6`, `PAY_AMT1`-`PAY_AMT6`.
- **Excluded from the model**: `ID` and **`SEX`**. SEX is kept only for the separate fairness audit.
- **53 engineered features.** Each repayment-status column becomes three status indicators
  (codes -2, -1 and 0), a `delayed` flag and `delay_months` (the code 1-9 when delayed, otherwise
  missing rather than 0). EDUCATION and MARRIAGE are one-hot encoded.

### Undocumented category codes

Some codes occur in the data but have no meaning on the UCI dataset page. CreditScope never
assigns them a meaning:

| Column | Documented codes (UCI) | Undocumented codes | How CreditScope encodes them |
|---|---|---|---|
| `PAY_0`, `PAY_2`-`PAY_6` | -1 = paid duly; 1-8 = delay of that many months; 9 = nine months or more | -2, 0 | -2, -1 and 0 are three separate categories; 1-9 are months of delay |
| `EDUCATION` | 1 = graduate school, 2 = university, 3 = high school, 4 = others | 0, 5, 6 | combined into one `undocumented` category, kept separate from 4 ("others") |
| `MARRIAGE` | 1 = married, 2 = single, 3 = others | 0 | its own `undocumented` category, kept separate from 3 ("others") |

Combining EDUCATION 0, 5 and 6 is a modelling choice to avoid very small categories, not a claim
that the codes mean the same thing. Code 9 is documented but never occurs in this data; the app
accepts it and warns that it is outside the training data. Community interpretations of -2 and 0
are not official and are not used. Any other code is rejected. Details: [`docs/DATASET.md`](docs/DATASET.md).

### Model training and selection (Step 4)

- Trained on **4,000 rows** (the 5,000-row sample minus a 1,000-row validation set, split with
  the same group-aware method). The full 24,000-row train partition was not used for training.
- Models: prior-rate baseline, logistic regression (missing `delay_months` imputed with 0 inside
  its own pipeline) and XGBoost (missing values handled natively, no class weighting).
- XGBoost settings: `learning_rate 0.05`, `max_depth 4`, `min_child_weight 5`, `subsample 0.8`,
  `colsample_bytree 0.8`, `tree_method hist`, up to 1,000 trees with early stopping on validation
  log loss (patience 50). Early stopping selected **95 trees**; the saved model stores 145 and
  predicts with the first 95. No hyperparameter search was performed.
- The threshold was chosen to maximise F1 on the validation set. The validation set was also used
  for early stopping, so validation results are slightly optimistic.

### Final evaluation (Step 6)

- Before the test file was opened, a preflight confirmed that the model, metadata, threshold and
  validation results were unchanged, and a preregistration file recorded every frozen setting.
- The 6,000-row test partition was read once. No model, feature or threshold was changed afterwards.
- 95% intervals come from 2,000 bootstrap resamples (seed 42). Calibration statistics are
  descriptive and were never used to adjust the model.

## Results

### Validation results (Step 4, 1,000 rows, 221 defaults)

Used for model comparison, early stopping and threshold selection, so slightly optimistic.

| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss |
|---|---|---|---|---|---|
| Prior-rate baseline | 0.5000 | 0.2210 | 0.0000 | 0.1722 | 0.5282 |
| Logistic regression | 0.7374 | 0.5305 | 0.3638 | 0.1412 | 0.4527 |
| **XGBoost** | **0.7532** | **0.5422** | **0.3809** | **0.1404** | **0.4463** |

XGBoost at the selected threshold (0.221): precision 0.433, recall 0.602, F1 0.504, 30.7% flagged.
Calibration: expected calibration error (ECE) 0.0298, with 9 of 10 bins inside their 95% interval.

### Final holdout test results (Step 6, 6,000 rows, 1,327 defaults, used once)

| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss |
|---|---|---|---|---|---|
| **XGBoost** | **0.7732** [0.7586, 0.7877] | **0.5387** [0.5094, 0.5678] | **0.4201** [0.3950, 0.4493] | **0.1376** [0.1321, 0.1435] | **0.4365** [0.4222, 0.4514] |
| Logistic regression | 0.7603 [0.7450, 0.7757] | 0.5186 [0.4890, 0.5496] | 0.3944 [0.3692, 0.4247] | 0.1406 [0.1347, 0.1466] | 0.4470 [0.4314, 0.4639] |
| Prior-rate baseline | 0.5000 | 0.2212 | 0.0000 | 0.1723 | 0.5284 |

Brackets are 95% bootstrap intervals. Higher is better for ROC-AUC, PR-AUC and KS; lower is better
for Brier score and log loss. XGBoost's ROC-AUC is higher than logistic regression's by +0.0129
(95% CI [0.0040, 0.0216]): a statistically supported but small advantage.

**XGBoost decisions on the test set**

| Threshold | Precision | Recall | F1 | Flagged | TN / FP / FN / TP |
|---|---|---|---|---|---|
| **0.22131194174289703** (frozen) | 0.4514 | 0.6292 | 0.5257 | 30.8% | 3,658 / 1,015 / 492 / 835 |
| 0.5 (comparison only) | 0.6382 | 0.3602 | 0.4605 | 12.5% | 4,402 / 271 / 849 / 478 |

At the frozen threshold, about 55% of flagged customers did not default, and 492 of the 1,327
defaulters were missed.

**Calibration (descriptive)**: ECE 0.0120, 10 of 10 bins inside their 95% interval, slope 0.944,
intercept -0.086. This is evidence about calibration on this dataset only, not a guarantee.

**Summary.** Ranking ability is clearly better than random but moderate: many defaulters and
non-defaulters receive similar scores. Every XGBoost test metric falls inside its validation 95%
interval or is better than the validation value.

**Known blind spot.** The model relies heavily on the most recent repayment status (`PAY_0`).
Among test customers whose September status was -2, only 15.5% of those who defaulted were flagged
(71 of 84 missed). Most missed defaulters had not been recently late.

Full details: [`reports/step4_validation_report.md`](reports/step4_validation_report.md),
[`reports/step6_test_report.md`](reports/step6_test_report.md) and
[`reports/step6_test_metrics.json`](reports/step6_test_metrics.json).

## SHAP explainability

SHAP (TreeSHAP) splits each prediction into contributions from the 22 inputs:

- every customer starts from the model's average output (base value 0.220 probability);
- a **positive** contribution means the input **raised** this customer's estimated risk; a
  **negative** one means it **lowered** it;
- contributions are in log-odds and add up exactly to the model's output, which is then converted
  to a probability. Engineered columns are summed back into the 22 original inputs.

**SHAP contributions are explanatory, not causal.** They show how this model uses its inputs. They
do not show that an input causes default, and they are not reasons a lender could rely on.

Explanations are computed on an in-memory copy of the model with exactly the 95 trees it predicts
with; the saved model file is never modified. Every explanation, in the reports and in the API, is
checked for additivity (tolerance 1e-4 log-odds), probability reconstruction (1e-5) and agreement
with XGBoost's native TreeSHAP.

**Global importance (validation set, mean |SHAP|, share of total)**

| Rank | Input | Share |
|---|---|---|
| 1 | `PAY_0` (repayment status, September 2005) | 32.9% |
| 2 | `LIMIT_BAL` (credit limit) | 8.7% |
| 3 | `PAY_AMT3` (amount paid, July 2005) | 7.5% |
| 4 | `PAY_AMT2` (amount paid, August 2005) | 7.0% |
| 5 | `BILL_AMT2` (bill amount, August 2005) | 3.9% |
| 7 | `AGE` | 3.8% |
| 19 | `MARRIAGE` | 1.5% |

SEX is not a model input, so it has no SHAP value. That does not establish fairness. Full table,
beeswarm plots and five worked examples: [`reports/step5_shap_report.md`](reports/step5_shap_report.md).

## Fairness audit

The Step 7 audit compares the frozen model's decisions across SEX, AGE (21-29, 30-39, 40-49, 50+),
MARRIAGE and EDUCATION groups, using only the 6,000 saved test predictions.

**SEX is excluded from model training, but fairness is audited separately.** Excluding SEX does
not guarantee equal outcomes across SEX groups, because other input features may be statistically
associated with SEX.

**Method.** Groups were fixed in advance. A group counts as reliable only with at least
100 customers, 30 defaulters and 30 non-defaulters; smaller groups are reported but excluded from
summaries. Rates have 95% Wilson intervals; differences have 95% bootstrap intervals (2,000
resamples). Intervals are not adjusted for multiple comparisons.

**Findings at the frozen threshold (differences in flag rate, with unadjusted 95% intervals that
exclude 0):**

| Comparison (vs largest group) | Flag-rate difference | Observed default rates |
|---|---|---|
| male vs female | +0.029 [0.005, 0.054] | 22.7% vs 21.8% |
| AGE 50+ vs 30-39 | +0.161 [0.116, 0.207] | 27.2% vs 19.8% |
| AGE 21-29 vs 30-39 | +0.040 [0.011, 0.067] | 23.7% vs 19.8% |
| AGE 40-49 vs 30-39 | +0.039 [0.008, 0.069] | 21.9% vs 19.8% |
| married vs single | +0.052 [0.027, 0.075] | 23.9% vs 20.5% |
| high school vs university | +0.073 [0.039, 0.109] | 25.2% vs 24.1% |
| graduate school vs university | -0.055 [-0.079, -0.028] | 18.5% vs 24.1% |

The report also gives true- and false-positive-rate differences, predictive values, calibration
by group, a logistic-regression comparison and a descriptive SEX x AGE breakdown.

**How to read these results.**

- A statistical disparity is **not proof of discrimination**: it can come from different base
  rates, historical patterns, unrecorded factors or chance.
- Similar metrics are **not proof of fairness**. This audit draws no overall fairness conclusion,
  and the model is not claimed to be fair or unbiased.
- Fairness definitions conflict: when default rates differ between groups, flag rates, error
  rates and calibration generally cannot all be equalised at once.
- AGE and MARRIAGE are model inputs, so part of those differences reflects the model design.
- Many comparisons are made, so some intervals can exclude 0 by chance.
- Small groups (MARRIAGE "others" and "undocumented", EDUCATION "others" and "undocumented")
  give unstable estimates.
- This is not a legal compliance certification.

Full audit: [`reports/step7_fairness_report.md`](reports/step7_fairness_report.md). Provenance
notes: [`reports/step7_provenance.md`](reports/step7_provenance.md) and
[`reports/step8_figure_provenance.md`](reports/step8_figure_provenance.md).

## Project structure

```
CreditScope/
├── src/creditscope/
│   ├── split.py               Step 3: group-aware train/test split and 5,000-row sample
│   ├── features.py            the 22 inputs -> 53 engineered features; code validation
│   ├── train.py               Step 4: baselines, XGBoost, validation metrics, threshold
│   ├── explain.py             Step 5: verified SHAP explanations
│   ├── evaluate.py            Step 6: one-time final test evaluation
│   ├── fairness.py            Step 7: fairness audit of the saved test predictions
│   ├── build_app_assets.py    Step 8: read-only data files for the app
│   └── api/                   FastAPI app: config, constants, schemas, model service, reports
├── tests/                     pytest suite (API, features, evaluation, SHAP, fairness)
├── models/                    frozen XGBoost pipeline (.joblib) and its metadata (.json)
├── reports/                   Step 4-8 reports, metrics JSON, preregistration, lock, figures/
├── app_assets/                input ranges, example customers, aggregated test summary, manifest
├── frontend/                  React + TypeScript dashboard (Vite)
│   └── src/                   app shell, API client, pages, charts, tests and recorded fixtures
├── docs/DATASET.md            dataset source, checks, code meanings, protected attributes
├── data/raw/, data/processed/ local data only; not committed (empty placeholders)
├── notebooks/                 empty placeholder
├── .env.example               backend settings template (no secrets required)
├── pyproject.toml             package definition (Python 3.12)
└── requirements.txt           Python dependencies
```

## Setup on Windows (PowerShell)

### Prerequisites

- **Python 3.12** (the project requires `>=3.12,<3.13`). Check with `py -3.12 --version`.
- **Node.js 22.12 or newer** with npm. Check with `node --version`.
- **Git**.

The dataset is **not** needed to run the app or the API tests. The saved model, reports and app
data files are included in the repository.

### 1. Get the code

```powershell
git clone <repository-url> CreditScope
cd CreditScope
```

### 2. Backend

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

The last command installs the `creditscope` package from `src/` in editable mode, so that
`python -m creditscope.api` can find it.

Optional: copy `.env.example` to `.env` to change settings. The defaults (host `127.0.0.1`, port
`8000`) work without a `.env` file, and no secret keys are needed.

```powershell
Copy-Item .env.example .env
```

### 3. Frontend

```powershell
cd frontend
npm ci
cd ..
```

Optional: copy `frontend/.env.example` to `frontend/.env.local` only if the backend runs at a
different address.

## Running the app locally

Use two PowerShell windows, both opened in the project folder.

**Window 1 - backend (FastAPI on http://127.0.0.1:8000):**

```powershell
.\.venv\Scripts\python.exe -m creditscope.api
```

At startup the backend checks the model and results files against their recorded SHA-256
fingerprints and stops with an error if any file differs.

**Window 2 - frontend (Vite on http://127.0.0.1:5173):**

```powershell
cd frontend
npm run dev
```

Open **http://127.0.0.1:5173**. The Vite dev server forwards `/api` requests to the backend, so no
CORS configuration is needed locally. If the backend is not running, the pages say that the API cannot
be reached and show the command that starts it.

Interactive API documentation (Swagger UI): **http://127.0.0.1:8000/api/docs**.

To stop either server, press `Ctrl+C` in its window.

**Production build of the frontend (optional):**

```powershell
cd frontend
npm run build      # type-checks, then builds into frontend/dist
npm run preview    # serves the build on http://127.0.0.1:4173
```

## API reference

Base URL: `http://127.0.0.1:8000`. All endpoints are read-only except `POST /api/predict`, which
computes a prediction without storing it.

| Method | Path | Returns |
|---|---|---|
| GET | `/api/health` | status, model fingerprint, trees used/stored, threshold, startup checks |
| GET | `/api/model-info` | model details, inputs, training summary, validation and test metrics, dataset attribution, limitations, disclaimer |
| GET | `/api/input-schema` | the 22 input fields with sections, allowed codes (documented vs undocumented) and training ranges |
| GET | `/api/examples` | the 5 Step 5 example customers (22 inputs only, from the validation set) |
| POST | `/api/predict` | probability, flag decision, SHAP contributions, top factors, warnings, verification results |
| GET | `/api/metrics/performance` | the saved Step 6 metrics file (`reports/step6_test_metrics.json`), byte-for-byte |
| GET | `/api/metrics/fairness` | the saved Step 7 metrics file (`reports/step7_fairness_metrics.json`), byte-for-byte |
| GET | `/api/visualization/test-predictions` | aggregated chart data (histogram, ROC and PR curve points); no individual rows |
| GET | `/api/reports` | list of the 6 available reports |
| GET | `/api/reports/{report_id}` | one report as Markdown |
| GET | `/api/figures` | list of the 16 figures |
| GET | `/api/figures/{name}` | one figure as PNG |
| GET | `/api/docs`, `/api/openapi.json` | Swagger UI and OpenAPI schema |

**Prediction input.** A JSON object with exactly these 22 fields: `LIMIT_BAL`, `EDUCATION`,
`MARRIAGE`, `AGE`, `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`, `BILL_AMT1`-`BILL_AMT6`,
`PAY_AMT1`-`PAY_AMT6`.

- Missing fields, extra fields (including `SEX` and `ID`), wrong types and codes outside the
  allowed lists are rejected with HTTP 422.
- Error responses name the field and the problem but never echo the submitted values.
- Values that are valid but outside the range seen in the 4,000 training rows are accepted with a
  warning.

**Prediction output.**

- `probability`; `threshold`; `flagged` / `decision` (`flagged` when probability >= threshold).
- `base_value_probability` and `logodds`.
- `contributions`: one per input, with a plain-language description.
- `raised` / `lowered`: the strongest factors in each direction.
- `warnings`, `verification` (additivity and TreeSHAP checks, `passed: true`) and `disclaimer`.

Reports available through `/api/reports/{report_id}`: `step4-validation`, `step5-shap`, `step6-test`,
`step7-fairness`, `step7-provenance`, `step8-figure-provenance`.

## Example prediction workflow

**In the dashboard:** open **Risk Prediction**, load one of the five example customers or enter
your own values, and submit. The page shows the probability, the flag decision at the frozen
threshold, the SHAP contribution chart, the strongest factors in each direction and any
training-range warnings.

**From PowerShell** (with the backend running), using the first example customer:

```powershell
$examples = Invoke-RestMethod http://127.0.0.1:8000/api/examples
$body = $examples.customers[0].inputs | ConvertTo-Json
$result = Invoke-RestMethod http://127.0.0.1:8000/api/predict -Method Post -ContentType "application/json" -Body $body

$result.probability          # estimated default probability
$result.decision             # "flagged" or "not_flagged" at threshold 0.22131194174289703
$result.raised  | Select-Object feature, shap, description
$result.lowered | Select-Object feature, shap, description
$result.verification.passed  # True: the explanation passed its checks
```

Windows PowerShell 5.1 may display the dash (—) in `description` as `â`. The API sends correct
UTF-8; PowerShell 5.1 decodes JSON responses that do not declare a character set differently.

The example customers are records from the public UCI dataset (validation set) that are also
explained in the Step 5 report. The API returns only their 22 model inputs (no SEX, no outcome).

## Tests

**Backend** (from the project folder):

```powershell
.\.venv\Scripts\python.exe -m pytest
```

On a fresh clone without `data/`, the tests that need the local dataset files are **skipped**
(they need the Step 3-6 data outputs), and the API, feature and integrity tests run. When the
data files are present, the full suite runs.

**Frontend** (from `frontend/`):

```powershell
npm test            # Vitest unit and page tests (uses recorded real API responses)
npm run typecheck
npm run lint
npm run build
```

## Dataset and attribution

| | |
|---|---|
| Dataset | Default of Credit Card Clients |
| Source | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| DOI | https://doi.org/10.24432/C55S3H |
| Creator | I-Cheng Yeh |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Content | 30,000 credit-card customers in Taiwan, April-September 2005; amounts in New Taiwan dollars |

**Citation:** Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C55S3H

**Introductory paper:** Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining
techniques for the predictive accuracy of probability of default of credit card clients.
*Expert Systems with Applications*.

The dataset files are **not** included in this repository. To re-run the pipeline, download the
archive from the UCI page, place the extracted file at `data/raw/default_of_credit_card_clients.xls`
and compare its SHA-256 with the value in [`docs/DATASET.md`](docs/DATASET.md). The app itself does
not need the dataset.

The CreditScope reports, figures, example customers and model are derived from this dataset.
CreditScope does not own the dataset, and the code license does not apply to it.

## Privacy, security and data handling

- **No dataset files in the repository.** `data/` is excluded by `.gitignore`, including the raw
  file, the train and test partitions, and the per-customer test predictions.
- **Only aggregated test results are served.** The API returns summary metrics, curves and
  histograms, never individual test-set predictions. The example customers come from the
  validation set and carry only their 22 model inputs.
- **Nothing is stored.** Prediction inputs are not logged, saved or echoed back in error messages.
  Server logs record only the method, path, status code and duration.
- **Local by default.** The backend listens on `127.0.0.1` only and sends no CORS headers unless
  `CORS_ORIGINS` is set. Responses include `X-Content-Type-Options: nosniff` and
  `Referrer-Policy: no-referrer`; predictions are sent with `Cache-Control: no-store`.
- **Allowlisted files only.** Reports and figures are served by name from a fixed list; request
  paths are never joined onto file paths.
- **Model file safety.** The model is a joblib (pickle) file. Loading a pickle can execute code,
  so only load model files from a source you trust. CreditScope checks the file's full SHA-256
  against the value in its source code before loading it.
- **No secrets.** The project needs no API keys or passwords. Real `.env` files are excluded from
  Git; only `.env.example` templates are committed.
- **Byte-exact artifacts.** `.gitattributes` stores the fingerprinted files byte-for-byte, so
  line-ending conversion cannot change them.

## Limitations and responsible use

- **Educational prototype only.** Not a credit score, not a lending decision and not validated
  for real-world use. Do not use it to make or support decisions about real people.
- **Old, single-source data.** One dataset from one country and period (Taiwan, 2005). Results
  may not transfer to other populations, products or times.
- **Small training set.** The model was trained on 4,000 rows, without hyperparameter search.
- **Educational threshold.** The threshold maximises F1 on validation data. A real policy would
  weigh the cost of each error type, regulation and a fairness review.
- **Moderate performance.** Test ROC-AUC 0.773. At the frozen threshold, about 55% of flagged
  customers did not default and 37% of defaulters were missed.
- **Blind spot.** Defaulters without a recent late payment are often missed.
- **Explanations are not causes.** SHAP shows how the model uses its inputs, not why a customer
  defaulted. The explanations are not legally compliant adverse-action notices.
- **No fairness guarantee.** The audit reports observed disparities with unadjusted intervals; it
  does not show that the model is fair or unbiased. AGE and MARRIAGE are model inputs, and other
  inputs may be associated with SEX.
- **Undocumented codes.** Several category codes have no documented meaning; the model treats them
  as separate categories without interpreting them.
- **Historical reports are unchanged.** The reports in `reports/` are kept exactly as generated.
  Some statements reflect the state at the time of writing: for example, the Step 4 report says
  the model files are not committed to Git, but the two required model files are now included so
  the app can run.
- **Do not re-run training to "refresh" the model.** `python -m creditscope.train` overwrites the
  model files and the Step 4 report. The API then refuses to start, because the model no longer
  matches its recorded fingerprint. The final evaluation (`python -m creditscope.evaluate`) is
  locked against a second run.

## License

The original CreditScope source code is licensed under the terms in [`LICENSE`](LICENSE).

The UCI "Default of Credit Card Clients" dataset is **not** covered by that license. It is
published by its creator under **CC BY 4.0** (see [Dataset and attribution](#dataset-and-attribution)).
Files derived from it (model, reports, figures and example customers) must keep that attribution.
