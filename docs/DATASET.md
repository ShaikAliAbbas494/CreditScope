# Dataset: Default of Credit Card Clients (UCI)

## Source and attribution

| Item | Value |
|---|---|
| Dataset page | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| Download URL used | https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip |
| DOI | https://doi.org/10.24432/C55S3H |
| Creator | I-Cheng Yeh (donated to UCI on 2016-01-25) |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Downloaded | 2026-12-05 |

**Dataset citation (as given by UCI):**
Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

**Introductory paper:**
Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive
accuracy of probability of default of credit card clients. *Expert Systems with Applications*.

CC BY 4.0 permits sharing and adaptation for any purpose, provided appropriate credit is given.

## Local files (not committed to Git)

| File | SHA-256 |
|---|---|
| `data/raw/default_of_credit_card_clients_uci.zip` (original archive, 5,539,494 bytes) | `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` |
| `data/raw/default_of_credit_card_clients.xls` (extracted from `default of credit card clients.xls`, renamed only, contents unchanged, 5,539,328 bytes) | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |

Anyone can re-download the archive from the URL above and compare hashes to confirm they have the identical file.

## File layout (important for loading)

- One sheet, named `Data`.
- **Two header rows:** row 1 holds generic codes (`X1` ... `X23`, `Y`); row 2 holds the real column names.
  Load with `pd.read_excel(path, engine="xlrd", header=1)`.
- The target column in this official file is named **`default payment next month`** (with spaces).
  The dotted form `default.payment.next.month` appears in some third-party CSV copies, not in this file.

## Verification results (raw data, nothing cleaned or changed)

| Check | Result |
|---|---|
| Rows | 30,000 |
| Columns | 25 (`ID`, 23 features, target) |
| Repayment columns | `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6` (original names; there is no `PAY_1`) |
| Data types | All 25 columns are integers |
| Missing values | 0 |
| Exact duplicate rows (incl. ID) | 0; `ID` is unique, 1-30000 |
| Rows identical when `ID` is ignored | 70 rows (35 extra copies). All 30,000 rows were retained, including these; none were removed |
| Target `0` (no default) | 23,364 (77.88%) |
| Target `1` (default) | 6,636 (22.12%) |

## Documented codes vs. what the data actually contains

The UCI page documents the repayment-status scale (X6-X11) as:
`-1` = pay duly; `1`-`8` = payment delay of that many months; `9` = delay of nine months and above.

| Column | Codes observed in the file | Undocumented codes |
|---|---|---|
| `PAY_0`, `PAY_2`...`PAY_6` | -2, -1, 0, 1-8 | **-2** and **0** (not on the UCI page). Code 9 never appears |
| `EDUCATION` | 0-6 | **0, 5, 6** (documented: 1 graduate school, 2 university, 3 high school, 4 others) |
| `MARRIAGE` | 0-3 | **0** (documented: 1 married, 2 single, 3 others) |
| `SEX` | 1, 2 | none (1 male, 2 female) |

### Assumptions (cautious, to be confirmed or revised)

- **PAY = -2 and PAY = 0:** a commonly repeated interpretation is "-2 = no consumption / no balance"
  and "0 = revolving credit (minimum paid)". This is **community interpretation, not official
  documentation**. CreditScope keeps -2, -1 and 0 as three **distinct categories** and does not
  rely on that interpretation being correct.
- **PAY = 1 is rare** in `PAY_2`...`PAY_6` (4-28 rows each; zero in `PAY_5`/`PAY_6`) but common in
  `PAY_0` (3,688 rows). The cause is unknown; recorded as an observation only.
- **EDUCATION 0/5/6 and MARRIAGE 0** have no documented meaning; see "How CreditScope handles
  undocumented codes" below.
- **Negative `BILL_AMT` values** exist (minimum -165,580). Plausibly an over-payment / credit balance;
  not documented.
- Amounts are in New Taiwan dollars; the data covers April-September 2005 in Taiwan.

## How CreditScope handles undocumented codes

"Documented" means the meaning is defined on the UCI dataset page. "Undocumented" means the code
occurs in the data but the UCI page gives it no meaning. CreditScope never assigns a meaning to an
undocumented code.

| Column | Documented codes (UCI) | Undocumented codes | How CreditScope encodes them |
|---|---|---|---|
| `PAY_0`, `PAY_2`...`PAY_6` | -1 = paid duly; 1-8 = payment delay of that many months; 9 = delay of nine months or more | -2, 0 | -2, -1 and 0 are three separate categories; 1-9 are treated as months of delay |
| `EDUCATION` | 1 = graduate school, 2 = university, 3 = high school, 4 = others | 0, 5, 6 | 0, 5 and 6 are combined into one category, `undocumented`, kept separate from 4 ("others") |
| `MARRIAGE` | 1 = married, 2 = single, 3 = others | 0 | 0 is its own category, `undocumented`, kept separate from 3 ("others") |

- Combining EDUCATION 0, 5 and 6 is a modelling choice to avoid very small categories. It is
  **not** a claim that the three codes mean the same thing.
- Code 9 is documented but never occurs in this data. The app accepts it as valid input and warns
  that it lies outside the training data.
- Community interpretations of -2 ("no consumption") and 0 ("revolving credit") are not official
  documentation. They are not used by the model and are not shown as meanings in the app.
- Any code outside the lists above is rejected: feature building raises an error and the API
  returns a validation error (HTTP 422).

## Protected attributes (per approved plan)

- `SEX` is excluded from model training but kept for separate fairness evaluation.
- `AGE` and `MARRIAGE` are kept as model features for now.
- The model does not use `SEX` directly, but excluding `SEX` does **not** guarantee equal outcomes
  across SEX groups, because other input features may be statistically associated with `SEX`.
