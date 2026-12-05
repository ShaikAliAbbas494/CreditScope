"""Step 4: feature engineering for CreditScope.

Turns the 22 raw model-input columns into model-ready features using FIXED rules taken from the
dataset documentation (docs/DATASET.md). Nothing is learned from data, so this transformer cannot
leak information between training, validation and test rows.

Rules (approved plan):
- PAY_0, PAY_2..PAY_6: -2, -1 and 0 stay three SEPARATE status categories (yes/no columns).
  Codes 1..9 are "months late": a yes/no `delayed` column plus `delay_months` (= the code).
  `delay_months` is left MISSING (NaN), not 0, when the customer was not delayed.
  Original column names are kept as prefixes; there is never a PAY_1.
- EDUCATION codes 0/5/6 and MARRIAGE code 0 are undocumented: each column gets a separate
  "undocumented" category, not merged into "others".
- Numeric columns pass through unchanged (no scaling; negative bill amounts kept).
- ID and SEX are never features. Any unknown code or missing value raises an error.

The input DataFrame is never modified; a new DataFrame is returned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

TARGET = "default payment next month"
ID_COL = "ID"
PROTECTED_NOT_A_FEATURE = "SEX"

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
# Documented: -1 pay duly, 1..8 months late, 9 = nine months and above.
# Undocumented but present in the data: -2 and 0 (kept as distinct categories).
PAY_STATUS_CODES = [-2, -1, 0]
PAY_DELAY_CODES = list(range(1, 10))
PAY_VALID_CODES = set(PAY_STATUS_CODES + PAY_DELAY_CODES)

EDUCATION_MAP = {1: "graduate_school", 2: "university", 3: "high_school", 4: "others",
                 0: "undocumented", 5: "undocumented", 6: "undocumented"}
EDUCATION_CATEGORIES = ["graduate_school", "university", "high_school", "others", "undocumented"]

MARRIAGE_MAP = {1: "married", 2: "single", 3: "others", 0: "undocumented"}
MARRIAGE_CATEGORIES = ["married", "single", "others", "undocumented"]

NUMERIC_COLS = (["LIMIT_BAL", "AGE"]
                + [f"BILL_AMT{i}" for i in range(1, 7)]
                + [f"PAY_AMT{i}" for i in range(1, 7)])

# The 22 raw columns a model is allowed to see (ID, SEX and target excluded).
RAW_INPUT_COLS = (["LIMIT_BAL", "EDUCATION", "MARRIAGE", "AGE"] + PAY_COLS
                  + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)])


def _pay_feature_names(col: str) -> list[str]:
    return [f"{col}_code_{c}" for c in PAY_STATUS_CODES] + [f"{col}_delayed", f"{col}_delay_months"]


FEATURE_NAMES: list[str] = (
    NUMERIC_COLS
    + [f"EDUCATION_{c}" for c in EDUCATION_CATEGORIES]
    + [f"MARRIAGE_{c}" for c in MARRIAGE_CATEGORIES]
    + [name for col in PAY_COLS for name in _pay_feature_names(col)]
)


def _validate(df: pd.DataFrame) -> None:
    missing_cols = [c for c in RAW_INPUT_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required input columns: {missing_cols}")
    n_missing = df[RAW_INPUT_COLS].isna().sum()
    if n_missing.any():
        raise ValueError(f"Missing values are not allowed: {n_missing[n_missing > 0].to_dict()}")

    allowed = {**{c: PAY_VALID_CODES for c in PAY_COLS},
               "EDUCATION": set(EDUCATION_MAP), "MARRIAGE": set(MARRIAGE_MAP)}
    for col, valid in allowed.items():
        bad = sorted(set(df[col].unique()) - valid)
        if bad:
            raise ValueError(f"Unknown code(s) in {col}: {bad}. Allowed: {sorted(valid)}")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the engineered feature table (columns in FEATURE_NAMES order)."""
    _validate(df)
    out: dict[str, pd.Series] = {}

    for col in NUMERIC_COLS:
        out[col] = df[col].astype("float64")

    edu = df["EDUCATION"].map(EDUCATION_MAP)
    for cat in EDUCATION_CATEGORIES:
        out[f"EDUCATION_{cat}"] = (edu == cat).astype("int8")

    mar = df["MARRIAGE"].map(MARRIAGE_MAP)
    for cat in MARRIAGE_CATEGORIES:
        out[f"MARRIAGE_{cat}"] = (mar == cat).astype("int8")

    for col in PAY_COLS:
        code = df[col]
        for c in PAY_STATUS_CODES:
            out[f"{col}_code_{c}"] = (code == c).astype("int8")
        delayed = code >= 1
        out[f"{col}_delayed"] = delayed.astype("int8")
        out[f"{col}_delay_months"] = code.where(delayed, np.nan).astype("float64")

    return pd.DataFrame(out, index=df.index)[FEATURE_NAMES]


def _feature_names_out(_transformer, _input_features=None):
    return np.asarray(FEATURE_NAMES, dtype=object)


def make_feature_transformer() -> FunctionTransformer:
    """Stateless sklearn step: fitting learns nothing, so it is leakage-safe by construction."""
    return FunctionTransformer(engineer_features, validate=False,
                               feature_names_out=_feature_names_out)
