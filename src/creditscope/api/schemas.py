"""Request/response schemas. Input fields use the ORIGINAL dataset names (PAY_0, PAY_2...PAY_6).

Validation is strict:
- all 22 model inputs are required; any other field (including SEX, ID or the target) is rejected;
- codes must be integers in their allowed sets (PAY -2..9, EDUCATION 0..6, MARRIAGE 0..3);
- no booleans, strings, NaN or infinity;
- LIMIT_BAL > 0, AGE 21..100, PAY_AMT >= 0; BILL_AMT may be negative (credit balance).
The amount caps (|value| <= 100,000,000 NT$) only reject absurd input; values outside the
TRAINING range are accepted with a warning (see ModelService.range_warnings).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from creditscope.features import EDUCATION_MAP, MARRIAGE_MAP, PAY_COLS, RAW_INPUT_COLS

MAX_AMOUNT = 100_000_000
_MONTHS = ["September", "August", "July", "June", "May", "April"]

PayCode = Annotated[int, Field(ge=-2, le=9)]
Amount = Annotated[float, Field(ge=-MAX_AMOUNT, le=MAX_AMOUNT)]
Payment = Annotated[float, Field(ge=0, le=MAX_AMOUNT)]


class CustomerInput(BaseModel):
    """The 22 approved model inputs. SEX is not a model input and is rejected."""
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    LIMIT_BAL: Annotated[float, Field(gt=0, le=MAX_AMOUNT)]
    EDUCATION: Annotated[int, Field(ge=0, le=6)]
    MARRIAGE: Annotated[int, Field(ge=0, le=3)]
    AGE: Annotated[int, Field(ge=21, le=100)]
    PAY_0: PayCode
    PAY_2: PayCode
    PAY_3: PayCode
    PAY_4: PayCode
    PAY_5: PayCode
    PAY_6: PayCode
    BILL_AMT1: Amount
    BILL_AMT2: Amount
    BILL_AMT3: Amount
    BILL_AMT4: Amount
    BILL_AMT5: Amount
    BILL_AMT6: Amount
    PAY_AMT1: Payment
    PAY_AMT2: Payment
    PAY_AMT3: Payment
    PAY_AMT4: Payment
    PAY_AMT5: Payment
    PAY_AMT6: Payment


assert list(CustomerInput.model_fields) == RAW_INPUT_COLS


# --------------------------------------------------------------------------- form metadata
def _options(field: str) -> list[dict]:
    from creditscope.api.service import code_label
    if field in PAY_COLS:
        codes = range(-2, 10)
    elif field == "EDUCATION":
        codes = sorted(EDUCATION_MAP)
    else:
        codes = sorted(MARRIAGE_MAP)
    out = []
    for c in codes:
        label = code_label(field, c)
        out.append({"value": c, "label": label, "documented": "undocumented" not in label})
    return out


def _build_specs() -> dict[str, dict]:
    specs: dict[str, dict] = {
        "LIMIT_BAL": {"label": "Credit limit", "section": "profile", "kind": "amount", "unit": "NT$",
                      "min": 1, "max": MAX_AMOUNT,
                      "help": "Amount of given credit (individual and family/supplementary credit)."},
        "AGE": {"label": "Age", "section": "profile", "kind": "integer", "unit": "years",
                "min": 21, "max": 100, "help": "Age in years. AGE is a model input."},
        "EDUCATION": {"label": "Education", "section": "profile", "kind": "code",
                      "help": "Codes 0, 5 and 6 have no documented meaning in the UCI dataset."},
        "MARRIAGE": {"label": "Marital status", "section": "profile", "kind": "code",
                     "help": "Code 0 has no documented meaning in the UCI dataset."},
    }
    for col, month in zip(PAY_COLS, _MONTHS):
        specs[col] = {"label": f"Repayment status, {month} 2005", "section": "repayment",
                      "kind": "code",
                      "help": ("-1 = paid duly; 1-8 = months late; 9 = nine or more months late. "
                               "-2 and 0 are undocumented codes kept as separate categories.")}
    for i, month in enumerate(_MONTHS, start=1):
        specs[f"BILL_AMT{i}"] = {"label": f"Bill statement, {month} 2005", "section": "bill",
                                 "kind": "amount", "unit": "NT$", "min": -MAX_AMOUNT, "max": MAX_AMOUNT,
                                 "help": "Bill statement amount. Negative values mean a credit balance."}
        specs[f"PAY_AMT{i}"] = {"label": f"Amount paid, {month} 2005", "section": "payment",
                                "kind": "amount", "unit": "NT$", "min": 0, "max": MAX_AMOUNT,
                                "help": "Amount of previous payment."}
    for name, spec in specs.items():
        if spec["kind"] == "code":
            spec["options"] = _options(name)
            spec["min"] = min(o["value"] for o in spec["options"])
            spec["max"] = max(o["value"] for o in spec["options"])
    return {name: specs[name] for name in RAW_INPUT_COLS}


FIELD_SPECS = _build_specs()
SECTIONS = [
    {"id": "profile", "title": "Customer profile"},
    {"id": "repayment", "title": "Repayment history (April-September 2005)"},
    {"id": "bill", "title": "Bill amounts"},
    {"id": "payment", "title": "Payment amounts"},
]


# --------------------------------------------------------------------------- responses
class Contribution(BaseModel):
    feature: str
    value: int | float
    shap: float = Field(description="SHAP contribution in log-odds (positive raises the estimate)")
    description: str


class RangeWarning(BaseModel):
    field: str
    value: int | float
    message: str


class Verification(BaseModel):
    additivity_error_logodds: float
    probability_error: float
    native_shap_max_diff: float
    tolerance_logodds: float
    tolerance_probability: float
    passed: bool


class PredictionResponse(BaseModel):
    probability: float = Field(description="Predicted default probability from the XGBoost pipeline")
    threshold: float
    flagged: bool = Field(description="probability >= frozen educational threshold")
    decision: Literal["flagged", "not_flagged"]
    base_value_logodds: float
    base_value_probability: float
    logodds: float
    contributions: list[Contribution]
    raised: list[Contribution]
    lowered: list[Contribution]
    warnings: list[RangeWarning]
    verification: Verification
    model_sha256: str
    disclaimer: str
