"""Tests for Step 4 feature engineering and test-set isolation."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from creditscope import features as F
from creditscope import train

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "train_sample_5000.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
TEST_SHA256 = "c5bb6405e93c775f7e4d3e5f8055872b0f59613c5b582bd239b8e67d73c9856a"  # from split_report.md


def make_rows(n: int = 1, **overrides) -> pd.DataFrame:
    """Valid raw rows (all 22 inputs + ID + SEX); override any column with a list or scalar."""
    base = {c: [1000.0] * n for c in F.NUMERIC_COLS}
    base.update({"AGE": [30] * n, "EDUCATION": [2] * n, "MARRIAGE": [1] * n,
                 "ID": list(range(1, n + 1)), "SEX": [1] * n})
    base.update({c: [0] * n for c in F.PAY_COLS})
    for k, v in overrides.items():
        base[k] = v if isinstance(v, list) else [v] * n
    return pd.DataFrame(base)


# ---------------------------------------------------------------- PAY mapping
@pytest.mark.parametrize("col", F.PAY_COLS)
@pytest.mark.parametrize("code", sorted(F.PAY_VALID_CODES))
def test_every_pay_code_maps_correctly(col, code):
    out = F.engineer_features(make_rows(**{col: code})).iloc[0]
    assert out[f"{col}_code_-2"] == (code == -2)
    assert out[f"{col}_code_-1"] == (code == -1)
    assert out[f"{col}_code_0"] == (code == 0)
    assert out[f"{col}_delayed"] == (code >= 1)
    if code >= 1:
        assert out[f"{col}_delay_months"] == code
    else:
        assert np.isnan(out[f"{col}_delay_months"]), "non-delayed must be missing, not 0"


def test_minus2_minus1_zero_are_distinct():
    out = F.engineer_features(make_rows(3, PAY_0=[-2, -1, 0]))
    cols = [c for c in F.FEATURE_NAMES if c.startswith("PAY_0_")]
    rows = [tuple(np.nan_to_num(r, nan=-999)) for r in out[cols].to_numpy()]
    assert len(set(rows)) == 3


def test_each_pay_column_has_exactly_one_status():
    codes = sorted(F.PAY_VALID_CODES)
    out = F.engineer_features(make_rows(len(codes), PAY_3=codes))
    status = out[["PAY_3_code_-2", "PAY_3_code_-1", "PAY_3_code_0", "PAY_3_delayed"]]
    assert (status.sum(axis=1) == 1).all()


@pytest.mark.parametrize("bad", [-3, 10, 99])
@pytest.mark.parametrize("col", F.PAY_COLS)
def test_unknown_pay_code_raises(col, bad):
    with pytest.raises(ValueError, match=f"Unknown code.*{col}"):
        F.engineer_features(make_rows(**{col: bad}))


def test_fractional_pay_code_raises():
    with pytest.raises(ValueError, match="Unknown code"):
        F.engineer_features(make_rows(PAY_0=1.5))


# ---------------------------------------------------------------- EDUCATION / MARRIAGE
@pytest.mark.parametrize("code,cat", [(1, "graduate_school"), (2, "university"), (3, "high_school"),
                                      (4, "others"), (0, "undocumented"), (5, "undocumented"),
                                      (6, "undocumented")])
def test_education_mapping(code, cat):
    out = F.engineer_features(make_rows(EDUCATION=code)).iloc[0]
    edu = out[[f"EDUCATION_{c}" for c in F.EDUCATION_CATEGORIES]]
    assert edu[f"EDUCATION_{cat}"] == 1 and edu.sum() == 1


@pytest.mark.parametrize("code,cat", [(1, "married"), (2, "single"), (3, "others"), (0, "undocumented")])
def test_marriage_mapping(code, cat):
    out = F.engineer_features(make_rows(MARRIAGE=code)).iloc[0]
    mar = out[[f"MARRIAGE_{c}" for c in F.MARRIAGE_CATEGORIES]]
    assert mar[f"MARRIAGE_{cat}"] == 1 and mar.sum() == 1


def test_undocumented_not_merged_into_others():
    out = F.engineer_features(make_rows(2, EDUCATION=[4, 5], MARRIAGE=[3, 0]))
    assert out["EDUCATION_others"].tolist() == [1, 0]
    assert out["MARRIAGE_others"].tolist() == [1, 0]


@pytest.mark.parametrize("col,bad", [("EDUCATION", 7), ("EDUCATION", -1), ("MARRIAGE", 4)])
def test_unknown_category_raises(col, bad):
    with pytest.raises(ValueError, match=f"Unknown code.*{col}"):
        F.engineer_features(make_rows(**{col: bad}))


# ---------------------------------------------------------------- general rules
def test_missing_value_raises():
    df = make_rows(2)
    df.loc[0, "LIMIT_BAL"] = np.nan
    with pytest.raises(ValueError, match="Missing values"):
        F.engineer_features(df)


def test_missing_column_raises():
    with pytest.raises(ValueError, match="Missing required input columns"):
        F.engineer_features(make_rows().drop(columns="PAY_4"))


def test_feature_names_rules():
    names = F.FEATURE_NAMES
    assert len(names) == len(set(names)) == 53
    assert not any(n == "SEX" or n.startswith("SEX_") for n in names)
    assert "ID" not in names and F.TARGET not in names
    assert not any(n.startswith("PAY_1") for n in names)
    assert "AGE" in names and any(n.startswith("MARRIAGE_") for n in names)
    for col in F.PAY_COLS:
        assert f"{col}_code_-2" in names


def test_sex_and_id_ignored_even_if_present():
    a = F.engineer_features(make_rows(SEX=1, ID=1))
    b = F.engineer_features(make_rows(SEX=2, ID=999))
    pd.testing.assert_frame_equal(a, b)


def test_input_not_modified_and_numeric_passthrough():
    df = make_rows(2, BILL_AMT1=[-165580.0, 964511.0], PAY_0=[-2, 3])
    before = df.copy()
    out = F.engineer_features(df)
    pd.testing.assert_frame_equal(df, before)
    assert out["BILL_AMT1"].tolist() == [-165580.0, 964511.0]


def test_transformer_is_stateless():
    t = F.make_feature_transformer()
    df = make_rows(3, PAY_0=[-2, 0, 4])
    pd.testing.assert_frame_equal(t.fit_transform(df), F.engineer_features(df))
    assert list(t.get_feature_names_out()) == F.FEATURE_NAMES


# ---------------------------------------------------------------- real data (skipped if absent)
@pytest.mark.skipif(not SAMPLE_PATH.exists(), reason="training sample not generated")
def test_all_observed_codes_in_training_sample_map():
    sample = pd.read_csv(SAMPLE_PATH)
    out = F.engineer_features(sample)
    assert len(out) == 5000 and list(out.columns) == F.FEATURE_NAMES
    for col in F.PAY_COLS:
        delayed = sample[col] >= 1
        assert (out.loc[delayed, f"{col}_delay_months"] == sample.loc[delayed, col]).all()
        assert out.loc[~delayed, f"{col}_delay_months"].isna().all()
        for c in (-2, -1, 0):
            assert (out[f"{col}_code_{c}"] == (sample[col] == c)).all()


@pytest.mark.skipif(not SAMPLE_PATH.exists(), reason="training sample not generated")
def test_validation_split_has_no_profile_or_id_leakage():
    sample = pd.read_csv(SAMPLE_PATH)
    fit, val = train.validation_split(sample)
    assert len(fit) + len(val) == 5000
    assert set(fit["ID"]).isdisjoint(val["ID"])
    key = lambda d: set(map(tuple, d[F.RAW_INPUT_COLS].to_numpy()))
    assert not (key(fit) & key(val))


# ---------------------------------------------------------------- test-set isolation
def test_training_code_never_references_test_partition():
    src = inspect.getsource(train)
    assert "test.csv" not in src and "train_full" not in src
    assert train.SAMPLE_PATH.name == "train_sample_5000.csv"


@pytest.mark.skipif(not TEST_PATH.exists(), reason="test partition not generated")
def test_test_partition_unchanged():
    assert hashlib.sha256(TEST_PATH.read_bytes()).hexdigest() == TEST_SHA256
