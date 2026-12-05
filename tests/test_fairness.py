"""Tests for Step 7 fairness audit. Never reads the original test partition."""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from creditscope import fairness as F

HAVE_PREDS = F.PRED_PATH.exists() and F.STEP6_METRICS_PATH.exists()
needs_preds = pytest.mark.skipif(not HAVE_PREDS, reason="Step 6 predictions not available")

_OPENED: list[str] = []
_REC = {"on": False}


def _hook(event, args):
    if _REC["on"] and event == "open" and args and isinstance(args[0], (str, Path)):
        _OPENED.append(str(args[0]).replace("\\", "/"))


sys.addaudithook(_hook)


@pytest.fixture(scope="module")
def audit():
    before = hashlib.sha256(F.PRED_PATH.read_bytes()).hexdigest()
    _OPENED.clear()
    _REC["on"] = True
    try:
        R = F.run(write_outputs=False)
    finally:
        _REC["on"] = False
    after = hashlib.sha256(F.PRED_PATH.read_bytes()).hexdigest()
    return R, before, after


# ---------------------------------------------------------------- safeguards on the real run
@needs_preds
def test_original_test_partition_never_opened(audit):
    assert _OPENED, "recorder captured nothing"
    assert not [p for p in _OPENED if p.endswith("/test.csv")]
    assert any(p.endswith("/test_predictions.csv") for p in _OPENED)


@needs_preds
def test_only_allowed_files_read(audit):
    data_files = {Path(p).name for p in _OPENED if "/data/" in p}
    assert data_files == {"test_predictions.csv"}


@needs_preds
def test_predictions_unchanged(audit):
    R, before, after = audit
    assert before == after == R["sha_before"] == R["sha_after"] and R["predictions_unchanged"]


@needs_preds
def test_integrity_checks_pass_and_step6_gap_reported(audit):
    R, _, _ = audit
    results = {c["check"]: c["result"] for c in R["integrity"]}
    assert "FAIL" not in results.values()
    assert results["fingerprint recorded by Step 6"] == "NOT AVAILABLE"
    assert results["all 9 recorded confusion matrices reproduce exactly"] == "PASS"


@needs_preds
def test_group_counts_sum_to_step6_totals(audit):
    R, _, _ = audit
    for attr in F.ATTRIBUTES:
        t = R["attributes"][attr]["xgb"]["table"]
        assert t["n"].sum() == 6000
        assert (t["tn"].sum(), t["fp"].sum(), t["fn"].sum(), t["tp"].sum()) == (3658, 1015, 492, 835)


def test_source_never_references_original_test_file():
    src = Path(F.__file__).read_text(encoding="utf-8")
    assert "test.csv" not in src and "train_full" not in src  # test_predictions.csv does not match


# ---------------------------------------------------------------- metric definitions
def toy():
    #           g:  A A A A B B B B
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    p = np.array([.9, .1, .8, .1, .9, .9, .1, .1])
    g = pd.Series(list("AAAABBBB"))
    return y, p, g


def test_counts_and_rates_hand_calculated(monkeypatch):
    monkeypatch.setattr(F, "MIN_DENOM", 1)
    y, p, g = toy()
    t = F.group_metrics(y, p, g, ["A", "B"], 0.5).set_index("group")
    a, b = t.loc["A"], t.loc["B"]
    assert (a.tp, a.fp, a.fn, a.tn) == (1, 1, 1, 1) and (b.tp, b.fp, b.fn, b.tn) == (1, 1, 0, 2)
    assert a.selection == 0.5 and a.tpr == 0.5 and a.fpr == 0.5 and a.ppv == 0.5 and a.npv == 0.5
    assert b.selection == 0.5 and b.tpr == 1.0 and b.fpr == pytest.approx(1 / 3)
    assert b.ppv == 0.5 and b.npv == 1.0
    s = F.disparity_summary(t.reset_index())
    assert s["demographic_parity_difference"]["diff"] == 0
    assert s["demographic_parity_ratio"]["value"] == 1
    assert s["equal_opportunity_difference"]["diff"] == 0.5
    assert s["fpr_difference"]["diff"] == pytest.approx(0.5 - 1 / 3)
    assert s["equalized_odds_difference"]["value"] == 0.5          # max(TPR gap, FPR gap)
    assert s["npv_difference"]["diff"] == 0.5


def test_identical_groups_zero_disparity_and_known_gap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    p = rng.uniform(size=4000)
    g = pd.Series(["A"] * 2000 + ["B"] * 2000)
    y2, p2 = np.concatenate([y[:2000], y[:2000]]), np.concatenate([p[:2000], p[:2000]])
    s = F.disparity_summary(F.group_metrics(y2, p2, g, ["A", "B"], 0.5))
    for k in ("demographic_parity_difference", "equal_opportunity_difference", "fpr_difference",
              "ppv_difference", "npv_difference"):
        assert s[k]["diff"] == 0
    p3 = np.concatenate([p[:2000], np.zeros(2000)])  # group B never flagged
    s3 = F.disparity_summary(F.group_metrics(y2, p3, g, ["A", "B"], 0.5))
    assert s3["demographic_parity_ratio"]["value"] == 0.0           # defined: min 0, max > 0


# ---------------------------------------------------------------- not estimable, never fabricated
def test_zero_denominators_not_estimable():
    y = np.array([0] * 50 + [1] * 50)
    p = np.array([0.0] * 100)                       # nobody flagged
    g = pd.Series(["A"] * 50 + ["B"] * 50)          # A has no defaulters, B no non-defaulters
    t = F.group_metrics(y, p, g, ["A", "B", "C"], 0.5).set_index("group")
    assert math.isnan(t.loc["A", "tpr"]) and "denominator 0" in t.loc["A", "tpr_status"]
    assert math.isnan(t.loc["B", "fpr"]) and "denominator 0" in t.loc["B", "fpr_status"]
    assert math.isnan(t.loc["A", "ppv"]) and math.isnan(t.loc["B", "ppv"])   # no predicted positives
    assert t.loc["A", "selection"] == 0.0                                    # 0/50 is a real zero
    assert t.loc["C", "n"] == 0 and math.isnan(t.loc["C", "selection"]) and t.loc["C", "reliability"] == "empty"


def test_parity_ratio_undefined_when_nobody_flagged():
    y = np.array([0, 1] * 50)
    g = pd.Series(["A"] * 50 + ["B"] * 50)
    s = F.disparity_summary(F.group_metrics(y, np.zeros(100), g, ["A", "B"], 0.5))
    assert math.isnan(s["demographic_parity_ratio"]["value"])
    assert F.NE in s["demographic_parity_ratio"]["status"]


def test_small_denominator_not_estimable():
    v, lo, hi, st = F.safe_rate(3, 9)
    assert math.isnan(v) and F.NE in st
    v, lo, hi, st = F.safe_rate(3, 10)
    assert v == 0.3 and lo < 0.3 < hi and st == "ok"


def test_reference_comparison_nan_when_reference_undefined():
    t = pd.DataFrame({"group": ["A", "B"], "n": [200, 100], "reliability": ["reliable"] * 2,
                      "selection": [0.0, 0.2], "tpr": [math.nan, 0.5], "fpr": [0.1, 0.1],
                      "ppv": [math.nan, 0.5], "npv": [0.9, 0.9]})
    r = F.reference_comparison(t, "A").iloc[0]
    assert math.isnan(r["tpr_diff"]) and math.isnan(r["selection_ratio"]) and r["selection_diff"] == 0.2


# ---------------------------------------------------------------- groups and rules
@pytest.mark.parametrize("age,grp", [(21, "21-29"), (29, "21-29"), (30, "30-39"), (39, "30-39"),
                                     (40, "40-49"), (49, "40-49"), (50, "50+"), (79, "50+")])
def test_age_bins(age, grp):
    assert F.age_group(age) == grp


def test_age_below_minimum_raises():
    with pytest.raises(ValueError):
        F.age_group(20)


def test_group_labels_and_unknown_codes():
    df = pd.DataFrame({"SEX": [1, 2, 2, 1], "AGE": [25, 35, 45, 55], "MARRIAGE": [0, 1, 2, 3],
                       "EDUCATION": [0, 5, 6, 4]})
    g = F.assign_groups(df)
    assert g["MARRIAGE"].tolist() == ["undocumented", "married", "single", "others"]
    assert g["EDUCATION"].tolist() == ["undocumented"] * 3 + ["others"]
    assert g["SEX x AGE"].tolist() == ["male 21-29", "female 30-39", "female 40-49", "male 50+"]
    for col, bad in (("SEX", 3), ("MARRIAGE", 4), ("EDUCATION", 7)):
        with pytest.raises(ValueError):
            F.assign_groups(df.assign(**{col: bad}))


def test_original_demographic_columns_not_modified():
    df = pd.DataFrame({"SEX": [1, 2], "AGE": [25, 60], "MARRIAGE": [0, 2], "EDUCATION": [5, 1]})
    before = df.copy()
    F.assign_groups(df)
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("n,pos,neg,expected", [(100, 30, 70, "reliable"), (99, 30, 69, "small"),
                                                (200, 29, 171, "small"), (200, 171, 29, "small"),
                                                (0, 0, 0, "empty")])
def test_reliability_rule(n, pos, neg, expected):
    assert F.reliability(n, pos, neg).startswith(expected)


def test_reference_is_largest_group():
    t = pd.DataFrame({"group": ["a", "b", "c"], "n": [10, 30, 20]})
    assert F.reference_group(t) == "b"


# ---------------------------------------------------------------- bootstrap
def test_bootstrap_deterministic_and_contains_estimate():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 3000)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 3000), 0, 1)
    g = pd.Series(np.where(rng.uniform(size=3000) < 0.5, "A", "B"))
    a = F.bootstrap_disparities(y, p, g, ["A", "B"], ["A", "B"], "A", 0.5, n_boot=300)
    b = F.bootstrap_disparities(y, p, g, ["A", "B"], ["A", "B"], "A", 0.5, n_boot=300)
    assert a == b
    est = F.reference_comparison(F.group_metrics(y, p, g, ["A", "B"], 0.5), "A").iloc[0]
    lo, hi = a["reference"]["B"]["selection_diff"]["ci"]
    assert lo <= est["selection_diff"] <= hi


def test_bootstrap_not_estimable_when_group_has_no_defaulters():
    y = np.array([0] * 200 + [0, 1] * 100)
    p = np.linspace(0, 1, 400)
    g = pd.Series(["A"] * 200 + ["B"] * 200)
    b = F.bootstrap_disparities(y, p, g, ["A", "B"], ["A", "B"], "B", 0.5, n_boot=100)
    assert b["headline"]["equal_opportunity_difference"]["status"].startswith(F.NE)
    assert b["reference"]["A"]["tpr_diff"]["status"].startswith(F.NE)


# ---------------------------------------------------------------- wording
@needs_preds
def test_report_wording_has_no_fairness_or_compliance_claims(tmp_path, monkeypatch, audit):
    R, _, _ = audit
    monkeypatch.setattr(F, "REPORT_PATH", tmp_path / "r.md")
    F.write_report(R)
    text = (tmp_path / "r.md").read_text(encoding="utf-8").lower()
    for banned in ("is fair", "are fair", "not discriminatory", "no discrimination", "is compliant",
                   "certified as", "unbiased", "free of bias"):
        assert banned not in text, banned
    assert "not proof of discrimination" in text and "not a legal compliance certification" in text
    # Documentation corrections (Step 7 review)
    for banned in ("statistically detectable", "unlikely to be chance", "chance is an unlikely"):
        assert banned not in text, banned
    assert "unadjusted" in text and "multiple comparisons" in text
    assert "lowest group flag rate / highest group flag rate" in text
    assert "group / reference" in text and "not** the demographic parity ratio" in text
    assert "does not use sex directly" in text
    assert "does **not** guarantee equal outcomes across sex groups" in text
    assert "does **not** authenticate" in text and "step7_provenance.md" in text


PROVENANCE = F.PROJECT_ROOT / "reports" / "step7_provenance.md"


@pytest.mark.skipif(not PROVENANCE.exists(), reason="provenance note not written")
def test_provenance_note_records_baseline_and_limitations():
    text = PROVENANCE.read_text(encoding="utf-8")
    assert F.STEP7_BASELINE_SHA256 in text
    assert "does not authenticate" in text.lower()
    for issue in ("Issue A", "Issue B", "Issue C"):
        assert issue in text
    assert "0bff719f515ee6e0b2d1bb24f759350fb781dbfd7a94608ed47bdc1aae1e2d01" in text  # lock-recorded prereg hash
