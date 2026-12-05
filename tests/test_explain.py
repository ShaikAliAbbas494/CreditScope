"""Tests for Step 5 SHAP explanations. Uses validation rows only; never opens the test partition."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from creditscope import explain as E
from creditscope.features import FEATURE_NAMES, PAY_COLS, RAW_INPUT_COLS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HAVE_ARTIFACTS = E.MODEL_PATH.exists() and (PROJECT_ROOT / "data/processed/train_sample_5000.csv").exists()
needs_artifacts = pytest.mark.skipif(not HAVE_ARTIFACTS, reason="Step 4 model/sample not available")

# Runtime file-access recorder (audit hooks cannot be removed; recording is switched on/off).
_OPENED: list[str] = []
_RECORDING = {"on": False}


def _hook(event, args):
    if _RECORDING["on"] and event == "open" and args and isinstance(args[0], (str, Path)):
        _OPENED.append(str(args[0]).replace("\\", "/"))


sys.addaudithook(_hook)


@pytest.fixture(scope="module")
def run_result():
    _OPENED.clear()
    _RECORDING["on"] = True
    try:
        return E.run(write_outputs=False)
    finally:
        _RECORDING["on"] = False


# ---------------------------------------------------------------- model identity
@needs_artifacts
def test_copy_has_95_trees_and_stored_model_keeps_145():
    pipe = E.load_pipeline()
    booster, n_used, n_stored = E.best_iteration_booster(pipe)
    assert n_used == pipe.named_steps["model"].best_iteration + 1 == 95
    assert booster.num_boosted_rounds() == 95
    assert n_stored == 145 and pipe.named_steps["model"].get_booster().num_boosted_rounds() == 145


@needs_artifacts
def test_copy_reproduces_pipeline_and_all_trees_do_not(run_result):
    eq = run_result["equivalence"]
    assert eq["copy_matches_pipeline"] and eq["copy_feature_names_match"]
    assert eq["max_abs_diff_logodds_copy_vs_pipeline"] <= E.TOL_LOGODDS
    assert eq["max_abs_diff_prob_copy_vs_pipeline"] <= E.TOL_PROB
    assert eq["all_trees_differ_from_pipeline"]


# ---------------------------------------------------------------- SHAP correctness
@needs_artifacts
def test_additivity_in_logodds(run_result):
    sv = run_result["shap_verification"]
    assert sv["additivity_ok"] and sv["max_abs_additivity_error_logodds"] <= E.TOL_LOGODDS
    assert sv["shap_shape"] == [1000, 53]


@needs_artifacts
def test_probability_conversion_matches_pipeline(run_result):
    sv = run_result["shap_verification"]
    assert sv["probability_ok"] and sv["max_abs_prob_error_vs_pipeline"] <= E.TOL_PROB
    recon = E.sigmoid(run_result["base"] + run_result["values"].sum(axis=1))
    assert np.allclose(recon, run_result["p"], atol=E.TOL_PROB)


@needs_artifacts
def test_shap_library_agrees_with_xgboost_native(run_result):
    assert run_result["shap_verification"]["native_agreement_ok"]


@needs_artifacts
def test_artifact_unchanged(run_result):
    assert run_result["artifact_unchanged"]


@needs_artifacts
def test_test_partition_never_opened(run_result):
    assert _OPENED, "audit hook recorded nothing - recorder not working"
    assert not [p for p in _OPENED if p.endswith("test.csv")]
    assert any(p.endswith("train_sample_5000.csv") for p in _OPENED)


def test_explain_source_has_no_test_partition_reference():
    src = Path(E.__file__).read_text(encoding="utf-8")
    assert "test.csv" not in src and "train_full" not in src


# ---------------------------------------------------------------- grouping
def test_every_engineered_feature_maps_to_one_of_22_raw():
    assert set(E.FEATURE_GROUPS) == set(FEATURE_NAMES)
    assert set(E.FEATURE_GROUPS.values()) == set(RAW_INPUT_COLS)
    assert len(set(E.FEATURE_GROUPS.values())) == 22
    for col in PAY_COLS:
        assert sum(1 for g in E.FEATURE_GROUPS.values() if g == col) == 5
    assert E.FEATURE_GROUPS["PAY_AMT1"] == "PAY_AMT1"  # not swallowed by a PAY_ prefix
    assert not {"SEX", "ID", "PAY_1"} & set(E.FEATURE_GROUPS.values())


def test_grouped_row_sums_equal_ungrouped():
    rng = np.random.default_rng(0)
    vals = rng.normal(size=(7, len(FEATURE_NAMES)))
    grouped = E.group_to_raw_features(vals)
    assert list(grouped.columns) == RAW_INPUT_COLS
    assert np.allclose(grouped.sum(axis=1), vals.sum(axis=1))


# ---------------------------------------------------------------- wording
@pytest.mark.parametrize("shap_value,word", [(0.4, "raised"), (-0.4, "lowered")])
def test_contribution_direction_words(shap_value, word):
    s = E.describe_contribution("PAY_0", 2, shap_value)
    assert word in s and ("lowered" if word == "raised" else "raised") not in s


@pytest.mark.parametrize("feature,value", [("PAY_0", -2), ("PAY_2", -1), ("PAY_3", 0), ("PAY_4", 3),
                                           ("LIMIT_BAL", 50000), ("AGE", 30), ("EDUCATION", 5),
                                           ("MARRIAGE", 0), ("BILL_AMT1", -100), ("PAY_AMT6", 0)])
def test_wording_is_non_causal(feature, value):
    s = E.describe_contribution(feature, value, 0.1).lower()
    for banned in ("cause", "because", "due to", "leads to", "results in"):
        assert banned not in s


def test_undocumented_codes_labelled_cautiously():
    assert "undocumented" in E.describe_value("PAY_0", -2)
    assert "undocumented" in E.describe_value("PAY_0", 0)
    assert "paid duly" in E.describe_value("PAY_0", -1)
    assert "undocumented" in E.describe_value("EDUCATION", 6)


# ---------------------------------------------------------------- selection
def test_selection_is_deterministic_and_includes_required_id():
    ids = np.array([2561, 10, 11, 12, 13, 14])
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.02, 0.90, 0.80, 0.01, 0.22, 0.10])
    a = E.select_examples(ids, y, p, 0.2213)
    b = E.select_examples(ids, y, p, 0.2213)
    assert a == b
    got = [c["ID"] for c in a]
    assert got[0] == 2561 and len(set(got)) == len(got) == 5
    assert got[1:] == [10, 11, 12, 13]


def test_selection_requires_2561():
    with pytest.raises(ValueError):
        E.select_examples(np.array([1, 2]), np.array([0, 1]), np.array([0.1, 0.9]), 0.5)
