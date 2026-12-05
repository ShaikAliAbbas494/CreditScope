"""Tests for Step 6. None of these tests read the real test partition."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from creditscope import evaluate as V

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HAVE_ARTIFACTS = V.MODEL_PATH.exists() and V.TRAIN_FULL_PATH.exists()
needs_artifacts = pytest.mark.skipif(not HAVE_ARTIFACTS, reason="Step 3/4 artifacts missing")

_OPENED: list[str] = []
_REC = {"on": False}


def _hook(event, args):
    if _REC["on"] and event == "open" and args and isinstance(args[0], (str, Path)):
        _OPENED.append(str(args[0]).replace("\\", "/"))


sys.addaudithook(_hook)


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    _OPENED.clear()
    _REC["on"] = True
    try:
        out = V.Outputs(tmp_path_factory.mktemp("pf"))
        return V.preflight(require_no_lock=False, outputs=out)
    finally:
        _REC["on"] = False


# ---------------------------------------------------------------- preflight
@needs_artifacts
def test_preflight_passes_and_never_opens_test_file(frozen):
    assert all(ok for _, ok, _ in frozen["checks"])
    assert _OPENED and not [p for p in _OPENED if p.endswith("/test.csv")]


@needs_artifacts
def test_threshold_full_precision_matches_step4(frozen):
    t = frozen["t_xgb"]
    assert round(t, 4) == 0.2213 and f"{t:.6f}" == "0.221312"


@needs_artifacts
def test_logreg_reproduction_matches_step4(frozen):
    for k, v in V.STEP4_LR_VALIDATION.items():
        assert abs(frozen["lr_val"][k] - v) < V.REPRO_TOL
    assert round(frozen["t_lr"], 4) == 0.3345


@needs_artifacts
def test_preflight_stops_on_wrong_fingerprint(monkeypatch, tmp_path):
    monkeypatch.setitem(V.EXPECTED_SHA256, "model", "0" * 64)
    _OPENED.clear()
    _REC["on"] = True
    try:
        with pytest.raises(V.PreflightError):
            V.preflight(require_no_lock=False, outputs=V.Outputs(tmp_path))
    finally:
        _REC["on"] = False
    assert not [p for p in _OPENED if p.endswith("/test.csv")]


@needs_artifacts
def test_preflight_refuses_when_lock_exists(tmp_path):
    out = V.Outputs(tmp_path)
    out.lock.write_text("done")
    with pytest.raises(V.PreflightError):
        V.preflight(require_no_lock=True, outputs=out)


# ---------------------------------------------------------------- one-time mechanics
def test_lock_refuses_second_acquire(tmp_path):
    lock = tmp_path / "step6.lock"
    V.acquire_lock(lock, {"a": 1})
    with pytest.raises(FileExistsError):
        V.acquire_lock(lock, {"a": 2})


def _write_csv(path: Path, df: pd.DataFrame) -> str:
    df.to_csv(path, index=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_test_once_checks_fingerprint_rows_columns(tmp_path):
    df = pd.DataFrame({"ID": [1, 2, 3], "x": [0.1, 0.2, 0.3]})
    p = tmp_path / "t.csv"
    sha = _write_csv(p, df)
    pd.testing.assert_frame_equal(V.load_test_once(p, sha, 3, ["ID", "x"]), df)
    with pytest.raises(RuntimeError, match="fingerprint"):
        V.load_test_once(p, "0" * 64, 3, ["ID", "x"])
    with pytest.raises(RuntimeError, match="rows"):
        V.load_test_once(p, sha, 4, ["ID", "x"])
    with pytest.raises(RuntimeError, match="columns"):
        V.load_test_once(p, sha, 3, ["ID", "y"])


def test_load_test_once_reads_file_once(tmp_path):
    p = tmp_path / "t.csv"
    sha = _write_csv(p, pd.DataFrame({"ID": [1, 2], "x": [1, 2]}))
    _OPENED.clear()
    _REC["on"] = True
    try:
        V.load_test_once(p, sha, 2, ["ID", "x"])
    finally:
        _REC["on"] = False
    assert sum(1 for o in _OPENED if o.endswith("/t.csv")) == 1


def test_preregistration_never_overwritten(tmp_path):
    out = V.Outputs(tmp_path)
    fake = {"hashes": {}, "n_used": 95, "n_stored": 145, "t_xgb": 0.2, "t_lr": 0.3, "checks": []}
    V.write_preregistration(fake, out)
    with pytest.raises(FileExistsError):
        V.write_preregistration(fake, out)


# ---------------------------------------------------------------- statistics
def test_bootstrap_deterministic_and_contains_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 800)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 800), 0.01, 0.99)
    a, b = V.bootstrap_ci(y, p, n=200), V.bootstrap_ci(y, p, n=200)
    assert a == b
    est = V.score_model(y, p)
    for k, (lo, hi) in a.items():
        assert lo <= est[k] <= hi


def test_calibration_slope_intercept_on_calibrated_data():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, 200_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    c = V.calibration_slope_intercept(y, p)
    assert abs(c["slope"] - 1) < 0.03 and abs(c["intercept"]) < 0.03
    assert abs(c["calibration_in_the_large"]) < 0.01


def test_calibration_slope_detects_overconfidence():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.1, 0.9, 100_000)
    y = (rng.uniform(size=true_p.size) < true_p).astype(int)
    logit = np.log(true_p / (1 - true_p))
    over = 1 / (1 + np.exp(-2 * logit))  # too extreme
    assert V.calibration_slope_intercept(y, over)["slope"] < 0.6


def test_error_analysis_matches_hand_calculation():
    pay0 = np.array([-2, -2, -1, 0, 1, 2, 3])
    y = np.array([1, 0, 0, 1, 1, 1, 0])
    p = np.array([0.1, 0.5, 0.1, 0.3, 0.9, 0.05, 0.6])
    ea = V.error_analysis_by_status(pay0, y, p, 0.25).set_index("PAY_0 group")
    g = ea.loc["1) -2 (undocumented)"]
    assert g["rows"] == 2 and g["defaults"] == 1 and g["recall"] == 0 and g["missed_defaulters"] == 1
    assert g["false_alarm_rate"] == 1.0
    late = ea.loc["5) 2+ months late"]
    assert late["rows"] == 2 and late["recall"] == 0 and late["false_alarm_rate"] == 1.0


def test_paired_auc_diff_sign():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 2000)
    good = y + rng.normal(0, 0.5, 2000)
    bad = y + rng.normal(0, 3, 2000)
    d = V.paired_auc_diff(y, good, bad, n=300)
    assert d["diff"] > 0 and d["ci"][0] > 0 and d["share_a_better"] > 0.95


def test_compare_validation_test_direction():
    val = {"metrics": {k: 0.5 for k in V.METRICS}, "ci": {k: (0.45, 0.55) for k in V.METRICS}}
    tst = {"metrics": {k: 0.4 for k in V.METRICS}, "ci": {k: (0.38, 0.42) for k in V.METRICS}}
    c = V.compare_validation_test(val, tst).set_index("metric")
    assert c.loc["roc_auc", "test_worse"] and not c.loc["brier", "test_worse"]
    assert not c.loc["roc_auc", "test_inside_val_ci"]


def test_overlap_check_detects_engineered_collision():
    from creditscope.features import NUMERIC_COLS, PAY_COLS
    base = {c: [1.0, 1.0] for c in NUMERIC_COLS}
    base.update({c: [0, 0] for c in PAY_COLS})
    base.update({"ID": [1, 2], "SEX": [1, 1], "MARRIAGE": [1, 1], "EDUCATION": [5, 6],
                 "default payment next month": [0, 1]})
    df = pd.DataFrame(base)
    o = V.engineered_overlap_check(df.iloc[[0]], df.iloc[[1]])
    assert o["shared_raw_profiles"] == 0 and o["shared_engineered_profiles"] == 1
