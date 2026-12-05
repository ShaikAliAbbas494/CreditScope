"""Step 8 Phase 1: FastAPI backend tests.

Safeguards proven here:
- the running app never opens anything under data/ (audit hook over the whole app lifetime);
- the API probability is exactly pipeline.predict_proba; threshold exact; 95 of 145 trees;
- every explanation passes the SHAP checks; all five Step 5 examples reproduce the report;
- strict input validation (SEX and unknown codes rejected);
- only allow-listed reports/figures can be served; traversal attempts return 404;
- customer inputs never appear in logs; historical artifacts are unchanged (full SHA-256).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from creditscope.api import constants as C
from creditscope.api import reports as R
from creditscope.api.config import Settings
from creditscope.api.main import create_app
from creditscope.features import RAW_INPUT_COLS

DATA_DIR = os.path.normcase(os.path.abspath(C.PROJECT_ROOT / "data"))
_RECORD: dict = {"on": False, "opened": []}


def _hook(event, args):
    if _RECORD["on"] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            _RECORD["opened"].append(os.path.normcase(os.path.abspath(os.fsdecode(args[0]))))
        except (TypeError, ValueError):
            pass


sys.addaudithook(_hook)

HISTORICAL = {
    C.MODEL_PATH: C.MODEL_SHA256,
    C.METADATA_PATH: C.METADATA_SHA256,
    C.STEP6_METRICS_PATH: C.STEP6_METRICS_SHA256,
    C.STEP7_METRICS_PATH: C.STEP7_METRICS_SHA256,
    C.STEP5_REPORT_PATH: C.STEP5_REPORT_SHA256,
    C.REPORTS_DIR / "step7_fairness_report.md":
        "61a8bf59bf20b16f5ad2070e53083653be3c9436b51ecb48e7f5325ffffc91b9",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def client():
    _RECORD["opened"].clear()
    _RECORD["on"] = True
    try:
        with TestClient(create_app(settings=Settings(cors_origins=""))) as c:
            yield c
    finally:
        _RECORD["on"] = False


@pytest.fixture(scope="module")
def examples() -> list[dict]:
    return json.loads(C.EXAMPLES_PATH.read_bytes())["customers"]


def example_inputs(examples, cid=2561) -> dict:
    return dict(next(e for e in examples if e["id"] == cid)["inputs"])


# --------------------------------------------------------------------------- model integrity
def test_health_reports_full_fingerprint_threshold_and_trees(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["model_sha256"] == "4575557042f07cfdab07fe3d54aa30f72f758c03fe824f2b3119fdabdeed1583"
    assert len(h["model_sha256"]) == 64
    assert h["threshold"] == 0.22131194174289703
    assert (h["trees_used"], h["trees_stored"]) == (95, 145)
    assert h["startup_checks"]["examples_verified"] == 5


def test_model_info_threshold_is_exact(client):
    info = client.get("/api/model-info").json()
    assert info["threshold"] == 0.22131194174289703
    assert info["threshold_repr"] == "0.22131194174289703"
    assert "SEX" in info["excluded_from_inputs"] and "SEX" not in info["inputs"]
    assert info["test_metrics"]["n"] == 6000 and info["test_metrics"]["n_default"] == 1327


def test_wrong_model_fingerprint_refuses_to_start(monkeypatch):
    monkeypatch.setattr(C, "MODEL_SHA256", "0" * 64)
    with pytest.raises(Exception, match="does not match"):
        with TestClient(create_app()):
            pass


def test_wrong_threshold_refuses_to_start(monkeypatch):
    monkeypatch.setattr(C, "XGB_THRESHOLD", 0.2213)
    with pytest.raises(Exception, match="threshold"):
        with TestClient(create_app()):
            pass


# --------------------------------------------------------------------------- predictions
def test_probability_equals_pipeline_predict_proba_exactly(client, examples):
    pipeline = joblib.load(io.BytesIO(C.MODEL_PATH.read_bytes()))
    for e in examples:
        expected = float(pipeline.predict_proba(pd.DataFrame([e["inputs"]])[RAW_INPUT_COLS])[0, 1])
        got = client.post("/api/predict", json=e["inputs"]).json()
        assert got["probability"] == expected
        assert got["flagged"] == (expected >= 0.22131194174289703)
        assert got["decision"] == ("flagged" if got["flagged"] else "not_flagged")


def test_95_tree_behaviour_not_145(client, examples):
    pipeline = joblib.load(io.BytesIO(C.MODEL_PATH.read_bytes()))
    import xgboost as xgb
    X = pd.DataFrame([e["inputs"] for e in examples])[RAW_INPUT_COLS]
    d = xgb.DMatrix(pipeline.named_steps["features"].transform(X), missing=np.nan)
    p_all = pipeline.named_steps["model"].get_booster().predict(d)        # all 145 trees
    p_95 = pipeline.named_steps["model"].get_booster().predict(d, iteration_range=(0, 95))
    api = np.array([client.post("/api/predict", json=e["inputs"]).json()["probability"] for e in examples])
    assert np.max(np.abs(api - p_95)) < 1e-6
    assert np.max(np.abs(api - p_all)) > 1e-3


def test_shap_additivity_and_probability(client, examples):
    for e in examples:
        r = client.post("/api/predict", json=e["inputs"]).json()
        total = r["base_value_logodds"] + sum(c["shap"] for c in r["contributions"])
        assert abs(total - r["logodds"]) < 1e-9
        assert abs(1 / (1 + np.exp(-total)) - r["probability"]) < 1e-5
        assert r["verification"]["passed"]
        assert r["verification"]["additivity_error_logodds"] <= 1e-4
        assert [c["feature"] for c in r["contributions"]] == RAW_INPUT_COLS


def test_all_five_step5_examples_reproduce_report(client, examples):
    assert sorted(e["id"] for e in examples) == sorted(C.STEP5_EXAMPLE_IDS)
    for e in examples:
        r = client.post("/api/predict", json=e["inputs"]).json()
        rec = e["step5_recorded"]
        assert f"{r['probability']:.3f}" == rec["probability_text"]
        assert f"{r['logodds']:+.3f}" == rec["logodds_text"]
        assert [c["description"] for c in r["raised"]] == rec["raised"]
        assert [c["description"] for c in r["lowered"]] == rec["lowered"]


def test_examples_also_match_report_text_directly(examples):
    """Independent of the builder: every recorded line is present verbatim in the Step 5 report."""
    report = C.STEP5_REPORT_PATH.read_text(encoding="utf-8")
    for e in examples:
        assert f"### Customer ID {e['id']} - " in report
        for line in e["step5_recorded"]["raised"] + e["step5_recorded"]["lowered"]:
            assert f"- {line}\n" in report


def test_examples_endpoint_exposes_only_model_inputs(client):
    body = client.get("/api/examples").json()
    assert len(body["customers"]) == 5
    for c in body["customers"]:
        assert set(c["inputs"]) == set(RAW_INPUT_COLS)
        assert "SEX" not in c["inputs"] and "default payment next month" not in json.dumps(c)


def test_borderline_example_equals_threshold_and_is_flagged(client, examples):
    r = client.post("/api/predict", json=example_inputs(examples, 25985)).json()
    assert r["probability"] == r["threshold"] == 0.22131194174289703
    assert r["flagged"] is True  # rule is probability >= threshold, as in Steps 4-7


# --------------------------------------------------------------------------- validation
@pytest.mark.parametrize("change", [
    {"SEX": 1}, {"ID": 1}, {"default payment next month": 0},           # extra fields
    {"PAY_0": 10}, {"PAY_0": -3}, {"PAY_6": 2.0}, {"PAY_2": "2"}, {"PAY_3": True},
    {"EDUCATION": 7}, {"MARRIAGE": 4}, {"MARRIAGE": -1},
    {"AGE": 20}, {"AGE": 101}, {"AGE": 30.5},
    {"LIMIT_BAL": 0}, {"LIMIT_BAL": -5}, {"PAY_AMT1": -1}, {"BILL_AMT1": 1e12},
    {"LIMIT_BAL": "50000"}, {"LIMIT_BAL": None},
])
def test_invalid_inputs_rejected(client, examples, change):
    body = example_inputs(examples) | change
    assert client.post("/api/predict", json=body).status_code == 422


@pytest.mark.parametrize("field", RAW_INPUT_COLS)
def test_missing_field_rejected(client, examples, field):
    body = example_inputs(examples)
    del body[field]
    assert client.post("/api/predict", json=body).status_code == 422


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_rejected(client, examples, literal):
    raw = json.dumps(example_inputs(examples) | {"BILL_AMT1": "__X__"}).replace('"__X__"', literal)
    assert f'"BILL_AMT1": {literal}' in raw and raw.count(literal) == 1
    r = client.post("/api/predict", content=raw.encode(), headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "BILL_AMT1"]


def test_validation_errors_do_not_echo_inputs(client, examples):
    r = client.post("/api/predict", json=example_inputs(examples) | {"SEX": 424242, "AGE": 20})
    assert r.status_code == 422
    assert "424242" not in r.text and '"input"' not in r.text
    assert {tuple(e["loc"]) for e in r.json()["detail"]} == {("body", "SEX"), ("body", "AGE")}


def test_negative_bill_amount_allowed(client, examples):
    assert client.post("/api/predict", json=example_inputs(examples) | {"BILL_AMT1": -500}).status_code == 200


def test_training_range_warnings(client, examples):
    base = client.post("/api/predict", json=example_inputs(examples)).json()
    fields = {w["field"] for w in base["warnings"]}
    r = client.post("/api/predict", json=example_inputs(examples) | {"AGE": 85, "PAY_0": 9}).json()
    warned = {w["field"] for w in r["warnings"]} - fields
    assert warned == {"AGE", "PAY_0"}


def test_input_ranges_come_from_fit_rows_only():
    ranges = json.loads(C.INPUT_RANGES_PATH.read_bytes())
    assert ranges["rows"] == 4000 and ranges["test_data_used"] is False
    assert ranges["source_sha256"] == C.SAMPLE_SHA256
    assert "test.csv" not in json.dumps(ranges)


def test_input_schema_lists_22_fields_with_codes(client):
    s = client.get("/api/input-schema").json()
    assert [f["name"] for f in s["fields"]] == RAW_INPUT_COLS
    pay0 = next(f for f in s["fields"] if f["name"] == "PAY_0")
    labels = {o["value"]: o for o in pay0["options"]}
    assert labels[-1]["documented"] and not labels[-2]["documented"] and not labels[0]["documented"]
    assert [x["id"] for x in s["sections"]] == ["profile", "repayment", "bill", "payment"]


# --------------------------------------------------------------------------- read-only reports
def test_metrics_served_byte_for_byte(client):
    assert client.get("/api/metrics/performance").content == C.STEP6_METRICS_PATH.read_bytes()
    assert client.get("/api/metrics/fairness").content == C.STEP7_METRICS_PATH.read_bytes()


def test_visualization_summary_is_aggregated_and_consistent(client):
    v = client.get("/api/visualization/test-predictions").json()
    step6 = json.loads(C.STEP6_METRICS_PATH.read_bytes())
    assert v["n"] == 6000 and sum(b["total"] for b in v["histogram"]["bins"]) == 6000
    assert abs(v["xgboost"]["roc_auc"] - step6["xgb"]["metrics"]["roc_auc"]) < 1e-9
    assert abs(v["xgboost"]["pr_auc"] - step6["xgb"]["metrics"]["pr_auc"]) < 1e-9
    sel = step6["xgb"]["thresholds"]["selected"]["confusion"]
    assert v["histogram"]["flagged_at_threshold"] == sel["tp"] + sel["fp"]
    assert "test_predictions.csv" in v["data_source"] and "ID" not in v


def test_reports_and_figures_served_from_allow_list(client):
    listed = client.get("/api/reports").json()["reports"]
    assert {r["id"] for r in listed} == set(R.REPORTS)
    for rid, entry in R.REPORTS.items():
        body = client.get(f"/api/reports/{rid}").json()
        assert body["markdown"] == (C.REPORTS_DIR / entry["file"]).read_bytes().decode("utf-8")
    for name in R.FIGURES:
        r = client.get(f"/api/figures/{name}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        assert r.content == (C.FIGURES_DIR / name).read_bytes()


def test_figure_allowlist_covers_every_existing_figure():
    """All 16 historical figures are served; none is silently excluded or invented."""
    on_disk = sorted(p.name for p in C.FIGURES_DIR.iterdir() if p.is_file())
    assert sorted(R.FIGURES) == on_disk
    assert len(R.FIGURES) == 16
    import re
    referenced = set()
    for entry in R.REPORTS.values():
        text = (C.REPORTS_DIR / entry["file"]).read_bytes().decode("utf-8")
        referenced |= set(re.findall(r"\(figures/([A-Za-z0-9_.-]+\.png)\)", text))
    assert referenced == set(R.FIGURES)  # every figure a served report shows can be loaded


@pytest.mark.parametrize("url", [
    "/api/reports/test.csv", "/api/reports/step6.lock", "/api/reports/step6_test_report.md",
    "/api/reports/..%2F..%2Fdata%2Fprocessed%2Ftest.csv", "/api/reports/%2e%2e%2fmodels",
    "/api/figures/test.csv", "/api/figures/..%2F..%2Fdata%2Fprocessed%2Ftest.csv",
    "/api/figures/../../data/processed/test.csv", "/api/figures/%2e%2e%5c%2e%2e%5cmodels",
    "/api/figures/step6_preregistration.json", "/data/processed/test.csv",
    "/data/processed/test_predictions.csv", "/models/creditscope_xgb_pipeline.joblib",
    "/app_assets/example_customers.json", "/api/files/test.csv", "/",
])
def test_no_arbitrary_file_access(client, url):
    r = client.get(url)
    assert r.status_code == 404
    assert b"default payment" not in r.content and b"LIMIT_BAL,SEX" not in r.content


def test_no_cors_headers_by_default(client):
    r = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers


# --------------------------------------------------------------------------- privacy & safety
def test_customer_inputs_never_logged(client, examples, caplog):
    marker = 987_654
    with caplog.at_level(logging.DEBUG):
        r = client.post("/api/predict", json=example_inputs(examples) | {"PAY_AMT6": marker})
        bad = client.post("/api/predict", json=example_inputs(examples) | {"SEX": marker})
    assert r.status_code == 200 and bad.status_code == 422
    assert str(marker) not in caplog.text and "987,654" not in caplog.text
    assert "/api/predict" in caplog.text  # the path IS logged


def test_prediction_response_not_cached(client, examples):
    r = client.post("/api/predict", json=example_inputs(examples))
    assert r.headers["cache-control"] == "no-store"


def test_app_never_opened_anything_under_data(client):
    client.get("/api/health")  # ensure startup happened in the recorded window
    opened_data = [p for p in _RECORD["opened"] if p.startswith(DATA_DIR)]
    assert opened_data == [], opened_data
    assert any(p.endswith("creditscope_xgb_pipeline.joblib") for p in _RECORD["opened"])


def test_api_source_never_references_test_csv():
    api_dir = C.PROJECT_ROOT / "src" / "creditscope" / "api"
    for f in api_dir.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert "test.csv" not in text.replace("test_predictions.csv", ""), f.name
        assert "train_full" not in text, f.name


def test_asset_manifest_matches_files():
    manifest = json.loads(C.ASSET_MANIFEST_PATH.read_bytes())
    for name, expected in manifest["files"].items():
        assert sha(C.ASSET_DIR / name) == expected


def test_historical_artifacts_unchanged(client):
    for path, expected in HISTORICAL.items():
        assert sha(path) == expected, path.name
