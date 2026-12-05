"""Fixed values the app must preserve. Every fingerprint is the FULL 64-character SHA-256.

These describe historical artifacts that the app only READS. If any of them changes, the app
refuses to start instead of serving a different model or different recorded results.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# --- Model (Step 4) -------------------------------------------------------------------------
MODEL_PATH = PROJECT_ROOT / "models" / "creditscope_xgb_pipeline.joblib"
MODEL_SHA256 = "4575557042f07cfdab07fe3d54aa30f72f758c03fe824f2b3119fdabdeed1583"
METADATA_PATH = PROJECT_ROOT / "models" / "creditscope_xgb_metadata.json"
METADATA_SHA256 = "d6870312534bc7484e11ebcc6ffd69c00d41a05c8663a29d1f55684adcaf76e5"
TREES_STORED = 145          # trees saved in the booster
TREES_USED = 95             # best_iteration (94) + 1: the trees every prediction uses

# --- Frozen decision threshold (selected on validation in Step 4, recorded by Step 6) ------
XGB_THRESHOLD = 0.22131194174289703
LR_THRESHOLD = 0.33454975054156566     # shown in reports only; the LR model is not served
COMPARISON_THRESHOLD = 0.5             # comparison only, never used for decisions

# --- Historical results (read-only) --------------------------------------------------------
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
STEP6_METRICS_PATH = REPORTS_DIR / "step6_test_metrics.json"
STEP6_METRICS_SHA256 = "b7b51bca1871c8e0460212c104b3558720a276a42cb3e7965b091413a35e7002"
STEP7_METRICS_PATH = REPORTS_DIR / "step7_fairness_metrics.json"
STEP7_METRICS_SHA256 = "a5c8cabfeb4bd2e6442cc92562b00a0eb899ef85ea2609e84b1b9ceb8697d5bf"
STEP5_REPORT_PATH = REPORTS_DIR / "step5_shap_report.md"
STEP5_REPORT_SHA256 = "99a83255920c25ce850000d901a22ea3f1161547d71a9742fba8ef29f9e232c8"

# --- Approved inputs for the derived app assets (used ONLY by build_app_assets) -------------
SAMPLE_SHA256 = "6f99c00c441d4f506949867a00ce116105432138639ebf7420161768eb7b2d53"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "test_predictions.csv"
PREDICTIONS_SHA256 = "e6b9072ea6227d43bcfbf2c015c86a3c2966ff720d71d312dfd76f616d61d68e"

# --- Derived app assets (new in Step 8, separate from all historical artifacts) -------------
ASSET_DIR = PROJECT_ROOT / "app_assets"
INPUT_RANGES_PATH = ASSET_DIR / "input_ranges.json"
EXAMPLES_PATH = ASSET_DIR / "example_customers.json"
VISUALIZATION_PATH = ASSET_DIR / "test_prediction_summary.json"
ASSET_MANIFEST_PATH = ASSET_DIR / "manifest.json"

STEP5_EXAMPLE_IDS = (2561, 20722, 23360, 11421, 25985)

DISCLAIMER = ("Educational prototype trained on a public 2005 Taiwanese dataset. It is not a lending "
              "decision, not a credit score, and not validated for any real-world use. SHAP values "
              "describe how this model uses its inputs; they do not show causes.")
