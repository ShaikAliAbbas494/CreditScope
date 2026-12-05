"""Read-only catalogue of the historical reports and figures the app may serve.

Only the files listed here can ever be returned. Requests are resolved by looking the requested
NAME up in these dictionaries; a request string is never joined onto a filesystem path, so
'../', encoded separators or absolute paths cannot reach any other file. The data/ folder is
not referenced at all.
"""

from __future__ import annotations

from pathlib import Path

from creditscope.api import constants as C

REPORTS: dict[str, dict] = {
    "step4-validation": {"title": "Step 4 - Validation report", "file": "step4_validation_report.md"},
    "step5-shap": {"title": "Step 5 - SHAP explanation report", "file": "step5_shap_report.md"},
    "step6-test": {"title": "Step 6 - Final holdout test report", "file": "step6_test_report.md"},
    "step7-fairness": {"title": "Step 7 - Fairness audit report", "file": "step7_fairness_report.md"},
    "step7-provenance": {"title": "Step 7 - Provenance note", "file": "step7_provenance.md"},
    "step8-figure-provenance": {"title": "Step 8 - Figure provenance note", "file": "step8_figure_provenance.md"},
}

FIGURES: dict[str, dict] = {
    "shap_summary_bar_grouped.png": {"title": "SHAP global importance (22 inputs)", "step": 5},
    "shap_beeswarm_grouped.png": {"title": "SHAP beeswarm (22 inputs)", "step": 5},
    "shap_summary_bar_engineered.png": {"title": "SHAP global importance (engineered features)", "step": 5},
    "shap_beeswarm_engineered.png": {"title": "SHAP beeswarm (engineered features)", "step": 5},
    "shap_waterfall_ID2561.png": {"title": "SHAP waterfall - customer ID 2561", "step": 5},
    "shap_waterfall_ID20722.png": {"title": "SHAP waterfall - customer ID 20722", "step": 5},
    "shap_waterfall_ID23360.png": {"title": "SHAP waterfall - customer ID 23360", "step": 5},
    "shap_waterfall_ID11421.png": {"title": "SHAP waterfall - customer ID 11421", "step": 5},
    "shap_waterfall_ID25985.png": {"title": "SHAP waterfall - customer ID 25985", "step": 5},
    "step6_roc_pr_test.png": {"title": "ROC and precision-recall curves (test)", "step": 6},
    "step6_calibration_test.png": {"title": "Calibration (test)", "step": 6},
    "step7_sex.png": {"title": "Group metrics by SEX", "step": 7},
    "step7_age.png": {"title": "Group metrics by AGE", "step": 7},
    "step7_marriage.png": {"title": "Group metrics by MARRIAGE", "step": 7},
    "step7_education.png": {"title": "Group metrics by EDUCATION", "step": 7},
    "step7_group_calibration.png": {"title": "Calibration by group", "step": 7},
}


def report_path(report_id: str) -> Path | None:
    entry = REPORTS.get(report_id)
    return C.REPORTS_DIR / entry["file"] if entry else None


def figure_path(name: str) -> Path | None:
    return C.FIGURES_DIR / name if name in FIGURES else None


def missing_files() -> list[str]:
    paths = [C.REPORTS_DIR / r["file"] for r in REPORTS.values()] + [C.FIGURES_DIR / f for f in FIGURES]
    return [p.name for p in paths if not p.is_file()]
