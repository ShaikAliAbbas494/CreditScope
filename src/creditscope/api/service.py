"""ModelService: load the existing model once, verify it, and produce predictions + SHAP explanations.

Nothing here trains, tunes or writes anything. Startup refuses to continue unless:
1. the model file's full SHA-256 equals constants.MODEL_SHA256 (the verified bytes are the bytes loaded);
2. the frozen threshold recorded by Step 6 equals 0.22131194174289703 exactly;
3. the booster stores 145 trees, predictions use 95, and the in-memory 95-tree copy used for SHAP
   reproduces pipeline.predict_proba;
4. (when example customers are loaded) every example still reproduces its verified Step 5 values.

Every prediction's explanation passes the Step 5 checks (log-odds additivity, probability
reconstruction, agreement with XGBoost's native SHAP) or the request fails: no unverified output.
Customer inputs are never logged or stored.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from creditscope import explain as E
from creditscope.api import constants as C
from creditscope.features import (EDUCATION_MAP, MARRIAGE_MAP, NUMERIC_COLS, PAY_COLS,
                                  RAW_INPUT_COLS)

log = logging.getLogger("creditscope.api")
TOP_LISTED = 5  # same as the Step 5 report


class IntegrityError(RuntimeError):
    """A verified artifact does not match its expected fingerprint or recorded value."""


class ExplanationVerificationError(RuntimeError):
    """A SHAP explanation failed the additivity/probability checks; no result is returned."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_verified(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    actual = _sha256(data)
    if actual != expected:
        raise IntegrityError(f"{path.name}: SHA-256 {actual} does not match expected {expected}")
    return data


def _load_asset(path: Path) -> dict:
    """Load an app asset after checking it against the manifest written by build_app_assets."""
    manifest = json.loads(C.ASSET_MANIFEST_PATH.read_bytes())
    expected = manifest["files"].get(path.name)
    if expected is None:
        raise IntegrityError(f"{path.name} is not listed in app_assets/manifest.json")
    return json.loads(read_verified(path, expected))


class ModelService:
    def __init__(self, ranges_path: Path | None = C.INPUT_RANGES_PATH,
                 examples_path: Path | None = C.EXAMPLES_PATH) -> None:
        # 1. Model: hash the exact bytes, then load THOSE bytes (no second read).
        model_bytes = read_verified(C.MODEL_PATH, C.MODEL_SHA256)
        self.pipeline = joblib.load(io.BytesIO(model_bytes))
        self.model_sha256 = C.MODEL_SHA256

        # 2. Frozen threshold from the Step 6 record (verified file).
        step6 = json.loads(read_verified(C.STEP6_METRICS_PATH, C.STEP6_METRICS_SHA256))
        recorded = step6["threshold_xgb_full_precision"]
        if recorded != C.XGB_THRESHOLD or step6["t_xgb_repr"] != repr(C.XGB_THRESHOLD):
            raise IntegrityError(f"Step 6 threshold {recorded!r} != {C.XGB_THRESHOLD!r}")
        if step6["n_used"] != C.TREES_USED:
            raise IntegrityError(f"Step 6 recorded {step6['n_used']} trees, expected {C.TREES_USED}")
        self.threshold = C.XGB_THRESHOLD

        # 3. 95-tree behaviour.
        self.booster, n_used, n_stored = E.best_iteration_booster(self.pipeline)
        if (n_used, n_stored) != (C.TREES_USED, C.TREES_STORED):
            raise IntegrityError(f"Trees used/stored {n_used}/{n_stored} != {C.TREES_USED}/{C.TREES_STORED}")
        self.trees_used, self.trees_stored = n_used, n_stored

        self.ranges = _load_asset(ranges_path)["fields"] if ranges_path else None
        self.examples = _load_asset(examples_path) if examples_path else None
        self.startup_checks = self._self_check()
        log.info("Model service ready: sha256 %s, %d/%d trees, threshold %r",
                 self.model_sha256, n_used, n_stored, self.threshold)

    # ------------------------------------------------------------------ startup self-check
    def _self_check(self) -> dict:
        checks = {"model_sha256_verified": True, "threshold_verified": True,
                  "trees_used": self.trees_used, "trees_stored": self.trees_stored}
        if self.examples is None:
            checks["examples_verified"] = None
            return checks
        rows = pd.DataFrame([c["inputs"] for c in self.examples["customers"]])[RAW_INPUT_COLS]
        eq = E.verify_model_equivalence(self.pipeline, self.booster, rows)
        if not (eq["copy_matches_pipeline"] and eq["all_trees_differ_from_pipeline"]):
            raise IntegrityError(f"95-tree copy does not reproduce the pipeline: {eq}")
        checks["tree_copy_max_abs_prob_diff"] = eq["max_abs_diff_prob_copy_vs_pipeline"]
        for cust in self.examples["customers"]:
            res = self.predict(cust["inputs"])
            ref, rec = cust["verified"], cust["step5_recorded"]
            ok = (abs(res["probability"] - ref["probability"]) <= E.TOL_PROB
                  and f"{res['probability']:.3f}" == rec["probability_text"]
                  and [r["description"] for r in res["raised"]] == rec["raised"]
                  and [r["description"] for r in res["lowered"]] == rec["lowered"]
                  and max(abs(c["shap"] - ref["shap"][c["feature"]]) for c in res["contributions"])
                  <= E.TOL_LOGODDS)
            if not ok:
                raise IntegrityError(f"Example customer {cust['id']} no longer reproduces Step 5")
        checks["examples_verified"] = len(self.examples["customers"])
        return checks

    # ------------------------------------------------------------------ warnings
    def range_warnings(self, inputs: dict) -> list[dict]:
        if self.ranges is None:
            return []
        out = []
        for col in RAW_INPUT_COLS:
            r, v = self.ranges[col], inputs[col]
            if r["kind"] == "numeric" and not (r["min"] <= v <= r["max"]):
                out.append({"field": col, "value": v,
                            "message": (f"{col} = {v:,} is outside the range seen in the 4,000 training "
                                        f"rows ({r['min']:,} to {r['max']:,}). The model has not seen "
                                        f"such values; its estimate is an extrapolation.")})
            elif r["kind"] == "code" and str(int(v)) not in r["observed_codes"]:
                out.append({"field": col, "value": v,
                            "message": (f"{col} code {v} never appears in the 4,000 training rows. "
                                        f"The model has not learned anything about it.")})
        return out

    # ------------------------------------------------------------------ prediction
    def predict(self, inputs: dict) -> dict:
        """Probability from pipeline.predict_proba (as Step 6) + verified SHAP from the 95-tree copy."""
        X_raw = pd.DataFrame([{c: inputs[c] for c in RAW_INPUT_COLS}])[RAW_INPUT_COLS]
        p_pipeline = self.pipeline.predict_proba(X_raw)[:, 1]
        X_feat = self.pipeline.named_steps["features"].transform(X_raw)
        values, base = E.compute_shap(self.booster, X_feat)
        check = E.verify_shap(self.booster, X_feat, values, base, p_pipeline)
        if not (check["additivity_ok"] and check["probability_ok"] and check["native_agreement_ok"]):
            raise ExplanationVerificationError("SHAP explanation failed verification")

        grouped = E.group_to_raw_features(values).iloc[0]
        probability = float(p_pipeline[0])
        logodds = float(base + grouped.sum())
        contributions = [{"feature": f, "value": inputs[f], "shap": float(grouped[f]),
                          "description": E.describe_contribution(f, inputs[f], float(grouped[f]))}
                         for f in RAW_INPUT_COLS]
        order = sorted(contributions, key=lambda c: abs(c["shap"]), reverse=True)
        raised = [c for c in order if c["shap"] >= E.MIN_LISTED_SHAP][:TOP_LISTED]
        lowered = [c for c in order if c["shap"] <= -E.MIN_LISTED_SHAP][:TOP_LISTED]
        return {
            "probability": probability,
            "threshold": self.threshold,
            "flagged": bool(probability >= self.threshold),
            "base_value_logodds": float(base),
            "base_value_probability": float(E.sigmoid(base)),
            "logodds": logodds,
            "contributions": contributions,
            "raised": raised,
            "lowered": lowered,
            "warnings": self.range_warnings(inputs),
            "verification": {
                "additivity_error_logodds": check["max_abs_additivity_error_logodds"],
                "probability_error": check["max_abs_prob_error_vs_pipeline"],
                "native_shap_max_diff": check["max_abs_diff_vs_xgboost_native_shap"],
                "tolerance_logodds": E.TOL_LOGODDS,
                "tolerance_probability": E.TOL_PROB,
                "passed": True,
            },
        }

    # ------------------------------------------------------------------ info
    def field_info(self) -> list[dict]:
        """Form metadata: label, section, allowed values, code meanings and training range."""
        from creditscope.api.schemas import FIELD_SPECS
        out = []
        for name in RAW_INPUT_COLS:
            spec = dict(FIELD_SPECS[name])
            spec["name"] = name
            spec["training_range"] = self.ranges[name] if self.ranges else None
            out.append(spec)
        return out


def code_label(field: str, code: int) -> str:
    """Human label for a categorical code (same meanings as docs/DATASET.md and the Step 5 wording)."""
    if field in PAY_COLS:
        if code == -1:
            return "-1: paid duly"
        if code in (-2, 0):
            return f"{code}: undocumented code"
        if code == 9:
            return "9: nine or more months late"
        return f"{code}: {code} month{'s' if code > 1 else ''} late"
    if field == "EDUCATION":
        name = EDUCATION_MAP[code]
        return f"{code}: {'undocumented code' if name == 'undocumented' else name.replace('_', ' ')}"
    if field == "MARRIAGE":
        name = MARRIAGE_MAP[code]
        return f"{code}: {'undocumented code' if name == 'undocumented' else name}"
    raise ValueError(field)


assert set(NUMERIC_COLS) | set(PAY_COLS) | {"EDUCATION", "MARRIAGE"} == set(RAW_INPUT_COLS)
assert np.isfinite(C.XGB_THRESHOLD)
