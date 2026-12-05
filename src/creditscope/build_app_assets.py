"""Step 8 (Phase 1): build the app's derived, read-only metadata. Run once from the project root:

    python -m creditscope.build_app_assets            # refuses to overwrite existing assets
    python -m creditscope.build_app_assets --force    # rebuild (deterministic content)

Outputs (new folder app_assets/, separate from every historical artifact):
- input_ranges.json           min/max and observed codes of the 22 inputs, from the 4,000 FIT rows only
- example_customers.json      the 5 Step 5 example customers (22 inputs only), verified against the
                              Step 5 report before being written
- test_prediction_summary.json aggregated chart data (probability histogram, ROC and PR curve
                              points) from data/processed/test_predictions.csv ONLY
- manifest.json               SHA-256 of the exact bytes written for each file above

Safety rules:
- data/processed/test.csv is never opened: an audit hook blocks it for the whole process.
- Every input file is verified by its full SHA-256; the bytes hashed are the bytes parsed.
- Nothing is written unless every check passes. Nothing historical is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from creditscope.api import constants as C

_FORBIDDEN = os.path.normcase(os.path.abspath(C.PROJECT_ROOT / "data" / "processed" / "test.csv"))


def _block_test_csv(event: str, args: tuple) -> None:
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        except (TypeError, ValueError):
            return
        if path == _FORBIDDEN:
            raise PermissionError("Access to data/processed/test.csv is blocked in Step 8.")


def install_guard() -> None:
    sys.addaudithook(_block_test_csv)  # cannot be removed for the rest of the process


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_verified(path, expected_sha: str) -> bytes:
    data = path.read_bytes()
    actual = sha256_bytes(data)
    if actual != expected_sha:
        raise SystemExit(f"Fingerprint mismatch for {path.name}: expected {expected_sha}, got {actual}")
    return data


# ------------------------------------------------------------------------------- 1. ranges
def build_input_ranges(fit: pd.DataFrame) -> dict:
    from creditscope.features import NUMERIC_COLS, PAY_COLS, RAW_INPUT_COLS

    fields = {}
    for col in RAW_INPUT_COLS:
        s = fit[col]
        if col in NUMERIC_COLS:
            fields[col] = {"kind": "numeric", "min": int(s.min()), "max": int(s.max())}
        else:
            counts = s.value_counts().sort_index()
            fields[col] = {"kind": "code", "observed_codes": {str(int(k)): int(v) for k, v in counts.items()}}
    assert set(fields) == set(RAW_INPUT_COLS) and all(c in fields for c in PAY_COLS)
    return {
        "description": ("Range of each model input in the 4,000 rows the model was fitted on. "
                        "Values outside these ranges are allowed but trigger a warning: the model "
                        "has not seen such values, so its output there is extrapolation."),
        "source": "data/processed/train_sample_5000.csv -> train.validation_split -> fit partition",
        "source_sha256": C.SAMPLE_SHA256,
        "rows": int(len(fit)),
        "test_data_used": False,
        "fields": fields,
    }


# ----------------------------------------------------------------------------- 2. examples
_SECTION = re.compile(r"^### Customer ID (\d+) - .*?$(.*?)(?=^### |^## )", re.M | re.S)


def parse_step5_examples(report: str) -> dict[int, dict]:
    out = {}
    for m in _SECTION.finditer(report):
        cid, body = int(m.group(1)), m.group(2)
        prob = re.search(r"Predicted default probability \*\*([0-9.]+)\*\*", body).group(1)
        logodds = re.search(r"final log-odds ([+-]?[0-9.]+)\.", body).group(1)
        raised_block = body.split("Factors that **raised**")[1].split("Factors that **lowered**")[0]
        lowered_block = body.split("Factors that **lowered**")[1]
        lines = lambda block: [ln[2:].strip() for ln in block.splitlines() if ln.startswith("- ")]
        out[cid] = {"probability_text": prob, "logodds_text": logodds,
                    "raised": lines(raised_block), "lowered": lines(lowered_block)}
    return out


def build_examples(val: pd.DataFrame) -> dict:
    from creditscope import explain as E
    from creditscope.api.service import ModelService
    from creditscope.features import ID_COL, RAW_INPUT_COLS

    report_bytes = read_verified(C.STEP5_REPORT_PATH, C.STEP5_REPORT_SHA256)
    recorded = parse_step5_examples(report_bytes.decode("utf-8"))
    if sorted(recorded) != sorted(C.STEP5_EXAMPLE_IDS):
        raise SystemExit(f"Step 5 report examples {sorted(recorded)} != expected {sorted(C.STEP5_EXAMPLE_IDS)}")

    # Batch reference: the exact Step 5 computation on the 1,000 validation rows (nothing written).
    batch = E.run(write_outputs=False)
    if not batch["artifact_unchanged"]:
        raise SystemExit("Model artifact changed during the Step 5 recomputation")
    batch_ids = batch["val"][ID_COL].to_numpy()

    # Verifies model fingerprint, threshold and 95-tree behaviour; no assets exist yet.
    service = ModelService(ranges_path=None, examples_path=None)
    customers = []
    for cid in C.STEP5_EXAMPLE_IDS:
        row = val.loc[val[ID_COL] == cid]
        if len(row) != 1:
            raise SystemExit(f"Example ID {cid} not found exactly once in the validation rows")
        inputs = {c: int(row.iloc[0][c]) for c in RAW_INPUT_COLS}
        res = service.predict(inputs)
        rec = recorded[cid]

        # (a) Against the Step 5 REPORT text (the historical artifact).
        problems = []
        if f"{res['probability']:.3f}" != rec["probability_text"]:
            problems.append(f"probability {res['probability']:.3f} != report {rec['probability_text']}")
        if f"{res['logodds']:+.3f}" != rec["logodds_text"]:
            problems.append(f"log-odds {res['logodds']:+.3f} != report {rec['logodds_text']}")
        if [r["description"] for r in res["raised"]] != rec["raised"]:
            problems.append(f"raised lines differ: {[r['description'] for r in res['raised']]} vs {rec['raised']}")
        if [r["description"] for r in res["lowered"]] != rec["lowered"]:
            problems.append(f"lowered lines differ: {[r['description'] for r in res['lowered']]} vs {rec['lowered']}")

        # (b) Against the full-precision Step 5 batch computation.
        i = int(np.flatnonzero(batch_ids == cid)[0])
        batch_shap = batch["grouped"].iloc[i]
        max_shap_diff = max(abs(c["shap"] - float(batch_shap[c["feature"]])) for c in res["contributions"])
        prob_diff = abs(res["probability"] - float(batch["p"][i]))
        if max_shap_diff > E.TOL_LOGODDS:
            problems.append(f"SHAP differs from Step 5 batch by {max_shap_diff:.2e}")
        if prob_diff > E.TOL_PROB:
            problems.append(f"probability differs from Step 5 batch by {prob_diff:.2e}")
        if problems:
            raise SystemExit(f"Example ID {cid} failed verification - nothing written:\n  " + "\n  ".join(problems))

        customers.append({
            "id": cid,
            "label": f"Customer ID {cid} (Step 5 example)",
            "inputs": inputs,
            "step5_recorded": rec,
            "verified": {
                "probability": res["probability"],
                "logodds": res["logodds"],
                "flagged_at_frozen_threshold": res["flagged"],
                "shap": {c["feature"]: c["shap"] for c in res["contributions"]},
                "max_abs_shap_diff_vs_step5_batch": max_shap_diff,
                "abs_probability_diff_vs_step5_batch": prob_diff,
            },
        })
        print(f"[PASS] example ID {cid}: p={res['probability']:.6f} (report {rec['probability_text']}), "
              f"{len(rec['raised'])}+{len(rec['lowered'])} report lines identical, "
              f"max SHAP diff vs Step 5 batch {max_shap_diff:.1e}, flagged={res['flagged']}")

    return {
        "description": ("The five validation customers explained in the Step 5 SHAP report "
                        "(reports/step5_shap_report.md, section 5). Records from the public UCI "
                        "dataset; only the 22 model inputs are included (no SEX, no outcome)."),
        "source": "data/processed/train_sample_5000.csv -> train.validation_split -> validation partition",
        "source_sha256": C.SAMPLE_SHA256,
        "step5_report_sha256": C.STEP5_REPORT_SHA256,
        "verification": ("Each customer's probability, final log-odds and every listed SHAP line "
                         "reproduce the Step 5 report text exactly, and all 22 SHAP values match the "
                         "full-precision Step 5 computation within 1e-4 log-odds."),
        "customers": customers,
    }


# ------------------------------------------------------------------------ 3. visualization
def _thin(x: np.ndarray, n: int = 200) -> np.ndarray:
    """Indices of REAL curve points closest to n evenly spaced x positions (no interpolation)."""
    grid = np.linspace(float(x.min()), float(x.max()), n)
    idx = {int(np.argmin(np.abs(x - g))) for g in grid} | {0, len(x) - 1}
    return np.array(sorted(idx))


def _curve_block(y: np.ndarray, p: np.ndarray, model: str, recorded: dict, tol: float,
                 thresholds: dict) -> dict:
    from creditscope.train import threshold_metrics

    auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
    for name, got in (("roc_auc", auc), ("pr_auc", ap)):
        if abs(got - recorded["metrics"][name]) > tol:
            raise SystemExit(f"{model} {name} {got} != Step 6 recorded {recorded['metrics'][name]}")

    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    ri, pi = _thin(fpr), _thin(recall)

    operating = []
    for key, t in thresholds.items():
        tm = threshold_metrics(y, p, t)
        if tm["confusion"] != recorded["thresholds"][key]["confusion"]:
            raise SystemExit(f"{model} confusion at {t} != Step 6 recorded")
        c = tm["confusion"]
        operating.append({"name": key, "threshold": t,
                          "fpr": c["fp"] / (c["fp"] + c["tn"]), "tpr": c["tp"] / (c["tp"] + c["fn"]),
                          "precision": c["tp"] / (c["tp"] + c["fp"]), "confusion": c})
    return {
        "roc_auc": auc, "pr_auc": ap,
        "roc": {"points_full": int(len(fpr)), "points_shown": int(len(ri)),
                "fpr": fpr[ri].tolist(), "tpr": tpr[ri].tolist()},
        "pr": {"points_full": int(len(recall)), "points_shown": int(len(pi)),
               "recall": recall[pi].tolist(), "precision": precision[pi].tolist()},
        "operating_points": operating,
    }


def build_visualization() -> dict:
    from creditscope.features import TARGET

    step6 = json.loads(read_verified(C.STEP6_METRICS_PATH, C.STEP6_METRICS_SHA256))
    if step6["threshold_xgb_full_precision"] != C.XGB_THRESHOLD or \
       step6["threshold_lr_full_precision"] != C.LR_THRESHOLD:
        raise SystemExit("Thresholds differ from the Step 6 record")

    data = read_verified(C.PREDICTIONS_PATH, C.PREDICTIONS_SHA256)   # the bytes hashed are parsed
    df = pd.read_csv(io.BytesIO(data))
    if len(df) != step6["n_test"] or int(df[TARGET].sum()) != step6["n_test_pos"]:
        raise SystemExit("Row/default counts differ from the Step 6 record")
    y = df[TARGET].to_numpy().astype(int)
    p_xgb = df["p_xgb"].to_numpy().astype("float32")          # model's native precision (as Step 6/7)
    p_lr = df["p_logreg"].to_numpy().astype("float64")

    xgb_block = _curve_block(y, p_xgb, "XGBoost", step6["xgb"], 1e-9,
                             {"selected": C.XGB_THRESHOLD, "0.5": C.COMPARISON_THRESHOLD})
    lr_block = _curve_block(y, p_lr, "Logistic regression", step6["lr"], 1e-6,
                            {"selected": C.LR_THRESHOLD, "0.5": C.COMPARISON_THRESHOLD})

    edges = np.round(np.linspace(0.0, 1.0, 21), 2)
    h_neg, _ = np.histogram(p_xgb[y == 0], bins=edges)
    h_pos, _ = np.histogram(p_xgb[y == 1], bins=edges)
    hist = [{"bin_start": float(edges[i]), "bin_end": float(edges[i + 1]),
             "non_default": int(h_neg[i]), "default": int(h_pos[i]), "total": int(h_neg[i] + h_pos[i])}
            for i in range(len(edges) - 1)]
    assert sum(b["total"] for b in hist) == len(df)
    flagged = int((p_xgb >= C.XGB_THRESHOLD).sum())
    sel = step6["xgb"]["thresholds"]["selected"]["confusion"]
    assert flagged == sel["tp"] + sel["fp"]

    return {
        "title": "Predicted default probability distribution - XGBoost, held-out test set",
        "data_source": ("data/processed/test_predictions.csv: the predictions saved by the Step 6 "
                        "one-time test evaluation (6,000 held-out customers). The raw test file was "
                        "not opened. Aggregated counts and curve points only; no customer rows."),
        "source_sha256": C.PREDICTIONS_SHA256,
        "n": int(len(df)), "n_default": int(y.sum()),
        "consistency_checks": ("ROC-AUC and PR-AUC recomputed from these predictions equal the Step 6 "
                               "recorded values (XGBoost within 1e-9, logistic regression within 1e-6), "
                               "and all 4 confusion matrices equal the Step 6 records exactly."),
        "histogram": {"model": "XGBoost", "bin_width": 0.05, "bins": hist,
                      "threshold": C.XGB_THRESHOLD, "flagged_at_threshold": flagged},
        "curves_note": ("Curves show a subset of the real curve points (no interpolation) for display; "
                        "AUC values are computed from all points."),
        "xgboost": xgb_block,
        "logistic_regression": lr_block,
    }


# ---------------------------------------------------------------------------------- main
def _dump(obj: dict) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite existing app assets")
    args = parser.parse_args()
    install_guard()

    targets = [C.INPUT_RANGES_PATH, C.EXAMPLES_PATH, C.VISUALIZATION_PATH, C.ASSET_MANIFEST_PATH]
    existing = [p.name for p in targets if p.exists()]
    if existing and not args.force:
        raise SystemExit(f"Assets already exist ({existing}); use --force to rebuild.")

    from creditscope.features import TARGET
    from creditscope.train import METADATA_PATH, validation_split

    meta = json.loads(read_verified(METADATA_PATH, C.METADATA_SHA256))
    sample = pd.read_csv(io.BytesIO(read_verified(C.PROJECT_ROOT / "data" / "processed" /
                                                  "train_sample_5000.csv", C.SAMPLE_SHA256)))
    fit, val = validation_split(sample)
    if len(fit) != meta["fit_rows"] or len(val) != meta["validation_rows"]:
        raise SystemExit(f"Fit/validation sizes {len(fit)}/{len(val)} differ from model metadata")
    print(f"[PASS] sample fingerprint; fit rows {len(fit)} ({int(fit[TARGET].sum())} defaults), "
          f"validation rows {len(val)}")

    ranges = build_input_ranges(fit)
    print("[PASS] input ranges from the 4,000 fit rows")
    examples = build_examples(val)
    viz = build_visualization()
    print(f"[PASS] visualization summary: XGB AUC {viz['xgboost']['roc_auc']:.10f}, "
          f"PR-AUC {viz['xgboost']['pr_auc']:.10f}; 4 confusion matrices equal Step 6")

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    C.ASSET_DIR.mkdir(exist_ok=True)
    manifest = {"generated_utc": generated, "generator": "python -m creditscope.build_app_assets",
                "files": {}}
    for path, obj in ((C.INPUT_RANGES_PATH, ranges), (C.EXAMPLES_PATH, examples),
                      (C.VISUALIZATION_PATH, viz)):
        obj = {"generated_utc": generated, **obj}
        data = _dump(obj)
        path.write_bytes(data)                        # binary: the bytes hashed are the bytes written
        if sha256_bytes(path.read_bytes()) != sha256_bytes(data):
            raise SystemExit(f"Write verification failed for {path.name}")
        manifest["files"][path.name] = sha256_bytes(data)
    C.ASSET_MANIFEST_PATH.write_bytes(_dump(manifest))
    for name, sha in manifest["files"].items():
        print(f"wrote app_assets/{name}  sha256 {sha}")


if __name__ == "__main__":
    main()
