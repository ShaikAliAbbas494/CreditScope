"""Step 6: one-time final evaluation on the held-out test partition.

Run from the project root:
    python -m creditscope.evaluate                      # REAL run - uses the test partition ONCE
    python -m creditscope.evaluate --rehearsal DIR      # dry run: validation rows stand in for test,
                                                        # all outputs go to DIR, test file never opened

Order of operations (real run):
  Phase A  preflight()              - verify frozen models/thresholds; test file NOT opened.
  Phase B  write_preregistration()  - write every frozen setting BEFORE any test data is read.
  Phase C  acquire_lock()           - exclusive lock file; a second real run is refused.
           load_test_once()         - single read of the test file; fingerprint/rows/columns checked.
           predictions saved immediately, then metrics, calibration, comparisons, report.
If anything fails after the test file was read, a failure note is written and the run stops.
It must NOT be re-run automatically.

Nothing here trains on, tunes on, or recalibrates with test data. The logistic-regression baseline
is re-fitted on the SAME 4,000 Step 4 fit rows (it was never saved) and must reproduce the Step 4
validation metrics before the test file is touched. Calibration slope/intercept are descriptive
diagnostics only; they are never applied to either model.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import traceback
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

from creditscope.explain import best_iteration_booster, load_pipeline, verify_model_equivalence
from creditscope.features import ID_COL, RAW_INPUT_COLS, TARGET, engineer_features
from creditscope.train import (METADATA_PATH, MODEL_PATH, SAMPLE_PATH, best_f1_threshold,
                               build_logreg, calibration_table, load_sample, score_model,
                               threshold_metrics, validation_split)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
TEST_PATH = PROCESSED / "test.csv"
TRAIN_FULL_PATH = PROCESSED / "train_full.csv"
REPORTS = PROJECT_ROOT / "reports"

# ---------------------------------------------------------------- frozen expectations
EXPECTED_SHA256 = {
    "model": "4575557042f07cfdab07fe3d54aa30f72f758c03fe824f2b3119fdabdeed1583",
    "metadata": "d6870312534bc7484e11ebcc6ffd69c00d41a05c8663a29d1f55684adcaf76e5",
    "train_sample_5000": "6f99c00c441d4f506949867a00ce116105432138639ebf7420161768eb7b2d53",
    "train_full": "95504013156321dfd24d273d1b1c5e0892ee7f79debdc235ae0adadd3eadce67",
    "test": "c5bb6405e93c775f7e4d3e5f8055872b0f59613c5b582bd239b8e67d73c9856a",  # split_report.md
}
EXPECTED_TEST_ROWS = 6000
EXPECTED_TREES_USED, EXPECTED_TREES_STORED = 95, 145
STEP4_XGB_THRESHOLD_ROUNDED = 0.2213
STEP4_LR_THRESHOLD_ROUNDED = 0.3345
STEP4_LR_VALIDATION = {"roc_auc": 0.7374229636556904, "pr_auc": 0.530521765293838,
                       "ks": 0.36381484557879634, "brier": 0.14122016937021858,
                       "log_loss": 0.4526860293861861}
REPRO_TOL = 1e-8
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42
METRICS = ["roc_auc", "pr_auc", "ks", "brier", "log_loss"]
HIGHER_IS_BETTER = {"roc_auc": True, "pr_auc": True, "ks": True, "brier": False, "log_loss": False}
CONTEXT_THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]


class PreflightError(SystemExit):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


class Outputs:
    """All output locations. Real run -> project folders; rehearsal -> a separate directory."""

    def __init__(self, rehearsal_dir: Path | None = None):
        self.rehearsal = rehearsal_dir is not None
        base_reports = Path(rehearsal_dir) if self.rehearsal else REPORTS
        base_data = Path(rehearsal_dir) if self.rehearsal else PROCESSED
        self.prereg = base_reports / "step6_preregistration.json"
        self.lock = base_reports / "step6.lock"
        self.failure = base_reports / "step6_FAILED.txt"
        self.metrics = base_reports / "step6_test_metrics.json"
        self.report = base_reports / "step6_test_report.md"
        self.figures = base_reports / "figures"
        self.predictions = base_data / "test_predictions.csv"


# ================================================================ Phase A: preflight
def recompute_xgb_threshold(y_val, p_val) -> float:
    """Exact Step 4 threshold, recomputed with the Step 4 function on validation predictions."""
    return best_f1_threshold(y_val, p_val)


def reproduce_logreg_baseline(fit: pd.DataFrame):
    """Step 4 methodology: build_logreg() fitted on the same 4,000 fit rows."""
    return build_logreg().fit(fit[RAW_INPUT_COLS], fit[TARGET])


def preflight(require_no_lock: bool = True, outputs: Outputs | None = None) -> dict:
    """Phase A. Never opens the test file. Raises PreflightError if any check fails."""
    outputs = outputs or Outputs()
    checks: list[tuple[str, bool, str]] = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), str(detail)))

    hashes = {"model": sha256_file(MODEL_PATH), "metadata": sha256_file(METADATA_PATH),
              "train_sample_5000": sha256_file(SAMPLE_PATH)}
    train_full_bytes = TRAIN_FULL_PATH.read_bytes()
    hashes["train_full"] = sha256_bytes(train_full_bytes)
    for k, v in hashes.items():
        check(f"fingerprint {k} unchanged", v == EXPECTED_SHA256[k], v[:16])
    if require_no_lock:
        check("no previous final evaluation (lock file absent)", not outputs.lock.exists(), outputs.lock.name)
    check("test file present (existence only, not opened)", TEST_PATH.exists())

    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    sample = load_sample()
    fit, val = validation_split(sample)
    y_val = val[TARGET].to_numpy()

    pipeline = load_pipeline()
    booster, n_used, n_stored = best_iteration_booster(pipeline)
    check("pipeline uses 95 trees; 145 stored", (n_used, n_stored) == (EXPECTED_TREES_USED, EXPECTED_TREES_STORED),
          f"{n_used}/{n_stored}")
    eq = verify_model_equivalence(pipeline, booster, val[RAW_INPUT_COLS])
    check("95-tree copy reproduces pipeline on validation; 145 trees differ",
          eq["copy_matches_pipeline"] and eq["all_trees_differ_from_pipeline"],
          f"max diff {eq['max_abs_diff_prob_copy_vs_pipeline']:.1e}")

    p_val_xgb = pipeline.predict_proba(val[RAW_INPUT_COLS])[:, 1]
    xgb_val = score_model(y_val, p_val_xgb)
    check("XGBoost validation metrics = Step 4 metadata",
          all(abs(xgb_val[k] - meta["validation_metrics"][k]) < REPRO_TOL for k in METRICS),
          f"roc_auc {xgb_val['roc_auc']:.6f}")

    t_xgb = recompute_xgb_threshold(y_val, p_val_xgb)
    check("XGBoost threshold recomputed; rounds to Step 4 value 0.2213",
          round(t_xgb, 4) == STEP4_XGB_THRESHOLD_ROUNDED == meta["educational_threshold_f1_on_validation"]
          and f"{t_xgb:.6f}" == "0.221312", repr(t_xgb))

    logreg = reproduce_logreg_baseline(fit)
    p_val_lr = logreg.predict_proba(val[RAW_INPUT_COLS])[:, 1]
    lr_val = score_model(y_val, p_val_lr)
    check("logistic regression reproduced on same 4,000 rows = Step 4 validation metrics",
          all(abs(lr_val[k] - STEP4_LR_VALIDATION[k]) < REPRO_TOL for k in METRICS),
          f"roc_auc {lr_val['roc_auc']:.6f}")
    t_lr = best_f1_threshold(y_val, p_val_lr)
    check("LR threshold recomputed; rounds to Step 4 value 0.3345",
          round(t_lr, 4) == STEP4_LR_THRESHOLD_ROUNDED, repr(t_lr))

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if failed:
        raise PreflightError(f"Preflight failed ({len(failed)} checks) - test file NOT opened.")

    train_full = pd.read_csv(io.BytesIO(train_full_bytes))
    return {"checks": checks, "hashes": hashes, "pipeline": pipeline, "booster": booster,
            "logreg": logreg, "t_xgb": t_xgb, "t_lr": t_lr, "val": val, "y_val": y_val,
            "p_val_xgb": p_val_xgb, "p_val_lr": p_val_lr, "xgb_val": xgb_val, "lr_val": lr_val,
            "train_full": train_full, "n_used": n_used, "n_stored": n_stored}


# ================================================================ Phase B / C helpers
def write_preregistration(frozen: dict, outputs: Outputs) -> str:
    prereg = {
        "purpose": "Frozen settings recorded BEFORE the test partition is read (CreditScope Step 6).",
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rehearsal": outputs.rehearsal,
        "fingerprints_sha256": {**frozen["hashes"], "test_expected": EXPECTED_SHA256["test"]},
        "expected_test_rows": EXPECTED_TEST_ROWS,
        "xgboost": {"trees_used": frozen["n_used"], "trees_stored": frozen["n_stored"],
                    "threshold_full_precision": repr(frozen["t_xgb"]),
                    "threshold_source": "best F1 on Step 4 validation predictions (recomputed)"},
        "logistic_regression": {"fit_rows": 4000, "method": "train.build_logreg on Step 4 fit rows",
                                "threshold_full_precision": repr(frozen["t_lr"])},
        "evaluation": {"metrics": METRICS, "xgb_thresholds_reported": [repr(frozen["t_xgb"]), "0.5"],
                       "context_thresholds_not_used_for_selection": CONTEXT_THRESHOLDS,
                       "bootstrap": {"resamples": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED,
                                     "interval": "95% percentile"},
                       "calibration": "10 equal-count bins + Wilson 95% CI + ECE; slope/intercept "
                                      "descriptive only (never applied)",
                       "overlap_check": "engineered 53-feature profiles, test vs train_full (24,000)"},
        "preflight_checks": [{"check": n, "pass": ok, "detail": d} for n, ok, d in frozen["checks"]],
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "pandas": pd.__version__},
    }
    outputs.prereg.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(prereg, indent=2)
    with open(outputs.prereg, "x", encoding="utf-8") as f:  # never overwrite
        f.write(text)
    return sha256_bytes(text.encode("utf-8"))


def acquire_lock(lock_path: Path, info: dict) -> None:
    """Atomic exclusive create: raises FileExistsError if a final evaluation already started."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def load_test_once(path: Path, expected_sha: str, expected_rows: int,
                   expected_columns: list[str]) -> pd.DataFrame:
    """Single read of the file; the bytes that are fingerprinted are the bytes that are parsed."""
    data = path.read_bytes()
    actual = sha256_bytes(data)
    if actual != expected_sha:
        raise RuntimeError(f"Test fingerprint mismatch: {actual} != {expected_sha}")
    df = pd.read_csv(io.BytesIO(data))
    if len(df) != expected_rows:
        raise RuntimeError(f"Test rows {len(df)} != {expected_rows}")
    if list(df.columns) != list(expected_columns):
        raise RuntimeError("Test columns differ from the training partition columns")
    if not df[ID_COL].is_unique:
        raise RuntimeError("Duplicate IDs in test partition")
    return df


# ---------------------------------------------------------------- metrics
def bootstrap_ci(y, p, n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict:
    """95% percentile bootstrap intervals for every metric in METRICS."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in METRICS}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        s = score_model(y[i], p[i])
        for k in METRICS:
            draws[k].append(s[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}


def paired_auc_diff(y, p_a, p_b, n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict:
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    d = np.asarray(d)
    return {"diff": float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)),
            "ci": (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))),
            "share_a_better": float((d > 0).mean())}


def calibration_slope_intercept(y, p, max_iter: int = 100) -> dict:
    """DESCRIPTIVE ONLY: fit logit P(y=1) = a + b * logit(p). Ideal: a = 0, b = 1.
    Newton-Raphson on two parameters; nothing is returned that could recalibrate the model."""
    y = np.asarray(y, dtype="float64")
    pc = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1 - 1e-6)
    x = np.log(pc / (1 - pc))
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])
    for _ in range(max_iter):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        grad = X.T @ (y - mu)
        hess = (X * (mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return {"intercept": float(beta[0]), "slope": float(beta[1]),
            "calibration_in_the_large": float(y.mean() - pc.mean())}


def calibration_diagnostics(y, p) -> dict:
    table, ece = calibration_table(y, p)
    return {"table": table, "ece": ece,
            "bins_inside_ci": int(table["predicted_inside_ci"].sum()), "n_bins": len(table),
            "max_gap": float((table["mean_predicted"] - table["observed_rate"]).abs().max()),
            **calibration_slope_intercept(y, p)}


def evaluate_model(y, p, thresholds: dict[str, float]) -> dict:
    return {"metrics": score_model(y, p), "ci": bootstrap_ci(y, p),
            "thresholds": {name: threshold_metrics(y, p, t) for name, t in thresholds.items()}}


def compare_validation_test(val_res: dict, test_res: dict) -> pd.DataFrame:
    rows = []
    for k in METRICS:
        v, t = val_res["metrics"][k], test_res["metrics"][k]
        lo, hi = val_res["ci"][k]
        worse = (t < v) if HIGHER_IS_BETTER[k] else (t > v)
        rows.append({"metric": k, "validation": v, "val_ci_low": lo, "val_ci_high": hi,
                     "test": t, "test_ci_low": test_res["ci"][k][0], "test_ci_high": test_res["ci"][k][1],
                     "test_minus_val": t - v, "test_worse": worse,
                     "test_inside_val_ci": lo <= t <= hi})
    return pd.DataFrame(rows)


def status_group(code: int) -> str:
    if code >= 2:
        return "5) 2+ months late"
    return {-2: "1) -2 (undocumented)", -1: "2) -1 (paid duly)", 0: "3) 0 (undocumented)",
            1: "4) 1 month late"}[int(code)]


def error_analysis_by_status(pay0, y, p, threshold: float) -> pd.DataFrame:
    """Descriptive: performance by September (PAY_0) repayment-status group."""
    df = pd.DataFrame({"group": [status_group(c) for c in pay0], "y": np.asarray(y),
                       "p": np.asarray(p)})
    df["flag"] = df["p"] >= threshold
    rows = []
    for g, d in df.groupby("group", sort=True):
        pos, neg = d[d.y == 1], d[d.y == 0]
        rows.append({"PAY_0 group": g, "rows": len(d), "defaults": len(pos),
                     "default_rate": d.y.mean(), "mean_predicted": d.p.mean(),
                     "flagged_pct": 100 * d.flag.mean(),
                     "recall": pos.flag.mean() if len(pos) else np.nan,
                     "missed_defaulters": int((~pos.flag).sum()),
                     "false_alarm_rate": neg.flag.mean() if len(neg) else np.nan})
    return pd.DataFrame(rows)


def engineered_overlap_check(train_full: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Descriptive: identical profiles between the full training partition and test."""
    def keys(df, cols=None):
        x = engineer_features(df[RAW_INPUT_COLS]).fillna(-999.0) if cols is None else df[cols]
        return pd.Series(list(map(tuple, x.to_numpy())), index=df.index)
    tr_e, te_e = keys(train_full), keys(test)
    tr_r, te_r = keys(train_full, RAW_INPUT_COLS), keys(test, RAW_INPUT_COLS)
    shared_e, shared_r = set(tr_e) & set(te_e), set(tr_r) & set(te_r)
    return {"train_rows": len(train_full), "test_rows": len(test),
            "shared_engineered_profiles": len(shared_e),
            "test_rows_with_engineered_match": int(te_e.isin(shared_e).sum()),
            "train_rows_with_engineered_match": int(tr_e.isin(shared_e).sum()),
            "shared_raw_profiles": len(shared_r),
            "shared_ids": len(set(train_full[ID_COL]) & set(test[ID_COL]))}


# ---------------------------------------------------------------- plots
def plot_curves(y, p_xgb, p_lr, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for name, p in (("XGBoost", p_xgb), ("Logistic regression", p_lr)):
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        ax[1].plot(rc, pr, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "--", color="grey", label="Random")
    ax[1].axhline(np.mean(y), ls="--", color="grey", label=f"Random ({np.mean(y):.3f})")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    for a in ax:
        a.legend(loc="best", fontsize=8)
    fig.suptitle("Final test partition (n = 6,000) - educational prototype")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(cal_xgb: dict, cal_lr: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    t = cal_xgb["table"]
    ax.errorbar(t["mean_predicted"], t["observed_rate"],
                yerr=[t["observed_rate"] - t["ci_low"], t["ci_high"] - t["observed_rate"]],
                fmt="o-", capsize=3, label=f"XGBoost (ECE {cal_xgb['ece']:.3f})")
    t = cal_lr["table"]
    ax.plot(t["mean_predicted"], t["observed_rate"], "s--", alpha=0.7,
            label=f"Logistic regression (ECE {cal_lr['ece']:.3f})")
    ax.set(xlabel="Mean predicted default probability (bin)", ylabel="Observed default rate (bin)",
           title="Calibration on test (10 equal-count bins, 95% Wilson CI)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- report
def _f(x, nd=4):
    return f"{x:.{nd}f}"


def _ci(c, nd=4):
    return f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def _conf(c: dict) -> list[str]:
    return ["| | Predicted no default | Predicted default |", "|---|---|---|",
            f"| **Actual no default** | TN = {c['tn']:,} | FP = {c['fp']:,} |",
            f"| **Actual default** | FN = {c['fn']:,} | TP = {c['tp']:,} |"]


def _table(df: pd.DataFrame, fmt: dict) -> list[str]:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(
            (format(r[c], fmt[c]) if c in fmt and pd.notna(r[c]) else str(r[c])) for c in cols) + " |")
    return out


def final_assessment(R: dict) -> list[str]:
    x, lr, cmp_x, d = R["xgb"], R["lr"], R["cmp_xgb"], R["auc_diff_test"]
    sel = x["thresholds"]["selected"]
    lines = []
    auc = x["metrics"]["roc_auc"]
    lines.append(f"- **Ranking ability:** XGBoost test ROC-AUC {auc:.3f} (95% CI {_ci(x['ci']['roc_auc'], 3)}), "
                 f"KS {x['metrics']['ks']:.3f}. Clearly better than random (0.5), but moderate: many "
                 "defaulters and non-defaulters receive similar scores.")
    if d["ci"][0] > 0:
        lines.append(f"- **XGBoost vs logistic regression:** XGBoost is higher by {d['diff']:+.4f} ROC-AUC and the "
                     f"95% CI {_ci(d['ci'])} excludes 0, so on this test set the advantage is statistically "
                     "supported, though small in size.")
    elif d["ci"][1] < 0:
        lines.append(f"- **XGBoost vs logistic regression:** logistic regression is higher ({d['diff']:+.4f}); "
                     f"95% CI {_ci(d['ci'])} excludes 0. The simpler model ranks better here.")
    else:
        lines.append(f"- **XGBoost vs logistic regression:** difference {d['diff']:+.4f} ROC-AUC, 95% CI "
                     f"{_ci(d['ci'])} includes 0. The test set does **not** show that XGBoost is better "
                     "than the simpler baseline.")
    n_worse_out = int((cmp_x["test_worse"] & ~cmp_x["test_inside_val_ci"]).sum())
    if n_worse_out == 0:
        lines.append("- **Generalization:** every XGBoost test metric lies inside its validation 95% interval or "
                     "is better; no evidence of a meaningful validation-to-test drop.")
    else:
        lines.append(f"- **Generalization:** {n_worse_out} XGBoost metric(s) fell below the validation 95% interval "
                     "on test, indicating a generalization gap (validation was used for early stopping and "
                     "threshold selection, so some optimism was expected).")
    lines.append(f"- **Decisions at the educational threshold {R['t_xgb_repr']}:** recall {sel['recall']:.3f}, "
                 f"precision {sel['precision']:.3f}, flagged {sel['flagged_pct']:.1f}% of customers. "
                 f"About {100 * (1 - sel['precision']):.0f}% of flagged customers did not default, and "
                 f"{sel['confusion']['fn']:,} of {sel['confusion']['fn'] + sel['confusion']['tp']:,} defaulters "
                 "were missed.")
    cx = R["cal_xgb"]
    lines.append(f"- **Calibration (descriptive):** ECE {cx['ece']:.4f}, {cx['bins_inside_ci']}/{cx['n_bins']} bins "
                 f"inside their 95% interval, slope {cx['slope']:.3f}, intercept {cx['intercept']:+.3f}. "
                 "This is evidence about calibration on this dataset only, not a guarantee.")
    ea = R["error_analysis"]
    g = ea[ea["PAY_0 group"].str.startswith("1)")]
    if len(g):
        g = g.iloc[0]
        lines.append(f"- **Known weakness (Step 5 blind spot):** among test customers with September status -2, "
                     f"{int(g['defaults'])} defaulted and the model flagged {g['recall']:.1%} of them "
                     f"({int(g['missed_defaulters'])} missed). The model leans heavily on the most recent "
                     "repayment status.")
    lines += [
        "- **Scope limits:** 2005 Taiwanese credit-card data; 22 features; trained on a 5,000-row sample; "
        "no hyperparameter search; fairness across SEX/AGE/MARRIAGE not yet evaluated (predictions saved "
        "for that step).",
        "- **Status:** educational prototype. The threshold is educational, not a lending policy; "
        "explanations are adverse-action-style reasons, not legally compliant notices.",
    ]
    return lines


def write_report(R: dict, outputs: Outputs) -> None:
    x, lr = R["xgb"], R["lr"]
    L = ["# CreditScope - Step 6 Final Holdout Test Evaluation", ""]
    if outputs.rehearsal:
        L += ["> **REHEARSAL ONLY** - validation rows stood in for the test set. These numbers are NOT test "
              "results.", ""]
    L += [f"Generated {R['generated_utc']} by `python -m creditscope.evaluate`.", "",
          "> **Educational prototype, not for real lending decisions.** The test partition was used once. "
          "No model, feature, or threshold was changed using test results. Calibration slope/intercept and "
          "all error analyses are **descriptive diagnostics only**; they are never applied to either model.",
          "", "## 1. Verification", "", "### Preflight (before the test file was opened)", "",
          "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in R["checks"]]
    L += ["", "### Test file and predictions", "", "| Check | Result |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in R["test_checks"].items()]
    L += ["", f"Preregistration (`{outputs.prereg.name}`) SHA-256: `{R['prereg_sha']}`.", "",
          "## 2. Frozen settings", "",
          f"- XGBoost: saved pipeline, {R['n_used']} effective trees, threshold **{R['t_xgb_repr']}** "
          "(full precision, recomputed from Step 4 validation predictions).",
          f"- Logistic regression: re-fitted on the same 4,000 Step 4 fit rows (reproduced Step 4 validation "
          f"metrics exactly); its validation-F1 threshold {R['t_lr_repr']}.",
          f"- Intervals: {BOOTSTRAP_N} bootstrap resamples, seed {BOOTSTRAP_SEED}, 95% percentile.", "",
          f"Test partition: {R['n_test']:,} rows, {R['n_test_pos']:,} defaults ({R['test_rate']:.2%}).", "",
          "## 3. Test metrics (threshold-free)", "",
          "| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss |", "|---|---|---|---|---|---|"]
    for name, res in (("XGBoost", x), ("Logistic regression", lr)):
        L.append(f"| {name} | " + " | ".join(f"{_f(res['metrics'][k])} {_ci(res['ci'][k])}" for k in METRICS) + " |")
    L.append(f"| Prior-rate baseline | 0.5000 | {R['test_rate']:.4f} | 0.0000 | {_f(R['prior_brier'])} | "
             f"{_f(R['prior_logloss'])} |")
    d = R["auc_diff_test"]
    L += ["", "Brackets = 95% bootstrap intervals. Higher is better for ROC-AUC, PR-AUC, KS; lower for Brier "
          "and log loss. The prior-rate row predicts the training default rate for everyone.", "",
          f"**XGBoost minus logistic regression, ROC-AUC:** {d['diff']:+.4f}, 95% CI {_ci(d['ci'])}; "
          f"XGBoost higher in {d['share_a_better']:.0%} of resamples.", "",
          "![ROC and PR curves](figures/step6_roc_pr_test.png)", "",
          "## 4. XGBoost decisions", ""]
    for key, label in (("selected", f"educational threshold {R['t_xgb_repr']}"), ("0.5", "threshold 0.5")):
        t = x["thresholds"][key]
        L += [f"### At {label}", "",
              f"Precision **{t['precision']:.4f}**, recall **{t['recall']:.4f}**, F1 **{t['f1']:.4f}**, "
              f"flagged {t['flagged_pct']:.1f}%.", ""] + _conf(t["confusion"]) + [""]
    L += ["### Trade-off at fixed context thresholds (reported only; not used to choose anything)", "",
          "| Threshold | Precision | Recall | F1 | Flagged |", "|---|---|---|---|---|"]
    for t in R["xgb_context"]:
        L.append(f"| {t['threshold']} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | "
                 f"{t['flagged_pct']:.1f}% |")
    L += ["", "### Logistic regression decisions (for comparison)", "",
          "| Threshold | Precision | Recall | F1 | Flagged | TN / FP / FN / TP |", "|---|---|---|---|---|---|"]
    for key, label in (("selected", R["t_lr_repr"] + " (its validation-F1)"), ("0.5", "0.5")):
        t = lr["thresholds"][key]
        c = t["confusion"]
        L.append(f"| {label} | {t['precision']:.4f} | {t['recall']:.4f} | {t['f1']:.4f} | {t['flagged_pct']:.1f}% | "
                 f"{c['tn']} / {c['fp']} / {c['fn']} / {c['tp']} |")
    L += ["", "> The threshold is **educational**, chosen to maximise F1 on validation. A real lending policy "
          "would weigh the cost of each error type, regulation and a fairness review.", "",
          "## 5. Calibration (descriptive)", ""]
    cx, cl = R["cal_xgb"], R["cal_lr"]
    L += ["| Model | ECE | Bins inside 95% CI | Largest bin gap | Slope | Intercept | Calibration-in-the-large |",
          "|---|---|---|---|---|---|---|"]
    for name, c in (("XGBoost", cx), ("Logistic regression", cl)):
        L.append(f"| {name} | {c['ece']:.4f} | {c['bins_inside_ci']}/{c['n_bins']} | {c['max_gap']:.4f} | "
                 f"{c['slope']:.3f} | {c['intercept']:+.3f} | {c['calibration_in_the_large']:+.4f} |")
    L += ["", "### XGBoost bins (equal-count, ~600 rows each)", ""]
    L += _table(cx["table"][["bin", "n", "mean_predicted", "observed_rate", "ci_low", "ci_high",
                             "predicted_inside_ci"]],
                {"mean_predicted": ".3f", "observed_rate": ".3f", "ci_low": ".3f", "ci_high": ".3f"})
    L += ["", "![Calibration](figures/step6_calibration_test.png)", "",
          "**Method.** Customers are sorted by predicted probability and cut into 10 equal-size bins. In each bin "
          "the average prediction is compared with the observed default rate (95% Wilson interval). ECE is the "
          "size-weighted average gap. Slope and intercept come from a two-parameter logistic fit of the outcome "
          "on the logit of the prediction (ideal: slope 1, intercept 0); calibration-in-the-large = observed "
          "rate minus mean prediction (ideal 0).", "",
          "**These are descriptive diagnostics computed on test predictions. They were NOT used to recalibrate "
          "or modify either model.**", "",
          "**Limitations.** ECE depends on the number and type of bins and is biased upward in small samples; "
          "with 10 bins, about one may fall outside its 95% interval by chance; slope/intercept summarise the "
          "whole range and can hide local miscalibration; one dataset and one period (Taiwan 2005), so "
          "calibration may not transfer to other populations or times; calibration within groups (SEX, AGE, "
          "MARRIAGE) is not assessed here.", "",
          "## 6. Validation vs test", "",
          "Validation (1,000 rows) was used for early stopping and threshold selection, so some optimism is "
          "expected. Test has 6,000 rows, so its intervals are narrower.", ""]
    for name, key in (("XGBoost", "cmp_xgb"), ("Logistic regression", "cmp_lr")):
        L += [f"### {name}", ""]
        c = R[key].copy()
        c["validation 95% CI"] = [f"[{a:.4f}, {b:.4f}]" for a, b in zip(c.val_ci_low, c.val_ci_high)]
        c["test 95% CI"] = [f"[{a:.4f}, {b:.4f}]" for a, b in zip(c.test_ci_low, c.test_ci_high)]
        c = c[["metric", "validation", "validation 95% CI", "test", "test 95% CI", "test_minus_val",
               "test_worse", "test_inside_val_ci"]]
        L += _table(c, {"validation": ".4f", "test": ".4f", "test_minus_val": "+.4f"}) + [""]
    L += ["### XGBoost decisions: validation vs test", "",
          "| Threshold | Set | Precision | Recall | F1 | Flagged |", "|---|---|---|---|---|---|"]
    for key, label in (("selected", R["t_xgb_repr"]), ("0.5", "0.5")):
        for set_name, res in (("validation", R["xgb_val_res"]), ("test", x)):
            t = res["thresholds"][key]
            L.append(f"| {label} | {set_name} | {t['precision']:.4f} | {t['recall']:.4f} | {t['f1']:.4f} | "
                     f"{t['flagged_pct']:.1f}% |")
    L += ["", f"Validation AUC difference (XGBoost - LR): {R['auc_diff_val']['diff']:+.4f}, 95% CI "
          f"{_ci(R['auc_diff_val']['ci'])}.", "",
          "## 7. Error analysis by September repayment status (descriptive)", "",
          f"XGBoost at threshold {R['t_xgb_repr']}. Recall = share of defaulters flagged; false-alarm rate = "
          "share of non-defaulters flagged.", ""]
    L += _table(R["error_analysis"], {"default_rate": ".3f", "mean_predicted": ".3f", "flagged_pct": ".1f",
                                      "recall": ".3f", "false_alarm_rate": ".3f"})
    o = R["overlap"]
    L += ["", "## 8. Train/test profile overlap (descriptive)", "",
          f"Compared against the **full {o['train_rows']:,}-row training partition**.", "",
          "| Check | Count |", "|---|---|",
          f"| Shared IDs | {o['shared_ids']} |",
          f"| Shared raw 22-feature profiles | {o['shared_raw_profiles']} |",
          f"| Shared engineered 53-feature profiles | {o['shared_engineered_profiles']} |",
          f"| Test rows whose engineered profile also occurs in train | {o['test_rows_with_engineered_match']} |",
          f"| Train rows whose engineered profile also occurs in test | {o['train_rows_with_engineered_match']} |",
          "", "A non-zero engineered count would come from the EDUCATION 0/5/6 -> `undocumented` merge (distinct "
          "raw profiles becoming identical model inputs). It is reported, not corrected; the test set is not "
          "changed.", "",
          "## 9. Final assessment", ""]
    L += final_assessment(R)
    L += ["", "## 10. Files", "",
          f"- Preregistration: `reports/{outputs.prereg.name}` (written before the test file was read)",
          f"- Lock: `reports/{outputs.lock.name}`",
          f"- Metrics (all numbers): `reports/{outputs.metrics.name}`",
          f"- Predictions: `data/processed/{outputs.predictions.name}` (not committed to Git)",
          "- Figures: `reports/figures/step6_roc_pr_test.png`, `reports/figures/step6_calibration_test.png`",
          f"- Versions: Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
          f"xgboost {xgboost.__version__}", ""]
    outputs.report.write_text("\n".join(L), encoding="utf-8")


def _jsonable(o):
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


# ================================================================ main
def run(rehearsal_dir: Path | None = None) -> dict:
    outputs = Outputs(rehearsal_dir)
    print("== Phase A: preflight (test file not opened)")
    frozen = preflight(require_no_lock=not outputs.rehearsal, outputs=outputs)

    print("== Phase B: preregistration")
    if outputs.rehearsal:
        outputs.prereg.parent.mkdir(parents=True, exist_ok=True)
        for p in (outputs.prereg, outputs.lock, outputs.predictions):
            p.unlink(missing_ok=True)
    prereg_sha = write_preregistration(frozen, outputs)
    print(f"   written {outputs.prereg} (sha256 {prereg_sha[:16]}...)")

    print("== Phase C: single evaluation")
    acquire_lock(outputs.lock, {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "preregistration_sha256": prereg_sha, "rehearsal": outputs.rehearsal,
                                "note": "Final test evaluation started. Do not re-run."})
    test_accessed = False
    try:
        if outputs.rehearsal:
            test = frozen["val"].reset_index(drop=True)  # stand-in; real test file NOT opened
            test_checks = {"REHEARSAL": "validation rows used as stand-in; test file not opened"}
        else:
            test_accessed = True
            test = load_test_once(TEST_PATH, EXPECTED_SHA256["test"], EXPECTED_TEST_ROWS,
                                  list(frozen["train_full"].columns))
            test_checks = {"SHA-256 matches split_report.md": "PASS",
                           f"rows = {EXPECTED_TEST_ROWS}": "PASS",
                           "columns = training partition columns (25)": "PASS",
                           "IDs unique": "PASS", "file read once (bytes hashed = bytes parsed)": "PASS"}
        X_test, y_test = test[RAW_INPUT_COLS], test[TARGET].to_numpy()

        pipeline, logreg = frozen["pipeline"], frozen["logreg"]
        p_xgb = pipeline.predict_proba(X_test)[:, 1]
        p_lr = logreg.predict_proba(X_test)[:, 1]
        eq_test = verify_model_equivalence(pipeline, frozen["booster"], X_test)
        if not eq_test["copy_matches_pipeline"]:
            raise RuntimeError(f"95-tree equivalence failed on test rows: {eq_test}")
        test_checks["predictions use exactly 95 trees (copy = pipeline on test rows)"] = "PASS"

        # Preserve predictions immediately (exclusive create: never overwrite).
        preds = pd.DataFrame({ID_COL: test[ID_COL], TARGET: y_test, "p_xgb": p_xgb.astype("float64"),
                              "p_logreg": p_lr, "SEX": test["SEX"], "AGE": test["AGE"],
                              "MARRIAGE": test["MARRIAGE"], "EDUCATION": test["EDUCATION"]})
        outputs.predictions.parent.mkdir(parents=True, exist_ok=True)
        with open(outputs.predictions, "x", encoding="utf-8", newline="") as f:
            preds.to_csv(f, index=False, float_format="%.10g")
        test_checks["predictions saved before metrics"] = "PASS"

        t_xgb, t_lr = frozen["t_xgb"], frozen["t_lr"]
        thr_x = {"selected": t_xgb, "0.5": 0.5}
        prior_rate = float(frozen["train_full"][TARGET].mean())
        xgb_res = evaluate_model(y_test, p_xgb, thr_x)
        lr_res = evaluate_model(y_test, p_lr, {"selected": t_lr, "0.5": 0.5})
        xgb_val_res = evaluate_model(frozen["y_val"], frozen["p_val_xgb"], thr_x)
        lr_val_res = evaluate_model(frozen["y_val"], frozen["p_val_lr"], {"selected": t_lr, "0.5": 0.5})
        R = {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "checks": frozen["checks"], "test_checks": test_checks, "prereg_sha": prereg_sha,
            "n_used": frozen["n_used"], "t_xgb_repr": repr(t_xgb), "t_lr_repr": repr(t_lr),
            "n_test": len(test), "n_test_pos": int(y_test.sum()), "test_rate": float(y_test.mean()),
            "prior_brier": float(np.mean((prior_rate - y_test) ** 2)),
            "prior_logloss": float(-np.mean(y_test * np.log(prior_rate) + (1 - y_test) * np.log(1 - prior_rate))),
            "xgb": xgb_res, "lr": lr_res, "xgb_val_res": xgb_val_res, "lr_val_res": lr_val_res,
            "xgb_context": [threshold_metrics(y_test, p_xgb, t) for t in CONTEXT_THRESHOLDS],
            "auc_diff_test": paired_auc_diff(y_test, p_xgb, p_lr),
            "auc_diff_val": paired_auc_diff(frozen["y_val"], frozen["p_val_xgb"], frozen["p_val_lr"]),
            "cal_xgb": calibration_diagnostics(y_test, p_xgb),
            "cal_lr": calibration_diagnostics(y_test, p_lr),
            "cmp_xgb": compare_validation_test(xgb_val_res, xgb_res),
            "cmp_lr": compare_validation_test(lr_val_res, lr_res),
            "error_analysis": error_analysis_by_status(test["PAY_0"], y_test, p_xgb, t_xgb),
            "overlap": engineered_overlap_check(frozen["train_full"], test),
        }
        outputs.figures.mkdir(parents=True, exist_ok=True)
        plot_curves(y_test, p_xgb, p_lr, outputs.figures / "step6_roc_pr_test.png")
        plot_calibration(R["cal_xgb"], R["cal_lr"], outputs.figures / "step6_calibration_test.png")

        metrics_out = {k: v for k, v in R.items() if k not in ("checks",)}
        metrics_out["preflight_checks"] = [{"check": n, "pass": ok, "detail": d} for n, ok, d in frozen["checks"]]
        metrics_out["threshold_xgb_full_precision"] = t_xgb
        metrics_out["threshold_lr_full_precision"] = t_lr
        with open(outputs.metrics, "x" if not outputs.rehearsal else "w", encoding="utf-8") as f:
            json.dump(metrics_out, f, indent=2, default=_jsonable)
        write_report(R, outputs)
        with open(outputs.lock, "a", encoding="utf-8") as f:
            f.write(f"\ncompleted_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
        return R
    except BaseException:
        outputs.failure.write_text(
            f"Step 6 failed at {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
            f"test file accessed before failure: {test_accessed}\n"
            "Do NOT re-run automatically. Report to the project owner.\n\n" + traceback.format_exc(),
            encoding="utf-8")
        raise


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rehearsal", type=Path, default=None,
                    help="dry run with validation rows as stand-in; outputs to this directory")
    args = ap.parse_args(argv)
    R = run(args.rehearsal)
    x, lr = R["xgb"], R["lr"]
    print("\n== RESULTS" + (" (REHEARSAL - not test results)" if args.rehearsal else ""))
    for name, res in (("XGBoost", x), ("LogReg", lr)):
        print(name, {k: round(v, 4) for k, v in res["metrics"].items()})
        print("   CI", {k: (round(a, 4), round(b, 4)) for k, (a, b) in res["ci"].items()})
        for key, t in res["thresholds"].items():
            print(f"   @{key}: P={t['precision']:.4f} R={t['recall']:.4f} F1={t['f1']:.4f} "
                  f"flagged={t['flagged_pct']:.1f}% {t['confusion']}")
    print("AUC diff test", R["auc_diff_test"])
    for name in ("cal_xgb", "cal_lr"):
        c = R[name]
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k != "table"})
    print(R["cal_xgb"]["table"].round(3).to_string(index=False))
    print(R["cmp_xgb"].round(4).to_string(index=False))
    print(R["cmp_lr"].round(4).to_string(index=False))
    print(R["error_analysis"].round(3).to_string(index=False))
    print("overlap", R["overlap"])


if __name__ == "__main__":
    main()
