"""Step 4: first XGBoost model vs. baselines, evaluated on a validation split.

Run from the project root:
    python -m creditscope.train

Data used: ONLY data/processed/train_sample_5000.csv (the 5,000-row training sample).
The held-out test partition is never read here; it is reserved for the final evaluation step.

1. Group-aware, stratified 80/20 split of the sample -> ~4,000 fit rows / ~1,000 validation rows.
2. Models: prior-rate baseline, logistic regression baseline, XGBoost (no class weighting).
3. Validation metrics: ROC-AUC, PR-AUC, KS, Brier, log loss, calibration table,
   precision/recall/F1 at the F1-optimal threshold and at 0.5.
4. Saves the XGBoost pipeline + metadata to models/ and a report to reports/.

The decision threshold chosen here is EDUCATIONAL ONLY, not a real lending policy.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from creditscope.features import (FEATURE_NAMES, ID_COL, RAW_INPUT_COLS, TARGET,
                                  make_feature_transformer)
from creditscope.split import profile_groups

RANDOM_SEED = 42
VAL_FOLDS = 5  # one of five folds = validation (~20% of the sample)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "train_sample_5000.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "creditscope_xgb_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "creditscope_xgb_metadata.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "step4_validation_report.md"

XGB_PARAMS = dict(
    objective="binary:logistic",
    n_estimators=1000,
    early_stopping_rounds=50,
    eval_metric="logloss",
    learning_rate=0.05,
    max_depth=4,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)


# --------------------------------------------------------------------------- data
def load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)


def validation_split(sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified + group-aware: identical model-input profiles never straddle fit/validation."""
    groups = profile_groups(sample, RAW_INPUT_COLS)
    sgkf = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fit_idx, val_idx = next(sgkf.split(sample[RAW_INPUT_COLS], sample[TARGET], groups))
    fit, val = sample.iloc[fit_idx], sample.iloc[val_idx]

    # Guard: no shared profile between fit and validation.
    g = pd.Series(groups.values, index=sample.index)
    assert set(g[fit.index]).isdisjoint(set(g[val.index])), "profile leakage fit/validation"
    assert set(fit[ID_COL]).isdisjoint(set(val[ID_COL])), "ID overlap fit/validation"
    return fit.reset_index(drop=True), val.reset_index(drop=True)


# --------------------------------------------------------------------------- models
def build_logreg() -> Pipeline:
    # LR cannot accept missing values. `*_delay_months` is NaN when not delayed; for this
    # baseline ONLY it is imputed with a constant 0. Because the separate `_code_-2/-1/0`
    # and `_delayed` columns remain, the three statuses are still fully distinguishable.
    # Imputer and scaler are fitted on the fit rows only (inside the pipeline).
    return Pipeline([
        ("features", make_feature_transformer()),
        ("impute", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_SEED)),
    ])


def build_xgb() -> Pipeline:
    return Pipeline([("features", make_feature_transformer()),
                     ("model", XGBClassifier(**XGB_PARAMS))])


# --------------------------------------------------------------------------- metrics
def ks_statistic(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def threshold_metrics(y, p, t: float) -> dict:
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": round(float(t), 4),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "flagged_pct": float(pred.mean() * 100),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def best_f1_threshold(y, p) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.nanargmax(f1))])


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def calibration_table(y, p, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Equal-count bins: mean predicted vs observed default rate, with 95% Wilson CI."""
    df = pd.DataFrame({"y": np.asarray(y), "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    rows = []
    for b, g in df.groupby("bin"):
        k, n = int(g["y"].sum()), len(g)
        lo, hi = wilson_interval(k, n)
        rows.append({"bin": int(b) + 1, "n": n, "mean_predicted": g["p"].mean(),
                     "observed_rate": k / n, "ci_low": lo, "ci_high": hi,
                     "predicted_inside_ci": lo <= g["p"].mean() <= hi})
    table = pd.DataFrame(rows)
    ece = float((table["n"] * (table["mean_predicted"] - table["observed_rate"]).abs()).sum()
                / table["n"].sum())
    return table, ece


def score_model(y, p) -> dict:
    return {"roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "ks": ks_statistic(y, p),
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p))}


# --------------------------------------------------------------------------- report
def _fmt_conf(c: dict) -> list[str]:
    return ["| | Predicted no default (0) | Predicted default (1) |",
            "|---|---|---|",
            f"| **Actual no default (0)** | TN = {c['tn']} | FP = {c['fp']} |",
            f"| **Actual default (1)** | FN = {c['fn']} | TP = {c['tp']} |"]


def write_report(ctx: dict) -> None:
    m, thr = ctx["metrics"], ctx["thresholds"]
    L = [
        "# CreditScope - Step 4 Validation Report",
        "",
        f"Generated {ctx['generated_utc']} by `python -m creditscope.train`.",
        "",
        "> **Educational prototype.** The decision threshold below was chosen to maximise F1 on a "
        "validation set. It is an educational threshold, **not a real lending policy**: a real policy "
        "would weigh the business cost of each error type, regulatory requirements and fairness review.",
        "",
        "## Data",
        f"- Source: `data/processed/train_sample_5000.csv` only (SHA-256 `{ctx['sample_sha256'][:16]}...`). "
        "The 6,000-row test partition was **not read**.",
        f"- Validation split: `StratifiedGroupKFold(n_splits={VAL_FOLDS}, shuffle=True, random_state={RANDOM_SEED})`, "
        "first fold = validation; identical model-input profiles kept on one side.",
        "",
        "| Part | Rows | Defaults | Default rate |",
        "|---|---|---|---|",
    ]
    for name, (n, k) in ctx["split_counts"].items():
        L.append(f"| {name} | {n:,} | {k:,} | {100 * k / n:.2f}% |")
    L += [
        "",
        "## Features",
        f"{len(FEATURE_NAMES)} engineered features from 22 raw inputs (ID and SEX excluded; AGE and MARRIAGE included).",
        "",
        "- PAY_0, PAY_2..PAY_6: `_code_-2`, `_code_-1`, `_code_0` (three separate statuses), `_delayed`, "
        "and `_delay_months` (= code 1-9 when delayed, otherwise **missing**, not 0).",
        "- EDUCATION 0/5/6 and MARRIAGE 0 map to a separate `undocumented` category (assumption: their "
        "meaning is unknown, so they are not merged into `others`).",
        "- Logistic regression only: missing `_delay_months` imputed with 0 inside its own pipeline "
        "(the status columns still distinguish -2/-1/0). XGBoost receives the missing values natively.",
        "",
        "## Model comparison (validation set, threshold-free metrics)",
        "",
        "| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in m.items():
        L.append(f"| {name} | {s['roc_auc']:.4f} | {s['pr_auc']:.4f} | {s['ks']:.4f} | "
                 f"{s['brier']:.4f} | {s['log_loss']:.4f} |")
    L += ["",
          "Higher is better for ROC-AUC, PR-AUC, KS; lower is better for Brier and log loss. "
          f"A random ranking scores ROC-AUC 0.5 and PR-AUC ~{ctx['val_default_rate']:.2f}.",
          "",
          f"XGBoost: early stopping on validation log loss kept {ctx['xgb_best_iteration'] + 1} trees "
          f"(of max {XGB_PARAMS['n_estimators']}).",
          "",
          "**Caveat:** the validation set was also used for early stopping and threshold selection, so "
          "these numbers are slightly optimistic. With ~1,000 rows (~220 defaults) they also carry "
          "sampling noise. The unbiased estimate will come from the untouched test set later.",
          "",
          "## Thresholds (XGBoost)",
          "",
          "| Threshold | Precision | Recall | F1 | % flagged as default |",
          "|---|---|---|---|---|"]
    for t in thr["xgb_tradeoff"]:
        tag = " (F1-selected)" if t["threshold"] == thr["xgb_selected"]["threshold"] else (
            " (0.5)" if t["threshold"] == 0.5 else "")
        L.append(f"| {t['threshold']:.3f}{tag} | {t['precision']:.3f} | {t['recall']:.3f} | "
                 f"{t['f1']:.3f} | {t['flagged_pct']:.1f}% |")
    L += ["",
          f"### Confusion matrix at F1-selected threshold {thr['xgb_selected']['threshold']:.3f}", ""]
    L += _fmt_conf(thr["xgb_selected"]["confusion"])
    L += ["", "### Confusion matrix at threshold 0.5", ""]
    L += _fmt_conf(thr["xgb_at_0.5"]["confusion"])
    L += ["",
          "### Logistic regression at its own F1-selected threshold",
          "",
          f"Threshold {thr['lr_selected']['threshold']:.3f}: precision {thr['lr_selected']['precision']:.3f}, "
          f"recall {thr['lr_selected']['recall']:.3f}, F1 {thr['lr_selected']['f1']:.3f}.",
          "",
          "## Calibration assessment (XGBoost, validation)",
          "",
          "Equal-count bins of ~100 rows. If the probabilities were well calibrated, the mean predicted "
          "probability would sit close to the observed default rate in each bin.",
          "",
          "| Bin | Rows | Mean predicted | Observed rate | 95% CI (Wilson) | Predicted inside CI? |",
          "|---|---|---|---|---|---|"]
    for _, r in ctx["calibration"].iterrows():
        L.append(f"| {r['bin']} | {r['n']} | {r['mean_predicted']:.3f} | {r['observed_rate']:.3f} | "
                 f"{r['ci_low']:.3f}-{r['ci_high']:.3f} | {'yes' if r['predicted_inside_ci'] else 'no'} |")
    L += ["",
          f"Expected calibration error (ECE, equal-count bins): {ctx['ece']:.4f}. "
          f"{ctx['calib_inside']} of {len(ctx['calibration'])} bins have the mean prediction inside "
          "the observed rate's 95% interval.",
          "",
          f"**Interpretation:** {ctx['calib_verdict']}",
          "",
          "## Validation prediction examples (XGBoost, 8 rows, seed 42)",
          ""]
    L += [ctx["examples_md"], "",
          "## Reproducibility",
          f"- Python {platform.python_version()}, scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}",
          f"- XGBoost parameters: `{json.dumps({k: v for k, v in XGB_PARAMS.items()})}`",
          f"- Model artifact: `models/{MODEL_PATH.name}` (not committed to Git), metadata `models/{METADATA_PATH.name}`",
          ""]
    REPORT_PATH.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- main
def main() -> None:
    sample = load_sample()
    fit, val = validation_split(sample)
    X_fit, y_fit = fit[RAW_INPUT_COLS], fit[TARGET]
    X_val, y_val = val[RAW_INPUT_COLS], val[TARGET]

    # Baselines
    prior = DummyClassifier(strategy="prior").fit(X_fit, y_fit)
    p_prior = prior.predict_proba(X_val)[:, 1]
    logreg = build_logreg().fit(X_fit, y_fit)
    p_lr = logreg.predict_proba(X_val)[:, 1]

    # XGBoost: the stateless feature step transforms the validation rows for early stopping.
    xgb = build_xgb()
    X_val_feat = xgb.named_steps["features"].fit(X_fit).transform(X_val)
    xgb.fit(X_fit, y_fit, model__eval_set=[(X_val_feat, y_val)], model__verbose=False)
    p_xgb = xgb.predict_proba(X_val)[:, 1]
    best_it = int(xgb.named_steps["model"].best_iteration)

    metrics = {"Prior-rate baseline": score_model(y_val, p_prior),
               "Logistic regression": score_model(y_val, p_lr),
               "XGBoost": score_model(y_val, p_xgb)}

    t_xgb = best_f1_threshold(y_val, p_xgb)
    t_lr = best_f1_threshold(y_val, p_lr)
    tradeoff_ts = sorted({0.2, 0.3, 0.4, 0.5, 0.6, round(t_xgb, 4)})
    thresholds = {"xgb_selected": threshold_metrics(y_val, p_xgb, t_xgb),
                  "xgb_at_0.5": threshold_metrics(y_val, p_xgb, 0.5),
                  "xgb_tradeoff": [threshold_metrics(y_val, p_xgb, t) for t in tradeoff_ts],
                  "lr_selected": threshold_metrics(y_val, p_lr, t_lr)}

    calib, ece = calibration_table(y_val, p_xgb)
    inside = int(calib["predicted_inside_ci"].sum())
    frac_pos, mean_pred = calibration_curve(y_val, p_xgb, n_bins=10, strategy="quantile")
    max_gap = float(np.max(np.abs(frac_pos - mean_pred)))
    verdict = (f"{inside}/{len(calib)} bins are consistent with calibration at the 95% level and the "
               f"largest bin gap is {max_gap:.3f}. This is evidence about calibration on ~1,000 "
               "validation rows only; it is not proof that the probabilities are calibrated. It must be "
               "re-checked on the untouched test set before any probability is described as calibrated.")

    rng = np.random.default_rng(RANDOM_SEED)
    ex_idx = np.sort(rng.choice(len(val), size=8, replace=False))
    ex = val.iloc[ex_idx][[ID_COL, "LIMIT_BAL", "AGE", "PAY_0", "PAY_2", TARGET]].copy()
    ex["P(default) XGB"] = p_xgb[ex_idx].round(3)
    ex["P(default) LR"] = p_lr[ex_idx].round(3)
    ex["XGB decision @ selected"] = np.where(p_xgb[ex_idx] >= t_xgb, "flag", "no flag")
    ex["correct?"] = np.where((p_xgb[ex_idx] >= t_xgb).astype(int) == ex[TARGET].to_numpy(), "yes", "no")
    examples_md = ex.rename(columns={TARGET: "actual"}).to_markdown(index=False) \
        if _has_tabulate() else "```\n" + ex.to_string(index=False) + "\n```"

    # Save artifact + metadata
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(xgb, MODEL_PATH)
    sample_sha = hashlib.sha256(SAMPLE_PATH.read_bytes()).hexdigest()
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    METADATA_PATH.write_text(json.dumps({
        "model": "XGBoost pipeline (features + XGBClassifier)",
        "status": "educational prototype - validation only, not evaluated on test",
        "generated_utc": generated,
        "training_data": str(SAMPLE_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "training_data_sha256": sample_sha,
        "fit_rows": len(fit), "validation_rows": len(val),
        "raw_input_columns": RAW_INPUT_COLS, "feature_names": FEATURE_NAMES,
        "excluded_from_features": [ID_COL, "SEX"],
        "target": TARGET,
        "xgb_params": XGB_PARAMS, "best_iteration": best_it,
        "educational_threshold_f1_on_validation": round(t_xgb, 4),
        "validation_metrics": metrics["XGBoost"],
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "pandas": pd.__version__},
    }, indent=2), encoding="utf-8")

    split_counts = {"Sample (input)": (len(sample), int(sample[TARGET].sum())),
                    "Fit": (len(fit), int(y_fit.sum())),
                    "Validation": (len(val), int(y_val.sum()))}
    write_report({"metrics": metrics, "thresholds": thresholds, "calibration": calib, "ece": ece,
                  "calib_inside": inside, "calib_verdict": verdict, "examples_md": examples_md,
                  "split_counts": split_counts, "xgb_best_iteration": best_it,
                  "val_default_rate": float(y_val.mean()), "sample_sha256": sample_sha,
                  "generated_utc": generated})

    # Console summary
    print(json.dumps({"split": split_counts, "metrics": metrics,
                      "xgb_best_iteration": best_it,
                      "xgb_threshold_selected": thresholds["xgb_selected"],
                      "xgb_threshold_0.5": thresholds["xgb_at_0.5"],
                      "lr_threshold_selected": thresholds["lr_selected"],
                      "ece": ece}, indent=1))
    print(calib.round(3).to_string(index=False))
    print(ex.to_string(index=False))
    print(f"\nSaved model: {MODEL_PATH}\nReport: {REPORT_PATH}")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
