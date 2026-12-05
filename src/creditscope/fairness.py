"""Step 7: educational fairness and bias audit of the saved test predictions.

Run from the project root:
    python -m creditscope.fairness

Data rules:
- ALL fairness calculations use ONLY data/processed/test_predictions.csv (written once by Step 6).
- Step 6 reports/metadata are read ONLY to verify that the predictions file reproduces the numbers
  Step 6 recorded (integrity check) and that the frozen thresholds match.
- The original test partition is never opened, read or inspected.
- No model is loaded or fitted; no threshold is selected; nothing existing is modified.

Fairness metrics describe statistical disparities between groups. A disparity is not proof of
discrimination, and similar metrics are not proof of fairness. Educational audit only - not a
legal compliance certification and not a lending tool.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from creditscope.features import EDUCATION_MAP, MARRIAGE_MAP, TARGET
from creditscope.train import calibration_table, score_model, threshold_metrics, wilson_interval

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRED_PATH = PROJECT_ROOT / "data" / "processed" / "test_predictions.csv"
STEP6_METRICS_PATH = PROJECT_ROOT / "reports" / "step6_test_metrics.json"
STEP6_LOCK_PATH = PROJECT_ROOT / "reports" / "step6.lock"
REPORT_PATH = PROJECT_ROOT / "reports" / "step7_fairness_report.md"
METRICS_PATH = PROJECT_ROOT / "reports" / "step7_fairness_metrics.json"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

# ---------------------------------------------------------------- frozen settings
XGB_THRESHOLD = 0.22131194174289703   # frozen in Step 4/6 (full precision)
LR_THRESHOLD = 0.33454975054156566    # frozen LR validation-F1 threshold (Step 6)
COMPARISON_THRESHOLD = 0.5            # context only, never selected
STEP6_RECORDED_PREDICTIONS_SHA256 = None  # Step 6 did NOT record this fingerprint
STEP7_BASELINE_SHA256 = "e6b9072ea6227d43bcfbf2c015c86a3c2966ff720d71d312dfd76f616d61d68e"
EXPECTED_COLUMNS = ["ID", TARGET, "p_xgb", "p_logreg", "SEX", "AGE", "MARRIAGE", "EDUCATION"]
EXPECTED_ROWS = 6000

MIN_N, MIN_POS, MIN_NEG = 100, 30, 30   # reliability rule (approved)
MIN_DENOM = 10                          # rates with denominator < 10 are not estimable
BOOT_N, BOOT_SEED = 2000, 42

SEX_LABELS = {1: "male", 2: "female"}
AGE_ORDER = ["21-29", "30-39", "40-49", "50+"]
MARRIAGE_LABELS = MARRIAGE_MAP                      # 0 -> undocumented
EDUCATION_LABELS = EDUCATION_MAP                    # 0/5/6 -> undocumented
ATTR_ORDER = {
    "SEX": ["male", "female"],
    "AGE": AGE_ORDER,
    "MARRIAGE": ["married", "single", "others", "undocumented"],
    "EDUCATION": ["graduate_school", "university", "high_school", "others", "undocumented"],
}
ATTRIBUTES = list(ATTR_ORDER)
RATE_METRICS = ["selection", "tpr", "fpr", "fnr", "ppv", "npv"]
NE = "not estimable"


class IntegrityError(SystemExit):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ================================================================ integrity
def verify_predictions_file(path: Path = PRED_PATH) -> tuple[pd.DataFrame, list[dict], str]:
    """Read the predictions file ONCE and verify it is the unchanged Step 6 output."""
    data = path.read_bytes()
    sha = sha256_bytes(data)
    df = pd.read_csv(io.BytesIO(data))
    checks: list[dict] = []

    def check(name, ok, detail="", kind="PASS/FAIL"):
        checks.append({"check": name, "result": ("PASS" if ok else "FAIL") if kind == "PASS/FAIL" else kind,
                       "detail": str(detail)})

    # Structure
    check("columns are exactly the 8 Step 6 columns", list(df.columns) == EXPECTED_COLUMNS)
    check(f"{EXPECTED_ROWS} rows, unique IDs, no missing values",
          len(df) == EXPECTED_ROWS and df["ID"].is_unique and not df.isna().any().any())
    check("outcome in {0,1}; probabilities in [0,1]",
          set(df[TARGET].unique()) <= {0, 1}
          and df[["p_xgb", "p_logreg"]].apply(lambda s: s.between(0, 1).all()).all())
    check("demographic codes valid (SEX 1/2, AGE >= 21, MARRIAGE 0-3, EDUCATION 0-6)",
          set(df["SEX"]) <= set(SEX_LABELS) and df["AGE"].min() >= 21
          and set(df["MARRIAGE"]) <= set(MARRIAGE_LABELS) and set(df["EDUCATION"]) <= set(EDUCATION_LABELS))

    # Fingerprints
    if STEP6_RECORDED_PREDICTIONS_SHA256 is None:
        check("fingerprint recorded by Step 6", True,
              "Step 6 did not record a predictions fingerprint; integrity is established by "
              "content reproduction below", kind="NOT AVAILABLE")
    else:
        check("fingerprint = Step 6 recorded fingerprint", sha == STEP6_RECORDED_PREDICTIONS_SHA256, sha[:16])
    check("fingerprint = Step 7 baseline (recorded before this audit)", sha == STEP7_BASELINE_SHA256, sha[:16])

    # Content reproduction of every Step 6 recorded number derivable from the file
    rec = json.loads(STEP6_METRICS_PATH.read_text(encoding="utf-8"))
    y = df[TARGET].to_numpy()
    p_x = df["p_xgb"].to_numpy().astype("float32")  # model's native precision (Step 6 used float32)
    p_l = df["p_logreg"].to_numpy()
    check("frozen thresholds equal Step 6 recorded values",
          rec["threshold_xgb_full_precision"] == XGB_THRESHOLD
          and rec["threshold_lr_full_precision"] == LR_THRESHOLD)
    check("row count and defaults = Step 6", rec["n_test"] == len(df) and rec["n_test_pos"] == int(y.sum()),
          f"{len(df)} rows, {int(y.sum())} defaults")
    sx, sl = score_model(y, p_x), score_model(y, p_l)
    check("XGBoost metrics = Step 6 (tol 1e-9)",
          all(abs(sx[k] - rec["xgb"]["metrics"][k]) < 1e-9 for k in sx), f"AUC {sx['roc_auc']:.10f}")
    check("LR metrics = Step 6 (tol 1e-6; file stores 10 significant digits)",
          all(abs(sl[k] - rec["lr"]["metrics"][k]) < 1e-6 for k in sl), f"AUC {sl['roc_auc']:.10f}")
    conf_ok = all(threshold_metrics(y, p_x, t)["confusion"] == rec["xgb"]["thresholds"][k]["confusion"]
                  for k, t in (("selected", XGB_THRESHOLD), ("0.5", 0.5)))
    conf_ok &= all(threshold_metrics(y, p_x, c["threshold"])["confusion"] == c["confusion"]
                   for c in rec["xgb_context"])
    conf_ok &= all(threshold_metrics(y, p_l, t)["confusion"] == rec["lr"]["thresholds"][k]["confusion"]
                   for k, t in (("selected", LR_THRESHOLD), ("0.5", 0.5)))
    check("all 9 recorded confusion matrices reproduce exactly", conf_ok)
    cal_ok = True
    for key, p, tol in (("cal_xgb", p_x, 1e-9), ("cal_lr", p_l, 1e-6)):
        table, ece = calibration_table(y, p)
        rt = pd.DataFrame(rec[key]["table"])
        cal_ok &= (table["n"].tolist() == rt["n"].tolist()
                   and np.allclose(table["observed_rate"], rt["observed_rate"], atol=1e-12, rtol=0)
                   and np.allclose(table["mean_predicted"], rt["mean_predicted"], atol=tol, rtol=0)
                   and abs(ece - rec[key]["ece"]) < tol)
    check("calibration tables and ECE reproduce (both models)", cal_ok)
    from creditscope.evaluate import bootstrap_ci, paired_auc_diff  # Step 6 functions, same seed
    bx, bl = bootstrap_ci(y, p_x), bootstrap_ci(y, p_l)
    ok_ci = all(abs(bx[k][i] - rec["xgb"]["ci"][k][i]) < 1e-9 for k in bx for i in (0, 1))
    ok_ci &= all(abs(bl[k][i] - rec["lr"]["ci"][k][i]) < 1e-6 for k in bl for i in (0, 1))
    d = paired_auc_diff(y, p_x, p_l)
    ok_ci &= abs(d["diff"] - rec["auc_diff_test"]["diff"]) < 1e-6 and all(
        abs(d["ci"][i] - rec["auc_diff_test"]["ci"][i]) < 1e-6 for i in (0, 1))
    check("2,000-resample bootstrap intervals + paired AUC interval reproduce (seed 42)", ok_ci,
          "any changed row would almost surely shift these")

    # Supporting (informational): file written during the Step 6 run
    lock = STEP6_LOCK_PATH.read_text(encoding="utf-8")
    completed = [ln.split(": ", 1)[1].strip() for ln in lock.splitlines() if ln.startswith("completed_utc")]
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    info = f"last modified {mtime.isoformat(timespec='seconds')}; Step 6 completed {completed[0] if completed else '?'}"
    check("file last modified before Step 6 completed (supporting only; timestamps can be altered)",
          bool(completed) and mtime <= datetime.fromisoformat(completed[0]), info, kind="INFO")

    failed = [c for c in checks if c["result"] == "FAIL"]
    for c in checks:
        print(f"[{c['result']}] {c['check']}" + (f"  ({c['detail']})" if c["detail"] else ""))
    if failed:
        raise IntegrityError(f"Predictions integrity failed ({len(failed)} checks) - no fairness metrics computed.")
    return df, checks, sha


# ================================================================ groups
def age_group(age: int) -> str:
    a = int(age)
    if a < 21:
        raise ValueError(f"Age {a} below dataset minimum (21)")
    if a <= 29:
        return "21-29"
    if a <= 39:
        return "30-39"
    if a <= 49:
        return "40-49"
    return "50+"


def assign_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Fixed, pre-specified group labels. Unknown codes raise. Original columns are not changed."""
    def mapped(col, mapping):
        bad = sorted(set(df[col]) - set(mapping))
        if bad:
            raise ValueError(f"Unknown {col} code(s): {bad}")
        return df[col].map(mapping)

    g = pd.DataFrame(index=df.index)
    g["SEX"] = mapped("SEX", SEX_LABELS)
    g["AGE"] = df["AGE"].map(age_group)
    g["MARRIAGE"] = mapped("MARRIAGE", MARRIAGE_LABELS)
    g["EDUCATION"] = mapped("EDUCATION", EDUCATION_LABELS)
    g["SEX x AGE"] = g["SEX"] + " " + g["AGE"]
    return g


SEXxAGE_ORDER = [f"{s} {a}" for s in ATTR_ORDER["SEX"] for a in AGE_ORDER]


# ================================================================ metrics
def safe_rate(num: int, den: int) -> tuple[float, float, float, str]:
    """(value, ci_low, ci_high, status). Never fabricates: zero or tiny denominators -> NaN."""
    if den == 0:
        return (math.nan, math.nan, math.nan, f"{NE} (denominator 0)")
    if den < MIN_DENOM:
        return (math.nan, math.nan, math.nan, f"{NE} (denominator {den} < {MIN_DENOM})")
    lo, hi = wilson_interval(int(num), int(den))
    return (num / den, float(lo), float(hi), "ok")


def reliability(n: int, pos: int, neg: int) -> str:
    if n == 0:
        return "empty"
    return "reliable" if (n >= MIN_N and pos >= MIN_POS and neg >= MIN_NEG) else "small - interpret with caution"


def counts(y: np.ndarray, flag: np.ndarray) -> dict:
    y, flag = np.asarray(y).astype(bool), np.asarray(flag).astype(bool)
    return {"n": int(y.size), "pos": int(y.sum()), "neg": int((~y).sum()),
            "tp": int((y & flag).sum()), "fp": int((~y & flag).sum()),
            "fn": int((y & ~flag).sum()), "tn": int((~y & ~flag).sum())}


def rates_from_counts(c: dict) -> dict:
    pred_pos, pred_neg = c["tp"] + c["fp"], c["tn"] + c["fn"]
    return {"default_rate": safe_rate(c["pos"], c["n"]),
            "selection": safe_rate(pred_pos, c["n"]),
            "tpr": safe_rate(c["tp"], c["pos"]),
            "fpr": safe_rate(c["fp"], c["neg"]),
            "fnr": safe_rate(c["fn"], c["pos"]),
            "ppv": safe_rate(c["tp"], pred_pos),
            "npv": safe_rate(c["tn"], pred_neg)}


def group_metrics(y, p, groups: pd.Series, order: list[str], threshold: float) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p)
    flag = p >= threshold
    rows = []
    for g in order:
        m = (groups == g).to_numpy()
        c = counts(y[m], flag[m])
        r = {"group": g, **c, "reliability": reliability(c["n"], c["pos"], c["neg"])}
        for k, (v, lo, hi, st) in rates_from_counts(c).items():
            r[k], r[f"{k}_ci_low"], r[f"{k}_ci_high"], r[f"{k}_status"] = v, lo, hi, st
        rows.append(r)
    return pd.DataFrame(rows)


def _spread(table: pd.DataFrame, metric: str) -> dict:
    t = table[table[metric].notna()]
    if len(t) < 2:
        return {"diff": math.nan, "max_group": None, "min_group": None, "groups_used": len(t),
                "status": f"{NE} (fewer than 2 groups with an estimable {metric})"}
    i_max, i_min = t[metric].idxmax(), t[metric].idxmin()
    return {"diff": float(t.loc[i_max, metric] - t.loc[i_min, metric]),
            "max_group": t.loc[i_max, "group"], "min_group": t.loc[i_min, "group"],
            "groups_used": len(t), "status": "ok"}


def disparity_summary(table: pd.DataFrame) -> dict:
    """Max-min disparities over the groups in `table` (pass reliable groups for the headline)."""
    s = {m: _spread(table, m) for m in ("selection", "tpr", "fpr", "ppv", "npv")}
    sel = table["selection"].dropna()
    if len(sel) < 2:
        ratio = {"value": math.nan, "status": f"{NE} (fewer than 2 groups)"}
    elif sel.max() == 0:
        ratio = {"value": math.nan, "status": f"{NE} (no group has any flagged customer)"}
    else:
        ratio = {"value": float(sel.min() / sel.max()), "status": "ok"}
    eodds = (max(s["tpr"]["diff"], s["fpr"]["diff"])
             if not (math.isnan(s["tpr"]["diff"]) or math.isnan(s["fpr"]["diff"])) else math.nan)
    return {"demographic_parity_difference": s["selection"], "demographic_parity_ratio": ratio,
            "equal_opportunity_difference": s["tpr"], "fpr_difference": s["fpr"],
            "equalized_odds_difference": {"value": eodds,
                                          "status": "ok" if not math.isnan(eodds) else NE},
            "ppv_difference": s["ppv"], "npv_difference": s["npv"]}


def reference_group(table: pd.DataFrame) -> str:
    """Largest group by size (fixed rule, independent of outcomes)."""
    return table.sort_values(["n", "group"], ascending=[False, True]).iloc[0]["group"]


def reference_comparison(table: pd.DataFrame, ref: str) -> pd.DataFrame:
    r = table.set_index("group").loc[ref]
    rows = []
    for _, g in table.iterrows():
        if g["group"] == ref:
            continue
        row = {"group": g["group"], "reference": ref, "reliability": g["reliability"]}
        for m in ("selection", "tpr", "fpr", "ppv", "npv"):
            row[f"{m}_diff"] = g[m] - r[m] if pd.notna(g[m]) and pd.notna(r[m]) else math.nan
        row["selection_ratio"] = (g["selection"] / r["selection"]
                                  if pd.notna(g["selection"]) and pd.notna(r["selection"]) and r["selection"] > 0
                                  else math.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- bootstrap
def _boot_counts(y: np.ndarray, flag: np.ndarray, rng, n_boot: int) -> dict:
    n = y.size
    if n == 0:
        z = np.zeros(n_boot, dtype=int)
        return {k: z for k in ("n", "pos", "neg", "tp", "fp", "fn", "tn")}
    idx = rng.integers(0, n, (n_boot, n))
    yy, ff = y[idx], flag[idx]
    return {"n": np.full(n_boot, n), "pos": yy.sum(1), "neg": (~yy).sum(1),
            "tp": (yy & ff).sum(1), "fp": (~yy & ff).sum(1),
            "fn": (yy & ~ff).sum(1), "tn": (~yy & ~ff).sum(1)}


def _vec_rate(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    out = np.full(num.shape, np.nan)
    ok = den >= MIN_DENOM
    out[ok] = num[ok] / den[ok]
    return out


def bootstrap_disparities(y, p, groups: pd.Series, order: list[str], headline: list[str], ref: str,
                          threshold: float, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """Stratified bootstrap (resample within each group; group sizes fixed). Percentile 95% CIs."""
    y, flag = np.asarray(y).astype(bool), np.asarray(p) >= threshold
    rng = np.random.default_rng(seed)
    R = {}
    for g in order:
        m = (groups == g).to_numpy()
        c = _boot_counts(y[m], flag[m], rng, n_boot)
        R[g] = {"selection": _vec_rate(c["tp"] + c["fp"], c["n"]), "tpr": _vec_rate(c["tp"], c["pos"]),
                "fpr": _vec_rate(c["fp"], c["neg"]), "ppv": _vec_rate(c["tp"], c["tp"] + c["fp"]),
                "npv": _vec_rate(c["tn"], c["tn"] + c["fn"])}

    def ci(arr):
        arr = np.asarray(arr, float)
        valid = np.isfinite(arr)
        if valid.mean() < 0.9:
            return {"ci": (math.nan, math.nan), "valid_share": float(valid.mean()),
                    "status": f"{NE} (<90% of resamples estimable)"}
        return {"ci": (float(np.percentile(arr[valid], 2.5)), float(np.percentile(arr[valid], 97.5))),
                "valid_share": float(valid.mean()), "status": "ok"}

    out = {"headline": {}, "reference": {}}
    if len(headline) >= 2:
        H = {m: np.vstack([R[g][m] for g in headline]) for m in ("selection", "tpr", "fpr", "ppv", "npv")}
        # Plain max/min propagate NaN: a resample where any headline group is not estimable
        # yields a not-estimable spread (never a fabricated value).
        spread = {m: H[m].max(0) - H[m].min(0) for m in H}
        mx = H["selection"].max(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(mx > 0, H["selection"].min(0) / np.where(mx > 0, mx, 1.0), np.nan)
        out["headline"] = {"demographic_parity_difference": ci(spread["selection"]),
                           "demographic_parity_ratio": ci(ratio),
                           "equal_opportunity_difference": ci(spread["tpr"]),
                           "fpr_difference": ci(spread["fpr"]),
                           "equalized_odds_difference": ci(np.maximum(spread["tpr"], spread["fpr"])),
                           "ppv_difference": ci(spread["ppv"]), "npv_difference": ci(spread["npv"])}
    for g in order:
        if g == ref:
            continue
        out["reference"][g] = {f"{m}_diff": ci(R[g][m] - R[ref][m]) for m in ("selection", "tpr", "fpr", "ppv", "npv")}
        with np.errstate(invalid="ignore", divide="ignore"):
            rr = np.where(R[ref]["selection"] > 0, R[g]["selection"] / R[ref]["selection"], np.nan)
        out["reference"][g]["selection_ratio"] = ci(rr)
    return out


# ---------------------------------------------------------------- calibration / AUC by group
def group_calibration(y, p, groups: pd.Series, order: list[str], n_boot: int = BOOT_N,
                      seed: int = BOOT_SEED) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p, dtype="float64")
    rng = np.random.default_rng(seed)
    rows = []
    for g in order:
        m = (groups == g).to_numpy()
        yg, pg = y[m], p[m]
        n, pos = int(m.sum()), int(yg.sum())
        neg = n - pos
        row = {"group": g, "n": n, "defaults": pos, "reliability": reliability(n, pos, neg)}
        obs = safe_rate(pos, n)
        row.update({"observed_rate": obs[0], "observed_ci_low": obs[1], "observed_ci_high": obs[2],
                    "mean_predicted": float(pg.mean()) if n else math.nan})
        row["predicted_minus_observed"] = (row["mean_predicted"] - row["observed_rate"]
                                           if obs[3] == "ok" else math.nan)
        row["mean_predicted_inside_ci"] = (bool(obs[1] <= row["mean_predicted"] <= obs[2])
                                           if obs[3] == "ok" else None)
        if pos >= MIN_DENOM and neg >= MIN_DENOM:
            row["auc"] = float(roc_auc_score(yg, pg))
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, n, n)
                if 0 < yg[i].sum() < n:
                    boots.append(roc_auc_score(yg[i], pg[i]))
            row["auc_ci_low"], row["auc_ci_high"] = (float(np.percentile(boots, 2.5)),
                                                     float(np.percentile(boots, 97.5)))
            row["auc_status"] = "ok"
        else:
            row.update({"auc": math.nan, "auc_ci_low": math.nan, "auc_ci_high": math.nan,
                        "auc_status": f"{NE} (fewer than {MIN_DENOM} defaulters or non-defaulters)"})
        rows.append(row)
    return pd.DataFrame(rows)


# ================================================================ plots
def plot_attribute(table: pd.DataFrame, attr: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=False)
    titles = {"selection": "Flag (selection) rate", "tpr": "True positive rate (recall)",
              "fpr": "False positive rate", "ppv": "Precision (PPV)"}
    x = np.arange(len(table))
    for ax, m in zip(axes, titles):
        v = table[m].to_numpy(float)
        lo = v - table[f"{m}_ci_low"].to_numpy(float)
        hi = table[f"{m}_ci_high"].to_numpy(float) - v
        small = (table["reliability"] != "reliable").to_numpy()
        bars = ax.bar(x, np.nan_to_num(v), color=["#bbbbbb" if s else "#1f77b4" for s in small],
                      hatch=None)
        for b, s in zip(bars, small):
            if s:
                b.set_hatch("//")
        ax.errorbar(x, np.nan_to_num(v), yerr=[np.nan_to_num(lo), np.nan_to_num(hi)], fmt="none",
                    ecolor="black", capsize=3)
        for xi, vi in zip(x, v):
            if np.isnan(vi):
                ax.text(xi, 0.02, "n/e", ha="center", fontsize=8, color="red")
        ax.set_xticks(x, table["group"], rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(titles[m], fontsize=10)
    fig.suptitle(f"{attr}: XGBoost at frozen threshold {XGB_THRESHOLD} (95% Wilson CI; "
                 "grey hatched = small group; n/e = not estimable)", fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_group_calibration(cals: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, 0.6], [0, 0.6], "--", color="grey", label="mean predicted = observed")
    for attr, t in cals.items():
        t = t[t["observed_rate"].notna()]
        ax.errorbar(t["mean_predicted"], t["observed_rate"],
                    yerr=[t["observed_rate"] - t["observed_ci_low"], t["observed_ci_high"] - t["observed_rate"]],
                    fmt="o", capsize=3, label=attr, alpha=0.8)
        for _, r in t.iterrows():
            ax.annotate(r["group"], (r["mean_predicted"], r["observed_rate"]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="Mean predicted default probability (XGBoost)", ylabel="Observed default rate (95% CI)",
           title="Calibration-in-the-large by group (test predictions)", xlim=(0, 0.6), ylim=(0, 0.6))
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ================================================================ report helpers
def _pct(v, nd=1):
    return "n/e" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.{nd}f}%"


def _num(v, nd=3, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/e"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def _ci_txt(c, nd=3):
    if c is None or c.get("status") != "ok":
        return "n/e"
    return f"[{c['ci'][0]:.{nd}f}, {c['ci'][1]:.{nd}f}]"


def _rate_cell(r, m):
    if r[f"{m}_status"] != "ok":
        return "n/e"
    return f"{100 * r[m]:.1f}% ({100 * r[f'{m}_ci_low']:.1f}-{100 * r[f'{m}_ci_high']:.1f})"


def _group_table(t: pd.DataFrame) -> list[str]:
    L = ["| Group | n | Defaults | Default rate | Flag rate | TPR | FPR | Precision (PPV) | NPV | TN / FP / FN / TP | Reliability |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r['group']} | {r['n']:,} | {r['pos']:,} | {_rate_cell(r, 'default_rate')} | "
                 f"{_rate_cell(r, 'selection')} | {_rate_cell(r, 'tpr')} | {_rate_cell(r, 'fpr')} | "
                 f"{_rate_cell(r, 'ppv')} | {_rate_cell(r, 'npv')} | {r['tn']} / {r['fp']} / {r['fn']} / {r['tp']} | "
                 f"{'reliable' if r['reliability'] == 'reliable' else '⚠ ' + r['reliability']} |")
    return L


def _disp_lines(summary: dict, boot: dict) -> list[str]:
    names = [("demographic_parity_difference", "Demographic parity difference (flag rate, max-min)"),
             ("demographic_parity_ratio", "Demographic parity ratio (lowest group flag rate / highest group flag rate)"),
             ("equal_opportunity_difference", "Equal opportunity difference (TPR, max-min)"),
             ("fpr_difference", "FPR difference (max-min)"),
             ("equalized_odds_difference", "Equalized odds difference (max of TPR and FPR gaps)"),
             ("ppv_difference", "Predictive value difference: PPV (max-min)"),
             ("npv_difference", "Predictive value difference: NPV (max-min)")]
    L = ["| Measure | Value | 95% bootstrap CI | Groups (max / min) |", "|---|---|---|---|"]
    for key, label in names:
        s = summary[key]
        val = s.get("diff", s.get("value"))
        grp = f"{s.get('max_group')} / {s.get('min_group')}" if s.get("max_group") else ""
        if s.get("status") != "ok":
            L.append(f"| {label} | {s['status']} | n/e | |")
        else:
            L.append(f"| {label} | {_num(val)} | {_ci_txt(boot.get(key))} | {grp} |")
    return L


def _ref_lines(refc: pd.DataFrame, boot_ref: dict) -> list[str]:
    L = ["Pairwise comparisons with the reference group. The flag-rate ratio here is group / reference "
         "(one pair at a time); it is **not** the demographic parity ratio above, which is lowest / highest "
         "across all listed groups.", "",
         "| Group vs reference | Flag-rate diff [95% CI] | Flag-rate ratio, group / reference [95% CI] | TPR diff [95% CI] | "
         "FPR diff [95% CI] | PPV diff [95% CI] | Reliability |", "|---|---|---|---|---|---|---|"]
    for _, r in refc.iterrows():
        b = boot_ref[r["group"]]
        L.append(f"| {r['group']} vs {r['reference']} | {_num(r['selection_diff'], sign=True)} {_ci_txt(b['selection_diff'])} | "
                 f"{_num(r['selection_ratio'])} {_ci_txt(b['selection_ratio'])} | "
                 f"{_num(r['tpr_diff'], sign=True)} {_ci_txt(b['tpr_diff'])} | "
                 f"{_num(r['fpr_diff'], sign=True)} {_ci_txt(b['fpr_diff'])} | "
                 f"{_num(r['ppv_diff'], sign=True)} {_ci_txt(b['ppv_diff'])} | "
                 f"{'reliable' if r['reliability'] == 'reliable' else '⚠ small'} |")
    return L


def interpret_attribute(attr: str, res: dict) -> list[str]:
    """Cautious, generated wording: detectable vs not-distinguishable; never 'fair'."""
    t, refc, bref = res["xgb"]["table"], res["xgb"]["reference"], res["xgb"]["boot"]["reference"]
    rel = t[t["reliability"] == "reliable"]
    L = []
    if len(rel) >= 2:
        L.append(f"- Observed default rates (reliable groups) range from {_pct(rel['default_rate'].min())} to "
                 f"{_pct(rel['default_rate'].max())}; flag rates from {_pct(rel['selection'].min())} to "
                 f"{_pct(rel['selection'].max())}.")
    for _, r in refc.iterrows():
        if r["reliability"] != "reliable":
            continue
        b = bref[r["group"]]
        for m, label in (("selection", "flag rate"), ("tpr", "true positive rate"), ("fpr", "false positive rate"),
                         ("ppv", "precision")):
            c = b[f"{m}_diff"]
            if c["status"] != "ok" or math.isnan(r[f"{m}_diff"]):
                continue
            lo, hi = c["ci"]
            if lo > 0 or hi < 0:
                L.append(f"- **{r['group']} vs {r['reference']}, {label}:** {r[f'{m}_diff']:+.3f} "
                         f"(unadjusted 95% CI [{lo:.3f}, {hi:.3f}]). The unadjusted interval excludes 0. This is "
                         "one of many comparisons in this audit, so multiple comparisons and sampling uncertainty "
                         "must be considered; it is not a definitive finding.")
    if len(L) <= 1:
        L.append("- No reference-group difference among reliable groups has a 95% interval excluding 0. "
                 "This means the sample cannot distinguish the gaps from zero; it does **not** show the groups "
                 "are treated equally.")
    small = t[t["reliability"] != "reliable"]["group"].tolist()
    if small:
        L.append(f"- Small groups ({', '.join(small)}) are reported but too small for reliable conclusions.")
    return L


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return _clean(o.to_dict(orient="records"))
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ================================================================ main
def audit_attribute(df, groups, attr, order, p, threshold, with_boot=True) -> dict:
    y = df[TARGET].to_numpy()
    table = group_metrics(y, p, groups[attr], order, threshold)
    ref = reference_group(table)
    headline = table[table["reliability"] == "reliable"]["group"].tolist()
    res = {"table": table, "reference_group": ref, "headline_groups": headline,
           "summary_reliable": disparity_summary(table[table["group"].isin(headline)]),
           "summary_all_estimable": disparity_summary(table),
           "reference": reference_comparison(table, ref)}
    if with_boot:
        res["boot"] = bootstrap_disparities(y, p, groups[attr], order, headline, ref, threshold)
    return res


def run(write_outputs: bool = True) -> dict:
    df, checks, sha_before = verify_predictions_file()
    groups = assign_groups(df)
    y = df[TARGET].to_numpy()
    p_x = df["p_xgb"].to_numpy().astype("float32")
    p_l = df["p_logreg"].to_numpy()

    R = {"integrity": checks, "sha_before": sha_before, "attributes": {}}
    for attr in ATTRIBUTES:
        order = ATTR_ORDER[attr]
        R["attributes"][attr] = {
            "xgb": audit_attribute(df, groups, attr, order, p_x, XGB_THRESHOLD),
            "xgb_0.5": audit_attribute(df, groups, attr, order, p_x, COMPARISON_THRESHOLD, with_boot=False),
            "lr": audit_attribute(df, groups, attr, order, p_l, LR_THRESHOLD),
            "calibration_xgb": group_calibration(y, p_x, groups[attr], order),
            "calibration_lr": group_calibration(y, p_l, groups[attr], order),
        }
    R["intersectional"] = {
        "table": group_metrics(y, p_x, groups["SEX x AGE"], SEXxAGE_ORDER, XGB_THRESHOLD),
        "calibration": group_calibration(y, p_x, groups["SEX x AGE"], SEXxAGE_ORDER),
    }
    R["edu_raw_counts"] = df["EDUCATION"].value_counts().sort_index().to_dict()
    R["mar_raw_counts"] = df["MARRIAGE"].value_counts().sort_index().to_dict()
    R["n"], R["pos"] = len(df), int(y.sum())

    if write_outputs:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        R["figures"] = {}
        for attr in ATTRIBUTES:
            f = FIG_DIR / f"step7_{attr.lower()}.png"
            plot_attribute(R["attributes"][attr]["xgb"]["table"], attr, f)
            R["figures"][attr] = f"figures/{f.name}"
        f = FIG_DIR / "step7_group_calibration.png"
        plot_group_calibration({a: R["attributes"][a]["calibration_xgb"] for a in ATTRIBUTES}, f)
        R["figures"]["calibration"] = f"figures/{f.name}"

    sha_after = sha256_bytes(PRED_PATH.read_bytes())
    R["sha_after"] = sha_after
    R["predictions_unchanged"] = sha_after == sha_before
    if not R["predictions_unchanged"]:
        raise IntegrityError("Predictions file changed during the audit")
    R["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if write_outputs:
        write_report(R)
        METRICS_PATH.write_text(json.dumps(_clean({
            "generated_utc": R["generated_utc"], "input": "data/processed/test_predictions.csv",
            "predictions_sha256_before": sha_before, "predictions_sha256_after": sha_after,
            "step6_recorded_predictions_sha256": STEP6_RECORDED_PREDICTIONS_SHA256,
            "thresholds": {"xgb_frozen": XGB_THRESHOLD, "lr_frozen": LR_THRESHOLD,
                           "comparison_only": COMPARISON_THRESHOLD},
            "rules": {"reliable_if": {"n": MIN_N, "defaulters": MIN_POS, "non_defaulters": MIN_NEG},
                      "not_estimable_if_denominator_below": MIN_DENOM,
                      "bootstrap": {"resamples": BOOT_N, "seed": BOOT_SEED, "type": "stratified within group"}},
            "integrity_checks": checks,
            "attributes": R["attributes"], "intersectional_sex_x_age": R["intersectional"],
            "education_raw_code_counts": R["edu_raw_counts"], "marriage_raw_code_counts": R["mar_raw_counts"],
        }), indent=2), encoding="utf-8")
    return R


def write_report(R: dict) -> None:
    L = ["# CreditScope - Step 7 Fairness and Bias Audit (educational)", "",
         f"Generated {R['generated_utc']} by `python -m creditscope.fairness`."
         + (f" {R['doc_revision']}" if R.get("doc_revision") else ""), "",
         "> **Educational audit, not a legal compliance certification.** These metrics describe statistical "
         "disparities between groups in one set of saved test predictions. A disparity is **not proof of "
         "discrimination**, and similar metrics are **not proof of fairness**. Data: Taiwan, 2005. "
         "Not for real lending decisions.", "",
         "## 1. Data and integrity", "",
         "- Input: **only** `data/processed/test_predictions.csv` (6,000 rows, written once by Step 6). "
         "The original test partition was not opened. No model was loaded or fitted; no threshold was selected.",
         f"- XGBoost frozen threshold **{XGB_THRESHOLD}**; logistic regression frozen threshold **{LR_THRESHOLD}**; "
         f"{COMPARISON_THRESHOLD} shown for context only.",
         "- Step 6 did **not** record a fingerprint of the predictions file, so it cannot be compared with an "
         "original fingerprint. Integrity is instead established by reproducing every Step 6 recorded number "
         "derivable from the file (below), and a Step 7 baseline fingerprint is now recorded. The Step 7 "
         "baseline fingerprint only detects changes made after this audit began; it does **not** authenticate "
         "the file as the original Step 6 output. Known historical limitations (Step 6 issues A, B, C) are "
         "recorded in `reports/step7_provenance.md`.", "",
         "| Integrity check | Result | Detail |", "|---|---|---|"]
    L += [f"| {c['check']} | {c['result']} | {c['detail']} |" for c in R["integrity"]]
    L += ["", f"Fingerprint before audit `{R['sha_before']}`; after audit `{R['sha_after']}`; "
          f"unchanged = {R['predictions_unchanged']}.", "",
          "## 2. Method", "",
          "- Groups fixed in advance: SEX (male, female); AGE (21-29, 30-39, 40-49, 50+); MARRIAGE (married, single, "
          "others, undocumented code 0); EDUCATION (graduate school, university, high school, others, "
          "undocumented codes 0/5/6).",
          f"- **Reliable group:** at least {MIN_N} customers, {MIN_POS} defaulters and {MIN_NEG} non-defaulters. "
          "Smaller groups are fully reported but flagged and excluded from headline summaries.",
          f"- **Not estimable (n/e):** any rate whose denominator is 0 or below {MIN_DENOM} (e.g. TPR for a group "
          "with no defaulters, precision for a group with no flagged customers). Never reported as 0.",
          "- Rates: 95% Wilson intervals. Disparities: 95% percentile intervals from "
          f"{BOOT_N:,} bootstrap resamples (seed {BOOT_SEED}), resampling within each group.",
          "- **Reference group** = the largest group of each attribute (fixed rule). Signed reference differences "
          "are the main reading. Max-min summaries are always >= 0 and tend to be inflated by noise, so their "
          "intervals cannot be used to test for 'no gap'.",
          "- Definitions: flag (selection) rate = share flagged; TPR = defaulters flagged; FPR = non-defaulters "
          "flagged; PPV = flagged who defaulted; NPV = not-flagged who did not default; equalized odds difference "
          "= larger of the TPR and FPR gaps.",
          "- **Demographic parity ratio** = the **lowest** group flag rate divided by the **highest** group flag "
          "rate among the listed (reliable) groups. It is a single across-group summary. It is different from the "
          "**pairwise flag-rate ratio** (group / reference group) reported in each reference comparison table.",
          "- All intervals are **unadjusted** for multiple comparisons. Many comparisons are made, so an interval "
          "excluding 0 is a signal worth examining, not a definitive finding.",
          "- The 0.8 ratio ('four-fifths rule') is mentioned only as a common screening heuristic from US "
          "employment guidance. It is not a legal standard for credit and not Taiwanese law.", ""]
    for attr in ATTRIBUTES:
        A = R["attributes"][attr]
        x = A["xgb"]
        L += [f"## {3 + ATTRIBUTES.index(attr)}. {attr}", ""]
        if attr == "SEX":
            L += ["SEX is **not** a model input: the model does not use SEX directly. Excluding SEX does **not** "
                  "guarantee equal outcomes across SEX groups, because other input features may be statistically "
                  "associated with SEX. Any differences below are observed in outcomes; they do not show how, or "
                  "whether, SEX-related information enters the predictions.", ""]
        if attr == "AGE":
            L += ["AGE **is** a model input (ranked 7th of 22 by mean |SHAP| in Step 5), so some AGE differences are "
                  "a direct consequence of the approved design.", ""]
        if attr == "EDUCATION":
            L += [f"Raw EDUCATION code counts: {R['edu_raw_counts']} (0/5/6 grouped as undocumented).", ""]
        if attr == "MARRIAGE":
            L += [f"Raw MARRIAGE code counts: {R['mar_raw_counts']} (0 = undocumented).", ""]
        L += [f"### XGBoost at frozen threshold {XGB_THRESHOLD}", ""] + _group_table(x["table"])
        L += ["", f"![{attr}]({R['figures'][attr]})" if "figures" in R else "", "",
              f"**Disparity summary - reliable groups only** ({', '.join(x['headline_groups']) or 'none'}):", ""]
        L += _disp_lines(x["summary_reliable"], x["boot"]["headline"]) + [""]
        L += [f"**Each group vs reference group `{x['reference_group']}`:**", ""]
        L += _ref_lines(x["reference"], x["boot"]["reference"]) + [""]
        L += ["**Interpretation (cautious):**", ""] + interpret_attribute(attr, A) + [""]
        L += ["### Context: XGBoost at threshold 0.5 (not selected; comparison only)", ""]
        L += _group_table(A["xgb_0.5"]["table"]) + [""]
        s5 = A["xgb_0.5"]["summary_reliable"]
        L += [f"Reliable groups at 0.5: demographic parity difference {_num(s5['demographic_parity_difference']['diff'])}, "
              f"ratio {_num(s5['demographic_parity_ratio']['value'])}, equal opportunity difference "
              f"{_num(s5['equal_opportunity_difference']['diff'])}, equalized odds difference "
              f"{_num(s5['equalized_odds_difference']['value'])}.", ""]
        lr = A["lr"]
        sl, sx = lr["summary_reliable"], x["summary_reliable"]
        L += [f"### Comparison: logistic regression at its frozen threshold {LR_THRESHOLD}", "",
              "| Measure (reliable groups) | XGBoost | Logistic regression |", "|---|---|---|",
              f"| Demographic parity difference | {_num(sx['demographic_parity_difference']['diff'])} | {_num(sl['demographic_parity_difference']['diff'])} {_ci_txt(lr['boot']['headline'].get('demographic_parity_difference'))} |",
              f"| Demographic parity ratio | {_num(sx['demographic_parity_ratio']['value'])} | {_num(sl['demographic_parity_ratio']['value'])} {_ci_txt(lr['boot']['headline'].get('demographic_parity_ratio'))} |",
              f"| Equal opportunity difference | {_num(sx['equal_opportunity_difference']['diff'])} | {_num(sl['equal_opportunity_difference']['diff'])} {_ci_txt(lr['boot']['headline'].get('equal_opportunity_difference'))} |",
              f"| Equalized odds difference | {_num(sx['equalized_odds_difference']['value'])} | {_num(sl['equalized_odds_difference']['value'])} {_ci_txt(lr['boot']['headline'].get('equalized_odds_difference'))} |",
              f"| PPV difference | {_num(sx['ppv_difference']['diff'])} | {_num(sl['ppv_difference']['diff'])} |",
              "", "The two models flag different numbers of customers overall (different thresholds), which affects "
              "every comparison above.", "",
              "### Calibration and ranking by group", "",
              "| Group | n | Observed default rate [95% CI] | XGB mean predicted | Pred - obs | Inside CI? | XGB AUC [95% CI] | LR mean predicted | LR AUC | Reliability |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for (_, c), (_, cl) in zip(A["calibration_xgb"].iterrows(), A["calibration_lr"].iterrows()):
            obs = (f"{_pct(c['observed_rate'])} [{_pct(c['observed_ci_low'])}, {_pct(c['observed_ci_high'])}]"
                   if not math.isnan(c["observed_rate"]) else "n/e")
            auc = (f"{c['auc']:.3f} [{c['auc_ci_low']:.3f}, {c['auc_ci_high']:.3f}]"
                   if c["auc_status"] == "ok" else "n/e")
            L.append(f"| {c['group']} | {c['n']:,} | {obs} | {_pct(c['mean_predicted'])} | "
                     f"{_num(c['predicted_minus_observed'], sign=True)} | "
                     f"{'n/e' if c['mean_predicted_inside_ci'] is None else ('yes' if c['mean_predicted_inside_ci'] else 'no')} | "
                     f"{auc} | {_pct(cl['mean_predicted'])} | {_num(cl['auc'])} | "
                     f"{'reliable' if c['reliability'] == 'reliable' else '⚠ small'} |")
        L.append("")
    L += [f"## {3 + len(ATTRIBUTES)}. SEX x AGE (descriptive only)", "",
          f"XGBoost at frozen threshold {XGB_THRESHOLD}. No disparity statistics are computed for these cells; "
          "many are small.", ""]
    L += _group_table(R["intersectional"]["table"])
    L += ["", "| Cell | Observed default rate | Mean predicted | Pred - obs |", "|---|---|---|---|"]
    for _, c in R["intersectional"]["calibration"].iterrows():
        L.append(f"| {c['group']} | {_pct(c['observed_rate'])} | {_pct(c['mean_predicted'])} | "
                 f"{_num(c['predicted_minus_observed'], sign=True)} |")
    if "figures" in R:
        L += ["", f"![Group calibration]({R['figures']['calibration']})"]
    L += ["", f"## {4 + len(ATTRIBUTES)}. Limitations and how to read this audit", "",
          "1. **Statistical disparity is not proof of discrimination.** Differences can arise from different base "
          "rates, historical patterns in the data, unrecorded factors, or chance. Establishing discrimination "
          "requires legal and causal analysis that this audit does not perform.",
          "2. **Similar metrics are not proof of fairness.** Groups can look similar on these metrics while "
          "differing on others, in sub-groups, or through proxies. This audit draws no overall fairness "
          "conclusion.",
          "3. **Fairness definitions conflict.** When default rates differ between groups, a model cannot in "
          "general equalise flag rates, error rates (TPR/FPR) and calibration at the same time (Kleinberg et al. "
          "2016; Chouldechova 2017). Which to prioritise is a policy and values decision.",
          "4. **Excluding SEX does not guarantee equal group outcomes.** The model does not use SEX directly, but "
          "other input features may be statistically associated with SEX. Measuring such associations "
          "requires the model inputs, which the predictions file does not contain (the test partition cannot be "
          "reopened); a proxy analysis on training data is a possible future step.",
          "5. **AGE is a model input**, so AGE differences partly reflect the approved design.",
          "6. **Recent repayment status dominates the model (Step 6).** If groups differ in how often members were "
          "recently late, flag rates differ too. PAY_0 is not in the predictions file, so this cannot be "
          "decomposed here.",
          "7. **Multiple comparisons.** Many intervals are reported; around 1 in 20 can exclude 0 by chance.",
          "8. **Small groups** (flagged) give unstable estimates; 'not estimable' means the data cannot support "
          "a value, not that the value is zero.",
          "9. **Single dataset and period** (Taiwan, 2005), an educational threshold, and an educational model. "
          "Results do not transfer to other populations or times.",
          "10. **Not a legal compliance certification.** Legal requirements depend on jurisdiction and context.", ""]
    REPORT_PATH.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    R = run()
    print(f"\nPredictions unchanged: {R['predictions_unchanged']}")
    for attr in ATTRIBUTES:
        x = R["attributes"][attr]["xgb"]
        cols = ["group", "n", "pos", "default_rate", "selection", "tpr", "fpr", "ppv", "npv",
                "tn", "fp", "fn", "tp", "reliability"]
        print(f"\n== {attr} (reference: {x['reference_group']}; headline: {x['headline_groups']})")
        print(x["table"][cols].round(4).to_string(index=False))
        s, b = x["summary_reliable"], x["boot"]["headline"]
        for k in ("demographic_parity_difference", "demographic_parity_ratio", "equal_opportunity_difference",
                  "fpr_difference", "equalized_odds_difference", "ppv_difference", "npv_difference"):
            v = s[k].get("diff", s[k].get("value"))
            print(f"   {k}: {_num(v, 4)} {_ci_txt(b.get(k), 4)}  [{s[k]['status']}]")
        print("   reference comparisons:")
        for _, r in x["reference"].iterrows():
            bb = x["boot"]["reference"][r["group"]]
            print(f"     {r['group']:>16}: sel {_num(r['selection_diff'], 4, True)} {_ci_txt(bb['selection_diff'], 4)} "
                  f"ratio {_num(r['selection_ratio'], 3)} | tpr {_num(r['tpr_diff'], 4, True)} {_ci_txt(bb['tpr_diff'], 4)} "
                  f"| fpr {_num(r['fpr_diff'], 4, True)} {_ci_txt(bb['fpr_diff'], 4)} | ppv {_num(r['ppv_diff'], 4, True)} "
                  f"{_ci_txt(bb['ppv_diff'], 4)} | {r['reliability']}")
        c = R["attributes"][attr]["calibration_xgb"]
        print(c[["group", "n", "observed_rate", "mean_predicted", "predicted_minus_observed",
                 "mean_predicted_inside_ci", "auc", "auc_ci_low", "auc_ci_high"]].round(4).to_string(index=False))
        sl = R["attributes"][attr]["lr"]["summary_reliable"]
        print(f"   LR: dp_diff {_num(sl['demographic_parity_difference']['diff'], 4)} dp_ratio "
              f"{_num(sl['demographic_parity_ratio']['value'], 4)} eo {_num(sl['equal_opportunity_difference']['diff'], 4)} "
              f"eodds {_num(sl['equalized_odds_difference']['value'], 4)}")
        s5 = R["attributes"][attr]["xgb_0.5"]["summary_reliable"]
        print(f"   XGB@0.5: dp_diff {_num(s5['demographic_parity_difference']['diff'], 4)} ratio "
              f"{_num(s5['demographic_parity_ratio']['value'], 4)} eo {_num(s5['equal_opportunity_difference']['diff'], 4)} "
              f"eodds {_num(s5['equalized_odds_difference']['value'], 4)}")
    print("\n== SEX x AGE")
    print(R["intersectional"]["table"][["group", "n", "pos", "default_rate", "selection", "tpr", "fpr", "ppv",
                                         "reliability"]].round(4).to_string(index=False))
    print(f"\nReport: {REPORT_PATH}\nMetrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
