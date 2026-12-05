"""Step 5: SHAP explanations for the exact 95-tree XGBoost model.

Run from the project root:
    python -m creditscope.explain

Safety rules:
- The saved pipeline (models/creditscope_xgb_pipeline.joblib) is only READ, never written.
  Its booster stores 145 trees, but the pipeline predicts with the first best_iteration+1 = 95.
  SHAP is therefore given an IN-MEMORY 95-tree copy (`booster[0:95]`), never the stored booster.
- Before any SHAP value is used, the copy must reproduce the pipeline's predictions, and
  SHAP values must add up to the model output (log-odds), then convert to the same probabilities.
- Data: the 1,000 validation rows only (rebuilt with train.validation_split from the 5,000-row
  sample). The held-out test partition is never opened.

SHAP describes how THIS MODEL uses each feature. It does not show that a feature causes default.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no window

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from creditscope.features import (EDUCATION_MAP, FEATURE_NAMES, ID_COL, MARRIAGE_MAP, PAY_COLS,
                                  RAW_INPUT_COLS, TARGET)
from creditscope.train import MODEL_PATH, METADATA_PATH, load_sample, validation_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "reports" / "step5_shap_report.md"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
REQUIRED_EXAMPLE_ID = 2561

# Tolerances: XGBoost computes in float32 (~7 significant digits).
TOL_LOGODDS = 1e-4
TOL_PROB = 1e-5
MIN_LISTED_SHAP = 0.001  # smallest |SHAP| (log-odds) named in plain-language text lists

# Months per UCI documentation (Sept 2005 = most recent).
_MONTH = {1: "Sep", 2: "Aug", 3: "Jul", 4: "Jun", 5: "May", 6: "Apr"}
_PAY_MONTH = dict(zip(PAY_COLS, ["Sep", "Aug", "Jul", "Jun", "May", "Apr"]))


# ---------------------------------------------------------------- model
def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pipeline(path: Path = MODEL_PATH):
    """Read-only load of the saved Step 4 pipeline."""
    return joblib.load(path)


def best_iteration_booster(pipeline) -> tuple[xgb.Booster, int, int]:
    """In-memory copy of the booster with exactly best_iteration+1 trees. Stored model untouched."""
    model = pipeline.named_steps["model"]
    full = model.get_booster()
    n_stored = full.num_boosted_rounds()
    n_used = int(model.best_iteration) + 1
    sliced = full[0:n_used]  # new Booster object; `full` is not modified
    if sliced.num_boosted_rounds() != n_used:
        raise RuntimeError(f"Slice has {sliced.num_boosted_rounds()} trees, expected {n_used}")
    if full.num_boosted_rounds() != n_stored:
        raise RuntimeError("Stored booster was modified by slicing")
    return sliced, n_used, n_stored


def _dmatrix(X_feat: pd.DataFrame) -> xgb.DMatrix:
    return xgb.DMatrix(X_feat, missing=np.nan)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype="float64")))


def verify_model_equivalence(pipeline, booster: xgb.Booster, X_raw: pd.DataFrame) -> dict:
    """The 95-tree copy must reproduce the pipeline; the 145-tree model must not."""
    X_feat = pipeline.named_steps["features"].transform(X_raw)
    model = pipeline.named_steps["model"]
    p_pipe = pipeline.predict_proba(X_raw)[:, 1]
    margin_pipe = model.predict(X_feat, output_margin=True)          # sklearn: uses best iteration
    d = _dmatrix(X_feat)
    margin_copy = booster.predict(d, output_margin=True)
    p_copy = booster.predict(d)
    p_all = model.get_booster().predict(d)                            # all stored trees
    res = {
        "rows": len(X_raw),
        "copy_feature_names_match": booster.feature_names == FEATURE_NAMES
                                    and list(X_feat.columns) == FEATURE_NAMES,
        "max_abs_diff_logodds_copy_vs_pipeline": float(np.max(np.abs(margin_copy - margin_pipe))),
        "max_abs_diff_prob_copy_vs_pipeline": float(np.max(np.abs(p_copy - p_pipe))),
        "max_abs_diff_prob_all_trees_vs_pipeline": float(np.max(np.abs(p_all - p_pipe))),
    }
    res["copy_matches_pipeline"] = (res["copy_feature_names_match"]
                                    and res["max_abs_diff_logodds_copy_vs_pipeline"] <= TOL_LOGODDS
                                    and res["max_abs_diff_prob_copy_vs_pipeline"] <= TOL_PROB)
    res["all_trees_differ_from_pipeline"] = res["max_abs_diff_prob_all_trees_vs_pipeline"] > 1e-3
    return res


# ---------------------------------------------------------------- SHAP
def compute_shap(booster: xgb.Booster, X_feat: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Exact TreeSHAP (tree-path-dependent) in log-odds units for the given booster."""
    explainer = shap.TreeExplainer(booster)
    values = np.asarray(explainer.shap_values(X_feat, check_additivity=False), dtype="float64")
    base = float(np.ravel(explainer.expected_value)[0])
    return values, base


def verify_shap(booster: xgb.Booster, X_feat: pd.DataFrame, values: np.ndarray, base: float,
                p_pipeline: np.ndarray) -> dict:
    d = _dmatrix(X_feat)
    margin = booster.predict(d, output_margin=True).astype("float64")
    recon = base + values.sum(axis=1)
    native = booster.predict(d, pred_contribs=True)  # XGBoost's own TreeSHAP; last column = bias
    res = {
        "shap_shape": list(values.shape),
        "max_abs_additivity_error_logodds": float(np.max(np.abs(recon - margin))),
        "max_abs_prob_error_vs_pipeline": float(np.max(np.abs(sigmoid(recon) - p_pipeline))),
        "max_abs_diff_vs_xgboost_native_shap": float(np.max(np.abs(native[:, :-1] - values))),
        "base_value_logodds": base,
        "base_value_native_logodds": float(native[0, -1]),
        "base_value_as_probability": float(sigmoid(base)),
    }
    res["additivity_ok"] = res["max_abs_additivity_error_logodds"] <= TOL_LOGODDS
    res["probability_ok"] = res["max_abs_prob_error_vs_pipeline"] <= TOL_PROB
    res["native_agreement_ok"] = (res["max_abs_diff_vs_xgboost_native_shap"] <= TOL_LOGODDS
                                  and abs(base - res["base_value_native_logodds"]) <= TOL_LOGODDS)
    return res


# ---------------------------------------------------------------- grouping
def raw_feature_of(engineered: str) -> str:
    for col in PAY_COLS:
        if engineered.startswith(f"{col}_"):
            return col
    for col in ("EDUCATION", "MARRIAGE"):
        if engineered.startswith(f"{col}_"):
            return col
    if engineered in RAW_INPUT_COLS:
        return engineered
    raise ValueError(f"Cannot map engineered feature {engineered!r}")


FEATURE_GROUPS: dict[str, str] = {f: raw_feature_of(f) for f in FEATURE_NAMES}


def group_to_raw_features(values: np.ndarray) -> pd.DataFrame:
    """Sum SHAP values of the engineered columns belonging to each of the 22 raw features."""
    df = pd.DataFrame(values, columns=FEATURE_NAMES)
    grouped = df.T.groupby(pd.Series(FEATURE_GROUPS)).sum().T
    return grouped[RAW_INPUT_COLS]


# ---------------------------------------------------------------- wording
def describe_value(feature: str, value) -> str:
    v = int(value) if float(value).is_integer() else value
    if feature in PAY_COLS:
        m = _PAY_MONTH[feature]
        if v == -1:
            return f"repayment status {m} 2005 = -1 (paid duly)"
        if v in (-2, 0):
            return f"repayment status {m} 2005 = {v} (undocumented code)"
        return f"repayment status {m} 2005 = {v} ({v} month{'s' if v > 1 else ''} late)"
    if feature == "LIMIT_BAL":
        return f"credit limit = NT${v:,}"
    if feature == "AGE":
        return f"age = {v}"
    if feature == "EDUCATION":
        return f"education code {v} ({EDUCATION_MAP[v].replace('_', ' ')})"
    if feature == "MARRIAGE":
        return f"marital-status code {v} ({MARRIAGE_MAP[v]})"
    if feature.startswith("BILL_AMT"):
        return f"bill amount {_MONTH[int(feature[-1])]} 2005 = NT${v:,}"
    if feature.startswith("PAY_AMT"):
        return f"amount paid {_MONTH[int(feature[-1])]} 2005 = NT${v:,}"
    return f"{feature} = {v}"


def describe_contribution(feature: str, value, shap_value: float) -> str:
    """Plain-language, non-causal sentence for one feature's contribution."""
    direction = "raised" if shap_value > 0 else "lowered"
    return (f"{feature}: {describe_value(feature, value)} — {direction} the model's risk estimate "
            f"({shap_value:+.3f} log-odds)")


# ---------------------------------------------------------------- selection
def select_examples(ids: np.ndarray, y: np.ndarray, p: np.ndarray, threshold: float) -> list[dict]:
    """Deterministic rule-based selection; ID 2561 always included. Ties broken by ID."""
    df = pd.DataFrame({"ID": ids, "y": y, "p": p})
    flag = df["p"] >= threshold
    chosen: list[dict] = []

    def add(rule: str, cand: pd.DataFrame, ascending: bool):
        cand = cand[~cand["ID"].isin([c["ID"] for c in chosen])]
        if len(cand):
            row = cand.sort_values(["p", "ID"], ascending=[ascending, True]).iloc[0]
            chosen.append({"ID": int(row["ID"]), "rule": rule})

    if REQUIRED_EXAMPLE_ID not in set(df["ID"]):
        raise ValueError(f"Required example ID {REQUIRED_EXAMPLE_ID} not in validation set")
    chosen.append({"ID": REQUIRED_EXAMPLE_ID, "rule": "Required example (defaulted, low predicted risk)"})
    add("Most confident correct alarm (defaulted, highest risk)", df[(df.y == 1) & flag], False)
    add("Most confident false alarm (did not default, highest risk)", df[(df.y == 0) & flag], False)
    add("Most confident miss (defaulted, lowest risk; excluding the required example)",
        df[(df.y == 1) & ~flag], True)
    df["dist"] = (df["p"] - threshold).abs()
    rest = df[~df["ID"].isin([c["ID"] for c in chosen])].sort_values(["dist", "ID"])
    chosen.append({"ID": int(rest.iloc[0]["ID"]), "rule": "Borderline (closest to the threshold)"})
    return chosen


# ---------------------------------------------------------------- plots
def _save(fig_name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / fig_name
    plt.gcf().savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    return f"figures/{fig_name}"


def plot_global(grouped: pd.DataFrame, X_raw: pd.DataFrame, values: np.ndarray,
                X_feat: pd.DataFrame, base: float) -> dict[str, str]:
    figs = {}
    g_expl = shap.Explanation(values=grouped.to_numpy(), base_values=np.full(len(grouped), base),
                              data=X_raw[RAW_INPUT_COLS].to_numpy(dtype=float),
                              feature_names=RAW_INPUT_COLS)
    e_expl = shap.Explanation(values=values, base_values=np.full(len(values), base),
                              data=X_feat.to_numpy(dtype=float), feature_names=FEATURE_NAMES)

    shap.plots.bar(g_expl, max_display=23, show=False)
    plt.title("Mean |SHAP| per raw feature (22 groups, validation n=1,000)")
    figs["summary_bar_grouped"] = _save("shap_summary_bar_grouped.png")

    shap.plots.beeswarm(g_expl, max_display=23, show=False)
    plt.title("SHAP beeswarm - 22 raw features (log-odds)")
    figs["beeswarm_grouped"] = _save("shap_beeswarm_grouped.png")

    shap.plots.bar(e_expl, max_display=16, show=False)
    plt.title("Mean |SHAP| - top 15 of 53 engineered features")
    figs["summary_bar_engineered"] = _save("shap_summary_bar_engineered.png")

    shap.plots.beeswarm(e_expl, max_display=16, show=False)
    plt.title("SHAP beeswarm - top 15 of 53 engineered features (log-odds)")
    figs["beeswarm_engineered"] = _save("shap_beeswarm_engineered.png")
    return figs


def plot_waterfall(row_id: int, grouped_row: np.ndarray, raw_row: np.ndarray, base: float,
                   prob: float) -> str:
    expl = shap.Explanation(values=grouped_row, base_values=base, data=raw_row,
                            feature_names=RAW_INPUT_COLS)
    shap.plots.waterfall(expl, max_display=11, show=False)
    plt.title(f"Customer ID {row_id}: predicted default probability {prob:.3f} (log-odds scale)")
    return _save(f"shap_waterfall_ID{row_id}.png")


# ---------------------------------------------------------------- tables
def global_importance_table(grouped: pd.DataFrame) -> pd.DataFrame:
    mean_abs = grouped.abs().mean()
    t = pd.DataFrame({"feature": grouped.columns, "mean_abs_shap": mean_abs.values,
                      "share_pct": 100 * mean_abs.values / mean_abs.sum(),
                      "raised_pct": 100 * (grouped > 0).mean().values,
                      "lowered_pct": 100 * (grouped < 0).mean().values})
    t = t.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    t.insert(0, "rank", range(1, len(t) + 1))
    return t


def engineered_importance_table(values: np.ndarray, top: int = 15) -> pd.DataFrame:
    df = pd.DataFrame(values, columns=FEATURE_NAMES)
    t = pd.DataFrame({"engineered_feature": FEATURE_NAMES, "mean_abs_shap": df.abs().mean().values})
    t = t.sort_values("mean_abs_shap", ascending=False).head(top).reset_index(drop=True)
    t.insert(0, "rank", range(1, len(t) + 1))
    return t


def explain_row(row_id: int, rule: str, val: pd.DataFrame, grouped: pd.DataFrame, base: float,
                p: np.ndarray, threshold: float, top: int = 5) -> dict:
    i = int(np.flatnonzero(val[ID_COL].to_numpy() == row_id)[0])
    contrib = grouped.iloc[i]
    raw = val.iloc[i]
    order = contrib.abs().sort_values(ascending=False).index
    # Text lists omit contributions that round to 0.000 (they stay visible in the waterfall plot).
    up = [f for f in order if contrib[f] >= MIN_LISTED_SHAP][:top]
    down = [f for f in order if contrib[f] <= -MIN_LISTED_SHAP][:top]
    fig = plot_waterfall(row_id, contrib.to_numpy(), raw[RAW_INPUT_COLS].to_numpy(dtype=float), base, p[i])
    return {
        "ID": row_id, "rule": rule, "actual": int(raw[TARGET]), "prob": float(p[i]),
        "flagged": bool(p[i] >= threshold), "logodds": float(base + contrib.sum()),
        "raised": [describe_contribution(f, raw[f], contrib[f]) for f in up],
        "lowered": [describe_contribution(f, raw[f], contrib[f]) for f in down],
        "figure": fig,
    }


# ---------------------------------------------------------------- report
def _md_table(df: pd.DataFrame, floatfmt: dict) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [format(r[c], floatfmt[c]) if c in floatfmt else str(r[c]) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(ctx: dict) -> None:
    eq, sv = ctx["equivalence"], ctx["shap_verification"]
    gi, ei = ctx["global_table"], ctx["engineered_table"]
    rank_of = dict(zip(gi["feature"], gi["rank"]))
    L = [
        "# CreditScope - Step 5 SHAP Explainability Report",
        "",
        f"Generated {ctx['generated_utc']} by `python -m creditscope.explain`.",
        "",
        "> **Educational prototype.** SHAP shows how this model uses each feature for its predictions. "
        "It does **not** show that any feature causes default, and it does not establish fairness. "
        "Not for real lending decisions.",
        "",
        "## 1. Which model is explained",
        "",
        f"- Saved pipeline `models/{MODEL_PATH.name}` stores **{ctx['n_stored']} trees**; it predicts with "
        f"the first **{ctx['n_used']}** (`best_iteration + 1`).",
        f"- SHAP is computed on an **in-memory {ctx['n_used']}-tree copy** (`booster[0:{ctx['n_used']}]`). "
        "The saved artifact is not modified "
        f"(SHA-256 before = after: `{ctx['artifact_sha_before'][:16]}...`, unchanged = {ctx['artifact_unchanged']}).",
        "- Data: the 1,000 validation rows from Step 4 (rebuilt with `train.validation_split`). "
        "The held-out test partition was not opened.",
        "",
        "## 2. Verification (all must pass before any SHAP value is used)",
        "",
        "| Check | Result | Value |",
        "|---|---|---|",
        f"| 95-tree copy reproduces pipeline (log-odds) | {'PASS' if eq['copy_matches_pipeline'] else 'FAIL'} | "
        f"max diff {eq['max_abs_diff_logodds_copy_vs_pipeline']:.2e} |",
        f"| 95-tree copy reproduces pipeline (probability) | {'PASS' if eq['copy_matches_pipeline'] else 'FAIL'} | "
        f"max diff {eq['max_abs_diff_prob_copy_vs_pipeline']:.2e} |",
        f"| All {ctx['n_stored']} stored trees give DIFFERENT predictions (check is sensitive) | "
        f"{'PASS' if eq['all_trees_differ_from_pipeline'] else 'FAIL'} | "
        f"max diff {eq['max_abs_diff_prob_all_trees_vs_pipeline']:.4f} |",
        f"| Feature names/order of copy = 53 FEATURE_NAMES | {'PASS' if eq['copy_feature_names_match'] else 'FAIL'} | |",
        f"| SHAP additivity in log-odds: base + sum(SHAP) = model log-odds | {'PASS' if sv['additivity_ok'] else 'FAIL'} | "
        f"max error {sv['max_abs_additivity_error_logodds']:.2e} |",
        f"| Probability conversion: sigmoid(base + sum(SHAP)) = pipeline probability | "
        f"{'PASS' if sv['probability_ok'] else 'FAIL'} | max error {sv['max_abs_prob_error_vs_pipeline']:.2e} |",
        f"| SHAP library = XGBoost native TreeSHAP (`pred_contribs`) | {'PASS' if sv['native_agreement_ok'] else 'FAIL'} | "
        f"max diff {sv['max_abs_diff_vs_xgboost_native_shap']:.2e} |",
        "",
        f"Tolerances: {TOL_LOGODDS:g} (log-odds), {TOL_PROB:g} (probability); XGBoost computes in float32. "
        f"Base value (model's average starting point): {sv['base_value_logodds']:.4f} log-odds "
        f"= {sv['base_value_as_probability']:.3f} probability.",
        "",
        "## 3. How to read SHAP values",
        "",
        "- Each customer starts at the **base value** (the model's average starting point).",
        "- A **positive** SHAP value means the feature **raised** this customer's predicted risk above that "
        "starting point; a **negative** value means it **lowered** it.",
        "- Values are in **log-odds** (the scale XGBoost adds up internally). They add up exactly to the "
        "model's log-odds output, which is then converted to a probability. Contributions do not add up on "
        "the probability scale, so the report shows log-odds plus the start and end probabilities.",
        "- Engineered columns are summed back into the **22 raw features** (e.g. PAY_0 = its five columns). "
        "This is valid because SHAP values are additive.",
        "",
        "## 4. Global feature importance (validation, n = 1,000)",
        "",
        "Mean |SHAP| = average size of a feature's push, in either direction. "
        "\"Raised %\" / \"lowered %\" = share of customers for whom it pushed risk up / down.",
        "",
        _md_table(gi, {"mean_abs_shap": ".4f", "share_pct": ".1f", "raised_pct": ".1f", "lowered_pct": ".1f"}),
        "",
        f"![Summary bar, 22 features]({ctx['figs']['summary_bar_grouped']})",
        "",
        f"![Beeswarm, 22 features]({ctx['figs']['beeswarm_grouped']})",
        "",
        "In the beeswarm, each dot is one customer; position = SHAP value; colour = the raw feature value "
        "(red high, blue low). For PAY columns colour follows the raw code, where -2/-1/0 are categories, "
        "not amounts.",
        "",
        "### Top 15 engineered features",
        "",
        _md_table(ei, {"mean_abs_shap": ".4f"}),
        "",
        f"![Summary bar, engineered]({ctx['figs']['summary_bar_engineered']})",
        "",
        f"![Beeswarm, engineered]({ctx['figs']['beeswarm_engineered']})",
        "",
        "### Notes on protected or sensitive attributes",
        "",
        f"- `SEX` is not a model input, so it has no SHAP value. That does **not** establish fairness; "
        "other features may act as proxies. Fairness is evaluated separately.",
        f"- `AGE` ranks **{rank_of['AGE']}** of 22 and `MARRIAGE` ranks **{rank_of['MARRIAGE']}** of 22 by mean |SHAP|. "
        "Both are model inputs by the approved design; their influence should be reviewed in the fairness step.",
        "",
        "## 5. Local explanations (selected validation customers)",
        "",
        f"Selection rules are fixed in `explain.select_examples` (threshold {ctx['threshold']} = the "
        "educational F1 threshold from Step 4, not a lending policy).",
        "",
    ]
    for ex in ctx["examples"]:
        outcome = "defaulted" if ex["actual"] == 1 else "did not default"
        decision = "flagged" if ex["flagged"] else "not flagged"
        L += [f"### Customer ID {ex['ID']} - {ex['rule']}",
              "",
              f"Actual: **{outcome}**. Predicted default probability **{ex['prob']:.3f}** "
              f"({decision} at {ctx['threshold']}). Started from the model average "
              f"{sv['base_value_as_probability']:.3f}; final log-odds {ex['logodds']:+.3f}.",
              "",
              "Factors that **raised** the model's estimate most:"]
        L += [f"- {s}" for s in ex["raised"]] or ["- none"]
        L += ["", "Factors that **lowered** the model's estimate most:"]
        L += [f"- {s}" for s in ex["lowered"]] or ["- none"]
        L += ["", f"![Waterfall ID {ex['ID']}]({ex['figure']})", ""]
        if ex["ID"] == REQUIRED_EXAMPLE_ID:
            L += ["**About this case:** the explanation shows which recorded patterns the model relied on to "
                  "give a low estimate. It cannot tell us why this customer actually defaulted: the reason is "
                  "not in the data. Cases like this are a known limitation of a model trained on six months of "
                  "billing and repayment history.", ""]
    L += [
        "## 6. Limitations",
        "",
        "- **Not causal.** SHAP describes the model's use of features, not real-world cause and effect.",
        "- **Correlated features share credit.** e.g. BILL_AMT1..6 move together; credit between them can be "
        "split somewhat arbitrarily. Grouped totals are more stable than individual months.",
        "- **Tree-path-dependent TreeSHAP** uses the training data's tree paths as the reference; a different "
        "SHAP variant (interventional, with a background sample) would give somewhat different values.",
        "- **Log-odds units**; contributions are not probability percentage points.",
        "- **1,000 validation rows only**, which were also used for early stopping and threshold selection.",
        "- **Undocumented codes** (PAY -2/0, EDUCATION 0/5/6, MARRIAGE 0): SHAP shows the model's use of them, "
        "but their real-world meaning is unconfirmed.",
        "- Explanations are **adverse-action-style reasons** for learning purposes. They are not legally "
        "compliant notices.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- main
def run(write_outputs: bool = True) -> dict:
    artifact_sha_before = file_sha256(MODEL_PATH)
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    threshold = float(meta["educational_threshold_f1_on_validation"])

    sample = load_sample()
    _fit, val = validation_split(sample)
    X_raw = val[RAW_INPUT_COLS]
    y = val[TARGET].to_numpy()

    pipeline = load_pipeline()
    booster, n_used, n_stored = best_iteration_booster(pipeline)
    equivalence = verify_model_equivalence(pipeline, booster, X_raw)
    if not (equivalence["copy_matches_pipeline"] and equivalence["all_trees_differ_from_pipeline"]):
        raise SystemExit(f"Model equivalence failed - no SHAP computed: {equivalence}")

    X_feat = pipeline.named_steps["features"].transform(X_raw)
    p = booster.predict(_dmatrix(X_feat)).astype("float64")  # 95-tree predictions used throughout
    p_pipeline = pipeline.predict_proba(X_raw)[:, 1]

    values, base = compute_shap(booster, X_feat)
    shap_check = verify_shap(booster, X_feat, values, base, p_pipeline)
    if not (shap_check["additivity_ok"] and shap_check["probability_ok"]
            and shap_check["native_agreement_ok"]):
        raise SystemExit(f"SHAP verification failed: {shap_check}")

    grouped = group_to_raw_features(values)
    result = {"equivalence": equivalence, "shap_verification": shap_check, "n_used": n_used,
              "n_stored": n_stored, "threshold": threshold, "values": values, "base": base,
              "grouped": grouped, "val": val, "p": p, "X_feat": X_feat}
    if not write_outputs:
        result["artifact_unchanged"] = file_sha256(MODEL_PATH) == artifact_sha_before
        return result

    figs = plot_global(grouped, X_raw, values, X_feat, base)
    examples = [explain_row(e["ID"], e["rule"], val, grouped, base, p, threshold)
                for e in select_examples(val[ID_COL].to_numpy(), y, p, threshold)]
    artifact_sha_after = file_sha256(MODEL_PATH)
    result.update({
        "figs": figs, "examples": examples,
        "global_table": global_importance_table(grouped),
        "engineered_table": engineered_importance_table(values),
        "artifact_sha_before": artifact_sha_before,
        "artifact_unchanged": artifact_sha_after == artifact_sha_before,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    })
    if not result["artifact_unchanged"]:
        raise SystemExit("Model artifact changed during Step 5 - aborting")
    write_report(result)
    return result


def main() -> None:
    r = run()
    print(json.dumps({"equivalence": r["equivalence"], "shap_verification": r["shap_verification"],
                      "trees_used": r["n_used"], "trees_stored": r["n_stored"],
                      "artifact_unchanged": r["artifact_unchanged"]}, indent=1))
    print("\nGLOBAL IMPORTANCE (22 raw features)")
    print(r["global_table"].round(4).to_string(index=False))
    print("\nTOP 15 ENGINEERED")
    print(r["engineered_table"].round(4).to_string(index=False))
    for ex in r["examples"]:
        print(f"\n--- ID {ex['ID']} | {ex['rule']} | actual={ex['actual']} p={ex['prob']:.3f} "
              f"flagged={ex['flagged']}")
        print("  raised:", *ex["raised"], sep="\n    ")
        print("  lowered:", *ex["lowered"], sep="\n    ")
    print(f"\nReport: {REPORT_PATH}\nFigures: {sorted(r['figs'].values()) + [e['figure'] for e in r['examples']]}")


if __name__ == "__main__":
    main()
