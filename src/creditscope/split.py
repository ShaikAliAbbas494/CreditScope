"""Step 3: leakage-safe train/test split and 5,000-row training sample.

Run from the project root:
    python -m creditscope.split

What it does (no cleaning, no transformation, no rows deleted):
1. Reads the raw UCI .xls exactly as published (the real column names are on sheet row 2).
2. Groups rows whose MODEL FEATURES are identical, so identical profiles can never
   land on both sides of the split (duplicate-profile leakage).
3. Stratified + group-aware ~80/20 split (StratifiedGroupKFold, 5 folds, 1 fold = test).
4. Draws exactly 5,000 rows, stratified by target, from the TRAIN partition only.
5. Saves the three partitions (all 25 original columns) and a split report.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

# --- Approved settings -------------------------------------------------------
RANDOM_SEED = 42
N_FOLDS = 5  # one of five folds becomes the test set, which gives roughly 20%
TRAIN_SAMPLE_SIZE = 5_000

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default_of_credit_card_clients.xls"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_PATH = PROJECT_ROOT / "reports" / "split_report.md"

TARGET = "default payment next month"  # official UCI name, kept exactly
ID_COL = "ID"                          # kept in the data for traceability, never a feature
EXCLUDED_FROM_FEATURES = [ID_COL, "SEX"]  # SEX is only used for the fairness evaluation
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw sheet unchanged. header=1 because sheet row 1 holds X1..X23/Y codes."""
    return pd.read_excel(path, engine="xlrd", header=1)


def model_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDED_FROM_FEATURES + [TARGET]]


def profile_groups(df: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
    """Same group id for rows whose model features are identical, so they are kept together."""
    return df.groupby(feature_cols, sort=False).ngroup()


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    features = model_feature_columns(df)
    groups = profile_groups(df, features)

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    train_idx, test_idx = next(sgkf.split(df[features], df[TARGET], groups))

    train = df.iloc[train_idx].sort_values(ID_COL).reset_index(drop=True)
    test = df.iloc[test_idx].sort_values(ID_COL).reset_index(drop=True)

    # Exactly 5,000 rows, stratified by target, drawn ONLY from train.
    sample, _ = train_test_split(
        train,
        train_size=TRAIN_SAMPLE_SIZE,
        stratify=train[TARGET],
        random_state=RANDOM_SEED,
    )
    sample = sample.sort_values(ID_COL).reset_index(drop=True)
    return train, test, sample, groups


def _dist(s: pd.Series) -> dict:
    vc = s.value_counts().sort_index()
    return {int(k): {"count": int(v), "pct": round(100 * v / len(s), 2)} for k, v in vc.items()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(df, train, test, sample, groups) -> dict[str, bool]:
    """Every check must be True; otherwise the script stops with an error."""
    ids_all, ids_tr, ids_te, ids_s = (set(x[ID_COL]) for x in (df, train, test, sample))
    gid = pd.Series(groups.values, index=df[ID_COL])
    features = model_feature_columns(df)
    raw_by_id = df.set_index(ID_COL)

    checks = {
        "all 30,000 rows accounted for (train + test, no overlap)":
            len(df) == 30_000 and len(train) + len(test) == len(df)
            and ids_tr.isdisjoint(ids_te) and ids_tr | ids_te == ids_all,
        "no profile group appears in both partitions":
            set(gid[list(ids_tr)]).isdisjoint(set(gid[list(ids_te)])),
        "test rows identical to the raw data (not sampled or modified)":
            test.set_index(ID_COL).equals(raw_by_id.loc[test[ID_COL]]),
        "sample has exactly 5,000 rows, all from train, none from test":
            len(sample) == TRAIN_SAMPLE_SIZE and ids_s <= ids_tr and ids_s.isdisjoint(ids_te),
        "sample rows identical to the raw data":
            sample.set_index(ID_COL).equals(raw_by_id.loc[sample[ID_COL]]),
        "SEX and ID excluded from model features":
            "SEX" not in features and ID_COL not in features,
        "AGE and MARRIAGE included in model features":
            "AGE" in features and "MARRIAGE" in features,
        "original PAY column names present (no PAY_1)":
            all(c in features for c in PAY_COLS) and "PAY_1" not in df.columns,
        "PAY values unchanged (incl. -2, -1, 0)":
            all(x[PAY_COLS].equals(raw_by_id.loc[x[ID_COL], PAY_COLS].reset_index(drop=True))
                for x in (train, test, sample)),
        "official target name preserved in all outputs":
            all(TARGET in x.columns for x in (train, test, sample)),
        "all 25 original columns kept in every output":
            all(list(x.columns) == list(df.columns) for x in (train, test, sample)),
    }
    return checks


def write_report(df, train, test, sample, groups, checks, file_hashes) -> None:
    features = model_feature_columns(df)
    sizes = groups.value_counts()
    multi = sizes[sizes > 1]
    rows = [("Full dataset", df), ("Train partition", train), ("Test partition", test),
            ("Training sample", sample)]
    lines = [
        "# CreditScope - Split Report (Step 3)",
        "",
        "Generated by `python -m creditscope.split`. No rows were cleaned, transformed or deleted.",
        "",
        "## Settings",
        f"- Random seed: `{RANDOM_SEED}`",
        f"- Method: `StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True, random_state={RANDOM_SEED})`, "
        "first fold = test (~20%)",
        f"- Training sample: `train_test_split(train, train_size={TRAIN_SAMPLE_SIZE}, "
        f"stratify=target, random_state={RANDOM_SEED})`, drawn from the train partition only",
        "- Profile groups: rows with identical values in **all model features** "
        "(every column except ID, SEX and the target) share a group and stay in the same partition. "
        f"{len(multi)} groups contain more than one row ({int(multi.sum())} rows; largest group = {sizes.max()} rows).",
        "",
        "## Row counts and target distribution",
        "",
        f"| Partition | Rows | % of 30,000 | `{TARGET}` = 0 | = 1 |",
        "|---|---|---|---|---|",
    ]
    for name, x in rows:
        d = _dist(x[TARGET])
        lines.append(f"| {name} | {len(x):,} | {100 * len(x) / len(df):.2f}% | "
                     f"{d[0]['count']:,} ({d[0]['pct']}%) | {d[1]['count']:,} ({d[1]['pct']}%) |")
    lines += [
        "",
        "## Columns",
        f"- Target: `{TARGET}` (official UCI name)",
        f"- Kept in the data but **not** model features: `{ID_COL}` (traceability), "
        "`SEX` (fairness evaluation only)",
        f"- Model features ({len(features)}): " + ", ".join(f"`{c}`" for c in features),
        "",
        "Excluding SEX from the features does not guarantee fairness; it is evaluated separately.",
        "",
        "## Output files (`data/processed/`, not committed to Git)",
        "",
        "| File | Rows | SHA-256 |",
        "|---|---|---|",
    ]
    for fname, (n, h) in file_hashes.items():
        lines.append(f"| `{fname}` | {n:,} | `{h}` |")
    lines += ["", "## Verification", ""]
    lines += [f"- [{'x' if ok else ' '}] {name}" for name, ok in checks.items()]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df = load_raw()
    train, test, sample, groups = split(df)

    checks = verify(df, train, test, sample, groups)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit("Verification failed - nothing saved.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {"train_full.csv": train, "test.csv": test, "train_sample_5000.csv": sample}
    file_hashes = {}
    for fname, x in outputs.items():
        path = OUT_DIR / fname
        x.to_csv(path, index=False)
        # Round-trip check: reading the CSV back must give the identical table.
        assert pd.read_csv(path).equals(x), f"{fname} changed when saved"
        file_hashes[fname] = (len(x), _sha256(path))

    write_report(df, train, test, sample, groups, checks, file_hashes)
    print(f"\nSaved: {', '.join(outputs)} -> {OUT_DIR}")
    print(f"Report: {REPORT_PATH}")
    print(json.dumps({n: {"rows": len(x), "target": _dist(x[TARGET])}
                      for n, x in [("full", df), ("train", train), ("test", test), ("sample", sample)]},
                     indent=1))


if __name__ == "__main__":
    main()
