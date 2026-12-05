# CreditScope - Step 7 Provenance Note

Written 2026-12-05 11:56 UTC. This is a record of fingerprints and known historical limitations. It does
not change any earlier file, and it makes **no** authenticity claim beyond what is stated below.

## 1. What the Step 7 baseline fingerprint means and does not mean

| File | SHA-256 (of the bytes on disk) |
|---|---|
| `data/processed/test_predictions.csv` | `e6b9072ea6227d43bcfbf2c015c86a3c2966ff720d71d312dfd76f616d61d68e` |

- This is the **Step 7 baseline**. It was first computed at the start of Step 7 (2026-12-05), not during Step 6.
- It can only detect changes made **after** that moment. It confirmed that the audit did not change the file
  (same fingerprint before and after).
- It **does not authenticate** the file as the original Step 6 output. Step 6 did not record a fingerprint
  for this file (Issue C below), so no fingerprint-based proof of origin exists.
- Evidence that the content matches what Step 6 produced comes from **content reproduction**. From this
  file alone, Step 7 re-derived every number recorded in `reports/step6_test_metrics.json` that depends on
  the predictions:
  - both models' metrics;
  - all 9 confusion matrices;
  - calibration tables and ECE;
  - the 2,000-resample bootstrap intervals and the paired AUC-difference interval (seed 42).

  All matched. This is strong evidence of matching content. It is not a cryptographic proof of origin.

## 2. Known historical limitations of Step 6 (Step 6 files were NOT modified)

### Issue A - preregistration fingerprint computed before line-ending translation
- `reports/step6.lock` records the preregistration fingerprint
  `0bff719f515ee6e0b2d1bb24f759350fb781dbfd7a94608ed47bdc1aae1e2d01`.
- The file's bytes on disk hash to
  `51c278f68bcd410cf3b77941722d3efe04d3a7ac2ebf702a178386f003c24fca`.
- **Cause:** `evaluate.write_preregistration` hashed the text in memory, then wrote it in Windows text
  mode, which converts `\n` to `\r\n`.
- **Verification:** replacing the 118 `\r\n` sequences with `\n` reproduces exactly `0bff719f...`. The
  file's last-modified time (11:14:31 UTC) is unchanged from the Step 6 run.
- **Status:** the content is consistent with the recorded fingerprint; the fingerprinting method was flawed.
  Not corrected in Step 6 files.

### Issue B - Step 6 report modification time after Step 6 completed
- `reports/step6_test_report.md` shows a last-modified time of 11:25:12 UTC. Step 6 completed at
  11:17:38 UTC. No Step 6 or Step 7 command wrote to it in that window.
- **Verification:** regenerating the report with Step 6's own `write_report` from
  `reports/step6_test_metrics.json` (written to a scratch location, not the project) produced a
  **byte-identical** file (12,075 bytes).
- **Status:** the content is unchanged; only the timestamp changed (likely an editor or previewer touching
  the file). Cause not confirmed.

### Issue C - no fingerprint recorded for the predictions file
- Step 6 saved `data/processed/test_predictions.csv` but did not record its fingerprint.
- **Status:** handled by content reproduction (section 1). Cannot be corrected retrospectively.

**Lesson applied going forward:** fingerprint the exact bytes written to disk, and record fingerprints for
every output at the time it is created.

## 3. Step 6 file fingerprints as observed at Step 7 (for future comparison only)

These are observations, not original Step 6 records.

| File | SHA-256 observed 2026-12-05 |
|---|---|
| `reports/step6_preregistration.json` | `51c278f68bcd410cf3b77941722d3efe04d3a7ac2ebf702a178386f003c24fca` |
| `reports/step6_test_report.md` | `133bc9d54473d038c27668f87da42be4328142a3571803e4ad856aec2f654405` |
| `reports/step6_test_metrics.json` | `b7b51bca1871c8e0460212c104b3558720a276a42cb3e7965b091413a35e7002` |
| `reports/step6.lock` | `7e2c694389c9448529f20eb0c7df6d061b2ec2ae7176c499a0f0a5f92a58c7f4` |

## 4. Step 7 output fingerprints (bytes on disk, after the documentation revision)

| File | SHA-256 |
|---|---|
| `reports/step7_fairness_report.md` | `61a8bf59bf20b16f5ad2070e53083653be3c9436b51ecb48e7f5325ffffc91b9` |
| `reports/step7_fairness_metrics.json` | `a5c8cabfeb4bd2e6442cc92562b00a0eb899ef85ea2609e84b1b9ceb8697d5bf` |
| `reports/figures/step7_sex.png` | `ae174d1907e811e2c37b9066515a767e72129f77502e53e3c3f3e8562f88fe4c` |
| `reports/figures/step7_age.png` | `34d16ebb5657cf35ee4e95b3ccc6c2c560c831bfcdd88ae0372328de72037aea` |
| `reports/figures/step7_marriage.png` | `2bc3b436c4accd1e50a83bb876f010a6257c8ce092787d67dd6687bb83390f6e` |
| `reports/figures/step7_education.png` | `5ae323dfdf53da72330817aa11f4a32c2e4671d200e0009212b090dd61932f21` |
| `reports/figures/step7_group_calibration.png` | `57812aeca7fb842b4a247974f76b2766edfc35e227b7ace23079e212d54e51e6` |
| `src/creditscope/fairness.py` | `4027dd9eae00f2263327eb610f55e28190220f98cc4bf6bd0d124972e24a9b18` |
| `tests/test_fairness.py` | `0faa39df7454ba068acf548220883cf6a80af9aa9647924a5df9532f50718d3e` |

The report was regenerated once for wording corrections (2026-12-05). Its numbers are identical to the
original Step 7 run, and the metrics JSON and figures were not rewritten (fingerprints unchanged).
