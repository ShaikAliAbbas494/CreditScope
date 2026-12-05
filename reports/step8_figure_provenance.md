# CreditScope - Step 8 Figure Provenance Note

Written 2026-12-05 12:54 UTC, before Step 8 Phase 2. This note records the SHA-256 fingerprint of
each of the 16 existing figures in `reports/figures/`. It does not change any figure or earlier
report. No figure was regenerated, and `data/processed/test.csv` was not accessed.

## 1. What this baseline means and does not mean

- These fingerprints were computed from the files **as they are now**. They establish a
  **baseline from the current state only**: any later change to a figure can be detected by
  comparing against this list.
- They **do not prove historical integrity**. They cannot show that a figure is identical to what
  Step 5, 6 or 7 originally wrote, except where an earlier fingerprint was recorded (section 2).
- Fingerprints are of the exact bytes on disk.

## 2. Figures verified against an earlier recorded baseline (5)

These five Step 7 figures were fingerprinted when Step 7 was finalized, in
`reports/step7_provenance.md` (section 4). Their current fingerprints are **identical** to
those recorded values.

| Figure | SHA-256 | Earlier record |
|---|---|---|
| `step7_age.png` | `34d16ebb5657cf35ee4e95b3ccc6c2c560c831bfcdd88ae0372328de72037aea` | Matches Step 7 baseline |
| `step7_education.png` | `5ae323dfdf53da72330817aa11f4a32c2e4671d200e0009212b090dd61932f21` | Matches Step 7 baseline |
| `step7_group_calibration.png` | `57812aeca7fb842b4a247974f76b2766edfc35e227b7ace23079e212d54e51e6` | Matches Step 7 baseline |
| `step7_marriage.png` | `2bc3b436c4accd1e50a83bb876f010a6257c8ce092787d67dd6687bb83390f6e` | Matches Step 7 baseline |
| `step7_sex.png` | `ae174d1907e811e2c37b9066515a767e72129f77502e53e3c3f3e8562f88fe4c` | Matches Step 7 baseline |

Note: the Step 7 baseline itself was recorded at the end of Step 7, not by an independent
earlier process. It confirms these figures have not changed since then.

## 3. Figures with NO earlier recorded fingerprint (11): baseline starts here

No fingerprint was recorded for these figures when Step 5 or Step 6 created them. A search of the
project's reports, docs and app assets, and of the working notes and session record, found none.
**For these 11 figures, the fingerprints below are the first record. They do not show that the
files are unchanged since Step 5 or Step 6.**

| Figure | Created by | SHA-256 (first recorded here) |
|---|---|---|
| `shap_beeswarm_engineered.png` | Step 5 | `275293e6022ee3545ded2d8760472bc84e2730e77a0e0c050b6b0004c21bd4d8` |
| `shap_beeswarm_grouped.png` | Step 5 | `11c5547200eb18bc70ee661820e61c2cf2e2eb6be30011e88f2f95496ff23f92` |
| `shap_summary_bar_engineered.png` | Step 5 | `bee3630ca1046f37e825b4018505d3f7f80734638ed0ce62d2c8aa8ebf7b6cc0` |
| `shap_summary_bar_grouped.png` | Step 5 | `ffdade3d5b7b34305118bb822ca01927ff1286ddb8265cec97d4b9e5a85652ec` |
| `shap_waterfall_ID11421.png` | Step 5 | `e51bdda0ddeee23ad699bff1fce63d041554d69e9ad3952acaf877f45add3dd0` |
| `shap_waterfall_ID20722.png` | Step 5 | `474c482462f61339a616778b072d369dda7f0282d57c8624308cf0f60238b821` |
| `shap_waterfall_ID23360.png` | Step 5 | `cc65c25ffd45e0d9c56b383ca00c7482c91b8019b92246deaa8ed3dc40864393` |
| `shap_waterfall_ID2561.png` | Step 5 | `890feffc1619e10e85f0fbe25da57917be725a0d235566cdc884286169152a29` |
| `shap_waterfall_ID25985.png` | Step 5 | `c9b9e07206fcc4d1a11590b91b95d8c3c07106351b27c3b1d06cdb596409b1e2` |
| `step6_calibration_test.png` | Step 6 | `e5b479837a87ac340334b66e6d92276bda5ffdcd07ae2ce7b70d695eb0682742` |
| `step6_roc_pr_test.png` | Step 6 | `e80f11c811c296cf832c50f4f3c8b7b7b0a63b0825edac3caf847989431c98cd` |

Supporting observation only (not proof; timestamps can be altered): the files' last-modified
times match when they were created. The Step 5 figures show 10:58 UTC, during the Step 5 run.
The Step 6 figures show 11:17:38 UTC, the second Step 6 completed.

## 4. Machine-checkable list (all 16)

From the project root, on a system with `sha256sum`: copy the block below into a file and run
`sha256sum -c <file>`.

```
275293e6022ee3545ded2d8760472bc84e2730e77a0e0c050b6b0004c21bd4d8 *reports/figures/shap_beeswarm_engineered.png
11c5547200eb18bc70ee661820e61c2cf2e2eb6be30011e88f2f95496ff23f92 *reports/figures/shap_beeswarm_grouped.png
bee3630ca1046f37e825b4018505d3f7f80734638ed0ce62d2c8aa8ebf7b6cc0 *reports/figures/shap_summary_bar_engineered.png
ffdade3d5b7b34305118bb822ca01927ff1286ddb8265cec97d4b9e5a85652ec *reports/figures/shap_summary_bar_grouped.png
e51bdda0ddeee23ad699bff1fce63d041554d69e9ad3952acaf877f45add3dd0 *reports/figures/shap_waterfall_ID11421.png
474c482462f61339a616778b072d369dda7f0282d57c8624308cf0f60238b821 *reports/figures/shap_waterfall_ID20722.png
cc65c25ffd45e0d9c56b383ca00c7482c91b8019b92246deaa8ed3dc40864393 *reports/figures/shap_waterfall_ID23360.png
890feffc1619e10e85f0fbe25da57917be725a0d235566cdc884286169152a29 *reports/figures/shap_waterfall_ID2561.png
c9b9e07206fcc4d1a11590b91b95d8c3c07106351b27c3b1d06cdb596409b1e2 *reports/figures/shap_waterfall_ID25985.png
e5b479837a87ac340334b66e6d92276bda5ffdcd07ae2ce7b70d695eb0682742 *reports/figures/step6_calibration_test.png
e80f11c811c296cf832c50f4f3c8b7b7b0a63b0825edac3caf847989431c98cd *reports/figures/step6_roc_pr_test.png
34d16ebb5657cf35ee4e95b3ccc6c2c560c831bfcdd88ae0372328de72037aea *reports/figures/step7_age.png
5ae323dfdf53da72330817aa11f4a32c2e4671d200e0009212b090dd61932f21 *reports/figures/step7_education.png
57812aeca7fb842b4a247974f76b2766edfc35e227b7ace23079e212d54e51e6 *reports/figures/step7_group_calibration.png
2bc3b436c4accd1e50a83bb876f010a6257c8ce092787d67dd6687bb83390f6e *reports/figures/step7_marriage.png
ae174d1907e811e2c37b9066515a767e72129f77502e53e3c3f3e8562f88fe4c *reports/figures/step7_sex.png
```

**Lesson applied going forward:** every figure created from Step 8 on is fingerprinted at the time
it is written.
