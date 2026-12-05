/**
 * Types for the two historical result files the API serves byte-for-byte:
 *   GET /api/metrics/performance -> reports/step6_test_metrics.json (Step 6)
 *   GET /api/metrics/fairness    -> reports/step7_fairness_metrics.json (Step 7)
 * Only the fields the dashboard reads are typed. Values that could not be estimated are null,
 * with the reason in the matching "*_status" field.
 */

import type { MetricSet } from "./types";

export type MetricName = keyof MetricSet;
export type Confusion = { tn: number; fp: number; fn: number; tp: number };

export type ThresholdResult = {
  /** Rounded to 4 decimals in the file. Use threshold_*_full_precision for the exact value. */
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  flagged_pct: number;
  confusion: Confusion;
};

export type ModelResults = {
  metrics: MetricSet;
  ci: Record<MetricName, [number, number]>;
  thresholds: { selected: ThresholdResult; "0.5": ThresholdResult };
};

export type ValidationVsTest = {
  metric: MetricName;
  validation: number;
  val_ci_low: number;
  val_ci_high: number;
  test: number;
  test_ci_low: number;
  test_ci_high: number;
  test_minus_val: number;
  test_worse: boolean;
  test_inside_val_ci: boolean;
};

export type CalibrationBin = {
  bin: number;
  n: number;
  mean_predicted: number;
  observed_rate: number;
  ci_low: number;
  ci_high: number;
  predicted_inside_ci: boolean;
};

export type CalibrationSummary = {
  table: CalibrationBin[];
  ece: number;
  bins_inside_ci: number;
  n_bins: number;
  max_gap: number;
  intercept: number;
  slope: number;
  calibration_in_the_large: number;
};

export type ErrorAnalysisRow = {
  "PAY_0 group": string;
  rows: number;
  defaults: number;
  default_rate: number;
  mean_predicted: number;
  flagged_pct: number;
  recall: number;
  missed_defaulters: number;
  false_alarm_rate: number;
};

export type PerformanceMetrics = {
  generated_utc: string;
  n_used: number;
  n_test: number;
  n_test_pos: number;
  test_rate: number;
  threshold_xgb_full_precision: number;
  threshold_lr_full_precision: number;
  t_xgb_repr: string;
  t_lr_repr: string;
  xgb: ModelResults;
  lr: ModelResults;
  cmp_xgb: ValidationVsTest[];
  cmp_lr: ValidationVsTest[];
  cal_xgb: CalibrationSummary;
  cal_lr: CalibrationSummary;
  xgb_context: ThresholdResult[];
  auc_diff_test: { diff: number; ci: [number, number]; share_a_better: number };
  error_analysis: ErrorAnalysisRow[];
};

// ------------------------------------------------------------------ Step 7 fairness
export type Reliability = "reliable" | "small - interpret with caution";
export type Estimate = number | null;

export type GroupRow = {
  group: string;
  n: number;
  pos: number;
  neg: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  reliability: Reliability;
} & Record<`${RateName}`, Estimate> &
  Record<`${RateName}_ci_low` | `${RateName}_ci_high`, Estimate> &
  Record<`${RateName}_status`, string>;

export type RateName = "default_rate" | "selection" | "tpr" | "fpr" | "ppv" | "npv";

export type DiffSummary = { diff: Estimate; max_group?: string; min_group?: string; groups_used?: number; status: string };
export type ValueSummary = { value: Estimate; status: string };
export type DisparitySummary = {
  demographic_parity_difference: DiffSummary;
  demographic_parity_ratio: ValueSummary;
  equal_opportunity_difference: DiffSummary;
  fpr_difference: DiffSummary;
  equalized_odds_difference: ValueSummary;
  ppv_difference: DiffSummary;
  npv_difference: DiffSummary;
};
export type DisparityName = keyof DisparitySummary;

export type BootCi = { ci: [Estimate, Estimate]; valid_share: number; status: string };

export type ReferenceRow = {
  group: string;
  reference: string;
  reliability: Reliability;
  selection_diff: Estimate;
  tpr_diff: Estimate;
  fpr_diff: Estimate;
  ppv_diff: Estimate;
  npv_diff: Estimate;
  selection_ratio: Estimate;
};
export type ReferenceMeasure = "selection_diff" | "tpr_diff" | "fpr_diff" | "ppv_diff" | "npv_diff" | "selection_ratio";

export type AttributeModelResult = {
  table: GroupRow[];
  reference_group: string;
  headline_groups: string[];
  summary_reliable: DisparitySummary;
  summary_all_estimable: DisparitySummary;
  reference: ReferenceRow[];
  /** Bootstrap intervals exist for XGBoost and LR at their frozen thresholds, not for XGBoost at 0.5. */
  boot?: { headline: Record<DisparityName, BootCi>; reference: Record<string, Record<ReferenceMeasure, BootCi>> };
};

export type GroupCalibration = {
  group: string;
  n: number;
  defaults: number;
  reliability: Reliability;
  observed_rate: number;
  observed_ci_low: number;
  observed_ci_high: number;
  mean_predicted: number;
  predicted_minus_observed: number;
  mean_predicted_inside_ci: boolean;
  auc: Estimate;
  auc_ci_low: Estimate;
  auc_ci_high: Estimate;
  auc_status: string;
};

export type AttributeName = "SEX" | "AGE" | "MARRIAGE" | "EDUCATION";
export type FairnessModelKey = "xgb" | "xgb_0.5" | "lr";

export type FairnessMetrics = {
  generated_utc: string;
  input: string;
  thresholds: { xgb_frozen: number; lr_frozen: number; comparison_only: number };
  rules: {
    reliable_if: { n: number; defaulters: number; non_defaulters: number };
    not_estimable_if_denominator_below: number;
    bootstrap: { resamples: number; seed: number; type: string };
  };
  integrity_checks: Array<{ check: string; result: string; detail: string }>;
  attributes: Record<
    AttributeName,
    Record<FairnessModelKey, AttributeModelResult> & { calibration_xgb: GroupCalibration[]; calibration_lr: GroupCalibration[] }
  >;
  intersectional_sex_x_age: { table: GroupRow[]; calibration: GroupCalibration[] };
};
