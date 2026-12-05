/**
 * TypeScript types for the CreditScope FastAPI backend (src/creditscope/api).
 * They mirror the Phase 1 response shapes. The fetching client is added in Phase 3.
 * Field names use the ORIGINAL dataset names (PAY_0, PAY_2 ... PAY_6; there is no PAY_1).
 */

export const PAY_FIELDS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"] as const;
export const BILL_FIELDS = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"] as const;
export const PAYMENT_FIELDS = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"] as const;

/** The 22 approved model inputs, in the model's order. SEX is not a model input. */
export const MODEL_INPUTS = [
  "LIMIT_BAL", "EDUCATION", "MARRIAGE", "AGE",
  ...PAY_FIELDS, ...BILL_FIELDS, ...PAYMENT_FIELDS,
] as const;

export type ModelInputName = (typeof MODEL_INPUTS)[number];
export type CustomerInput = Record<ModelInputName, number>;

export type SectionId = "profile" | "repayment" | "bill" | "payment";

// ------------------------------------------------------------------ GET /api/input-schema
export type FieldOption = { value: number; label: string; documented: boolean };
export type NumericRange = { kind: "numeric"; min: number; max: number };
export type CodeRange = { kind: "code"; observed_codes: Record<string, number> };

export type FieldSpec = {
  name: ModelInputName;
  label: string;
  section: SectionId;
  kind: "amount" | "integer" | "code";
  unit?: string;
  min: number;
  max: number;
  help: string;
  options?: FieldOption[];
  training_range: NumericRange | CodeRange | null;
};

export type InputSchemaResponse = {
  sections: Array<{ id: SectionId; title: string }>;
  fields: FieldSpec[];
  training_rows: number;
  note: string;
};

// ------------------------------------------------------------------ GET /api/examples
export type ExampleCustomer = { id: number; label: string; inputs: CustomerInput; verified_probability: number };
export type ExamplesResponse = { description: string; verification: string; customers: ExampleCustomer[] };

// ------------------------------------------------------------------ POST /api/predict
export type Contribution = { feature: ModelInputName; value: number; shap: number; description: string };
export type RangeWarning = { field: ModelInputName; value: number; message: string };

export type PredictionResponse = {
  probability: number;
  threshold: number;
  flagged: boolean;
  decision: "flagged" | "not_flagged";
  base_value_logodds: number;
  base_value_probability: number;
  logodds: number;
  contributions: Contribution[];
  raised: Contribution[];
  lowered: Contribution[];
  warnings: RangeWarning[];
  verification: {
    additivity_error_logodds: number;
    probability_error: number;
    native_shap_max_diff: number;
    tolerance_logodds: number;
    tolerance_probability: number;
    passed: boolean;
  };
  model_sha256: string;
  disclaimer: string;
};

/** 422 response: field location, message and type only (inputs are never echoed back). */
export type ValidationErrorResponse = { detail: Array<{ loc: string[]; msg: string; type: string }> };

// ------------------------------------------------------------------ GET /api/health, /api/model-info
export type HealthResponse = {
  status: "ok";
  model_sha256: string;
  trees_used: number;
  trees_stored: number;
  threshold: number;
  startup_checks: Record<string, boolean | number | null>;
};

export type MetricSet = { roc_auc: number; pr_auc: number; ks: number; brier: number; log_loss: number };

export type ModelInfo = {
  name: string;
  version: string;
  model_sha256: string;
  trees_used: number;
  trees_stored: number;
  threshold: number;
  threshold_repr: string;
  threshold_source: string;
  comparison_threshold: number;
  inputs: ModelInputName[];
  excluded_from_inputs: string[];
  engineered_features: number;
  training: { rows_fit: number; rows_validation: number; source: string; best_iteration: number; params: Record<string, unknown> };
  validation_metrics: MetricSet;
  test_metrics: { n: number; n_default: number; metrics: MetricSet; ci: Record<keyof MetricSet, [number, number]> };
  versions: Record<string, string>;
  dataset: { name: string; doi: string; license: string; creator: string };
  limitations: string[];
  disclaimer: string;
};

// ------------------------------------------------------------------ GET /api/visualization/test-predictions
export type HistogramBin = { bin_start: number; bin_end: number; non_default: number; default: number; total: number };
export type OperatingPoint = {
  name: "selected" | "0.5";
  threshold: number;
  fpr: number;
  tpr: number;
  precision: number;
  confusion: { tn: number; fp: number; fn: number; tp: number };
};
export type CurveBlock = {
  roc_auc: number;
  pr_auc: number;
  roc: { points_full: number; points_shown: number; fpr: number[]; tpr: number[] };
  pr: { points_full: number; points_shown: number; recall: number[]; precision: number[] };
  operating_points: OperatingPoint[];
};
export type VisualizationSummary = {
  generated_utc: string;
  title: string;
  data_source: string;
  source_sha256: string;
  n: number;
  n_default: number;
  consistency_checks: string;
  histogram: { model: string; bin_width: number; bins: HistogramBin[]; threshold: number; flagged_at_threshold: number };
  curves_note: string;
  xgboost: CurveBlock;
  logistic_regression: CurveBlock;
};

// ------------------------------------------------------------------ reports & figures
export type ReportListResponse = { reports: Array<{ id: string; title: string }> };
export type ReportResponse = { id: string; title: string; markdown: string };
export type FigureListResponse = { figures: Array<{ name: string; title: string; step: number }> };
