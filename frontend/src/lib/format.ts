/**
 * Number formatting used across the dashboard.
 *
 * Rule: a value that is missing or not estimable is shown as "n/e" (not estimable) or "—",
 * NEVER as 0. Zero is only shown when the value really is zero.
 */

export const NOT_ESTIMABLE = "n/e";
export const NOT_AVAILABLE = "—";

export type Maybe = number | null | undefined;

export function isFiniteNumber(v: Maybe): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/** 0.2213 -> "22.1%" */
export function formatPercent(v: Maybe, digits = 1, missing = NOT_ESTIMABLE): string {
  return isFiniteNumber(v) ? `${(v * 100).toFixed(digits)}%` : missing;
}

/** Fixed decimals: 0.77321 -> "0.773" */
export function formatDecimal(v: Maybe, digits = 3, missing = NOT_ESTIMABLE): string {
  return isFiniteNumber(v) ? v.toFixed(digits) : missing;
}

/** Signed decimals for differences and SHAP values: 0.029 -> "+0.029" */
export function formatSigned(v: Maybe, digits = 3, missing = NOT_ESTIMABLE): string {
  if (!isFiniteNumber(v)) return missing;
  const s = v.toFixed(digits);
  if (Number(s) === 0) return (0).toFixed(digits); // avoid "-0.000" / "+0.000"
  return v > 0 ? `+${s}` : s;
}

/** Thousands separators: 6000 -> "6,000" */
export function formatInteger(v: Maybe, missing = NOT_AVAILABLE): string {
  return isFiniteNumber(v) ? Math.round(v).toLocaleString("en-US") : missing;
}

/** Currency used by the dataset (New Taiwan dollars): 66008 -> "NT$66,008" */
export function formatNTD(v: Maybe, missing = NOT_AVAILABLE): string {
  if (!isFiniteNumber(v)) return missing;
  const abs = Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 2 });
  return v < 0 ? `-NT$${abs}` : `NT$${abs}`;
}

/** Confidence interval: [0.7586, 0.7877] -> "[0.759, 0.788]"; any missing bound -> "n/e" */
export function formatInterval(low: Maybe, high: Maybe, digits = 3): string {
  return isFiniteNumber(low) && isFiniteNumber(high)
    ? `[${low.toFixed(digits)}, ${high.toFixed(digits)}]`
    : NOT_ESTIMABLE;
}
