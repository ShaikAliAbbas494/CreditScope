import type { CustomerInput, FieldSpec, ModelInputName } from "../../api/types";
import { formatInteger } from "../../lib/format";

export type FormValues = Partial<Record<ModelInputName, string>>;

/** Blocking problems: the API would reject the value (same limits as the backend schema). */
export function validateField(spec: FieldSpec, raw: string | undefined): string | null {
  const text = (raw ?? "").trim();
  if (text === "") return "Required.";
  const v = Number(text);
  if (!Number.isFinite(v)) return "Enter a number.";
  if (spec.kind !== "amount" && !Number.isInteger(v)) return "Enter a whole number.";
  if (spec.name === "LIMIT_BAL" && v <= 0) return "Must be greater than 0.";
  if (v < spec.min || v > spec.max) return `Allowed range: ${formatInteger(spec.min)} to ${formatInteger(spec.max)}.`;
  if (spec.options && !spec.options.some((o) => o.value === v)) return "Choose one of the listed codes.";
  return null;
}

/** Non-blocking note: the value is allowed but was not seen in the 4,000 training rows. */
export function trainingRangeNote(spec: FieldSpec, raw: string | undefined): string | null {
  const text = (raw ?? "").trim();
  const v = Number(text);
  if (text === "" || !Number.isFinite(v) || !spec.training_range) return null;
  const tr = spec.training_range;
  if (tr.kind === "numeric") {
    if (v < tr.min || v > tr.max) return `Outside the training range (${formatInteger(tr.min)} to ${formatInteger(tr.max)}); the estimate is less reliable.`;
    return null;
  }
  if (!(String(v) in tr.observed_codes)) return `Code ${v} did not appear in the training rows; the estimate is less reliable.`;
  return null;
}

export function validateAll(fields: FieldSpec[], values: FormValues): Partial<Record<ModelInputName, string>> {
  const errors: Partial<Record<ModelInputName, string>> = {};
  for (const f of fields) {
    const e = validateField(f, values[f.name]);
    if (e) errors[f.name] = e;
  }
  return errors;
}

/** Only called after validateAll passed: every value is a finite number. */
export function toCustomerInput(fields: FieldSpec[], values: FormValues): CustomerInput {
  return Object.fromEntries(fields.map((f) => [f.name, Number((values[f.name] ?? "").trim())])) as CustomerInput;
}

export function fromCustomerInput(input: CustomerInput): FormValues {
  return Object.fromEntries(Object.entries(input).map(([k, v]) => [k, String(v)])) as FormValues;
}
