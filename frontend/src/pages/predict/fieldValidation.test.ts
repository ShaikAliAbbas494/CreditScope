import { describe, expect, it } from "vitest";
import type { FieldSpec, InputSchemaResponse } from "../../api/types";
import { RAW } from "../../test/mockApi";
import { toCustomerInput, trainingRangeNote, validateAll, validateField } from "./fieldValidation";

const schema = JSON.parse(RAW.inputSchema) as InputSchemaResponse;
const spec = (name: string) => schema.fields.find((f) => f.name === name) as FieldSpec;

describe("form validation uses the API's schema limits", () => {
  it("the recorded schema has exactly the 22 model inputs and no SEX", () => {
    expect(schema.fields).toHaveLength(22);
    expect(schema.fields.map((f) => f.name)).not.toContain("SEX");
  });

  it("requires a value and a number", () => {
    expect(validateField(spec("AGE"), "")).toBe("Required.");
    expect(validateField(spec("AGE"), "abc")).toBe("Enter a number.");
  });

  it("enforces whole numbers for codes and age, and the schema min/max", () => {
    expect(validateField(spec("AGE"), "30.5")).toBe("Enter a whole number.");
    expect(validateField(spec("AGE"), "20")).toMatch(/Allowed range: 21 to 100/);
    expect(validateField(spec("PAY_0"), "10")).toMatch(/Allowed range/);
    expect(validateField(spec("PAY_0"), "-2")).toBeNull();
    expect(validateField(spec("LIMIT_BAL"), "0")).toBe("Must be greater than 0.");
    expect(validateField(spec("BILL_AMT1"), "-500.5")).toBeNull();
    expect(validateField(spec("PAY_AMT1"), "-1")).toMatch(/Allowed range/);
  });

  it("warns (without blocking) outside the training range, using the schema's training data", () => {
    const limit = spec("LIMIT_BAL").training_range;
    expect(limit?.kind).toBe("numeric");
    if (limit?.kind !== "numeric") return;
    expect(trainingRangeNote(spec("LIMIT_BAL"), String(limit.max + 1))).toMatch(/Outside the training range/);
    expect(trainingRangeNote(spec("LIMIT_BAL"), String(limit.min))).toBeNull();
    // EDUCATION code 0 is allowed but was not observed in the 4,000 training rows.
    expect(validateField(spec("EDUCATION"), "0")).toBeNull();
    expect(trainingRangeNote(spec("EDUCATION"), "0")).toMatch(/did not appear/);
  });

  it("converts a valid form to numbers for the API", () => {
    const example = JSON.parse(RAW.examples).customers[0];
    const values = Object.fromEntries(Object.entries(example.inputs).map(([k, v]) => [k, String(v)]));
    expect(validateAll(schema.fields, values)).toEqual({});
    expect(toCustomerInput(schema.fields, values)).toEqual(example.inputs);
  });
});
