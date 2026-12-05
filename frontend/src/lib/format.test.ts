import { describe, expect, it } from "vitest";
import {
  formatDecimal,
  formatInteger,
  formatInterval,
  formatNTD,
  formatPercent,
  formatSigned,
  NOT_ESTIMABLE,
} from "./format";

describe("missing values are never shown as zero", () => {
  const missing = [null, undefined, Number.NaN, Number.POSITIVE_INFINITY];
  it.each(missing)("%s -> n/e", (v) => {
    expect(formatPercent(v)).toBe(NOT_ESTIMABLE);
    expect(formatDecimal(v)).toBe(NOT_ESTIMABLE);
    expect(formatSigned(v)).toBe(NOT_ESTIMABLE);
    expect(formatInterval(v, 0.5)).toBe(NOT_ESTIMABLE);
    expect(formatInterval(0.5, v)).toBe(NOT_ESTIMABLE);
    expect(formatInteger(v)).not.toMatch(/0/);
    expect(formatNTD(v)).not.toMatch(/0/);
  });

  it("a real zero is shown as zero", () => {
    expect(formatPercent(0)).toBe("0.0%");
    expect(formatDecimal(0)).toBe("0.000");
    expect(formatInteger(0)).toBe("0");
  });
});

describe("formatting", () => {
  it("percent", () => expect(formatPercent(0.22131194174289703)).toBe("22.1%"));
  it("decimal", () => expect(formatDecimal(0.7732102244918659)).toBe("0.773"));
  it("signed adds + to positives only", () => {
    expect(formatSigned(0.0292)).toBe("+0.029");
    expect(formatSigned(-0.791)).toBe("-0.791");
  });
  it("signed never shows -0.000 or +0.000", () => {
    expect(formatSigned(-0.0001)).toBe("0.000");
    expect(formatSigned(0.0004)).toBe("0.000");
  });
  it("interval", () => expect(formatInterval(0.7585948694251645, 0.7876525655503145)).toBe("[0.759, 0.788]"));
  it("integer with separators", () => expect(formatInteger(6000)).toBe("6,000"));
  it("NT$ amounts, including negative bill balances", () => {
    expect(formatNTD(66008)).toBe("NT$66,008");
    expect(formatNTD(-500)).toBe("-NT$500");
  });
});
