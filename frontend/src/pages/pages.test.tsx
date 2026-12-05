/**
 * Page tests against RECORDED GENUINE API responses (src/test/fixtures). Every expected value is
 * read from those fixtures, not typed in by hand, so the tests check that the page shows what the
 * API returned.
 */
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { formatDecimal, formatInteger, formatInterval, formatPercent } from "../lib/format";
import { fx, jsonResponse, mockApi, RAW } from "../test/mockApi";
import { renderApp } from "../test/renderApp";

describe("Overview", () => {
  it("shows the Step 6 test metrics from /api/model-info", async () => {
    await renderApp("/");
    const tm = fx.modelInfo.test_metrics;
    const kpis = screen.getByRole("region", { name: "Key performance indicators" });
    await within(kpis).findByText(formatInteger(tm.n));
    expect(within(kpis).getByText(formatDecimal(tm.metrics.roc_auc))).toBeInTheDocument();
    expect(within(kpis).getByText(`95% CI ${formatInterval(tm.ci.roc_auc[0], tm.ci.roc_auc[1])}`)).toBeInTheDocument();
    expect(within(kpis).getByText(formatDecimal(tm.metrics.pr_auc))).toBeInTheDocument();
    expect(within(kpis).getByText(formatDecimal(tm.metrics.ks))).toBeInTheDocument();
    expect(within(kpis).getByText(formatDecimal(tm.metrics.brier, 4))).toBeInTheDocument();
  });

  it("shows model details including the full fingerprint and exact threshold", async () => {
    await renderApp("/");
    expect(await screen.findByText(fx.modelInfo.model_sha256)).toBeInTheDocument();
    expect(screen.getAllByText(fx.modelInfo.threshold_repr).length).toBeGreaterThan(0);
    expect(fx.modelInfo.threshold_repr).toBe("0.22131194174289703");
    for (const l of fx.modelInfo.limitations) expect(screen.getAllByText(l).length).toBeGreaterThan(0);
  });

  it("the risk distribution table lists every recorded bin", async () => {
    await renderApp("/");
    const table = await screen.findByRole("table", { name: "Customers per predicted-probability band" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(fx.visualization.histogram.bins.length);
    const total = fx.visualization.histogram.bins.reduce((s: number, b: { total: number }) => s + b.total, 0);
    expect(total).toBe(fx.visualization.n);
    expect(screen.getByText(new RegExp(`${formatInteger(fx.visualization.histogram.flagged_at_threshold)} of ${formatInteger(fx.visualization.n)} customers`))).toBeInTheDocument();
  });
});

describe("Risk Prediction", () => {
  it("builds all 22 fields from /api/input-schema with the documented codes", async () => {
    await renderApp("/predict");
    const form = await screen.findByRole("form", { name: "Customer inputs" });
    for (const f of fx.inputSchema.fields) expect(within(form).getByLabelText(`${f.label} ${f.name}`)).toBeInTheDocument();
    expect(within(form).queryByText("SEX")).toBeNull();
    const edu = within(form).getByLabelText(/ EDUCATION$/) as HTMLSelectElement;
    const options = Array.from(edu.options).slice(1).map((o) => o.textContent);
    expect(options).toEqual(fx.inputSchema.fields.find((f: { name: string }) => f.name === "EDUCATION").options.map((o: { label: string }) => o.label));
  });

  it("blocks Predict until all inputs are valid, and sends nothing meanwhile", async () => {
    const user = userEvent.setup();
    const { calls } = mockApi("ok");
    await renderApp("/predict");
    await user.click(await screen.findByRole("button", { name: /predict risk/i }));
    expect(screen.getByText("Please fix 22 inputs")).toBeInTheDocument();
    expect(calls.some((c) => c.method === "POST")).toBe(false);
  });

  it("loads a verified example and shows the API's probability, decision and SHAP values", async () => {
    const user = userEvent.setup();
    await renderApp("/predict");
    await user.selectOptions(await screen.findByLabelText("Verified example customer"), "20722");
    await user.click(screen.getByRole("button", { name: "Load example" }));
    expect((screen.getByLabelText(/ PAY_0$/) as HTMLSelectElement).value).toBe(String(fx.predict20722.contributions.find((c: { feature: string }) => c.feature === "PAY_0").value));
    await user.click(screen.getByRole("button", { name: /predict risk/i }));

    const result = screen.getByRole("region", { name: "Prediction result" });
    expect(await within(result).findByTestId("probability")).toHaveTextContent(formatPercent(fx.predict20722.probability));
    expect(within(result).getByText(String(fx.predict20722.probability))).toBeInTheDocument();
    expect(within(result).getByTestId("decision")).toHaveTextContent("Flagged for review");
    expect(within(result).getByText(String(fx.predict20722.threshold))).toBeInTheDocument();
    expect(within(result).getByText(/Matches the verified Step 5 probability for customer 20722/)).toBeInTheDocument();
    for (const c of [...fx.predict20722.raised, ...fx.predict20722.lowered]) expect(within(result).getAllByText(c.description).length).toBeGreaterThan(0);
    const shapTable = within(result).getByRole("table", { name: "SHAP contribution of every input" });
    expect(within(shapTable).getAllByRole("row")).toHaveLength(23);
  });

  it("a not-flagged example shows 'Not flagged'", async () => {
    const user = userEvent.setup();
    await renderApp("/predict");
    await user.selectOptions(await screen.findByLabelText("Verified example customer"), "2561");
    await user.click(screen.getByRole("button", { name: "Load example" }));
    await user.click(screen.getByRole("button", { name: /predict risk/i }));
    expect(await screen.findByTestId("decision")).toHaveTextContent("Not flagged");
    expect(fx.predict2561.flagged).toBe(false);
  });

  it("marks the result as out of date when an input changes", async () => {
    const user = userEvent.setup();
    await renderApp("/predict");
    await user.click(await screen.findByRole("button", { name: "Load example" }));
    await user.click(screen.getByRole("button", { name: /predict risk/i }));
    await screen.findByTestId("probability");
    const age = screen.getByLabelText(/ AGE$/);
    await user.clear(age);
    await user.type(age, "45");
    expect(screen.getByText("Inputs changed")).toBeInTheDocument();
  });

  it("shows the API's own field messages for a 422 response", async () => {
    const user = userEvent.setup();
    const { jsonResponse, RAW } = await import("../test/mockApi");
    mockApi("ok", { "/api/predict": () => jsonResponse(RAW.predict422, 422) });
    await renderApp("/predict");
    await user.click(await screen.findByRole("button", { name: "Load example" }));
    await user.click(screen.getByRole("button", { name: /predict risk/i }));
    expect(await screen.findByText("Input should be less than or equal to 9")).toBeInTheDocument();
    expect(screen.getByText(/The API rejected these values/)).toBeInTheDocument();
  });

  it("explains a stopped backend when predicting", async () => {
    const user = userEvent.setup();
    await renderApp("/predict");
    await user.click(await screen.findByRole("button", { name: "Load example" }));
    mockApi("network");
    await user.click(screen.getByRole("button", { name: /predict risk/i }));
    expect(await screen.findByText("Prediction failed")).toBeInTheDocument();
    expect(screen.getAllByText(/Cannot reach the CreditScope API/).length).toBeGreaterThan(0);
  });

  it("in the production build, a failed prediction explains the cold start and Try again re-sends it", async () => {
    vi.stubEnv("DEV", false);
    const user = userEvent.setup();
    await renderApp("/predict");
    await user.click(await screen.findByRole("button", { name: "Load example" }));
    mockApi("network");
    await user.click(screen.getByRole("button", { name: /predict risk/i }));
    const alert = (await screen.findByText("Prediction failed")).closest("[role='alert']") as HTMLElement;
    expect(alert.textContent).toMatch(/goes to sleep after 15 minutes without use/);
    expect(alert.textContent).not.toMatch(/python\.exe/);
    // The backend is awake again: Try again sends the same inputs and shows the real result.
    mockApi("ok");
    await user.click(within(alert).getByRole("button", { name: /try again/i }));
    expect(await screen.findByText(formatPercent(fx.predict2561.probability))).toBeInTheDocument();
    expect(screen.queryByText("Prediction failed")).not.toBeInTheDocument();
  });

  it("a rejected input (422) gets no Try again button: retrying would not help", async () => {
    const user = userEvent.setup();
    await renderApp("/predict");
    await user.click(await screen.findByRole("button", { name: "Load example" }));
    mockApi("ok", { "/api/predict": () => jsonResponse(RAW.predict422, 422) });
    await user.click(screen.getByRole("button", { name: /predict risk/i }));
    await screen.findByText(/Please fix/);
    expect(screen.queryByText("Prediction failed")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /try again/i })).not.toBeInTheDocument();
  });
});

describe("Model Performance", () => {
  it("shows recorded metrics, both confusion matrices and the error analysis", async () => {
    await renderApp("/performance");
    const m = fx.metricsPerformance;
    const metrics = await screen.findByRole("table", { name: /test metrics/i });
    expect(within(metrics).getByText(formatDecimal(m.xgb.metrics.roc_auc))).toBeInTheDocument();
    expect(within(metrics).getByText(formatInterval(m.xgb.ci.roc_auc[0], m.xgb.ci.roc_auc[1]))).toBeInTheDocument();

    const frozen = screen.getByRole("table", { name: `XGBoost confusion matrix at threshold ${m.t_xgb_repr}` });
    for (const k of ["tn", "fp", "fn", "tp"]) expect(within(frozen).getByText(formatInteger(m.xgb.thresholds.selected.confusion[k]))).toBeInTheDocument();
    const half = screen.getByRole("table", { name: "XGBoost confusion matrix at comparison threshold 0.5" });
    for (const k of ["tn", "fp", "fn", "tp"]) expect(within(half).getByText(formatInteger(m.xgb.thresholds["0.5"].confusion[k]))).toBeInTheDocument();
    expect(screen.getByText("comparison only")).toBeInTheDocument();

    const err = screen.getByRole("table", { name: "Error analysis by September repayment status" });
    expect(within(err).getAllByRole("row")).toHaveLength(m.error_analysis.length + 1);
  });

  it("ROC/PR operating points equal the recorded confusion matrices", async () => {
    await renderApp("/performance");
    const tables = await screen.findAllByRole("table", { name: "Operating points" });
    expect(tables).toHaveLength(2);
    const sel = fx.visualization.xgboost.operating_points[0];
    expect(sel.confusion).toEqual(fx.metricsPerformance.xgb.thresholds.selected.confusion);
    expect(within(tables[0]!).getByText(`${sel.threshold} (frozen)`)).toBeInTheDocument();
  });
});

describe("Fairness & Bias", () => {
  it("shows the audit caveats", async () => {
    await renderApp("/fairness");
    expect(screen.getByText(/not proof of discrimination/i)).toBeInTheDocument();
    expect(screen.getByText(/not a legal compliance/i)).toBeInTheDocument();
    expect(screen.getAllByText(/unadjusted/i).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/does not use SEX directly/i).length).toBeGreaterThan(0);
  });

  it("implements all five audit views with recorded group counts", async () => {
    const user = userEvent.setup();
    await renderApp("/fairness");
    await screen.findByRole("table", { name: "Group metrics by SEX" });
    const views: Array<[string, string, Array<{ group: string; n: number }>]> = [
      ["SEX", "SEX", fx.metricsFairness.attributes.SEX.xgb.table],
      ["AGE", "AGE", fx.metricsFairness.attributes.AGE.xgb.table],
      ["MARRIAGE", "MARRIAGE", fx.metricsFairness.attributes.MARRIAGE.xgb.table],
      ["EDUCATION", "EDUCATION", fx.metricsFairness.attributes.EDUCATION.xgb.table],
      ["SEX × AGE", "SEX × AGE", fx.metricsFairness.intersectional_sex_x_age.table],
    ];
    for (const [tab, label, rows] of views) {
      await user.click(screen.getByRole("tab", { name: tab }));
      const table = screen.getByRole("table", { name: `Group metrics by ${label}` });
      for (const r of rows) {
        const row = within(table).getByText(r.group).closest("tr")!;
        expect(row).toHaveTextContent(formatInteger(r.n));
      }
    }
  });

  it("shows 'n/e' with the reason for values that could not be estimated, never 0", async () => {
    const user = userEvent.setup();
    await renderApp("/fairness");
    await user.click(await screen.findByRole("tab", { name: "MARRIAGE" }));
    const row = within(screen.getByRole("table", { name: "Group metrics by MARRIAGE" })).getByText("undocumented").closest("tr")!;
    const undoc = fx.metricsFairness.attributes.MARRIAGE.xgb.table.find((r: { group: string }) => r.group === "undocumented");
    expect(undoc.tpr).toBeNull();
    const ne = within(row).getAllByText("n/e");
    expect(ne.length).toBeGreaterThan(0);
    expect(ne[0]).toHaveAttribute("title", expect.stringMatching(/not estimable/));
    expect(within(row).getByText("small")).toBeInTheDocument();
  });

  it("disparity summary uses the recorded values and bootstrap intervals", async () => {
    const user = userEvent.setup();
    await renderApp("/fairness");
    await user.click(await screen.findByRole("tab", { name: "AGE" }));
    const res = fx.metricsFairness.attributes.AGE.xgb;
    const table = screen.getByRole("table", { name: "Disparity summary across reliable groups" });
    const row = within(table).getByText("Demographic parity ratio").closest("tr")!;
    expect(row).toHaveTextContent(formatDecimal(res.summary_reliable.demographic_parity_ratio.value));
    const ci = res.boot.headline.demographic_parity_ratio.ci;
    expect(row).toHaveTextContent(formatInterval(ci[0], ci[1]));
  });

  it("switching to the 0.5 comparison shows its recorded table and says no intervals were computed", async () => {
    const user = userEvent.setup();
    await renderApp("/fairness");
    await user.click(await screen.findByRole("radio", { name: /0\.5 \(comparison only\)/ }));
    const r = fx.metricsFairness.attributes.SEX["xgb_0.5"].table[0];
    const row = within(screen.getByRole("table", { name: "Group metrics by SEX" })).getByText(r.group).closest("tr")!;
    expect(row).toHaveTextContent(formatDecimal(r.selection));
    expect(screen.getByText(/no intervals were computed for the 0.5 comparison threshold/)).toBeInTheDocument();
  });
});

describe("Reports", () => {
  it("lists the reports and renders the selected one from the API", async () => {
    const user = userEvent.setup();
    await renderApp("/reports");
    const nav = await screen.findByRole("navigation", { name: "Reports" });
    expect(within(nav).getAllByRole("button")).toHaveLength(fx.reports.reports.length);
    await user.click(within(nav).getByRole("button", { name: fx.reportStep6.title }));
    const article = await screen.findByRole("article", { name: "Report content" });
    const firstHeading = fx.reportStep6.markdown.split(/\r?\n/)[0].replace(/^# /, "");
    expect(within(article).getByRole("heading", { level: 1, name: firstHeading })).toBeInTheDocument();
    // Report images resolve to allow-listed API figure URLs only.
    const imgs = within(article).getAllByRole("img");
    expect(imgs.length).toBeGreaterThan(0);
    for (const img of imgs) expect(img.getAttribute("src")).toMatch(/^\/api\/figures\/[a-z0-9_]+\.png$/i);
  });

  it("shows all 16 figures in the gallery", async () => {
    await renderApp("/reports");
    await waitFor(() => expect(screen.getAllByRole("img").length).toBe(16));
    expect(fx.figures.figures).toHaveLength(16);
    for (const f of fx.figures.figures) expect(screen.getByAltText(f.title)).toHaveAttribute("src", `/api/figures/${f.name}`);
  });

  it("does not render raw HTML or script links inside Markdown", async () => {
    const { jsonResponse } = await import("../test/mockApi");
    const body = JSON.stringify({ id: "step6-test", title: "t", markdown: '# T\n\n<script>alert(1)</script>\n\n[x](javascript:alert(1))\n\n![y](../../data/processed/test.csv)' });
    mockApi("ok", { "/api/reports/step6-test": () => jsonResponse(body) });
    await renderApp("/reports?report=step6-test");
    const article = await screen.findByRole("article", { name: "Report content" });
    expect(article.querySelector("script")).toBeNull();
    expect(article.querySelector('a[href^="javascript"]')).toBeNull();
    expect(article.querySelector("img")).toBeNull();
    expect(article).toHaveTextContent("[figure not available: y]");
  });
});
