/**
 * Test double for the CreditScope API. It serves the RECORDED GENUINE responses in
 * src/test/fixtures (saved byte-for-byte from the running backend; see fixtures/manifest.json).
 * Nothing here invents a value: unknown requests fail loudly.
 */
import { vi } from "vitest";
import examples from "./fixtures/examples.json?raw";
import figures from "./fixtures/figures.json?raw";
import health from "./fixtures/health.json?raw";
import inputSchema from "./fixtures/input-schema.json?raw";
import metricsFairness from "./fixtures/metrics-fairness.json?raw";
import metricsPerformance from "./fixtures/metrics-performance.json?raw";
import modelInfo from "./fixtures/model-info.json?raw";
import predict20722 from "./fixtures/predict-20722.json?raw";
import predict2561 from "./fixtures/predict-2561.json?raw";
import predict422 from "./fixtures/predict-422.json?raw";
import reportStep6 from "./fixtures/report-step6-test.json?raw";
import reportStep7 from "./fixtures/report-step7-fairness.json?raw";
import reports from "./fixtures/reports.json?raw";
import visualization from "./fixtures/visualization.json?raw";

export const RAW = {
  health,
  modelInfo,
  inputSchema,
  examples,
  predict2561,
  predict20722,
  predict422,
  metricsPerformance,
  metricsFairness,
  visualization,
  reports,
  reportStep6,
  reportStep7,
  figures,
} as const;

/** Parsed copies for assertions. */
export const fx = Object.fromEntries(Object.entries(RAW).map(([k, v]) => [k, JSON.parse(v)])) as { [K in keyof typeof RAW]: any }; // eslint-disable-line @typescript-eslint/no-explicit-any

const GET: Record<string, string> = {
  "/api/health": health,
  "/api/model-info": modelInfo,
  "/api/input-schema": inputSchema,
  "/api/examples": examples,
  "/api/metrics/performance": metricsPerformance,
  "/api/metrics/fairness": metricsFairness,
  "/api/visualization/test-predictions": visualization,
  "/api/reports": reports,
  "/api/reports/step6-test": reportStep6,
  "/api/reports/step7-fairness": reportStep7,
  "/api/figures": figures,
};

const json = (body: string, status = 200) => new Response(body, { status, headers: { "Content-Type": "application/json" } });

/** Recorded predictions, keyed by the exact example inputs that produced them. */
function recordedPrediction(body: string): Response {
  const sent = JSON.parse(body) as Record<string, number>;
  for (const c of fx.examples.customers as Array<{ id: number; inputs: Record<string, number> }>) {
    const same = Object.keys(c.inputs).length === Object.keys(sent).length && Object.entries(c.inputs).every(([k, v]) => sent[k] === v);
    if (same && c.id === 2561) return json(predict2561);
    if (same && c.id === 20722) return json(predict20722);
  }
  throw new Error("mockApi: no recorded prediction for these inputs (only examples 2561 and 20722 were recorded)");
}

export type MockMode = "ok" | "network" | "proxy-down" | "server-error";

export type FetchCall = { url: string; method: string; body?: string };

/** Install a fetch mock. Returns the list of calls so tests can inspect what was sent. */
export function mockApi(mode: MockMode = "ok", overrides: Record<string, () => Response | Promise<Response>> = {}) {
  const calls: FetchCall[] = [];
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const method = init?.method ?? "GET";
    const body = typeof init?.body === "string" ? init.body : undefined;
    calls.push({ url, method, body });
    if (init?.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const path = url.replace(/^https?:\/\/[^/]+/, "");
    if (overrides[path]) return overrides[path]!();
    if (mode === "network") throw new TypeError("Failed to fetch");
    if (mode === "proxy-down") return new Response("", { status: 502 });
    if (mode === "server-error") return json('{"detail":"Internal error"}', 500);
    if (method === "POST" && path === "/api/predict") return recordedPrediction(body ?? "{}");
    const hit = GET[path];
    if (method === "GET" && hit !== undefined) return json(hit);
    return json('{"detail":"Not found"}', 404);
  });
  vi.stubGlobal("fetch", fn);
  return { fn, calls };
}

export { json as jsonResponse };
