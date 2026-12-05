/**
 * Typed client for the CreditScope FastAPI backend.
 *
 * Base URL: VITE_API_BASE_URL (see frontend/.env.example). Empty by default, so requests go to
 * the same origin ("/api/..."), which the Vite dev server forwards to http://127.0.0.1:8000.
 *
 * Privacy: customer inputs are sent only in the body of POST /api/predict. They are never
 * logged, stored, cached or put in a URL.
 */

import type { FairnessMetrics, PerformanceMetrics } from "./metricsTypes";
import type {
  CustomerInput,
  ExamplesResponse,
  FigureListResponse,
  HealthResponse,
  InputSchemaResponse,
  ModelInfo,
  PredictionResponse,
  ReportListResponse,
  ReportResponse,
  ValidationErrorResponse,
  VisualizationSummary,
} from "./types";

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

export type ApiErrorKind = "network" | "validation" | "http" | "parse" | "aborted";

/** One error type for every failure, with a message written for the person using the app. */
export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status?: number;
  /** For 422 responses: field name -> messages. Values are never echoed by the backend. */
  readonly fieldErrors: Record<string, string[]>;

  constructor(kind: ApiErrorKind, message: string, opts: { status?: number; fieldErrors?: Record<string, string[]> } = {}) {
    super(message);
    this.name = "ApiError";
    this.kind = kind;
    this.status = opts.status;
    this.fieldErrors = opts.fieldErrors ?? {};
  }
}

export const BACKEND_START_HINT = ".venv\\Scripts\\python.exe -m creditscope.api";

/** Shown for every "cannot reach the backend" failure; the explanation under it depends on the build. */
export const BACKEND_UNREACHABLE = "Cannot reach the CreditScope API.";

function parseValidation(body: unknown): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  const detail = (body as ValidationErrorResponse | null)?.detail;
  if (!Array.isArray(detail)) return out;
  for (const e of detail) {
    const field = e.loc?.[e.loc.length - 1] ?? "request";
    (out[field] ??= []).push(e.msg);
  }
  return out;
}

type RequestOptions = { method?: "GET" | "POST"; body?: unknown; signal?: AbortSignal };

export async function request<T>(path: string, { method = "GET", body, signal }: RequestOptions = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      signal,
      headers: body === undefined ? { Accept: "application/json" } : { Accept: "application/json", "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: method === "POST" ? "no-store" : "default",
    });
  } catch (err) {
    if (signal?.aborted || (err instanceof DOMException && err.name === "AbortError")) {
      throw new ApiError("aborted", "The request was cancelled.");
    }
    throw new ApiError("network", BACKEND_UNREACHABLE);
  }

  // 502/503/504 mean the backend is not available: the Vite dev proxy answers them when the local
  // backend is not running, and a hosting gateway can answer them while the server starts or wakes up.
  if ([502, 503, 504].includes(response.status)) {
    throw new ApiError("network", BACKEND_UNREACHABLE, { status: response.status });
  }

  let data: unknown = null;
  const text = await response.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      throw new ApiError("parse", `The API returned an unreadable response (HTTP ${response.status}).`, { status: response.status });
    }
  }

  if (response.status === 422) {
    throw new ApiError("validation", "Some inputs were rejected by the API.", { status: 422, fieldErrors: parseValidation(data) });
  }
  if (!response.ok) {
    const detail = typeof (data as { detail?: unknown } | null)?.detail === "string" ? (data as { detail: string }).detail : "";
    throw new ApiError("http", detail || `The API returned an error (HTTP ${response.status}).`, { status: response.status });
  }
  return data as T;
}

// ------------------------------------------------------------------ read-only data, cached
// These responses never change while the backend runs (they are verified historical files),
// so one in-memory copy per session is enough. reload() bypasses the cache.
const cache = new Map<string, Promise<unknown>>();

export function getCached<T>(path: string, { force = false, signal }: { force?: boolean; signal?: AbortSignal } = {}): Promise<T> {
  if (force) cache.delete(path);
  let p = cache.get(path) as Promise<T> | undefined;
  if (!p) {
    // Not tied to one component's signal: other pages may share the same request.
    p = request<T>(path);
    cache.set(path, p);
    p.catch(() => cache.delete(path)); // failures are retried next time
  }
  if (!signal) return p;
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(new ApiError("aborted", "The request was cancelled."));
    if (signal.aborted) return onAbort();
    signal.addEventListener("abort", onAbort, { once: true });
    p.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
  });
}

export function clearApiCache(): void {
  cache.clear();
}

type GetOpts = { force?: boolean; signal?: AbortSignal };

export const api = {
  health: (o?: GetOpts) => getCached<HealthResponse>("/api/health", o),
  modelInfo: (o?: GetOpts) => getCached<ModelInfo>("/api/model-info", o),
  inputSchema: (o?: GetOpts) => getCached<InputSchemaResponse>("/api/input-schema", o),
  examples: (o?: GetOpts) => getCached<ExamplesResponse>("/api/examples", o),
  performance: (o?: GetOpts) => getCached<PerformanceMetrics>("/api/metrics/performance", o),
  fairness: (o?: GetOpts) => getCached<FairnessMetrics>("/api/metrics/fairness", o),
  visualization: (o?: GetOpts) => getCached<VisualizationSummary>("/api/visualization/test-predictions", o),
  reports: (o?: GetOpts) => getCached<ReportListResponse>("/api/reports", o),
  report: (id: string, o?: GetOpts) => getCached<ReportResponse>(`/api/reports/${encodeURIComponent(id)}`, o),
  figures: (o?: GetOpts) => getCached<FigureListResponse>("/api/figures", o),
  /** Never cached: every call scores the given inputs afresh. */
  predict: (input: CustomerInput, signal?: AbortSignal) =>
    request<PredictionResponse>("/api/predict", { method: "POST", body: input, signal }),
};

export function figureUrl(name: string): string {
  return `${API_BASE_URL}/api/figures/${encodeURIComponent(name)}`;
}
