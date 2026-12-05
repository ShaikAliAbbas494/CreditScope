import { describe, expect, it, vi } from "vitest";
import { jsonResponse, mockApi, RAW } from "../test/mockApi";
import { api, ApiError, BACKEND_UNREACHABLE, getCached, request } from "./client";

describe("API client", () => {
  it("returns the recorded response unchanged", async () => {
    const info = await api.modelInfo();
    expect(info).toEqual(JSON.parse(RAW.modelInfo));
    expect(info.threshold).toBe(0.22131194174289703);
  });

  it("reports an unreachable backend as a network error with a neutral message", async () => {
    mockApi("network");
    const err = await api.health().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).kind).toBe("network");
    // The error itself names no local command; the page decides what explanation to show.
    expect((err as ApiError).message).toBe(BACKEND_UNREACHABLE);
  });

  it("treats the dev proxy's 502 as the backend being down", async () => {
    mockApi("proxy-down");
    await expect(api.health()).rejects.toMatchObject({ kind: "network", status: 502, message: BACKEND_UNREACHABLE });
  });

  it.each([503, 504])("treats a gateway %i (e.g. a hosted backend waking up) as the backend being unavailable", async (status) => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>waking up</html>", { status, headers: { "Content-Type": "text/html" } })));
    await expect(api.health()).rejects.toMatchObject({ kind: "network", status, message: BACKEND_UNREACHABLE });
  });

  it("maps a genuine 422 response to per-field messages (no values echoed)", async () => {
    mockApi("ok", { "/api/predict": () => jsonResponse(RAW.predict422, 422) });
    const err = (await request("/api/predict", { method: "POST", body: {} }).catch((e: unknown) => e)) as ApiError;
    expect(err.kind).toBe("validation");
    expect(err.fieldErrors).toEqual({
      PAY_0: ["Input should be less than or equal to 9"],
      SEX: ["Extra inputs are not permitted"],
    });
  });

  it("uses the server's message for other HTTP errors", async () => {
    mockApi("server-error");
    await expect(api.figures()).rejects.toMatchObject({ kind: "http", status: 500, message: "Internal error" });
  });

  it("caches read-only data, and force re-fetches", async () => {
    const { calls } = mockApi("ok");
    await api.reports();
    await api.reports();
    expect(calls.filter((c) => c.url.endsWith("/api/reports"))).toHaveLength(1);
    await api.reports({ force: true });
    expect(calls.filter((c) => c.url.endsWith("/api/reports"))).toHaveLength(2);
  });

  it("does not cache failures", async () => {
    mockApi("network");
    await expect(api.examples()).rejects.toBeInstanceOf(ApiError);
    mockApi("ok");
    await expect(api.examples()).resolves.toMatchObject({ customers: expect.any(Array) });
  });

  it("cancellation rejects with kind 'aborted'", async () => {
    const controller = new AbortController();
    const p = getCached("/api/metrics/fairness", { signal: controller.signal });
    controller.abort();
    await expect(p).rejects.toMatchObject({ kind: "aborted" });
  });

  it("predict sends inputs only in a POST body, never in the URL, and is never cached", async () => {
    const { calls } = mockApi("ok");
    const example = JSON.parse(RAW.examples).customers.find((c: { id: number }) => c.id === 2561);
    const r1 = await api.predict(example.inputs);
    await api.predict(example.inputs);
    const posts = calls.filter((c) => c.method === "POST");
    expect(posts).toHaveLength(2);
    expect(posts[0]!.url).toBe("/api/predict");
    expect(JSON.parse(posts[0]!.body!)).toEqual(example.inputs);
    expect(r1.probability).toBe(example.verified_probability);
  });

  it("never writes customer inputs to the console", async () => {
    const spies = (["log", "info", "warn", "error", "debug"] as const).map((m) => vi.spyOn(console, m).mockImplementation(() => {}));
    const example = JSON.parse(RAW.examples).customers[0];
    await api.predict(example.inputs);
    for (const s of spies) expect(s).not.toHaveBeenCalled();
    spies.forEach((s) => s.mockRestore());
  });
});
