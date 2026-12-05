/**
 * Deployment configuration checks (Vercel hosts the built frontend).
 *
 * These read the real config files, so a broken edit fails the test suite before it can break
 * the deployed site.
 */
import { describe, expect, it } from "vitest";
import { NAV_ITEMS } from "../app/navigation";
import packageLockRaw from "../../package-lock.json?raw";
import packageJsonRaw from "../../package.json?raw";
import vercelJsonRaw from "../../vercel.json?raw";

const vercel = JSON.parse(vercelJsonRaw) as { rewrites?: Array<{ source: string; destination: string }>; [k: string]: unknown };
const pkg = JSON.parse(packageJsonRaw) as { engines?: { node?: string } };
const lock = JSON.parse(packageLockRaw) as { packages: Record<string, { engines?: { node?: string } }> };

describe("vercel.json: single-page-app fallback", () => {
  it("rewrites every path to index.html, and does nothing else", () => {
    expect(vercel.rewrites).toEqual([{ source: "/(.*)", destination: "/index.html" }]);
    // Only the schema reference besides the rewrite: no redirects, headers or functions sneak in.
    expect(Object.keys(vercel).sort()).toEqual(["$schema", "rewrites"]);
  });

  it("covers every client-side route the app defines (direct links and page refreshes work)", () => {
    const pattern = new RegExp(`^${vercel.rewrites![0]!.source}$`);
    const paths = [...NAV_ITEMS.map((n) => n.path), "/fairness?tab=age", "/an-unknown-page"];
    expect(paths).toContain("/fairness");
    for (const path of paths) expect(path).toMatch(pattern);
  });
});

describe("Node.js version used for builds", () => {
  it("package.json pins the tested major version, 22.x", () => {
    expect(pkg.engines?.node).toBe("22.x");
  });

  it("package-lock.json records the same engines value (the two files stay consistent)", () => {
    expect(lock.packages[""]?.engines?.node).toBe(pkg.engines?.node);
  });
});
