import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { mockApi } from "../test/mockApi";
import { renderApp } from "../test/renderApp";
import { NAV_ITEMS } from "./navigation";

const PAGES = [
  { path: "/", heading: "Overview" },
  { path: "/predict", heading: "Risk Prediction" },
  { path: "/performance", heading: "Model Performance" },
  { path: "/fairness", heading: "Fairness & Bias" },
  { path: "/reports", heading: "Reports" },
];

describe("routing and layout", () => {
  it("sidebar lists the five pages", async () => {
    await renderApp("/");
    const nav = screen.getByRole("navigation", { name: "Main" });
    const links = within(nav).getAllByRole("link");
    expect(links.map((l) => l.textContent)).toEqual(NAV_ITEMS.map((n) => n.label));
    expect(links).toHaveLength(5);
  });

  it.each(PAGES)("$path renders its page with the disclaimer visible", async ({ path, heading }) => {
    await renderApp(path);
    expect(screen.getByRole("heading", { level: 1, name: heading })).toBeInTheDocument();
    const disclaimer = screen.getByRole("note", { name: "Educational disclaimer" });
    expect(disclaimer).toHaveTextContent(/not a lending decision/i);
    expect(document.title).toContain("CreditScope");
  });

  it("navigates between pages and marks the active link", async () => {
    const user = userEvent.setup();
    await renderApp("/");
    const nav = screen.getByRole("navigation", { name: "Main" });
    await user.click(within(nav).getByRole("link", { name: "Fairness & Bias" }));
    expect(await screen.findByRole("heading", { level: 1, name: "Fairness & Bias" })).toBeInTheDocument();
    expect(within(nav).getByRole("link", { name: "Fairness & Bias" })).toHaveAttribute("aria-current", "page");
  });

  it("unknown paths show a not-found page inside the layout", async () => {
    await renderApp("/does-not-exist");
    expect(screen.getByRole("heading", { level: 1, name: "Page not found" })).toBeInTheDocument();
    expect(screen.getByRole("note", { name: "Educational disclaimer" })).toBeInTheDocument();
  });
});

describe("backend not running: errors, never invented results", () => {
  it.each(PAGES)("$path shows an error with the start command and no numbers", async ({ path }) => {
    mockApi("network");
    await renderApp(path);
    const main = screen.getByRole("main");
    await waitFor(() => expect(within(main).getAllByText(/Cannot reach the CreditScope API/).length).toBeGreaterThan(0));
    expect(main.textContent).toMatch(/python\.exe -m creditscope\.api/);
    // Model results look like 0.773 or 22.1%; none may appear without the API.
    expect(main.textContent).not.toMatch(/\b0\.\d{2,}/);
    expect(main.textContent?.replaceAll("95% ", "")).not.toMatch(/\d%/);
  });

  it("overview KPI tiles show a dash, not a number, when loading fails", async () => {
    mockApi("proxy-down");
    await renderApp("/");
    for (const label of ["Test records", "ROC-AUC", "PR-AUC", "KS statistic", "Brier score"]) {
      expect(await screen.findByLabelText(`${label}: not loaded`)).toHaveTextContent("—");
    }
  });

  it.each(PAGES)("$path in the production build explains the sleeping free backend and hides the local command", async ({ path }) => {
    vi.stubEnv("DEV", false);
    mockApi("network");
    await renderApp(path);
    const main = screen.getByRole("main");
    await waitFor(() => expect(within(main).getAllByText(/Cannot reach the CreditScope API/).length).toBeGreaterThan(0));
    expect(main.textContent).toMatch(/goes to sleep after 15 minutes without use/);
    expect(main.textContent).toMatch(/about a minute/);
    expect(main.textContent).not.toMatch(/python\.exe|creditscope\.api|project folder/);
    // Every page loads data, so each offers the retry button the message refers to.
    expect(within(main).getAllByRole("button", { name: /try again/i }).length).toBeGreaterThan(0);
  });

  it("development build keeps the local start instructions and never mentions the hosting plan", async () => {
    mockApi("network");
    await renderApp("/performance");
    const main = screen.getByRole("main");
    await waitFor(() => expect(main.textContent).toMatch(/python\.exe -m creditscope\.api/));
    expect(main.textContent).not.toMatch(/free hosting plan|15 minutes/);
  });

  it("retry loads the data once the backend is back", async () => {
    const user = userEvent.setup();
    mockApi("network");
    await renderApp("/performance");
    const retry = (await screen.findAllByRole("button", { name: /try again/i }))[0]!;
    mockApi("ok");
    await user.click(retry);
    expect(await screen.findByRole("table", { name: /test metrics/i })).toBeInTheDocument();
  });
});

describe("mobile navigation", () => {
  it("opens as a dialog and closes on Escape and after navigating", async () => {
    const user = userEvent.setup();
    await renderApp("/");
    await user.click(screen.getByRole("button", { name: "Open navigation" }));
    const dialog = screen.getByRole("dialog", { name: "Navigation" });
    await user.keyboard("{Escape}");
    expect(dialog).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Open navigation" }));
    const nav = within(screen.getByRole("dialog", { name: "Navigation" })).getByRole("navigation");
    await user.click(within(nav).getByRole("link", { name: "Reports" }));
    expect(screen.queryByRole("dialog", { name: "Navigation" })).not.toBeInTheDocument();
    expect(await screen.findByRole("heading", { level: 1, name: "Reports" })).toBeInTheDocument();
  });
});
