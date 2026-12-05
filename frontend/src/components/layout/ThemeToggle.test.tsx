import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { THEME_STORAGE_KEY } from "../../lib/theme";
import { renderApp } from "../../test/renderApp";

describe("theme", () => {
  it("defaults to the system theme (light in tests)", async () => {
    await renderApp("/");
    expect(document.documentElement).not.toHaveClass("dark");
    expect(screen.getByRole("button", { name: "Switch to dark theme" })).toBeInTheDocument();
  });

  it("toggles dark mode and remembers the choice", async () => {
    const user = userEvent.setup();
    await renderApp("/");
    await user.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(document.documentElement).toHaveClass("dark");
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");

    await user.click(screen.getByRole("button", { name: "Switch to light theme" }));
    expect(document.documentElement).not.toHaveClass("dark");
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");
  });

  it("restores a saved dark theme on start", async () => {
    localStorage.setItem(THEME_STORAGE_KEY, "dark");
    await renderApp("/");
    expect(document.documentElement).toHaveClass("dark");
  });
});
