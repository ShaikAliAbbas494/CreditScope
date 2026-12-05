import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";
import { clearApiCache } from "../api/client";
import { mockApi } from "./mockApi";

// Every test starts with the recorded genuine API responses; tests can install another mode.
beforeEach(() => {
  mockApi("ok");
});

afterEach(() => {
  cleanup();
  clearApiCache();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs(); // tests that simulate the production build stub import.meta.env.DEV
  localStorage.clear();
  document.documentElement.classList.remove("dark");
});

// jsdom has no matchMedia; default to a light system theme in tests.
if (!window.matchMedia) {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  });
}
