import { render, screen } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { routes } from "../app/routes";
import { ThemeProvider } from "../components/layout/ThemeProvider";

/**
 * Render the full app (layout + routes) at a given path, without a browser.
 * Pages are lazy-loaded, so this waits until the first page has been loaded and rendered.
 */
export async function renderApp(path = "/") {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  const result = render(
    <ThemeProvider>
      <RouterProvider router={router} />
    </ThemeProvider>,
  );
  await screen.findByRole("heading", { level: 1 }, { timeout: 5000 });
  return { router, ...result };
}
