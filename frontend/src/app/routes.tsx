import type { RouteObject } from "react-router";
import { AppLayout } from "../components/layout/AppLayout";
import { LoadingState } from "../components/ui/States";
import { NotFoundPage } from "../pages/NotFoundPage";

/**
 * Shared by the browser router (main.tsx) and the in-memory router used in tests.
 * Each page is loaded on first visit (its own JavaScript chunk), so opening one page does not
 * download the chart and Markdown code of the others.
 */
export const routes: RouteObject[] = [
  {
    element: <AppLayout />,
    hydrateFallbackElement: <LoadingState label="Loading page…" className="p-8" />,
    children: [
      { index: true, lazy: async () => ({ Component: (await import("../pages/OverviewPage")).OverviewPage }) },
      { path: "predict", lazy: async () => ({ Component: (await import("../pages/PredictPage")).PredictPage }) },
      { path: "performance", lazy: async () => ({ Component: (await import("../pages/PerformancePage")).PerformancePage }) },
      { path: "fairness", lazy: async () => ({ Component: (await import("../pages/FairnessPage")).FairnessPage }) },
      { path: "reports", lazy: async () => ({ Component: (await import("../pages/ReportsPage")).ReportsPage }) },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
];
