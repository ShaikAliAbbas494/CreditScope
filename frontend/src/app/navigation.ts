import { FileText, Gauge, LayoutDashboard, Scale, ScanSearch, type LucideIcon } from "lucide-react";

export type NavItem = {
  path: string;
  label: string;
  /** Short description shown under the page title in the top bar. */
  description: string;
  icon: LucideIcon;
};

export const NAV_ITEMS: NavItem[] = [
  {
    path: "/",
    label: "Overview",
    description: "Headline test performance and model information",
    icon: LayoutDashboard,
  },
  {
    path: "/predict",
    label: "Risk Prediction",
    description: "Score one customer with the trained XGBoost model and see why",
    icon: ScanSearch,
  },
  {
    path: "/performance",
    label: "Model Performance",
    description: "Held-out test metrics, error trade-offs and calibration",
    icon: Gauge,
  },
  {
    path: "/fairness",
    label: "Fairness & Bias",
    description: "Educational group-level audit of the model's outcomes",
    icon: Scale,
  },
  {
    path: "/reports",
    label: "Reports",
    description: "Original Step 4-7 reports, charts and provenance notes",
    icon: FileText,
  },
];

export function navItemForPath(pathname: string): NavItem | undefined {
  return NAV_ITEMS.find((item) => item.path === pathname);
}
