import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { Button } from "./Button";
import { DataTable } from "./DataTable";
import { KpiTile } from "./KpiTile";
import { DataPendingState, EmptyState, ErrorState, LoadingState } from "./States";
import { Tabs } from "./Tabs";

describe("KpiTile", () => {
  it("shows the value only when ready", () => {
    render(<KpiTile label="ROC-AUC" value="0.773" detail="95% CI [0.759, 0.788]" />);
    expect(screen.getByText("0.773")).toBeInTheDocument();
    expect(screen.getByText("95% CI [0.759, 0.788]")).toBeInTheDocument();
  });

  it("never shows a number while loading, pending or failed", () => {
    const { container, rerender } = render(<KpiTile label="ROC-AUC" value="0.773" status="loading" />);
    expect(container.textContent).not.toContain("0.773");
    expect(container.firstChild).toHaveAttribute("aria-busy", "true");
    rerender(<KpiTile label="ROC-AUC" value="0.773" status="pending" />);
    expect(container.textContent).not.toContain("0.773");
    expect(screen.getByLabelText("ROC-AUC: not loaded")).toHaveTextContent("—");
    rerender(<KpiTile label="ROC-AUC" value="0.773" status="error" />);
    expect(container.textContent).not.toContain("0.773");
    expect(screen.getByText("Could not load")).toBeInTheDocument();
  });
});

describe("state components", () => {
  it("loading is announced as a status", () => {
    render(<LoadingState label="Loading metrics" />);
    expect(screen.getByRole("status")).toHaveTextContent("Loading metrics");
  });

  it("error is an alert with a working retry button", async () => {
    const onRetry = vi.fn();
    render(<ErrorState title="Could not reach the API" message="Is the backend running?" onRetry={onRetry} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Could not reach the API");
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it("empty and data-pending states describe what will appear and where it comes from", () => {
    render(
      <>
        <EmptyState title="No prediction yet">Fill in the form.</EmptyState>
        <DataPendingState title="Metrics not loaded yet" source="GET /api/metrics/performance" />
      </>,
    );
    expect(screen.getByText("No prediction yet")).toBeInTheDocument();
    expect(screen.getByText("GET /api/metrics/performance")).toBeInTheDocument();
  });
});

describe("Button", () => {
  it("is disabled and busy while loading", () => {
    render(<Button loading>Predict Risk</Button>);
    const b = screen.getByRole("button", { name: "Predict Risk" });
    expect(b).toBeDisabled();
    expect(b).toHaveAttribute("aria-busy", "true");
  });
});

describe("Tabs", () => {
  function Harness() {
    const [v, setV] = useState("a");
    return (
      <Tabs label="Attribute" value={v} onChange={setV} items={[{ id: "a", label: "A" }, { id: "b", label: "B" }, { id: "c", label: "C" }]}>
        <p>panel {v}</p>
      </Tabs>
    );
  }

  it("supports arrow keys, Home and End", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    screen.getByRole("tab", { name: "A" }).focus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "B" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "B" })).toHaveFocus();
    await user.keyboard("{End}");
    expect(screen.getByRole("tabpanel")).toHaveTextContent("panel c");
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "A" })).toHaveAttribute("aria-selected", "true");
    await user.keyboard("{ArrowLeft}");
    expect(screen.getByRole("tab", { name: "C" })).toHaveAttribute("aria-selected", "true");
  });
});

describe("DataTable", () => {
  type Row = { group: string; n: number };
  const columns = [
    { key: "g", header: "Group", render: (r: Row) => r.group },
    { key: "n", header: "n", render: (r: Row) => r.n, align: "right" as const },
  ];

  it("renders rows with an accessible caption", () => {
    render(<DataTable caption="Groups" columns={columns} rows={[{ group: "x", n: 1 }]} rowKey={(r) => r.group} />);
    expect(screen.getByRole("table", { name: "Groups" })).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "x" })).toBeInTheDocument();
  });

  it("shows the empty state when there are no rows", () => {
    render(<DataTable caption="Groups" columns={columns} rows={[]} rowKey={(r) => r.group} empty={<p>No groups</p>} />);
    expect(screen.getByText("No groups")).toBeInTheDocument();
    expect(screen.queryByRole("table")).toBeNull();
  });
});
