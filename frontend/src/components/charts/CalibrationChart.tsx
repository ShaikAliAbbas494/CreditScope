import { CartesianGrid, ComposedChart, ErrorBar, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import type { CalibrationSummary } from "../../api/metricsTypes";
import { formatDecimal, formatInteger, formatInterval } from "../../lib/format";
import { DataTable } from "../ui/DataTable";
import { ChartFrame, TooltipBox } from "./ChartFrame";
import { AXIS_PROPS, GRID_PROPS } from "./chartStyle";

type Pt = { x: number; y: number; err: [number, number]; bin: number; n: number; low: number; high: number; inside: boolean };

/** Reliability diagram from the recorded Step 6 calibration table (10 equal-count bins, 95% Wilson intervals). */
export function CalibrationChart({ cal }: { cal: CalibrationSummary }) {
  const pts: Pt[] = cal.table.map((b) => ({
    x: b.mean_predicted,
    y: b.observed_rate,
    err: [b.observed_rate - b.ci_low, b.ci_high - b.observed_rate],
    bin: b.bin,
    n: b.n,
    low: b.ci_low,
    high: b.ci_high,
    inside: b.predicted_inside_ci,
  }));
  const max = Math.min(1, Math.ceil(Math.max(...pts.map((p) => Math.max(p.x, p.high))) * 10) / 10);
  const ticks = Array.from({ length: Math.round(max * 10) + 1 }, (_, i) => i / 10);

  return (
    <ChartFrame
      label="Calibration of XGBoost on the test set: observed default rate against mean predicted probability in 10 bins, with 95% intervals and the perfect-calibration diagonal."
      legend={[
        { label: "XGBoost bin (observed rate, 95% interval)", color: "var(--chart-1)", shape: "dot" },
        { label: "Perfect calibration", color: "var(--chart-ref)", shape: "dash" },
      ]}
      height={300}
      table={
        <DataTable
          caption="Calibration bins"
          rows={pts}
          rowKey={(p) => String(p.bin)}
          columns={[
            { key: "b", header: "Bin", render: (p) => p.bin },
            { key: "n", header: "Customers", align: "right", render: (p) => formatInteger(p.n) },
            { key: "x", header: "Mean predicted", align: "right", render: (p) => formatDecimal(p.x) },
            { key: "y", header: "Observed rate", align: "right", render: (p) => formatDecimal(p.y) },
            { key: "ci", header: "95% interval", align: "right", render: (p) => formatInterval(p.low, p.high) },
            { key: "in", header: "Prediction inside interval", render: (p) => (p.inside ? "Yes" : "No") },
          ]}
        />
      }
    >
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart margin={{ top: 8, right: 16, bottom: 22, left: 4 }}>
          <CartesianGrid {...GRID_PROPS} vertical />
          <XAxis {...AXIS_PROPS} type="number" dataKey="x" domain={[0, max]} ticks={ticks} tickFormatter={(v: number) => v.toFixed(1)}
            label={{ value: "Mean predicted probability", position: "insideBottom", offset: -14, fill: "var(--chart-text)", fontSize: 11 }} />
          <YAxis {...AXIS_PROPS} type="number" dataKey="y" domain={[0, max]} ticks={ticks} tickFormatter={(v: number) => v.toFixed(1)} width={36} />
          <ReferenceLine segment={[{ x: 0, y: 0 }, { x: max, y: max }]} stroke="var(--chart-ref)" strokeDasharray="4 3" />
          <Scatter data={pts} fill="var(--chart-1)" isAnimationActive={false}
            shape={(props: { cx?: number; cy?: number }) =>
              props.cx === undefined || props.cy === undefined ? <g /> : (
                <g>
                  <circle cx={props.cx} cy={props.cy} r={12} fill="transparent" />
                  <circle cx={props.cx} cy={props.cy} r={4.5} fill="var(--chart-1)" stroke="var(--surface)" strokeWidth={2} />
                </g>
              )}
          >
            <ErrorBar dataKey="err" direction="y" width={6} stroke="var(--chart-1)" strokeWidth={1.5} />
          </Scatter>
          <Tooltip
            cursor={false}
            content={({ active, payload }) => {
              const p = active ? (payload?.[0]?.payload as Pt | undefined) : undefined;
              if (!p) return null;
              return (
                <TooltipBox
                  title={`Bin ${p.bin} · ${formatInteger(p.n)} customers`}
                  rows={[
                    { value: formatDecimal(p.y), label: `observed default rate ${formatInterval(p.low, p.high)}`, color: "var(--chart-1)" },
                    { value: formatDecimal(p.x), label: "mean predicted probability" },
                  ]}
                />
              );
            }}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
