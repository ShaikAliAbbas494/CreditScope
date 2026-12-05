import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { VisualizationSummary } from "../../api/types";
import { formatDecimal, formatInteger } from "../../lib/format";
import { DataTable } from "../ui/DataTable";
import { ChartFrame, TooltipBox } from "./ChartFrame";
import { AXIS_PROPS, GRID_PROPS } from "./chartStyle";

type Row = { mid: number; start: number; end: number; non_default: number; default: number; total: number };

const band = (r: { start: number; end: number }) => `${r.start.toFixed(2)}–${r.end.toFixed(2)}`;

/**
 * Predicted-probability distribution of the 6,000 held-out customers, stacked by actual outcome.
 * Counts come straight from GET /api/visualization/test-predictions (20 bins of width 0.05).
 */
export function RiskHistogram({ data }: { data: VisualizationSummary }) {
  const h = data.histogram;
  const rows: Row[] = h.bins.map((b) => ({
    mid: (b.bin_start + b.bin_end) / 2,
    start: b.bin_start,
    end: b.bin_end,
    non_default: b.non_default,
    default: b.default,
    total: b.total,
  }));

  return (
    <ChartFrame
      label={`Histogram of predicted default probabilities for ${formatInteger(data.n)} test customers, split into non-defaulters and defaulters, with the frozen threshold ${h.threshold} marked.`}
      legend={[
        { label: "Did not default", color: "var(--chart-1)" },
        { label: "Defaulted", color: "var(--chart-2)" },
        { label: `Frozen threshold ${formatDecimal(h.threshold, 4)}`, color: "var(--chart-ref)", shape: "dash" },
      ]}
      footnote={
        <>
          {formatInteger(h.flagged_at_threshold)} of {formatInteger(data.n)} customers have a probability at or above the
          threshold and would be flagged. Bin width {h.bin_width}. Source: saved Step 6 test predictions (aggregated counts only).
        </>
      }
      table={
        <DataTable
          caption="Customers per predicted-probability band"
          rows={rows}
          rowKey={(r) => String(r.start)}
          columns={[
            { key: "band", header: "Probability band", render: band },
            { key: "nd", header: "Did not default", align: "right", render: (r) => formatInteger(r.non_default) },
            { key: "d", header: "Defaulted", align: "right", render: (r) => formatInteger(r.default) },
            { key: "t", header: "Total", align: "right", render: (r) => formatInteger(r.total) },
          ]}
        />
      }
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 8, right: 12, bottom: 20, left: 4 }} barCategoryGap={2}>
          <CartesianGrid {...GRID_PROPS} />
          <XAxis
            {...AXIS_PROPS}
            type="number"
            dataKey="mid"
            domain={[0, 1]}
            ticks={[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]}
            tickFormatter={(v: number) => v.toFixed(1)}
            label={{ value: "Predicted default probability", position: "insideBottom", offset: -12, fill: "var(--chart-text)", fontSize: 11 }}
          />
          <YAxis {...AXIS_PROPS} axisLine={false} width={44} tickFormatter={(v: number) => formatInteger(v)} />
          <Tooltip
            cursor={{ fill: "var(--surface-3)", opacity: 0.6 }}
            content={({ active, payload }) => {
              const r = active ? (payload?.[0]?.payload as Row | undefined) : undefined;
              if (!r) return null;
              return (
                <TooltipBox
                  title={`Probability ${band(r)}`}
                  rows={[
                    { value: formatInteger(r.default), label: "defaulted", color: "var(--chart-2)" },
                    { value: formatInteger(r.non_default), label: "did not default", color: "var(--chart-1)" },
                    { value: formatInteger(r.total), label: "customers in band" },
                  ]}
                />
              );
            }}
          />
          <Bar dataKey="non_default" stackId="n" fill="var(--chart-1)" stroke="var(--surface)" strokeWidth={1} maxBarSize={24} isAnimationActive={false} />
          <Bar dataKey="default" stackId="n" fill="var(--chart-2)" stroke="var(--surface)" strokeWidth={1} maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false} />
          <ReferenceLine x={h.threshold} stroke="var(--chart-ref)" strokeDasharray="4 3" strokeWidth={1.5} ifOverflow="extendDomain" />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
