import { Bar, BarChart, CartesianGrid, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Contribution } from "../../api/types";
import { formatSigned } from "../../lib/format";
import { DataTable } from "../ui/DataTable";
import { ChartFrame, TooltipBox } from "./ChartFrame";
import { AXIS_PROPS } from "./chartStyle";

type Row = Contribution & { abs: number };

/** Bar with a 4px rounded data end and a square end at zero (works for negative widths too). */
function SignedBar(props: { x?: number; y?: number; width?: number; height?: number; fill?: string; payload?: { shap: number } }) {
  const { x = 0, y = 0, width = 0, height = 0, fill } = props;
  const positive = (props.payload?.shap ?? width) >= 0;
  const left = Math.min(x, x + width);
  const w = Math.abs(width);
  const r = Math.min(4, w / 2, height / 2);
  if (w < 0.5) return <rect x={left} y={y} width={Math.max(w, 1)} height={height} fill={fill} />;
  const d =
    positive
      ? `M${left},${y} h${w - r} a${r},${r} 0 0 1 ${r},${r} v${height - 2 * r} a${r},${r} 0 0 1 -${r},${r} h-${w - r} z`
      : `M${left + w},${y} h-${w - r} a${r},${r} 0 0 0 -${r},${r} v${height - 2 * r} a${r},${r} 0 0 0 ${r},${r} h${w - r} z`;
  return <path d={d} fill={fill} />;
}

/**
 * SHAP contributions (log-odds) of one prediction, largest first. Red raised the model's risk
 * estimate, blue lowered it; the sign is also printed, so colour is never the only cue.
 */
export function ShapChart({ contributions, top = 10 }: { contributions: Contribution[]; top?: number }) {
  const all: Row[] = contributions.map((c) => ({ ...c, abs: Math.abs(c.shap) })).sort((a, b) => b.abs - a.abs);
  const shown = all.slice(0, top);
  const maxAbs = Math.max(...shown.map((r) => r.abs), 0.01);
  // Extra room beyond the longest bar so its value label never collides with the input names.
  const lim = Math.ceil(maxAbs * 1.45 * 10) / 10;

  return (
    <ChartFrame
      label={`SHAP contributions for this prediction: the ${shown.length} inputs with the largest effect, in log-odds.`}
      legend={[
        { label: "Raised the risk estimate (+)", color: "var(--chart-raise)" },
        { label: "Lowered the risk estimate (−)", color: "var(--chart-lower)" },
      ]}
      height={Math.max(180, shown.length * 30 + 40)}
      footnote={`Top ${shown.length} of ${all.length} inputs by size of effect. Values are in log-odds; the data table lists all ${all.length}.`}
      table={
        <DataTable
          caption="SHAP contribution of every input"
          rows={all}
          rowKey={(r) => r.feature}
          columns={[
            { key: "f", header: "Input", render: (r) => <span className="font-mono text-xs">{r.feature}</span> },
            { key: "v", header: "Value", align: "right", render: (r) => r.value.toLocaleString("en-US") },
            { key: "s", header: "SHAP (log-odds)", align: "right", render: (r) => formatSigned(r.shap) },
            { key: "d", header: "Description", render: (r) => <span className="whitespace-normal text-fg-muted">{r.description}</span>, className: "min-w-72" },
          ]}
        />
      }
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={shown} layout="vertical" margin={{ top: 4, right: 52, bottom: 4, left: 4 }} barCategoryGap={4}>
          <CartesianGrid stroke="var(--chart-grid)" horizontal={false} />
          <XAxis {...AXIS_PROPS} type="number" domain={[-lim, lim]} tickFormatter={(v: number) => formatSigned(v, 1)} />
          <YAxis {...AXIS_PROPS} type="category" dataKey="feature" width={84} axisLine={false} tick={{ fill: "var(--chart-text)", fontSize: 11, fontFamily: "var(--font-mono)" }} />
          <ReferenceLine x={0} stroke="var(--chart-axis)" />
          <Tooltip
            cursor={{ fill: "var(--surface-3)", opacity: 0.6 }}
            content={({ active, payload }) => {
              const r = active ? (payload?.[0]?.payload as Row | undefined) : undefined;
              if (!r) return null;
              return (
                <TooltipBox
                  title={r.feature}
                  rows={[{ value: `${formatSigned(r.shap)} log-odds`, label: r.shap >= 0 ? "raised" : "lowered", color: r.shap >= 0 ? "var(--chart-raise)" : "var(--chart-lower)" }]}
                />
              );
            }}
          />
          <Bar dataKey="shap" maxBarSize={20} isAnimationActive={false} shape={<SignedBar />}>
            {shown.map((r) => (
              <Cell key={r.feature} fill={r.shap >= 0 ? "var(--chart-raise)" : "var(--chart-lower)"} />
            ))}
            <LabelList dataKey="shap" position="right" content={(p) => {
              const { x = 0, y = 0, width = 0, height = 0, value } = p as { x?: number; y?: number; width?: number; height?: number; value?: number };
              const v = Number(value);
              const a = Number(x), b = Number(x) + Number(width);
              const end = v >= 0 ? Math.max(a, b) + 4 : Math.min(a, b) - 4;
              return (
                <text x={end} y={Number(y) + Number(height) / 2} dy={4} fontSize={11} fill="var(--chart-text)" textAnchor={v >= 0 ? "start" : "end"}>
                  {formatSigned(v)}
                </text>
              );
            }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
