import { CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import type { CurveBlock, OperatingPoint, VisualizationSummary } from "../../api/types";
import { formatDecimal, formatInteger, formatPercent } from "../../lib/format";
import { DataTable } from "../ui/DataTable";
import { ChartFrame, TooltipBox } from "./ChartFrame";
import { AXIS_PROPS, GRID_PROPS } from "./chartStyle";

type Kind = "roc" | "pr";
type Pt = { x: number; y: number };
type OpPt = Pt & { model: string; op: OperatingPoint; color: string };

const MODELS = [
  { key: "xgboost", label: "XGBoost", color: "var(--chart-1)" },
  { key: "logistic_regression", label: "Logistic regression", color: "var(--chart-2)" },
] as const;

function points(block: CurveBlock, kind: Kind): Pt[] {
  return kind === "roc"
    ? block.roc.fpr.map((x, i) => ({ x, y: block.roc.tpr[i]! }))
    : block.pr.recall.map((x, i) => ({ x, y: block.pr.precision[i]! }));
}

function opName(op: OperatingPoint) {
  return op.name === "selected" ? `frozen threshold ${formatDecimal(op.threshold, 4)}` : "comparison threshold 0.5";
}

/**
 * ROC or precision-recall curve for both models, using the real curve points returned by
 * GET /api/visualization/test-predictions (a thinned subset of the full curve, no interpolation).
 * Operating points (frozen threshold and 0.5) are marked; the 0.5 point is comparison only.
 */
export function CurveChart({ data, kind }: { data: VisualizationSummary; kind: Kind }) {
  const prevalence = data.n_default / data.n;
  const ops: OpPt[] = MODELS.flatMap((m) =>
    data[m.key].operating_points.map((op) => ({
      x: kind === "roc" ? op.fpr : op.tpr,
      y: kind === "roc" ? op.tpr : op.precision,
      model: m.label,
      op,
      color: m.color,
    })),
  );
  const xLabel = kind === "roc" ? "False positive rate" : "Recall (true positive rate)";
  const yLabel = kind === "roc" ? "True positive rate" : "Precision";
  const auc = (b: CurveBlock) => (kind === "roc" ? b.roc_auc : b.pr_auc);
  const aucName = kind === "roc" ? "ROC-AUC" : "PR-AUC";

  return (
    <ChartFrame
      label={`${kind === "roc" ? "ROC" : "Precision-recall"} curves for XGBoost and logistic regression on the test set, with operating points marked.`}
      legend={[
        ...MODELS.map((m) => ({ label: `${m.label} (${aucName} ${formatDecimal(auc(data[m.key]))})`, color: m.color, shape: "line" as const })),
        { label: "Operating point (filled = frozen threshold, ring = 0.5 comparison)", color: "var(--chart-text)", shape: "dot" as const },
        {
          label: kind === "roc" ? "Random ranking" : `No-skill: share of defaulters ${formatPercent(prevalence)}`,
          color: "var(--chart-ref)",
          shape: "dash" as const,
        },
      ]}
      height={300}
      footnote={data.curves_note}
      table={
        <div className="space-y-3">
          <DataTable
            caption="Operating points"
            rows={ops}
            rowKey={(r) => `${r.model}-${r.op.name}`}
            columns={[
              { key: "m", header: "Model", render: (r) => r.model },
              { key: "t", header: "Threshold", render: (r) => (r.op.name === "selected" ? `${r.op.threshold} (frozen)` : "0.5 (comparison only)") },
              { key: "x", header: xLabel, align: "right", render: (r) => formatDecimal(r.x) },
              { key: "y", header: yLabel, align: "right", render: (r) => formatDecimal(r.y) },
              { key: "tp", header: "TP / FP / FN / TN", align: "right", render: (r) => `${formatInteger(r.op.confusion.tp)} / ${formatInteger(r.op.confusion.fp)} / ${formatInteger(r.op.confusion.fn)} / ${formatInteger(r.op.confusion.tn)}` },
            ]}
          />
          <p className="text-xs text-fg-subtle">
            Curve points shown: XGBoost {formatInteger(data.xgboost[kind].points_shown)} of {formatInteger(data.xgboost[kind].points_full)}, logistic regression{" "}
            {formatInteger(data.logistic_regression[kind].points_shown)} of {formatInteger(data.logistic_regression[kind].points_full)}.
          </p>
        </div>
      }
    >
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart margin={{ top: 8, right: 16, bottom: 22, left: 4 }}>
          <CartesianGrid {...GRID_PROPS} vertical />
          <XAxis {...AXIS_PROPS} type="number" dataKey="x" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v: number) => v.toFixed(1)}
            label={{ value: xLabel, position: "insideBottom", offset: -14, fill: "var(--chart-text)", fontSize: 11 }} />
          <YAxis {...AXIS_PROPS} type="number" dataKey="y" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v: number) => v.toFixed(1)} width={36} />
          {kind === "roc" ? (
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--chart-ref)" strokeDasharray="4 3" />
          ) : (
            <ReferenceLine y={prevalence} stroke="var(--chart-ref)" strokeDasharray="4 3" />
          )}
          {MODELS.map((m) => (
            <Line key={m.key} data={points(data[m.key], kind)} dataKey="y" name={m.label} type="linear" stroke={m.color} strokeWidth={2}
              dot={false} activeDot={false} isAnimationActive={false} strokeLinejoin="round" strokeLinecap="round" />
          ))}
          <Scatter
            data={ops}
            isAnimationActive={false}
            shape={(props: { cx?: number; cy?: number; payload?: OpPt }) => {
              const p = props.payload;
              if (props.cx === undefined || props.cy === undefined || !p) return <g />;
              const frozen = p.op.name === "selected";
              return (
                <g>
                  <circle cx={props.cx} cy={props.cy} r={12} fill="transparent" />
                  <circle cx={props.cx} cy={props.cy} r={5} fill={frozen ? p.color : "var(--surface)"} stroke={frozen ? "var(--surface)" : p.color} strokeWidth={2} />
                </g>
              );
            }}
          />
          <Tooltip
            cursor={false}
            content={({ active, payload }) => {
              const p = active ? (payload?.[0]?.payload as OpPt | undefined) : undefined;
              if (!p || !p.op) return null;
              return (
                <TooltipBox
                  title={`${p.model}, ${opName(p.op)}`}
                  rows={[
                    { value: formatDecimal(p.x), label: xLabel.toLowerCase(), color: p.color },
                    { value: formatDecimal(p.y), label: yLabel.toLowerCase() },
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
