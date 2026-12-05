import { Table2 } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "../../lib/cn";

export type LegendItem = { label: string; color: string; shape?: "rect" | "line" | "dot" | "dash" };

export function ChartLegend({ items, className }: { items: LegendItem[]; className?: string }) {
  return (
    <ul className={cn("flex flex-wrap gap-x-4 gap-y-1 text-xs text-fg-muted", className)} aria-label="Legend">
      {items.map((it) => (
        <li key={it.label} className="flex items-center gap-1.5">
          <svg width="16" height="10" aria-hidden className="shrink-0">
            {(it.shape ?? "rect") === "rect" && <rect x="2" y="1" width="12" height="8" rx="2" fill={it.color} />}
            {it.shape === "line" && <line x1="1" y1="5" x2="15" y2="5" stroke={it.color} strokeWidth="2" strokeLinecap="round" />}
            {it.shape === "dash" && <line x1="1" y1="5" x2="15" y2="5" stroke={it.color} strokeWidth="1.5" strokeDasharray="3 2" />}
            {it.shape === "dot" && <circle cx="8" cy="5" r="4" fill={it.color} />}
          </svg>
          {it.label}
        </li>
      ))}
    </ul>
  );
}

type ChartFrameProps = {
  /** Accessible description of what the chart shows. */
  label: string;
  legend?: LegendItem[];
  height?: number;
  children: ReactNode;
  /** The same values as a table: every chart has one, so no value depends on hovering or colour. */
  table: ReactNode;
  footnote?: ReactNode;
  className?: string;
};

/** Chart + legend + a "data table" disclosure with the exact values behind the chart. */
export function ChartFrame({ label, legend, height = 280, children, table, footnote, className }: ChartFrameProps) {
  return (
    <figure className={cn("space-y-3", className)}>
      {legend && legend.length > 0 && <ChartLegend items={legend} />}
      <div role="img" aria-label={label} style={{ height }} className="w-full">
        {children}
      </div>
      {footnote && <figcaption className="text-xs leading-5 text-fg-subtle">{footnote}</figcaption>}
      <details className="group rounded-xl border border-border">
        <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-xs font-medium text-fg-muted hover:text-fg">
          <Table2 className="size-3.5" aria-hidden />
          <span className="group-open:hidden">Show data table</span>
          <span className="hidden group-open:inline">Hide data table</span>
        </summary>
        <div className="border-t border-border p-3">{table}</div>
      </details>
    </figure>
  );
}

/** Tooltip box: values first and strong, labels secondary. */
export function TooltipBox({ title, rows }: { title?: ReactNode; rows: Array<{ label: ReactNode; value: ReactNode; color?: string }> }) {
  return (
    <div className="min-w-40 rounded-lg border border-border bg-surface px-3 py-2 text-xs shadow-card">
      {title && <p className="mb-1 font-medium text-fg">{title}</p>}
      <ul className="space-y-0.5">
        {rows.map((r, i) => (
          <li key={i} className="flex items-center gap-2">
            {r.color && <span className="h-0.5 w-3 shrink-0 rounded" style={{ background: r.color }} aria-hidden />}
            <span className="font-semibold tabular-nums text-fg">{r.value}</span>
            <span className="text-fg-muted">{r.label}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
