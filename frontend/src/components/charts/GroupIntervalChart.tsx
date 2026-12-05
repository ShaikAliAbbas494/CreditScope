import { cn } from "../../lib/cn";
import { formatDecimal, formatInterval, isFiniteNumber, NOT_ESTIMABLE, type Maybe } from "../../lib/format";
import { ChartLegend } from "./ChartFrame";

export type IntervalRow = {
  group: string;
  value: Maybe;
  low: Maybe;
  high: Maybe;
  small: boolean;
  /** Why the value is missing, e.g. "not estimable (denominator 2 < 10)". */
  status?: string;
  /** Optional second marker on the same row (e.g. mean predicted vs observed rate). */
  marker?: Maybe;
};

type Props = {
  rows: IntervalRow[];
  label: string;
  valueName: string;
  markerName?: string;
  /** Axis maximum; defaults to the largest interval bound, rounded up to 0.1. */
  max?: number;
};

const pct = (v: number, max: number) => `${Math.min(100, Math.max(0, (v / max) * 100))}%`;

/**
 * Dot-and-interval chart, one row per group: the dot is the estimate, the line its 95% interval.
 * Small groups get a hollow dot and a "small" tag; values that cannot be estimated are written
 * as "n/e" with the reason, never drawn at 0. Every value is also printed beside its row.
 */
export function GroupIntervalChart({ rows, label, valueName, markerName, max }: Props) {
  const bounds = rows.flatMap((r) => [r.high, r.value, r.marker]).filter(isFiniteNumber);
  const top = Math.max(...bounds, 0);
  const step = top <= 0.4 ? 0.1 : 0.2; // round tick values: 0.0, 0.1, ... or 0.0, 0.2, ...
  const axisMax = max ?? Math.min(1, Math.max(step, Math.ceil(top / step - 1e-9) * step));
  const ticks = Array.from({ length: Math.round(axisMax / step) + 1 }, (_, i) => Number((i * step).toFixed(1)));

  return (
    <figure className="space-y-3" aria-label={label}>
      <ChartLegend
        items={[
          { label: `${valueName} with 95% interval`, color: "var(--chart-1)", shape: "dot" },
          ...(markerName ? [{ label: markerName, color: "var(--chart-2)", shape: "dot" as const }] : []),
          { label: "Hollow dot = small group (interpret with caution)", color: "var(--chart-text)", shape: "dot" },
        ]}
      />
      <div className="space-y-1">
        {rows.map((r) => {
          const ok = isFiniteNumber(r.value);
          const desc = ok
            ? `${r.group}: ${valueName} ${formatDecimal(r.value)}, 95% interval ${formatInterval(r.low, r.high)}${markerName && isFiniteNumber(r.marker) ? `, ${markerName} ${formatDecimal(r.marker)}` : ""}${r.small ? ", small group" : ""}`
            : `${r.group}: ${valueName} not estimable${r.status ? ` (${r.status})` : ""}`;
          return (
            <div key={r.group} className="group grid grid-cols-[minmax(84px,128px)_minmax(0,1fr)_minmax(96px,auto)] items-center gap-3 rounded-lg px-1 py-1 hover:bg-surface-2" tabIndex={0} aria-label={desc} title={desc}>
              <span className="truncate text-xs font-medium text-fg">
                {r.group}
                {r.small && <span className="ml-1.5 rounded bg-warning-soft px-1 text-[10px] font-medium text-warning">small</span>}
              </span>
              <div className="relative h-6" aria-hidden>
                <div className="absolute inset-x-0 top-1/2 h-px bg-[var(--chart-grid)]" />
                {ok && isFiniteNumber(r.low) && isFiniteNumber(r.high) && (
                  <div className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded bg-[var(--chart-1)]" style={{ left: pct(r.low, axisMax), width: `calc(${pct(r.high, axisMax)} - ${pct(r.low, axisMax)})` }} />
                )}
                {isFiniteNumber(r.marker) && (
                  <div className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rotate-45 bg-[var(--chart-2)] ring-2 ring-[var(--surface)]" style={{ left: pct(r.marker, axisMax) }} />
                )}
                {ok && (
                  <div
                    className={cn(
                      "absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-[var(--surface)]",
                      r.small ? "border-2 border-[var(--chart-1)] bg-[var(--surface)]" : "bg-[var(--chart-1)]",
                    )}
                    style={{ left: pct(r.value as number, axisMax) }}
                  />
                )}
              </div>
              <span className="text-right text-xs tabular-nums text-fg-muted">
                {ok ? (
                  <>
                    <span className="font-semibold text-fg">{formatDecimal(r.value)}</span> {formatInterval(r.low, r.high)}
                  </>
                ) : (
                  <span title={r.status}>{NOT_ESTIMABLE}</span>
                )}
              </span>
            </div>
          );
        })}
      </div>
      <div className="grid grid-cols-[minmax(84px,128px)_minmax(0,1fr)_minmax(96px,auto)] gap-3 px-1" aria-hidden>
        <span />
        <div className="relative h-4 border-t border-[var(--chart-axis)] text-[10px] text-[var(--chart-text)]">
          {ticks.map((t) => (
            <span key={t} className="absolute top-1 -translate-x-1/2 tabular-nums" style={{ left: pct(t, axisMax) }}>
              {t.toFixed(1)}
            </span>
          ))}
        </div>
        <span />
      </div>
    </figure>
  );
}
