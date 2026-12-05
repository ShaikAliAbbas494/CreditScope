import type { ReactNode } from "react";
import { cn } from "../../lib/cn";
import { NOT_AVAILABLE } from "../../lib/format";
import { Skeleton } from "./Skeleton";

export type KpiStatus = "ready" | "loading" | "pending" | "error";

type KpiTileProps = {
  label: string;
  /** Pre-formatted value. Only shown when status is "ready". */
  value?: ReactNode;
  /** Confidence interval or other context line, e.g. "95% CI [0.759, 0.788]". */
  detail?: ReactNode;
  hint?: ReactNode;
  icon?: ReactNode;
  status?: KpiStatus;
  className?: string;
};

/**
 * Headline metric tile. When the value is not loaded ("pending", "loading" or "error") it never
 * shows a number: a skeleton, a dash, or an error note instead.
 */
export function KpiTile({ label, value, detail, hint, icon, status = "ready", className }: KpiTileProps) {
  return (
    <div
      className={cn("rounded-2xl border border-border bg-surface p-5 shadow-card", className)}
      aria-busy={status === "loading" || undefined}
    >
      <div className="flex items-center justify-between gap-3">
        <p className="text-sm font-medium text-fg-muted">{label}</p>
        {icon && <span className="text-fg-subtle">{icon}</span>}
      </div>
      <div className="mt-3 min-h-9">
        {status === "loading" && <Skeleton className="h-8 w-28" />}
        {status === "ready" && <p className="text-[28px] font-semibold leading-9 tracking-tight text-fg">{value}</p>}
        {(status === "pending" || status === "error") && (
          <p className="text-[28px] font-semibold leading-9 text-fg-subtle" aria-label={`${label}: not loaded`}>
            {NOT_AVAILABLE}
          </p>
        )}
      </div>
      <p className={cn("mt-1 min-h-5 text-xs", status === "error" ? "text-danger" : "text-fg-subtle")}>
        {status === "ready" && detail}
        {status === "pending" && "Not loaded yet"}
        {status === "error" && "Could not load"}
      </p>
      {hint && <p className="mt-2 border-t border-border pt-2 text-xs text-fg-muted">{hint}</p>}
    </div>
  );
}
