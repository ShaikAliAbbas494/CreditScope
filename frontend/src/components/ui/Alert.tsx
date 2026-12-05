import { CircleAlert, Info, ShieldCheck, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "../../lib/cn";

type AlertTone = "info" | "warning" | "danger" | "success";

const STYLES: Record<AlertTone, { box: string; icon: ReactNode }> = {
  info: { box: "border-info/25 bg-info-soft text-fg", icon: <Info className="size-4 text-info" aria-hidden /> },
  warning: {
    box: "border-warning/30 bg-warning-soft text-fg",
    icon: <TriangleAlert className="size-4 text-warning" aria-hidden />,
  },
  danger: {
    box: "border-danger/30 bg-danger-soft text-fg",
    icon: <CircleAlert className="size-4 text-danger" aria-hidden />,
  },
  success: {
    box: "border-success/30 bg-success-soft text-fg",
    icon: <ShieldCheck className="size-4 text-success" aria-hidden />,
  },
};

type AlertProps = { tone?: AlertTone; title?: ReactNode; children?: ReactNode; className?: string; role?: string };

/** Inline message box. Danger alerts use role="alert" so screen readers announce them. */
export function Alert({ tone = "info", title, children, className, role }: AlertProps) {
  const s = STYLES[tone];
  return (
    <div
      role={role ?? (tone === "danger" ? "alert" : "note")}
      className={cn("flex gap-3 rounded-xl border px-4 py-3 text-sm", s.box, className)}
    >
      <span className="mt-0.5 shrink-0">{s.icon}</span>
      <div className="min-w-0 space-y-1">
        {title && <p className="font-medium">{title}</p>}
        {children && <div className="text-fg-muted">{children}</div>}
      </div>
    </div>
  );
}
