import { CloudOff, Inbox, PlugZap, RefreshCw } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "../../lib/cn";
import { Button } from "./Button";
import { SkeletonText } from "./Skeleton";

type StateShellProps = { icon: ReactNode; title: ReactNode; children?: ReactNode; action?: ReactNode; className?: string; role?: string };

function StateShell({ icon, title, children, action, className, role }: StateShellProps) {
  return (
    <div
      role={role}
      className={cn(
        "flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-border-strong",
        "bg-surface-2/50 px-6 py-10 text-center",
        className,
      )}
    >
      <span className="flex size-11 items-center justify-center rounded-full bg-surface-3 text-fg-subtle">{icon}</span>
      <div className="max-w-md space-y-1">
        <p className="text-sm font-medium text-fg">{title}</p>
        {children && <div className="text-sm text-fg-muted">{children}</div>}
      </div>
      {action}
    </div>
  );
}

/** Content is loading. Announced politely to screen readers. */
export function LoadingState({ label = "Loading…", lines = 4, className }: { label?: string; lines?: number; className?: string }) {
  return (
    <div role="status" aria-live="polite" className={cn("space-y-3 py-2", className)}>
      <span className="sr-only">{label}</span>
      <SkeletonText lines={lines} />
    </div>
  );
}

/** A request failed. Shows what failed and offers a retry when one is possible. */
export function ErrorState({
  title = "Something went wrong",
  message,
  onRetry,
  className,
}: {
  title?: string;
  message?: ReactNode;
  onRetry?: () => void;
  className?: string;
}) {
  return (
    <StateShell
      role="alert"
      icon={<CloudOff className="size-5 text-danger" aria-hidden />}
      title={title}
      className={cn("border-danger/30", className)}
      action={
        onRetry && (
          <Button variant="secondary" size="sm" icon={<RefreshCw className="size-4" aria-hidden />} onClick={onRetry}>
            Try again
          </Button>
        )
      }
    >
      {message}
    </StateShell>
  );
}

/** Nothing to show yet (for example, no prediction has been made). */
export function EmptyState({ title, children, icon, action, className }: { title: ReactNode; children?: ReactNode; icon?: ReactNode; action?: ReactNode; className?: string }) {
  return (
    <StateShell icon={icon ?? <Inbox className="size-5" aria-hidden />} title={title} action={action} className={className}>
      {children}
    </StateShell>
  );
}

/**
 * Placeholder for content that will be loaded from the backend in Phase 3.
 * It names the real data source and never shows invented values.
 */
export function DataPendingState({ title, source, children, className }: { title: ReactNode; source: string; children?: ReactNode; className?: string }) {
  return (
    <StateShell icon={<PlugZap className="size-5" aria-hidden />} title={title} className={className}>
      {children && <p>{children}</p>}
      <p className="mt-2 font-mono text-xs text-fg-subtle">
        Source: <span className="text-fg-muted">{source}</span>
      </p>
    </StateShell>
  );
}
