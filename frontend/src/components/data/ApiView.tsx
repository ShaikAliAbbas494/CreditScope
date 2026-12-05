import type { ReactNode } from "react";
import { BACKEND_START_HINT } from "../../api/client";
import type { UseApiResult } from "../../api/useApi";
import { cn } from "../../lib/cn";
import { ErrorState, LoadingState } from "../ui/States";

/** Explains an API failure in plain language; for a stopped backend it shows how to start it. */
export function ApiErrorMessage({ error }: { error: NonNullable<UseApiResult<unknown>["error"]> }) {
  if (error.kind === "network") {
    return (
      <>
        <p>{error.message}</p>
        <p className="mt-2 text-xs">
          Start it from the project folder with <code className="rounded bg-surface-3 px-1 py-0.5 font-mono">{BACKEND_START_HINT}</code>, then try again.
        </p>
      </>
    );
  }
  return <p>{error.message}</p>;
}

type ApiViewProps<T> = {
  state: UseApiResult<T>;
  /** Short name of what is loading, e.g. "test metrics". */
  what: string;
  loadingLines?: number;
  children: (data: T) => ReactNode;
  className?: string;
};

/**
 * Renders the loading, error or success state of one API request.
 * On reload the previous content stays visible (dimmed), so the layout does not jump.
 */
export function ApiView<T>({ state, what, loadingLines = 4, children, className }: ApiViewProps<T>) {
  if (state.status === "loading") return <LoadingState label={`Loading ${what}…`} lines={loadingLines} className={className} />;
  if (state.status === "error") {
    return (
      <ErrorState title={`Could not load ${what}`} onRetry={state.reload} className={className} message={<ApiErrorMessage error={state.error} />} />
    );
  }
  return (
    <div className={cn(state.refreshing && "opacity-60 transition-opacity", className)} aria-busy={state.refreshing || undefined}>
      {children(state.data)}
    </div>
  );
}
