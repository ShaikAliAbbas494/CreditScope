import type { ReactNode } from "react";
import { BACKEND_START_HINT } from "../../api/client";
import type { UseApiResult } from "../../api/useApi";
import { cn } from "../../lib/cn";
import { ErrorState, LoadingState } from "../ui/States";

/**
 * Explains an API failure in plain language.
 *
 * When the backend cannot be reached, the explanation depends on the build:
 * - development (`npm run dev`): how to start the local backend;
 * - production (the deployed site): the backend runs on a free hosting plan that sleeps when
 *   unused, so the first request after a quiet period can fail while it wakes up.
 * In both cases the user is pointed to the "Try again" button shown with the message.
 */
export function ApiErrorMessage({ error }: { error: NonNullable<UseApiResult<unknown>["error"]> }) {
  if (error.kind === "network") {
    return (
      <>
        <p>{error.message}</p>
        {import.meta.env.DEV ? (
          <p className="mt-2 text-xs">
            Make sure the backend is running. Start it from the project folder with{" "}
            <code className="rounded bg-surface-3 px-1 py-0.5 font-mono">{BACKEND_START_HINT}</code>, then select Try again.
          </p>
        ) : (
          <p className="mt-2 text-xs">
            The backend runs on a free hosting plan that goes to sleep after 15 minutes without use.
            Waking it up takes about a minute. Please wait a moment, then select Try again.
          </p>
        )}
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
