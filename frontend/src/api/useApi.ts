import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "./client";

export type ApiState<T> =
  | { status: "loading"; data?: undefined; error?: undefined }
  | { status: "error"; data?: undefined; error: ApiError }
  | { status: "success"; data: T; error?: undefined };

export type UseApiResult<T> = ApiState<T> & {
  /** Fetch again, bypassing the cache. Keeps showing the previous data meanwhile. */
  reload: () => void;
  refreshing: boolean;
};

type Fetcher<T> = (opts: { force: boolean; signal: AbortSignal }) => Promise<T>;

function toApiError(err: unknown): ApiError {
  return err instanceof ApiError ? err : new ApiError("http", err instanceof Error ? err.message : "Unexpected error.");
}

/**
 * Load data for a component. The request is cancelled when the component unmounts or the
 * key changes, so a slow old response can never overwrite a newer one.
 */
export function useApi<T>(fetcher: Fetcher<T>, key: string): UseApiResult<T> {
  const [state, setState] = useState<ApiState<T>>({ status: "loading" });
  const [refreshing, setRefreshing] = useState(false);
  const [nonce, setNonce] = useState(0);
  const forceNext = useRef(false);
  const fetcherRef = useRef(fetcher);
  // Keep the latest fetcher without re-running the request on every render (runs before the effect below).
  useEffect(() => {
    fetcherRef.current = fetcher;
  });

  useEffect(() => {
    const controller = new AbortController();
    const force = forceNext.current;
    forceNext.current = false;
    fetcherRef
      .current({ force, signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setState({ status: "success", data });
      })
      .catch((err: unknown) => {
        const e = toApiError(err);
        if (!controller.signal.aborted && e.kind !== "aborted") setState({ status: "error", error: e });
      })
      .finally(() => {
        if (!controller.signal.aborted) setRefreshing(false);
      });
    return () => controller.abort();
  }, [key, nonce]);

  // A new key means different data: show loading instead of the previous key's data.
  const [lastKey, setLastKey] = useState(key);
  if (lastKey !== key) {
    setLastKey(key);
    setState({ status: "loading" });
  }

  const reload = useCallback(() => {
    forceNext.current = true;
    setRefreshing(true);
    setState((s) => (s.status === "error" ? { status: "loading" } : s));
    setNonce((n) => n + 1);
  }, []);

  return { ...state, reload, refreshing };
}

/** Combine two requests into one state: loading until both succeed, error if either fails. */
export function combineApi<A, B>(a: UseApiResult<A>, b: UseApiResult<B>): UseApiResult<[A, B]> {
  const reload = () => {
    if (a.status !== "success") a.reload();
    if (b.status !== "success") b.reload();
  };
  const refreshing = a.refreshing || b.refreshing;
  if (a.status === "error") return { status: "error", error: a.error, reload, refreshing };
  if (b.status === "error") return { status: "error", error: b.error, reload, refreshing };
  if (a.status === "success" && b.status === "success") return { status: "success", data: [a.data, b.data], reload, refreshing };
  return { status: "loading", reload, refreshing };
}
