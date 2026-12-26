import { useCallback, useEffect, useState } from "react";

import { isAbortError } from "../lib/api";

interface PollingOptions<T> {
  load: (signal: AbortSignal) => Promise<T>;
  intervalMs: number;
  enabled?: boolean;
  initialData?: T | null;
}

interface PollingResult<T> {
  data: T | null;
  error: unknown;
  loading: boolean;
  refreshing: boolean;
  refresh: () => void;
}


export function usePolling<T>({
  load,
  intervalMs,
  enabled = true,
  initialData = null,
}: PollingOptions<T>): PollingResult<T> {
  const [data, setData] = useState<T | null>(() => initialData);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(() => enabled && initialData === null);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshVersion, setRefreshVersion] = useState(0);

  const refresh = useCallback(() => {
    setRefreshVersion((version) => version + 1);
  }, []);

  useEffect(() => {
    if (!enabled) {
      setLoading(false);
      setRefreshing(false);
      return;
    }

    let disposed = false;
    let timer: number | undefined;
    let controller: AbortController | undefined;
    let hasLoaded = initialData !== null;

    const schedule = () => {
      if (!disposed && !document.hidden) {
        if (timer !== undefined) window.clearTimeout(timer);
        timer = window.setTimeout(() => {
          timer = undefined;
          void run();
        }, intervalMs);
      }
    };

    const run = async () => {
      if (disposed || controller) {
        return;
      }
      if (document.hidden) {
        return;
      }

      const request = new AbortController();
      controller = request;
      if (hasLoaded) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }

      try {
        const next = await load(request.signal);
        if (!disposed && !request.signal.aborted) {
          setData(next);
          setError(null);
          hasLoaded = true;
        }
      } catch (nextError) {
        if (!disposed && !request.signal.aborted && !isAbortError(nextError)) {
          setError(nextError);
          hasLoaded = true;
        }
      } finally {
        if (!disposed) {
          controller = undefined;
          setLoading(false);
          setRefreshing(false);
          schedule();
        }
      }
    };

    const handleVisibility = () => {
      if (timer !== undefined) {
        window.clearTimeout(timer);
        timer = undefined;
      }
      if (!document.hidden) {
        void run();
      }
    };

    void run();
    document.addEventListener("visibilitychange", handleVisibility);

    return () => {
      disposed = true;
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
      controller?.abort();
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, [enabled, intervalMs, load, refreshVersion]);

  return { data, error, loading, refreshing, refresh };
}
