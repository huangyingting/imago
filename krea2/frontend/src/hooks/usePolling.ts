import { useCallback, useEffect, useState } from "react";

interface PollingOptions<T> {
  load: (signal: AbortSignal) => Promise<T>;
  intervalMs: number;
  enabled?: boolean;
}

interface PollingResult<T> {
  data: T | null;
  error: unknown;
  loading: boolean;
  refreshing: boolean;
  refresh: () => void;
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

export function usePolling<T>({
  load,
  intervalMs,
  enabled = true,
}: PollingOptions<T>): PollingResult<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(enabled);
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
    let hasLoaded = false;

    const schedule = () => {
      if (!disposed) {
        timer = window.setTimeout(() => {
          void run();
        }, intervalMs);
      }
    };

    const run = async () => {
      if (disposed) {
        return;
      }
      if (document.hidden) {
        schedule();
        return;
      }

      controller?.abort();
      controller = new AbortController();
      if (hasLoaded) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }

      try {
        const next = await load(controller.signal);
        if (!disposed) {
          setData(next);
          setError(null);
          hasLoaded = true;
        }
      } catch (nextError) {
        if (!disposed && !isAbortError(nextError)) {
          setError(nextError);
          hasLoaded = true;
        }
      } finally {
        if (!disposed) {
          setLoading(false);
          setRefreshing(false);
          schedule();
        }
      }
    };

    const handleVisibility = () => {
      if (!document.hidden) {
        if (timer !== undefined) {
          window.clearTimeout(timer);
        }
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
