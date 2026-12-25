import { useEffect, useRef } from "react";

interface JobRefreshOptions {
  /** Bumps whenever job status events arrive over SSE. */
  jobsVersion: number;
  /** Whether work is still running, so a slow poll backs SSE up when disconnected. */
  active: boolean;
  intervalMs: number;
  /** True while the SSE stream is live; suppresses periodic polling. */
  live?: boolean;
}

/**
 * Reload what tracks submitted jobs (runs, sessions): on every job event,
 * on a slow fallback poll while work is active and SSE is not live, and
 * once whenever the page becomes visible again.
 */
export function useJobRefresh(
  refresh: (source: "event" | "poll") => void,
  { jobsVersion, active, intervalMs, live = false }: JobRefreshOptions,
): void {
  const latest = useRef(refresh);
  latest.current = refresh;

  useEffect(() => {
    if (jobsVersion === 0) return;
    latest.current("event");
  }, [jobsVersion]);

  useEffect(() => {
    if (!active) return;
    let timer: number | undefined;
    const schedule = () => {
      window.clearInterval(timer);
      timer =
        live || document.hidden
          ? undefined
          : window.setInterval(() => latest.current("poll"), intervalMs);
    };
    const handleVisibility = () => {
      if (!document.hidden) latest.current("poll");
      schedule();
    };
    schedule();
    document.addEventListener("visibilitychange", handleVisibility);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, [active, intervalMs, live]);
}
