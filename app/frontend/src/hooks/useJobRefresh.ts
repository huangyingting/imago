import { useEffect, useRef } from "react";

interface JobRefreshOptions {
  /** Bumps whenever job status events arrive over SSE. */
  jobsVersion: number;
  /** Whether work is still running, so a slow poll backs SSE up. */
  active: boolean;
  intervalMs: number;
}

/**
 * Reload what tracks submitted jobs (runs, sessions): on every job event,
 * and on a slow poll while work is active and the page is visible, with
 * one reload when the page becomes visible again.
 */
export function useJobRefresh(refresh: () => void, { jobsVersion, active, intervalMs }: JobRefreshOptions): void {
  const latest = useRef(refresh);
  latest.current = refresh;

  useEffect(() => {
    if (jobsVersion === 0) return;
    latest.current();
  }, [jobsVersion]);

  useEffect(() => {
    if (!active) return;
    let timer: number | undefined;
    const schedule = () => {
      window.clearInterval(timer);
      timer = document.hidden ? undefined : window.setInterval(() => latest.current(), intervalMs);
    };
    const handleVisibility = () => {
      if (!document.hidden) latest.current();
      schedule();
    };
    schedule();
    document.addEventListener("visibilitychange", handleVisibility);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, [active, intervalMs]);
}
