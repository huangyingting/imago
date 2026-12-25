import { useMemo } from "react";

import type { ServiceStatus } from "../../../types/api";

/**
 * The part of the service status the Studio shows: whether prompts can queue
 * and the running stage/ETA of a submitted render. Status events carry many
 * other fields (uptime, queue snapshots, storage) that change on every tick;
 * keeping them out lets the memoized Studio skip those renders.
 */
export interface StudioStatus {
  ready: boolean;
  state: string;
  stage: string | null;
  etaSeconds: number | null;
  /** The running job's origin (``current.source``), e.g. ``submitted``. */
  source: string | null;
}

/** A referentially stable {@link StudioStatus} that changes only when a shown field does. */
export function useStudioStatus(status: ServiceStatus | null): StudioStatus | null {
  const present = status !== null;
  const ready = status?.ready ?? false;
  const state = status?.state ?? "";
  const stage = status?.stage ?? null;
  const etaSeconds = status?.eta_seconds ?? null;
  const rawSource = status?.current?.source;
  const source = typeof rawSource === "string" ? rawSource : null;
  return useMemo(
    () => (present ? { ready, state, stage, etaSeconds, source } : null),
    [present, ready, state, stage, etaSeconds, source],
  );
}
