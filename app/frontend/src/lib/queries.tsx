import {
  QueryClientContext,
  QueryClientProvider,
  useQuery,
  type UseQueryResult,
} from "@tanstack/react-query";
import { useContext, type ReactNode } from "react";

import type {
  AuthMeResponse,
  GenerationData,
  GenerationDefaults,
  ServiceStatus,
} from "../types/api";
import { api, readDefaultsSnapshot } from "./api";
import { getActiveQueryClient, isTestingQueryClient } from "./queryClient";
import { queryKeys } from "./queryKeys";

const PRODUCTION_STALE = {
  defaults: 5 * 60_000,
  generationData: 10 * 60_000,
} as const;

function staleTimeFor(ms: number): number {
  return isTestingQueryClient() ? 0 : ms;
}

/**
 * Guarantees a QueryClient is available even when a component (such as `App`)
 * is rendered directly via `renderToString(<App />)` outside `main.tsx`.
 */
export function EnsureQueryProvider({ children }: { children: ReactNode }) {
  const existing = useContext(QueryClientContext);
  if (existing) {
    return <>{children}</>;
  }
  return (
    <QueryClientProvider client={getActiveQueryClient()}>
      {children}
    </QueryClientProvider>
  );
}

/**
 * Live `/v1/status` query. When SSE is connected (`streamLive`), status pushes
 * populate this query key directly via `queryClient.setQueryData` so polling
 * stops completely; when SSE drops, TanStack Query resumes polling automatically.
 */
export function useServiceStatusQuery(
  streamLive: boolean,
  fallbackPollMs = 5_000,
): UseQueryResult<ServiceStatus, Error> {
  return useQuery({
    queryKey: queryKeys.status(),
    queryFn: ({ signal }) => api.status(signal),
    enabled: !streamLive,
    refetchInterval: streamLive ? false : fallbackPollMs,
    staleTime: streamLive ? Infinity : 0,
  });
}

export function useAuthMeQuery(): UseQueryResult<AuthMeResponse, Error> {
  return useQuery({
    queryKey: queryKeys.authMe(),
    queryFn: ({ signal }) => api.authMe(signal),
    retry: false,
    staleTime: staleTimeFor(60_000),
  });
}

export function useDefaultsQuery(
  enabled = true,
): UseQueryResult<GenerationDefaults, Error> {
  return useQuery({
    queryKey: queryKeys.defaults(),
    queryFn: ({ signal }) => api.defaults(signal),
    enabled,
    staleTime: staleTimeFor(PRODUCTION_STALE.defaults),
    // Hydrate instantly from sessionStorage on cold reload while still
    // triggering a background revalidation (`initialDataUpdatedAt: 0`).
    initialData: () => readDefaultsSnapshot(),
    initialDataUpdatedAt: 0,
  });
}

/**
 * Cached & request-deduplicated reader for `/v1/images/:id/generation-data`.
 * Keying on `(url, revision)` guarantees revision bumps refetch while reopening
 * the same image revision returns immediately from memory.
 */
export function fetchGenerationData(
  url: string,
  revision?: string,
  options: { signal?: AbortSignal; passSignal?: boolean } = {},
): Promise<GenerationData> {
  const client = getActiveQueryClient();
  const key = queryKeys.images.generationData(url, revision);
  const passSignal = options.passSignal ?? true;
  return client.fetchQuery({
    queryKey: key,
    queryFn: ({ signal }) =>
      passSignal
        ? api.generationData(url, options.signal ?? signal)
        : api.generationData(url),
    staleTime: staleTimeFor(PRODUCTION_STALE.generationData),
  });
}

/** Speculatively warm adjacent lightbox slide metadata in production sessions. */
export function prefetchGenerationData(url: string, revision?: string): void {
  if (isTestingQueryClient()) {
    return;
  }
  const client = getActiveQueryClient();
  void client.prefetchQuery({
    queryKey: queryKeys.images.generationData(url, revision),
    queryFn: ({ signal }) => api.generationData(url, signal),
    staleTime: PRODUCTION_STALE.generationData,
  });
}
