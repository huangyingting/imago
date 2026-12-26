import {
  QueryClientContext,
  QueryClientProvider,
  useQuery,
  type UseQueryResult,
} from "@tanstack/react-query";
import { useContext, type ReactNode } from "react";

import type {
  ComparisonOptionsResponse,
  GenerationDefaults,
  LorasResponse,
  RecipesResponse,
  RegionCapabilitiesResponse,
  ServiceStatus,
} from "../types/api";
import { api } from "./api";
import { getActiveQueryClient } from "./queryClient";
import { queryKeys } from "./queryKeys";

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

export function useDefaultsQuery(
  enabled = true,
): UseQueryResult<GenerationDefaults, Error> {
  return useQuery({
    queryKey: queryKeys.defaults(),
    queryFn: ({ signal }) => api.defaults(signal),
    enabled,
  });
}

export function useRecipesQuery(
  enabled = true,
): UseQueryResult<RecipesResponse, Error> {
  return useQuery({
    queryKey: queryKeys.recipes(),
    queryFn: ({ signal }) => api.recipes(signal),
    enabled,
  });
}

export function useLorasQuery(
  enabled = true,
): UseQueryResult<LorasResponse, Error> {
  return useQuery({
    queryKey: queryKeys.loras(),
    queryFn: ({ signal }) => api.loras(signal),
    enabled,
  });
}

export function useComparisonOptionsQuery(
  enabled = true,
): UseQueryResult<ComparisonOptionsResponse, Error> {
  return useQuery({
    queryKey: queryKeys.comparisons.options(),
    queryFn: ({ signal }) => api.comparisonOptions(signal),
    enabled,
  });
}

export function useRegionCapabilitiesQuery(
  enabled = true,
): UseQueryResult<RegionCapabilitiesResponse, Error> {
  return useQuery({
    queryKey: queryKeys.regions.capabilities(),
    queryFn: ({ signal }) => api.regionCapabilities(signal),
    enabled,
    staleTime: 60_000,
  });
}
