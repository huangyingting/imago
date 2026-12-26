import { QueryClient } from "@tanstack/react-query";

import { ApiError } from "./apiErrors";

export interface CreateQueryClientOptions {
  /** Disable retries and GC delays inside deterministic unit tests. */
  testing?: boolean;
}

export function createAppQueryClient(
  options: CreateQueryClientOptions = {},
): QueryClient {
  const testing = options.testing ?? false;
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: testing ? 0 : 30_000,
        gcTime: testing ? 30_000 : 5 * 60_000,
        refetchOnWindowFocus: false,
        refetchOnReconnect: false,
        retry: testing
          ? false
          : (failureCount, error) => {
              if (error instanceof ApiError && error.status >= 400 && error.status < 500) {
                return false;
              }
              return failureCount < 1;
            },
      },
      mutations: {
        retry: false,
      },
    },
  });
}

export const appQueryClient = createAppQueryClient();

let activeQueryClient: QueryClient = appQueryClient;

export function getActiveQueryClient(): QueryClient {
  return activeQueryClient;
}

/**
 * Swap the active QueryClient (used by the test harness to give every render
 * an isolated cache without leaking server state across tests).
 */
export function setActiveQueryClient(client: QueryClient): () => void {
  const previous = activeQueryClient;
  activeQueryClient = client;
  return () => {
    if (activeQueryClient === client) {
      activeQueryClient = previous;
    }
  };
}
