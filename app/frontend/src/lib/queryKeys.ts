import type { ImageFilters } from "../types/api";

export const queryKeys = {
  all: ["imago"] as const,
  authMe: () => [...queryKeys.all, "authMe"] as const,
  status: () => [...queryKeys.all, "status"] as const,
  defaults: () => [...queryKeys.all, "defaults"] as const,
  loras: () => [...queryKeys.all, "loras"] as const,
  recipes: () => [...queryKeys.all, "recipes"] as const,
  jobs: {
    all: () => [...queryKeys.all, "jobs"] as const,
    list: (limit = 50, cursor?: string | null) =>
      [...queryKeys.all, "jobs", "list", { limit, cursor: cursor ?? null }] as const,
  },
  images: {
    all: () => [...queryKeys.all, "images"] as const,
    list: (filters: ImageFilters = {}, limit = 50) =>
      [...queryKeys.all, "images", "list", { filters, limit }] as const,
    detail: (id: string) => [...queryKeys.all, "images", "detail", id] as const,
    generationData: (url: string, revision?: string) =>
      [...queryKeys.all, "images", "generationData", url, revision ?? ""] as const,
  },
  comparisons: {
    all: () => [...queryKeys.all, "comparisons"] as const,
    options: () => [...queryKeys.all, "comparisons", "options"] as const,
    list: () => [...queryKeys.all, "comparisons", "list"] as const,
    detail: (id: string) => [...queryKeys.all, "comparisons", "detail", id] as const,
  },
  workflows: {
    all: () => [...queryKeys.all, "workflows"] as const,
    templates: () => [...queryKeys.all, "workflows", "templates"] as const,
    runs: (limit = 30) => [...queryKeys.all, "workflows", "runs", { limit }] as const,
    run: (id: string) => [...queryKeys.all, "workflows", "run", id] as const,
  },
  editSessions: {
    all: () => [...queryKeys.all, "editSessions"] as const,
    list: (limit = 40) => [...queryKeys.all, "editSessions", "list", { limit }] as const,
    detail: (id: string) => [...queryKeys.all, "editSessions", "detail", id] as const,
  },
  references: {
    all: () => [...queryKeys.all, "references"] as const,
    identity: () => [...queryKeys.all, "references", "identity"] as const,
  },
  regions: {
    capabilities: () => [...queryKeys.all, "regions", "capabilities"] as const,
  },
} as const;
