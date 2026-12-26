import type {
  ComparisonExportFormat,
  ComparisonOptionsResponse,
  ComparisonPreviewResponse,
  ComparisonReviewResponse,
  ComparisonReviewUpdate,
  ComparisonRunId,
  ComparisonRunResponse,
  ComparisonsResponse,
  ComparisonSubmission,
} from "../../types/api";
import { serializeExactJson } from "../decoders";
import { queryKeys } from "../queryKeys";
import {
  readFromQueryCache,
  requestJson,
  responseError,
  storeInQueryCache,
} from "./client";

export const comparisonsApi = {
  comparisons(signal?: AbortSignal): Promise<ComparisonsResponse> {
    return requestJson("/v1/comparisons?limit=100", { signal });
  },

  async comparisonOptions(
    signal?: AbortSignal,
  ): Promise<ComparisonOptionsResponse> {
    const response = await requestJson<ComparisonOptionsResponse>(
      "/v1/comparisons/options",
      { signal },
    );
    return storeInQueryCache(queryKeys.comparisons.options(), response);
  },

  cachedComparisonOptions(): ComparisonOptionsResponse | null {
    return readFromQueryCache<ComparisonOptionsResponse>(
      queryKeys.comparisons.options(),
    );
  },

  async currentComparisonOptions(
    signal?: AbortSignal,
  ): Promise<ComparisonOptionsResponse> {
    return this.cachedComparisonOptions() ?? this.comparisonOptions(signal);
  },

  comparison(
    id: ComparisonRunId,
    signal?: AbortSignal,
  ): Promise<ComparisonRunResponse> {
    return requestJson(`/v1/comparisons/${encodeURIComponent(id)}`, {
      signal,
    });
  },

  renameComparison(
    id: ComparisonRunId,
    name: string,
    signal?: AbortSignal,
  ): Promise<ComparisonRunResponse> {
    return requestJson(`/v1/comparisons/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
      signal,
    });
  },

  async deleteComparison(
    id: ComparisonRunId,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/comparisons/${encodeURIComponent(id)}`,
      { method: "DELETE", signal },
    );
  },

  createComparison(
    payload: ComparisonSubmission,
    signal?: AbortSignal,
  ): Promise<ComparisonRunResponse> {
    return requestJson("/v1/comparisons", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  previewComparison(
    payload: ComparisonSubmission,
    signal?: AbortSignal,
  ): Promise<ComparisonPreviewResponse> {
    return requestJson("/v1/comparisons/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  saveComparisonReview(
    id: ComparisonRunId,
    review: ComparisonReviewUpdate,
    signal?: AbortSignal,
  ): Promise<ComparisonReviewResponse> {
    return requestJson(`/v1/comparisons/${encodeURIComponent(id)}/review`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(review),
      signal,
    });
  },

  async exportComparison(
    id: ComparisonRunId,
    format: ComparisonExportFormat,
    signal?: AbortSignal,
  ): Promise<Blob> {
    const search = new URLSearchParams({ format });
    const response = await fetch(
      `/v1/comparisons/${encodeURIComponent(id)}/export?${search.toString()}`,
      {
        headers: {
          Accept: format === "json" ? "application/json" : "text/markdown",
        },
        credentials: "same-origin",
        signal,
      },
    );
    if (!response.ok) {
      throw await responseError(response);
    }
    return response.blob();
  },
};
