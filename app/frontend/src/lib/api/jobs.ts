import type {
  ClearedJobsResponse,
  JobBatchRequest,
  JobBatchResponse,
  JobId,
  JobResponse,
  JobsResponse,
  JobSubmission,
} from "../../types/api";
import { serializeExactJson } from "../decoders";
import { paginatedPath, requestJson } from "./client";

export const jobsApi = {
  submitJob(
    payload: JobSubmission,
    signal?: AbortSignal,
  ): Promise<JobResponse> {
    return requestJson("/v1/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  submitJobsBatch(
    payload: JobBatchRequest,
    signal?: AbortSignal,
  ): Promise<JobBatchResponse> {
    return requestJson("/v1/jobs/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  jobs(
    limit = 50,
    cursor?: string | null,
    signal?: AbortSignal,
  ): Promise<JobsResponse> {
    return requestJson(paginatedPath("/v1/jobs", limit, cursor), {
      signal,
    });
  },

  promoteJob(
    id: JobId,
    enhancement?: Record<string, unknown>,
    signal?: AbortSignal,
  ): Promise<JobResponse> {
    return requestJson(`/v1/jobs/${encodeURIComponent(id)}/promote`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(enhancement ? { enhancement } : {}),
      signal,
    });
  },

  pauseSource(
    paused: boolean,
    signal?: AbortSignal,
  ): Promise<{ source_paused: boolean }> {
    return requestJson(`/v1/source/${paused ? "pause" : "resume"}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
      signal,
    });
  },

  async cancelJob(id: JobId, signal?: AbortSignal): Promise<void> {
    await requestJson<undefined>(`/v1/jobs/${encodeURIComponent(id)}`, {
      method: "DELETE",
      signal,
    });
  },

  clearQueuedJobs(signal?: AbortSignal): Promise<ClearedJobsResponse> {
    return requestJson("/v1/jobs?state=queued", {
      method: "DELETE",
      signal,
    });
  },
};
