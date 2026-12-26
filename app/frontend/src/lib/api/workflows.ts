import type {
  IdentityReferenceResponse,
  IdentityReferencesResponse,
  SaveWorkflowTemplatePreviewRequest,
  WorkflowReferencesFromImagesRequest,
  WorkflowReferencesFromImagesResponse,
  WorkflowRunCancelResponse,
  WorkflowRunExportReferencesRequest,
  WorkflowRunExportReferencesResponse,
  WorkflowRunId,
  WorkflowRunPreviewResponse,
  WorkflowRunPromoteRequest,
  WorkflowRunPromoteResponse,
  WorkflowRunResponse,
  WorkflowRunRetryFailedResponse,
  WorkflowRunRetryRequest,
  WorkflowRunsResponse,
  WorkflowRunSubmission,
  WorkflowTemplateDraft,
  WorkflowTemplateId,
  WorkflowTemplateResponse,
  WorkflowTemplatesResponse,
} from "../../types/api";
import { serializeExactJson } from "../decoders";
import { requestJson } from "./client";

export const workflowsApi = {
  /** Uploads a style or structure reference into the reference store. */
  uploadReferenceImage(
    image: Blob,
    signal?: AbortSignal,
  ): Promise<IdentityReferenceResponse> {
    return requestJson("/v1/identity-references", {
      method: "POST",
      headers: { "Content-Type": image.type },
      body: image,
      signal,
    });
  },

  identityReferences(
    signal?: AbortSignal,
  ): Promise<IdentityReferencesResponse> {
    return requestJson("/v1/identity-references", { signal });
  },

  workflowTemplates(signal?: AbortSignal): Promise<WorkflowTemplatesResponse> {
    return requestJson("/v1/workflow-templates", { signal });
  },

  createWorkflowTemplate(
    draft: WorkflowTemplateDraft,
    signal?: AbortSignal,
  ): Promise<WorkflowTemplateResponse> {
    return requestJson("/v1/workflow-templates", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(draft),
      signal,
    });
  },

  updateWorkflowTemplate(
    id: WorkflowTemplateId,
    draft: WorkflowTemplateDraft,
    signal?: AbortSignal,
  ): Promise<WorkflowTemplateResponse> {
    return requestJson(`/v1/workflow-templates/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(draft),
      signal,
    });
  },

  async deleteWorkflowTemplate(
    id: WorkflowTemplateId,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/workflow-templates/${encodeURIComponent(id)}`,
      { method: "DELETE", signal },
    );
  },

  saveWorkflowTemplatePreview(
    id: WorkflowTemplateId,
    payload: SaveWorkflowTemplatePreviewRequest,
    signal?: AbortSignal,
  ): Promise<WorkflowTemplateResponse> {
    return requestJson(
      `/v1/workflow-templates/${encodeURIComponent(id)}/preview`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  workflowRuns(
    limit = 30,
    signal?: AbortSignal,
  ): Promise<WorkflowRunsResponse> {
    return requestJson(`/v1/workflow-runs?limit=${limit}`, { signal });
  },

  workflowRun(
    id: WorkflowRunId,
    signal?: AbortSignal,
  ): Promise<WorkflowRunResponse> {
    return requestJson(`/v1/workflow-runs/${encodeURIComponent(id)}`, {
      signal,
    });
  },

  previewWorkflowRun(
    payload: WorkflowRunSubmission,
    signal?: AbortSignal,
  ): Promise<WorkflowRunPreviewResponse> {
    return requestJson("/v1/workflow-runs/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  createWorkflowRun(
    payload: WorkflowRunSubmission,
    signal?: AbortSignal,
  ): Promise<WorkflowRunResponse> {
    return requestJson("/v1/workflow-runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  retryWorkflowRunItem(
    runId: WorkflowRunId,
    index: number,
    payload: WorkflowRunRetryRequest = {},
    signal?: AbortSignal,
  ): Promise<WorkflowRunResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/items/${index}/retry`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  cancelWorkflowRun(
    runId: WorkflowRunId,
    signal?: AbortSignal,
  ): Promise<WorkflowRunCancelResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/cancel`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
        signal,
      },
    );
  },

  exportWorkflowRunReferences(
    runId: WorkflowRunId,
    payload: WorkflowRunExportReferencesRequest = {},
    signal?: AbortSignal,
  ): Promise<WorkflowRunExportReferencesResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/export-references`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  importCatalogImagesAsReferences(
    payload: WorkflowReferencesFromImagesRequest,
    signal?: AbortSignal,
  ): Promise<WorkflowReferencesFromImagesResponse> {
    return requestJson("/v1/workflow-references/from-images", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  async deleteWorkflowRun(
    runId: WorkflowRunId,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/workflow-runs/${encodeURIComponent(runId)}`,
      { method: "DELETE", signal },
    );
  },

  promoteWorkflowRun(
    runId: WorkflowRunId,
    payload: WorkflowRunPromoteRequest = {},
    signal?: AbortSignal,
  ): Promise<WorkflowRunPromoteResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/promote`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  retryFailedWorkflowRun(
    runId: WorkflowRunId,
    signal?: AbortSignal,
  ): Promise<WorkflowRunRetryFailedResponse> {
    return requestJson(
      `/v1/workflow-runs/${encodeURIComponent(runId)}/retry-failed`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
        signal,
      },
    );
  },
};
