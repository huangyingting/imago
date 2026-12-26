import type {
  CreateEditSessionRequest,
  EditSessionId,
  EditSessionResponse,
  EditSessionsResponse,
  EditTurnId,
  IdentityReferenceResponse,
  PromoteEditTurnRequest,
  PromoteEditTurnResponse,
  RetryEditTurnRequest,
  SubmitEditTurnRequest,
  SubmitEditTurnResponse,
} from "../../types/api";
import { serializeExactJson } from "../decoders";
import { requestJson } from "./client";

export const editApi = {
  uploadEditReference(
    image: Blob,
    kind: "source" | "mask",
    signal?: AbortSignal,
  ): Promise<IdentityReferenceResponse> {
    return requestJson(`/v1/edit-references?kind=${kind}`, {
      method: "POST",
      headers: { "Content-Type": image.type },
      body: image,
      signal,
    });
  },

  editSessions(
    limit = 40,
    signal?: AbortSignal,
  ): Promise<EditSessionsResponse> {
    return requestJson(`/v1/edit-sessions?limit=${limit}`, { signal });
  },

  editSession(
    id: EditSessionId,
    signal?: AbortSignal,
  ): Promise<EditSessionResponse> {
    return requestJson(`/v1/edit-sessions/${encodeURIComponent(id)}`, {
      signal,
    });
  },

  createEditSession(
    payload: CreateEditSessionRequest,
    signal?: AbortSignal,
  ): Promise<EditSessionResponse> {
    return requestJson("/v1/edit-sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  submitEditTurn(
    sessionId: EditSessionId,
    payload: SubmitEditTurnRequest,
    signal?: AbortSignal,
  ): Promise<SubmitEditTurnResponse> {
    return requestJson(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}/turns`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  promoteEditTurn(
    sessionId: EditSessionId,
    turnId: EditTurnId,
    payload: PromoteEditTurnRequest = {},
    signal?: AbortSignal,
  ): Promise<PromoteEditTurnResponse> {
    return requestJson(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(turnId)}/promote`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  retryEditTurn(
    sessionId: EditSessionId,
    turnId: EditTurnId,
    payload: RetryEditTurnRequest = {},
    signal?: AbortSignal,
  ): Promise<SubmitEditTurnResponse> {
    return requestJson(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(turnId)}/retry`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializeExactJson(payload),
        signal,
      },
    );
  },

  renameEditSession(
    sessionId: EditSessionId,
    title: string,
    signal?: AbortSignal,
  ): Promise<EditSessionResponse> {
    return requestJson(`/v1/edit-sessions/${encodeURIComponent(sessionId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
      signal,
    });
  },

  async deleteEditSession(
    sessionId: EditSessionId,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}`,
      { method: "DELETE", signal },
    );
  },

  deleteEditTurn(
    sessionId: EditSessionId,
    turnId: EditTurnId,
    signal?: AbortSignal,
  ): Promise<EditSessionResponse> {
    return requestJson(
      `/v1/edit-sessions/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(turnId)}`,
      { method: "DELETE", signal },
    );
  },
};
