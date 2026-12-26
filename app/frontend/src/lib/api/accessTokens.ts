import type {
  AccessTokenCreateResponse,
  AccessTokenScope,
  AccessTokensResponse,
} from "../../types/api";
import { requestJson } from "./client";

export const accessTokensApi = {
  accessTokens(signal?: AbortSignal): Promise<AccessTokensResponse> {
    return requestJson("/v1/access-tokens", { signal });
  },

  createAccessToken(
    name: string,
    scope: AccessTokenScope,
    expiresInDays: number | null,
    signal?: AbortSignal,
  ): Promise<AccessTokenCreateResponse> {
    return requestJson("/v1/access-tokens", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, scope, expires_in_days: expiresInDays }),
      signal,
    });
  },

  async revokeAccessToken(id: string, signal?: AbortSignal): Promise<void> {
    await requestJson<undefined>(`/v1/access-tokens/${encodeURIComponent(id)}`, {
      method: "DELETE",
      signal,
    });
  },
};
