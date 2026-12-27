import type {
  AdminInvitationCreateResponse,
  AdminInvitationsResponse,
  AdminSettingsEnvelope,
  AdminUser,
  AdminUsersResponse,
  AuthIdentitiesResponse,
  AuthLinkStartResponse,
  AuthMeResponse,
} from "../../types/api";
import { requestJson } from "./client";

export const authApi = {
  authMe(signal?: AbortSignal): Promise<AuthMeResponse> {
    return requestJson("/v1/auth/me", { signal });
  },

  async logout(signal?: AbortSignal): Promise<void> {
    await requestJson<undefined>("/v1/auth/logout", {
      method: "POST",
      signal,
    });
  },

  authIdentities(signal?: AbortSignal): Promise<AuthIdentitiesResponse> {
    return requestJson("/v1/auth/identities", { signal });
  },

  startIdentityLink(
    providerId: string,
    signal?: AbortSignal,
  ): Promise<AuthLinkStartResponse> {
    return requestJson(`/v1/auth/link/${encodeURIComponent(providerId)}`, {
      method: "POST",
      signal,
    });
  },

  async unlinkIdentity(identityId: string, signal?: AbortSignal): Promise<void> {
    await requestJson<undefined>(
      `/v1/auth/identities/${encodeURIComponent(identityId)}`,
      {
        method: "DELETE",
        signal,
      },
    );
  },

  adminUsers(signal?: AbortSignal): Promise<AdminUsersResponse> {
    return requestJson("/v1/admin/users", { signal });
  },

  updateAdminUser(
    userId: string,
    patch: { role?: "admin" | "member"; disabled?: boolean },
    signal?: AbortSignal,
  ): Promise<{ user: AdminUser }> {
    return requestJson(`/v1/admin/users/${encodeURIComponent(userId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
      signal,
    });
  },

  adminInvitations(signal?: AbortSignal): Promise<AdminInvitationsResponse> {
    return requestJson("/v1/admin/invitations", { signal });
  },

  createAdminInvitation(
    input: {
      email?: string | null;
      role: "admin" | "member";
      expires_in_days: number;
    },
    signal?: AbortSignal,
  ): Promise<AdminInvitationCreateResponse> {
    return requestJson("/v1/admin/invitations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
      signal,
    });
  },

  async revokeAdminInvitation(
    invitationId: string,
    signal?: AbortSignal,
  ): Promise<void> {
    await requestJson<undefined>(
      `/v1/admin/invitations/${encodeURIComponent(invitationId)}`,
      {
        method: "DELETE",
        signal,
      },
    );
  },

  adminSettings(signal?: AbortSignal): Promise<AdminSettingsEnvelope> {
    return requestJson("/v1/admin/settings", { signal });
  },

  updateAdminSettings(
    registrationMode: "invite" | "open",
    signal?: AbortSignal,
  ): Promise<AdminSettingsEnvelope> {
    return requestJson("/v1/admin/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ registration_mode: registrationMode }),
      signal,
    });
  },
};
