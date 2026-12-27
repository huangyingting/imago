import {
  Check,
  CircleAlert,
  Copy,
  Link2,
  LoaderCircle,
  LogOut,
  MailPlus,
  Trash2,
  Unlink,
  UserRound,
} from "lucide-react";
import { type FormEvent, useCallback, useEffect, useId, useMemo, useState } from "react";

import { type MessageKey, useI18n } from "../i18n";
import { api, errorMessage, isAbortError } from "../lib/api";
import { formatDate } from "../lib/format";
import type {
  AdminInvitation,
  AdminSettings,
  AdminUser,
  AuthIdentity,
  AuthMeResponse,
} from "../types/api";
import {
  Badge,
  Button,
  EmptyState,
  Field,
  Input,
  KeyValueGrid,
  Modal,
  Notice,
  SegmentedControl,
  Select,
} from "./ui";

type AccountTab = "account" | "users" | "invitations" | "settings";

const INVITE_EXPIRY_OPTIONS: readonly { value: string; label: MessageKey; days: number }[] = [
  { value: "1", label: "1 day", days: 1 },
  { value: "7", label: "7 days", days: 7 },
  { value: "30", label: "30 days", days: 30 },
];

const INVITE_STATUS_META: Record<
  AdminInvitation["status"],
  { label: MessageKey; tone: "teal" | "neutral" | "danger" | "amber" }
> = {
  pending: { label: "Pending", tone: "teal" },
  used: { label: "Used", tone: "neutral" },
  revoked: { label: "Revoked", tone: "danger" },
  expired: { label: "Expired", tone: "amber" },
};

interface AccountModalProps {
  open: boolean;
  auth: AuthMeResponse;
  onClose: () => void;
  onSignedOut: () => void;
  onNavigateUrl?: (url: string) => void;
}

export function AccountModal({
  open,
  auth,
  onClose,
  onSignedOut,
  onNavigateUrl,
}: AccountModalProps) {
  if (!open || !auth.user) return null;
  return (
    <AccountDialog
      auth={auth}
      onClose={onClose}
      onSignedOut={onSignedOut}
      onNavigateUrl={onNavigateUrl}
    />
  );
}

function AccountDialog({
  auth,
  onClose,
  onSignedOut,
  onNavigateUrl,
}: {
  auth: AuthMeResponse;
  onClose: () => void;
  onSignedOut: () => void;
  onNavigateUrl?: (url: string) => void;
}) {
  const { locale, t } = useI18n();
  const user = auth.user!;
  const isAdmin = user.role === "admin";
  const inviteEmailId = useId();

  const [tab, setTab] = useState<AccountTab>("account");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [identities, setIdentities] = useState<AuthIdentity[] | null>(null);
  const [users, setUsers] = useState<AdminUser[] | null>(null);
  const [invitations, setInvitations] = useState<AdminInvitation[] | null>(null);
  const [settings, setSettings] = useState<AdminSettings | null>(null);

  const [inviteEmail, setInviteEmail] = useState("");
  const [inviteRole, setInviteRole] = useState<"member" | "admin">("member");
  const [inviteExpiry, setInviteExpiry] = useState("7");
  const [createdInviteUrl, setCreatedInviteUrl] = useState<string | null>(null);
  const [copiedInvite, setCopiedInvite] = useState(false);

  const tabs = useMemo(
    () =>
      isAdmin
        ? [
            { id: "account" as const, label: t("Account") },
            { id: "users" as const, label: t("Users") },
            { id: "invitations" as const, label: t("Invitations") },
            { id: "settings" as const, label: t("Settings") },
          ]
        : [{ id: "account" as const, label: t("Account") }],
    [isAdmin, t],
  );

  const loadIdentities = useCallback(
    async (signal?: AbortSignal) => {
      try {
        setIdentities((await api.authIdentities(signal)).identities);
      } catch (caught) {
        if (!isAbortError(caught)) setError(errorMessage(caught, locale));
      }
    },
    [locale],
  );

  const loadUsers = useCallback(
    async (signal?: AbortSignal) => {
      try {
        setUsers((await api.adminUsers(signal)).users);
      } catch (caught) {
        if (!isAbortError(caught)) setError(errorMessage(caught, locale));
      }
    },
    [locale],
  );

  const loadInvitations = useCallback(
    async (signal?: AbortSignal) => {
      try {
        setInvitations((await api.adminInvitations(signal)).invitations);
      } catch (caught) {
        if (!isAbortError(caught)) setError(errorMessage(caught, locale));
      }
    },
    [locale],
  );

  const loadSettings = useCallback(
    async (signal?: AbortSignal) => {
      try {
        setSettings((await api.adminSettings(signal)).settings);
      } catch (caught) {
        if (!isAbortError(caught)) setError(errorMessage(caught, locale));
      }
    },
    [locale],
  );

  useEffect(() => {
    setError(null);
    const controller = new AbortController();
    if (tab === "account") {
      void loadIdentities(controller.signal);
    } else if (tab === "users" && isAdmin) {
      void loadUsers(controller.signal);
    } else if (tab === "invitations" && isAdmin) {
      void loadInvitations(controller.signal);
    } else if (tab === "settings" && isAdmin) {
      void loadSettings(controller.signal);
    }
    return () => controller.abort();
  }, [isAdmin, loadIdentities, loadInvitations, loadSettings, loadUsers, tab]);

  const handleSignOut = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.logout();
      onClose();
      onSignedOut();
    } catch (caught) {
      setError(errorMessage(caught, locale));
    } finally {
      setBusy(false);
    }
  };

  const handleStartLink = async (providerId: string) => {
    setBusy(true);
    setError(null);
    try {
      const { authorize_url } = await api.startIdentityLink(providerId);
      if (onNavigateUrl) {
        onNavigateUrl(authorize_url);
        setBusy(false);
      } else {
        window.location.assign(authorize_url);
      }
    } catch (caught) {
      setError(errorMessage(caught, locale));
      setBusy(false);
    }
  };

  const handleUnlink = async (identityId: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.unlinkIdentity(identityId);
      await loadIdentities();
    } catch (caught) {
      setError(errorMessage(caught, locale));
    } finally {
      setBusy(false);
    }
  };

  const handleUpdateUser = async (
    targetId: string,
    patch: { role?: "admin" | "member"; disabled?: boolean },
  ) => {
    setBusy(true);
    setError(null);
    try {
      await api.updateAdminUser(targetId, patch);
      await loadUsers();
    } catch (caught) {
      setError(errorMessage(caught, locale));
    } finally {
      setBusy(false);
    }
  };

  const handleCreateInvitation = async (event: FormEvent) => {
    event.preventDefault();
    const option =
      INVITE_EXPIRY_OPTIONS.find((item) => item.value === inviteExpiry) ??
      INVITE_EXPIRY_OPTIONS[1];
    setBusy(true);
    setError(null);
    try {
      const result = await api.createAdminInvitation({
        email: inviteEmail.trim() || null,
        role: inviteRole,
        expires_in_days: option.days,
      });
      setCreatedInviteUrl(result.invite_url);
      setCopiedInvite(false);
      setInviteEmail("");
      await loadInvitations();
    } catch (caught) {
      setError(errorMessage(caught, locale));
    } finally {
      setBusy(false);
    }
  };

  const handleRevokeInvitation = async (invitationId: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.revokeAdminInvitation(invitationId);
      await loadInvitations();
    } catch (caught) {
      setError(errorMessage(caught, locale));
    } finally {
      setBusy(false);
    }
  };

  const handleCopyInvite = async () => {
    if (!createdInviteUrl) return;
    try {
      await navigator.clipboard.writeText(createdInviteUrl);
      setCopiedInvite(true);
    } catch {
      setCopiedInvite(false);
    }
  };

  const handleRegistrationModeChange = async (mode: "invite" | "open") => {
    setBusy(true);
    setError(null);
    try {
      const updated = await api.updateAdminSettings(mode);
      setSettings(updated.settings);
    } catch (caught) {
      setError(errorMessage(caught, locale));
    } finally {
      setBusy(false);
    }
  };

  const linkedProviderIds = useMemo(
    () => new Set((identities ?? []).map((item) => item.provider_id)),
    [identities],
  );
  const linkableProviders = useMemo(
    () => auth.providers.filter((provider) => !linkedProviderIds.has(provider.id)),
    [auth.providers, linkedProviderIds],
  );

  return (
    <Modal
      title={t("Account")}
      description={user.email ?? user.display_name}
      onClose={onClose}
      closeLabel={t("Close")}
      closeDisabled={busy}
      size="lg"
    >
      <div className="modal__body grid gap-4">
        {tabs.length > 1 && (
          <SegmentedControl
            mode="tabs"
            variant="tabs"
            options={tabs}
            value={tab}
            onChange={setTab}
            ariaLabel={t("Account")}
          />
        )}

        {error && (
          <p className="field__error">
            <CircleAlert size={14} aria-hidden="true" />
            {error}
          </p>
        )}

        {tab === "account" && (
          <div className="grid gap-4">
            <div className="surface-card surface-card--compact surface-row surface-row--between flex-row gap-3">
              <div className="surface-row gap-2.5 min-w-0">
                <span className="size-[36px] grid place-items-center rounded-sm bg-accent-soft text-accent flex-none">
                  <UserRound size={18} aria-hidden="true" />
                </span>
                <div className="grid gap-0.5 min-w-0">
                  <div className="surface-row surface-row--tight">
                    <strong className="u-truncate text-sm">{user.display_name}</strong>
                    <Badge tone={isAdmin ? "accent" : "neutral"}>
                      {isAdmin ? t("Admin") : t("Member")}
                    </Badge>
                  </div>
                  {user.email && (
                    <span className="text-muted text-xs u-truncate">{user.email}</span>
                  )}
                </div>
              </div>
              <Button
                variant="secondary"
                size="small"
                disabled={busy}
                onClick={() => void handleSignOut()}
              >
                <LogOut size={14} aria-hidden="true" />
                {t("Sign out")}
              </Button>
            </div>

            <div className="grid gap-2">
              <div className="grid gap-0.5">
                <h3 className="m-0 text-sm font-semibold text-ink">
                  {t("Linked sign-in methods")}
                </h3>
                <p className="m-0 text-xs text-muted">
                  {t("Link another provider so you can sign in with either account.")}
                </p>
              </div>

              {identities === null ? (
                <EmptyState
                  as="div"
                  compact
                  icon={<LoaderCircle className="spin" size={18} aria-hidden="true" />}
                  description={t("Loading account")}
                />
              ) : (
                <ul className="grid gap-1.5 m-0 p-0 list-none" aria-label={t("Linked sign-in methods")}>
                  {identities.map((identity) => {
                    const providerLabel =
                      auth.providers.find((p) => p.id === identity.provider_id)?.display_name ??
                      identity.provider_id;
                    return (
                      <li
                        key={identity.id}
                        className="surface-card surface-card--compact surface-row surface-row--between flex-row gap-2.5"
                      >
                        <div className="grid gap-0.5 min-w-0">
                          <strong className="text-sm u-truncate">{providerLabel}</strong>
                          <span className="text-muted text-2xs u-truncate">
                            {identity.email ?? identity.subject}
                          </span>
                        </div>
                        <Button
                          variant="danger-quiet"
                          size="small"
                          disabled={busy || identities.length <= 1}
                          aria-label={t("Unlink {provider}", { provider: providerLabel })}
                          onClick={() => void handleUnlink(identity.id)}
                        >
                          <Unlink size={14} aria-hidden="true" />
                          {t("Unlink")}
                        </Button>
                      </li>
                    );
                  })}
                </ul>
              )}

              {linkableProviders.length > 0 && (
                <div className="surface-row surface-row--tight surface-row--wrap">
                  {linkableProviders.map((provider) => (
                    <Button
                      key={provider.id}
                      variant="secondary"
                      size="small"
                      disabled={busy}
                      onClick={() => void handleStartLink(provider.id)}
                    >
                      <Link2 size={14} aria-hidden="true" />
                      {t("Link {provider}", { provider: provider.display_name })}
                    </Button>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {tab === "users" && isAdmin && (
          <div className="grid gap-2">
            {users === null ? (
              <EmptyState
                as="div"
                compact
                icon={<LoaderCircle className="spin" size={18} aria-hidden="true" />}
                description={t("Loading users")}
              />
            ) : users.length === 0 ? (
              <EmptyState as="div" compact description={t("No users found.")} />
            ) : (
              <ul className="grid gap-1.5 m-0 p-0 list-none" aria-label={t("Users")}>
                {users.map((item) => {
                  const isSelf = item.id === user.id;
                  return (
                    <li
                      key={item.id}
                      className="surface-card surface-card--compact surface-row surface-row--between surface-row--wrap gap-2.5"
                    >
                      <div className="grid gap-0.5 min-w-0">
                        <div className="surface-row surface-row--tight">
                          <strong className="text-sm u-truncate">{item.display_name}</strong>
                          <Badge tone={item.role === "admin" ? "accent" : "neutral"}>
                            {item.role === "admin" ? t("Admin") : t("Member")}
                          </Badge>
                          <Badge tone={item.disabled ? "danger" : "teal"}>
                            {item.disabled ? t("Disabled") : t("Active")}
                          </Badge>
                        </div>
                        <span className="text-muted text-2xs u-truncate">
                          {item.email ?? item.id}
                          {" · "}
                          {t("{count} linked", { count: item.identity_count })}
                        </span>
                      </div>
                      <div className="surface-row surface-row--tight">
                        <Button
                          variant="secondary"
                          size="small"
                          disabled={busy || isSelf}
                          onClick={() =>
                            void handleUpdateUser(item.id, {
                              role: item.role === "admin" ? "member" : "admin",
                            })
                          }
                        >
                          {item.role === "admin" ? t("Make member") : t("Make admin")}
                        </Button>
                        <Button
                          variant={item.disabled ? "secondary" : "danger-quiet"}
                          size="small"
                          disabled={busy || isSelf}
                          onClick={() =>
                            void handleUpdateUser(item.id, { disabled: !item.disabled })
                          }
                        >
                          {item.disabled ? t("Enable") : t("Disable")}
                        </Button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        )}

        {tab === "invitations" && isAdmin && (
          <div className="grid gap-3">
            <form className="grid gap-2.5" onSubmit={(event) => void handleCreateInvitation(event)}>
              <Field id={inviteEmailId} label={t("Email restriction")} optional inline>
                <Input
                  id={inviteEmailId}
                  type="email"
                  value={inviteEmail}
                  placeholder={t("Leave empty for any email")}
                  onChange={(event) => setInviteEmail(event.target.value)}
                />
              </Field>
              <Field id={`${inviteEmailId}-role`} label={t("Role")} groupLabel inline>
                <SegmentedControl
                  options={[
                    { id: "member" as const, label: t("Member") },
                    { id: "admin" as const, label: t("Admin") },
                  ]}
                  value={inviteRole}
                  onChange={setInviteRole}
                  ariaLabel={t("Role")}
                />
              </Field>
              <Field id={`${inviteEmailId}-expiry`} label={t("Token lifetime")} inline>
                <Select
                  id={`${inviteEmailId}-expiry`}
                  value={inviteExpiry}
                  options={INVITE_EXPIRY_OPTIONS.map((option) => ({
                    value: option.value,
                    label: t(option.label),
                  }))}
                  onChange={setInviteExpiry}
                />
              </Field>
              <div className="modal__footer">
                <Button type="submit" variant="primary" size="small" disabled={busy} aria-busy={busy}>
                  <MailPlus size={14} aria-hidden="true" />
                  {t("Create invitation")}
                </Button>
              </div>
            </form>

            {createdInviteUrl && (
              <Notice
                tone="info"
                role="status"
                icon={<MailPlus size={16} aria-hidden="true" />}
                bodyClassName="grid gap-2"
              >
                <p className="m-0">{t("Share this invitation link. It can only be used once.")}</p>
                <div className="surface-row">
                  <code className="flex-1 min-w-0 py-1.5 px-2 bg-control border border-line rounded-xs font-mono text-xs wrap-anywhere select-all">
                    {createdInviteUrl}
                  </code>
                  <Button variant="secondary" size="small" onClick={() => void handleCopyInvite()}>
                    {copiedInvite ? (
                      <Check size={14} aria-hidden="true" />
                    ) : (
                      <Copy size={14} aria-hidden="true" />
                    )}
                    {copiedInvite ? t("Copied") : t("Copy link")}
                  </Button>
                </div>
              </Notice>
            )}

            {invitations === null ? (
              <EmptyState
                as="div"
                compact
                icon={<LoaderCircle className="spin" size={18} aria-hidden="true" />}
                description={t("Loading invitations")}
              />
            ) : invitations.length === 0 ? (
              <EmptyState as="div" compact description={t("No invitations yet.")} />
            ) : (
              <ul className="grid gap-1.5 m-0 p-0 list-none" aria-label={t("Invitations")}>
                {invitations.map((inv) => {
                  const statusMeta = INVITE_STATUS_META[inv.status];
                  return (
                    <li
                      key={inv.id}
                      className="surface-card surface-card--compact surface-row surface-row--between flex-row gap-2.5"
                    >
                      <div className="grid gap-0.5 min-w-0">
                        <div className="surface-row surface-row--tight">
                          <strong className="text-sm u-truncate">
                            {inv.email ?? t("Any email")}
                          </strong>
                          <Badge tone={inv.role === "admin" ? "accent" : "neutral"}>
                            {inv.role === "admin" ? t("Admin") : t("Member")}
                          </Badge>
                          <Badge tone={statusMeta.tone}>{t(statusMeta.label)}</Badge>
                        </div>
                        {inv.expires_at && (
                          <span className="text-muted text-2xs">
                            {t("Expires {date}", {
                              date: formatDate(inv.expires_at, { timeStyle: undefined }, locale),
                            })}
                          </span>
                        )}
                      </div>
                      {inv.status === "pending" && (
                        <Button
                          variant="danger-quiet"
                          size="small"
                          disabled={busy}
                          onClick={() => void handleRevokeInvitation(inv.id)}
                        >
                          <Trash2 size={14} aria-hidden="true" />
                          {t("Revoke")}
                        </Button>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        )}

        {tab === "settings" && isAdmin && (
          <div className="grid gap-4">
            {settings === null ? (
              <EmptyState
                as="div"
                compact
                icon={<LoaderCircle className="spin" size={18} aria-hidden="true" />}
                description={t("Loading settings")}
              />
            ) : (
              <>
                <Field
                  label={t("Registration mode")}
                  description={t(
                    "Control whether new users need an invitation link before signing in.",
                  )}
                  groupLabel
                  inline
                >
                  <SegmentedControl
                    options={[
                      { id: "invite" as const, label: t("Invite only") },
                      { id: "open" as const, label: t("Open sign-up") },
                    ]}
                    value={settings.registration_mode}
                    onChange={(mode) => void handleRegistrationModeChange(mode)}
                    ariaLabel={t("Registration mode")}
                  />
                </Field>
                <KeyValueGrid
                  columns="two"
                  ariaLabel={t("Settings")}
                  items={[
                    {
                      label: t("Public origin"),
                      value: settings.public_origin ?? "—",
                      mono: true,
                      wide: true,
                    },
                    {
                      label: t("Session idle timeout"),
                      value: t("{days} days", { days: settings.session_idle_days }),
                    },
                    {
                      label: t("Session max lifetime"),
                      value: t("{days} days", { days: settings.session_max_days }),
                    },
                    {
                      label: t("Configured providers"),
                      value:
                        settings.providers.map((p) => p.display_name).join(", ") || "—",
                      wide: true,
                    },
                  ]}
                />
              </>
            )}
          </div>
        )}
      </div>
    </Modal>
  );
}
