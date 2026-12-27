import { Check, CircleAlert, Copy, KeyRound, LoaderCircle, Trash2 } from "lucide-react";
import { type FormEvent, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";

import { type MessageKey, useI18n } from "../i18n";
import { api, errorMessage, isAbortError } from "../lib/api";
import { formatDate } from "../lib/format";
import type { AccessToken, AccessTokenScope } from "../types/api";
import { Modal } from "./ui/Modal";
import { Select } from "./ui/Select";
import { Button, Checkbox, EmptyState, Field, Input, Notice } from "./ui";

const EXPIRY_OPTIONS: readonly { value: string; label: MessageKey; days: number | null }[] = [
  { value: "30", label: "30 days", days: 30 },
  { value: "90", label: "90 days", days: 90 },
  { value: "365", label: "1 year", days: 365 },
  { value: "never", label: "Never expires", days: null },
];

const SCOPE_OPTIONS: readonly { id: AccessTokenScope; label: MessageKey }[] = [
  { id: "read", label: "Read" },
  { id: "generate", label: "Generate images" },
  { id: "manage", label: "Manage" },
  { id: "admin", label: "Admin" },
];

const SCOPE_LABEL_MAP: Record<AccessTokenScope, MessageKey> = {
  read: "Read",
  generate: "Generate images",
  manage: "Manage",
  admin: "Admin",
};

interface AccessTokensModalProps {
  open: boolean;
  onClose: () => void;
  userRole?: "admin" | "member" | null;
}

export function AccessTokensModal({ open, onClose, userRole }: AccessTokensModalProps) {
  if (!open) return null;
  return <AccessTokensDialog onClose={onClose} userRole={userRole} />;
}

function AccessTokensDialog({
  onClose,
  userRole,
}: {
  onClose: () => void;
  userRole?: "admin" | "member" | null;
}) {
  const { locale, t } = useI18n();
  const nameId = useId();
  const nameRef = useRef<HTMLInputElement>(null);
  const [tokens, setTokens] = useState<AccessToken[] | null>(null);
  const [name, setName] = useState("");
  const [scopes, setScopes] = useState<AccessTokenScope[]>(["manage"]);
  const [expiry, setExpiry] = useState("90");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [created, setCreated] = useState<{ name: string; secret: string } | null>(null);
  const [copied, setCopied] = useState(false);
  const [revoking, setRevoking] = useState<string | null>(null);

  const visibleScopes = useMemo(
    () =>
      userRole === "member"
        ? SCOPE_OPTIONS.filter((option) => option.id !== "admin")
        : SCOPE_OPTIONS,
    [userRole],
  );

  const toggleScope = (scopeId: AccessTokenScope, checked: boolean) => {
    setScopes((current) => {
      if (checked) {
        return current.includes(scopeId) ? current : [...current, scopeId];
      }
      return current.filter((item) => item !== scopeId);
    });
  };

  const load = useCallback(async (signal?: AbortSignal) => {
    try {
      setTokens((await api.accessTokens(signal)).tokens);
    } catch (caught) {
      if (!isAbortError(caught)) setError(errorMessage(caught, locale));
    }
  }, [locale]);

  useEffect(() => {
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [load]);

  const create = async (event: FormEvent) => {
    event.preventDefault();
    if (scopes.length === 0) {
      setError(t("Select at least one permission."));
      return;
    }
    const option = EXPIRY_OPTIONS.find((item) => item.value === expiry) ?? EXPIRY_OPTIONS[1];
    setBusy(true);
    setError(null);
    try {
      const orderedScopes = SCOPE_OPTIONS.map((item) => item.id).filter((item) =>
        scopes.includes(item),
      );
      const result = await api.createAccessToken(name.trim(), orderedScopes, option.days);
      setCreated({ name: result.token.name, secret: result.secret });
      setCopied(false);
      setName("");
      await load();
    } catch (caught) {
      setError(errorMessage(caught, locale));
    } finally {
      setBusy(false);
    }
  };

  const revoke = async (id: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.revokeAccessToken(id);
      setRevoking(null);
      await load();
    } catch (caught) {
      setError(errorMessage(caught, locale));
    } finally {
      setBusy(false);
    }
  };

  const copy = async () => {
    if (!created) return;
    try {
      await navigator.clipboard.writeText(created.secret);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };

  return (
    <Modal
      title={t("Access tokens")}
      description={t("Scripts and other tools call the Imago API with a token instead of signing in.")}
      onClose={onClose}
      closeLabel={t("Close")}
      closeDisabled={busy}
      className="modal--md access-tokens-modal"
      initialFocusRef={nameRef}
    >
      <div className="modal__body">
        <form className="access-tokens__form grid gap-2.5" onSubmit={(event) => void create(event)}>
          <Field id={nameId} label={t("Token name")} inline>
            <Input
              id={nameId}
              ref={nameRef}
              value={name}
              maxLength={80}
              placeholder={t("For example: nightly batch script")}
              onChange={(event) => setName(event.target.value)}
            />
          </Field>
          <Field
            id={`${nameId}-scope`}
            label={t("Token permissions")}
            groupLabel
            inline
          >
            <div className="surface-row surface-row--tight surface-row--wrap">
              {visibleScopes.map((option) => (
                <Checkbox
                  key={option.id}
                  variant="pill"
                  checked={scopes.includes(option.id)}
                  onChange={(checked) => toggleScope(option.id, checked)}
                  disabled={busy}
                >
                  {t(option.label)}
                </Checkbox>
              ))}
            </div>
          </Field>
          <Field id={`${nameId}-expiry`} label={t("Token lifetime")} inline>
            <Select
              id={`${nameId}-expiry`}
              value={expiry}
              options={EXPIRY_OPTIONS.map((option) => ({ value: option.value, label: t(option.label) }))}
              onChange={setExpiry}
            />
          </Field>
          <div className="modal__footer">
            <Button
              type="submit"
              variant="primary"
              size="small"
              disabled={busy || !name.trim() || scopes.length === 0}
              aria-busy={busy}
            >
              <KeyRound size={14} aria-hidden="true" />
              {t("Create token")}
            </Button>
          </div>
        </form>

        {created && (
          <Notice
            tone="info"
            role="status"
            icon={<KeyRound size={16} aria-hidden="true" />}
            className="access-tokens__created"
            bodyClassName="grid gap-2"
          >
            <p className="m-0">
              <strong>{created.name}</strong>
              {" · "}
              {t("Copy this token now. It will not be shown again.")}
            </p>
            <div className="surface-row access-tokens__secret">
              <code className="flex-1 min-w-0 py-1.5 px-2 bg-control border border-line rounded-xs font-mono text-xs wrap-anywhere select-all">{created.secret}</code>
              <Button variant="secondary" size="small" onClick={() => void copy()}>
                {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
                {copied ? t("Copied") : t("Copy")}
              </Button>
            </div>
            <small className="m-0 text-muted">{t("Send it in the request header: Authorization: Bearer <token>")}</small>
          </Notice>
        )}

        {error && (
          <p className="field__error">
            <CircleAlert size={14} aria-hidden="true" />
            {error}
          </p>
        )}

        {tokens === null ? (
          <EmptyState
            as="div"
            compact
            icon={<LoaderCircle className="spin" size={18} aria-hidden="true" />}
            description={t("Loading tokens")}
          />
        ) : tokens.length === 0 ? (
          <EmptyState as="div" compact description={t("No access tokens yet.")} />
        ) : (
          <ul className="grid gap-1.5 m-0 p-0 list-none" aria-label={t("Access tokens")}>
            {tokens.map((token) => (
              <li key={token.id} className="surface-card surface-card--compact surface-row surface-row--between flex-row gap-2.5">
                <div className="access-tokens__item-text grid gap-0.5 min-w-0">
                  <strong className="u-truncate text-sm">{token.name}</strong>
                  <span className="text-muted text-2xs">
                    {token.scopes.map((item) => t(SCOPE_LABEL_MAP[item])).join(", ")}
                    {" · "}
                    {token.expires_at
                      ? t("Expires {date}", { date: formatDate(token.expires_at, { timeStyle: undefined }, locale) })
                      : t("Never expires")}
                    {" · "}
                    {token.last_used_at
                      ? t("Last used {date}", { date: formatDate(token.last_used_at, {}, locale) })
                      : t("Never used")}
                  </span>
                </div>
                {revoking === token.id ? (
                  <span className="surface-row surface-row--tight access-tokens__confirm">
                    <Button variant="text" onClick={() => setRevoking(null)} disabled={busy}>
                      {t("Keep")}
                    </Button>
                    <Button
                      variant="danger"
                      size="small"
                      onClick={() => void revoke(token.id)}
                      disabled={busy}
                    >
                      {t("Revoke")}
                    </Button>
                  </span>
                ) : (
                  <Button
                    variant="danger-quiet"
                    size="small"
                    onClick={() => setRevoking(token.id)}
                    disabled={busy}
                    aria-label={t("Revoke {name}", { name: token.name })}
                  >
                    <Trash2 size={14} aria-hidden="true" />
                    {t("Revoke")}
                  </Button>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </Modal>
  );
}
