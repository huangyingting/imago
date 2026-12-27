import { ArrowRight, CircleAlert, KeyRound, Moon, ShieldCheck, Sun } from "lucide-react";
import { useId, useMemo, useState } from "react";

import { useTheme } from "../hooks/useTheme";
import { type MessageKey, useI18n } from "../i18n";
import type { AuthMeResponse, AuthProviderSummary } from "../types/api";
import { Button, EmptyState, Field, IconButton, Input, Notice } from "./ui";

const AUTH_ERROR_MESSAGES: Record<string, MessageKey> = {
  registration_closed: "Sign-up is invite only. Ask an administrator for an invitation link.",
  invalid_invite: "This invitation link is invalid, expired, or has already been used.",
  invalid_setup_code: "This setup code is invalid or expired.",
  email_unverified: "Your provider account must have a verified email address to sign in.",
  user_disabled: "Your account has been disabled by an administrator.",
  identity_already_linked: "That provider identity is already linked to another account.",
  invalid_state: "Your sign-in session expired. Please try again.",
  provider_error: "The identity provider could not complete sign-in. Please try again.",
};

export function authErrorMessageKey(code: string): MessageKey {
  return AUTH_ERROR_MESSAGES[code] ?? "The identity provider could not complete sign-in. Please try again.";
}

export function buildProviderLoginUrl(
  provider: AuthProviderSummary,
  options: { setupCode?: string; inviteCode?: string },
): string {
  const params = new URLSearchParams();
  const setupCode = options.setupCode?.trim();
  const inviteCode = options.inviteCode?.trim();
  if (setupCode) {
    params.set("setup_code", setupCode);
  } else if (inviteCode) {
    params.set("invite", inviteCode);
  }
  const query = params.toString();
  const base = `/v1/auth/login/${encodeURIComponent(provider.id)}`;
  return query ? `${base}?${query}` : base;
}

interface SignInViewProps {
  auth: AuthMeResponse;
  onNavigateUrl?: (url: string) => void;
}

export function SignInView({ auth, onNavigateUrl }: SignInViewProps) {
  const { locale, setLocale, t } = useI18n();
  const { theme, toggleTheme } = useTheme();
  const codeFieldId = useId();

  const initialQuery = useMemo(() => {
    if (typeof window === "undefined") {
      return { invite: "", setupCode: "", authError: "" };
    }
    const params = new URLSearchParams(window.location.search);
    return {
      invite: params.get("invite") ?? "",
      setupCode: params.get("setup_code") ?? "",
      authError: params.get("auth_error") ?? "",
    };
  }, []);

  const [setupCode, setSetupCode] = useState(initialQuery.setupCode);
  const [inviteCode, setInviteCode] = useState(initialQuery.invite);

  const navigate = (url: string) => {
    if (onNavigateUrl) {
      onNavigateUrl(url);
      return;
    }
    window.location.assign(url);
  };

  const nextLocale = locale === "zh-CN" ? "en-US" : "zh-CN";
  const showInviteField =
    !auth.needs_setup && (auth.registration_mode === "invite" || Boolean(inviteCode));

  return (
    <div className="min-h-screen bg-canvas flex flex-col items-center justify-center p-6 relative">
      <div className="fixed top-4 right-4 surface-row surface-row--tight">
        <IconButton
          variant="soft"
          label={t("Switch language")}
          tooltipPlacement="bottom"
          className="size-[34px] text-2xs font-semibold tracking-[-0.02em] leading-none"
          onClick={() => setLocale(nextLocale)}
        >
          {locale === "zh-CN" ? "EN" : "中"}
        </IconButton>
        <IconButton
          variant="soft"
          label={theme === "light" ? t("Switch to dark theme") : t("Switch to light theme")}
          tooltipPlacement="bottom"
          className="size-[34px]"
          onClick={toggleTheme}
        >
          {theme === "light" ? <Moon size={16} aria-hidden="true" /> : <Sun size={16} aria-hidden="true" />}
        </IconButton>
      </div>

      <main className="w-full max-w-[420px] surface-card p-6 grid gap-5" aria-labelledby="signin-title">
        <div className="grid gap-2 text-center justify-items-center">
          <span
            className="size-[42px] grid place-items-center rounded-sm bg-[image:var(--accent-grad)] text-accent-contrast shadow-glow"
            aria-hidden="true"
          >
            <svg className="size-[22px]" width="22" height="22" viewBox="0 0 24 24" role="presentation">
              <path d="M7 4h3v16H7z" fill="currentColor" />
              <circle cx="19" cy="5.5" r="2.2" fill="currentColor" />
            </svg>
          </span>
          <h1 id="signin-title" className="m-0 text-xl font-semibold tracking-[-0.02em] text-ink">
            {t("Sign in to Imago Studio")}
          </h1>
          <p className="m-0 text-sm text-muted">
            {t("Choose a sign-in provider to continue.")}
          </p>
        </div>

        {initialQuery.authError && (
          <Notice
            tone="danger"
            role="alert"
            icon={<CircleAlert size={16} aria-hidden="true" />}
          >
            <strong>{t("Sign-in failed")}</strong>
            {" · "}
            {t(authErrorMessageKey(initialQuery.authError))}
          </Notice>
        )}

        {auth.needs_setup && (
          <Notice
            tone="info"
            icon={<ShieldCheck size={16} aria-hidden="true" />}
            bodyClassName="grid gap-1"
          >
            <strong>{t("First-time setup")}</strong>
            <span>
              {t(
                "No administrator account exists yet. Run imago --config <file> --create-setup-code on the server and enter the setup code below.",
              )}
            </span>
          </Notice>
        )}

        {auth.needs_setup ? (
          <Field id={codeFieldId} label={t("Setup code")}>
            <Input
              id={codeFieldId}
              mono
              value={setupCode}
              placeholder={t("Paste the one-time setup code")}
              onChange={(event) => setSetupCode(event.target.value)}
            />
          </Field>
        ) : showInviteField ? (
          <Field id={codeFieldId} label={t("Invitation code")} optional>
            <Input
              id={codeFieldId}
              mono
              value={inviteCode}
              placeholder={t("Optional for existing accounts")}
              onChange={(event) => setInviteCode(event.target.value)}
            />
          </Field>
        ) : null}

        {auth.providers.length === 0 ? (
          <EmptyState
            as="div"
            compact
            icon={<KeyRound size={18} aria-hidden="true" />}
            description={t("No sign-in providers are configured.")}
          />
        ) : (
          <div className="grid gap-2.5">
            {auth.providers.map((provider, index) => (
              <Button
                key={provider.id}
                variant={index === 0 ? "primary" : "secondary"}
                className="w-full justify-between"
                disabled={auth.needs_setup && !setupCode.trim()}
                onClick={() =>
                  navigate(
                    buildProviderLoginUrl(provider, {
                      setupCode: auth.needs_setup ? setupCode : undefined,
                      inviteCode: !auth.needs_setup ? inviteCode : undefined,
                    }),
                  )
                }
              >
                <span>{t("Continue with {provider}", { provider: provider.display_name })}</span>
                <ArrowRight size={15} aria-hidden="true" />
              </Button>
            ))}
          </div>
        )}
      </main>
    </div>
  );
}
