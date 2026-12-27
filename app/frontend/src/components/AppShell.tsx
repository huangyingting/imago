import {
  GitCompareArrows,
  Images,
  Keyboard,
  KeyRound,
  Layers,
  MessagesSquare,
  Moon,
  Sparkles,
  Sun,
  UserRound,
} from "lucide-react";
import {
  type ComponentType,
  type ReactNode,
  useEffect,
  useState,
} from "react";

import { useTheme } from "../hooks/useTheme";
import { type MessageKey, useI18n } from "../i18n";
import { isEditableTarget } from "../lib/keyboard";
import type { AuthMeResponse, ViewId } from "../types/api";
import { AccessTokensModal } from "./AccessTokensModal";
import { AccountModal } from "./AccountModal";
import { KeyboardShortcutsModal } from "./KeyboardShortcutsModal";
import { Tooltip } from "./ui/Tooltip";
import { Button, IconButton } from "./ui";

interface AppShellProps {
  view: ViewId;
  onNavigate: (view: ViewId) => void;
  auth?: AuthMeResponse;
  onSignedOut?: () => void;
  /** Fixed left-side message slot in the top bar. */
  notices?: ReactNode;
  /** Service readout that shares the top bar with navigation. */
  status?: ReactNode;
  /** Drawers and lightboxes that float above the shell. */
  overlay?: ReactNode;
  children: ReactNode;
}

interface NavigationItem {
  id: ViewId;
  label: MessageKey;
  icon: ComponentType<{ size?: number; "aria-hidden"?: boolean }>;
}

const NAVIGATION: NavigationItem[] = [
  { id: "studio", label: "Create images", icon: Sparkles },
  { id: "edit", label: "Chat edit", icon: MessagesSquare },
  { id: "workflows", label: "Workflows", icon: Layers },
  { id: "gallery", label: "Browse images", icon: Images },
  { id: "compare", label: "Compare settings", icon: GitCompareArrows },
];

function Brand({ onNavigate }: { onNavigate: (view: ViewId) => void }) {
  return (
    <Tooltip label="Imago Studio" placement="right">
      <button
        type="button"
        className="brand group flex max-tablet:hidden hover:-translate-y-px active:scale-96 flex-col items-center gap-1 min-w-0 py-1 px-0.5 bg-transparent border-0 rounded-sm text-ink cursor-pointer flex-none transition-transform duration-(--dur-fast) ease-(--ease-spring)"
        aria-label="Imago Studio"
        onClick={() => onNavigate("studio")}
      >
        <span className="brand__mark size-[34px] grid place-items-center rounded-sm bg-[image:var(--accent-grad)] text-accent-contrast shadow-glow flex-none transition-[transform,box-shadow] duration-(--dur-med) ease-(--ease-spring) group-hover:scale-[1.06]" aria-hidden="true">
          <svg className="size-[19px]" width="22" height="22" viewBox="0 0 24 24" role="presentation">
            <path
              d="M7 4h3v16H7z"
              fill="currentColor"
            />
            <circle cx="19" cy="5.5" r="2.2" fill="currentColor" />
          </svg>
        </span>
        <span className="hidden">
          <strong>Imago</strong>
          <span>Studio</span>
        </span>
      </button>
    </Tooltip>
  );
}

function Navigation({
  view,
  onNavigate,
}: Pick<AppShellProps, "view" | "onNavigate">) {
  const { t } = useI18n();
  return (
    <nav className="topnav" aria-label={t("Primary")}>
      {NAVIGATION.map((item) => {
        const Icon = item.icon;
        const active = view === item.id;
        const label = t(item.label);
        return (
          <Tooltip key={item.id} label={label} placement="right">
            <button
              type="button"
              className={`topnav__item grid place-items-center min-h-[38px] p-0 text-2xs tracking-[-0.01em] leading-[1.15] text-center cursor-pointer max-tablet:flex max-tablet:flex-col max-tablet:items-center max-tablet:justify-center max-tablet:gap-1 max-tablet:flex-1 max-tablet:min-h-[46px] max-tablet:py-1 max-tablet:px-0.5 max-tablet:text-2xs ${active ? "is-active" : ""}`}
              onClick={() => onNavigate(item.id)}
              aria-current={active ? "page" : undefined}
            >
              <Icon size={19} aria-hidden={true} />
              <span>{label}</span>
            </button>
          </Tooltip>
        );
      })}
    </nav>
  );
}

function ThemeToggle({
  theme,
  onToggle,
}: {
  theme: "light" | "dark";
  onToggle: () => void;
}) {
  const { t } = useI18n();
  const label =
    theme === "light"
      ? t("Switch to dark theme")
      : t("Switch to light theme");
  return (
    <IconButton
      variant="soft"
      label={label}
      tooltipPlacement="right"
      className="theme-toggle size-[34px] flex-none"
      onClick={onToggle}
    >
      {theme === "light" ? (
        <Moon size={16} aria-hidden="true" />
      ) : (
        <Sun size={16} aria-hidden="true" />
      )}
    </IconButton>
  );
}

function LanguageSwitch() {
  const { locale, setLocale, t } = useI18n();
  const nextLocale = locale === "zh-CN" ? "en-US" : "zh-CN";
  const nextName =
    locale === "zh-CN" ? t("English") : t("Simplified Chinese");
  const label = `${t("Switch language")}: ${nextName}`;

  return (
    <IconButton
      variant="soft"
      label={label}
      tooltipPlacement="right"
      className="theme-toggle size-[34px] flex-none language-switch max-tablet:hidden text-2xs font-semibold tracking-[-0.02em] leading-none"
      onClick={() => setLocale(nextLocale)}
      lang={nextLocale === "en-US" ? "en" : "zh-CN"}
    >
      {locale === "zh-CN" ? "EN" : "中"}
    </IconButton>
  );
}

function MobileLanguageButton() {
  const { locale, setLocale, t } = useI18n();
  const nextLocale = locale === "zh-CN" ? "en-US" : "zh-CN";

  return (
    <Tooltip label={t("Switch language")} placement="bottom">
      <Button
        variant="secondary"
        size="compact"
        className="hidden min-w-[38px] px-[9px] text-2xs flex-none max-tablet:inline-flex"
        onClick={() => setLocale(nextLocale)}
        aria-label={t("Switch language")}
      >
        {locale === "zh-CN" ? "EN" : "中文"}
      </Button>
    </Tooltip>
  );
}

export function AppShell({
  view,
  onNavigate,
  auth,
  onSignedOut,
  notices,
  status,
  overlay,
  children,
}: AppShellProps) {
  const { theme, toggleTheme } = useTheme();
  const { t } = useI18n();
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [tokensOpen, setTokensOpen] = useState(false);
  const [accountOpen, setAccountOpen] = useState(false);
  const activeItem = NAVIGATION.find((item) => item.id === view) ?? NAVIGATION[0];
  const signedInUser = auth?.auth_enabled && auth.authenticated ? auth.user ?? null : null;

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== "?" ||
        event.ctrlKey ||
        event.metaKey ||
        event.altKey ||
        event.defaultPrevented ||
        isEditableTarget(event.target)
      ) {
        return;
      }
      if (
        !shortcutsOpen &&
        document.querySelector('[role="dialog"][aria-modal="true"]')
      ) {
        return;
      }
      event.preventDefault();
      setShortcutsOpen((open) => !open);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [shortcutsOpen]);

  return (
    <div className={`app-shell app-shell--${view}`}>
      <a className="skip-link" href="#main-content">
        {t("Skip to content")}
      </a>

      <aside className="app-rail" aria-label={t("Primary")}>
        <Brand onNavigate={onNavigate} />
        <Navigation view={view} onNavigate={onNavigate} />
        <div className="app-rail__utility grid justify-items-center gap-2 w-full mt-auto pt-2.5 border-t border-t-line max-tablet:flex max-tablet:items-center max-tablet:gap-1.5 max-tablet:w-auto max-tablet:mt-0 max-tablet:pt-0 max-tablet:pl-1.5 max-tablet:border-t-0 max-tablet:border-l max-tablet:border-l-line">
          <LanguageSwitch />
          <IconButton
            variant="soft"
            label={t("Keyboard shortcuts")}
            tooltip={`${t("Keyboard shortcuts")} (?)`}
            tooltipPlacement="right"
            className="theme-toggle size-[34px] flex-none rail-shortcuts-btn max-tablet:hidden"
            onClick={() => setShortcutsOpen(true)}
          >
            <Keyboard size={16} aria-hidden="true" />
          </IconButton>
          <IconButton
            variant="soft"
            label={t("Access tokens")}
            tooltipPlacement="right"
            className="theme-toggle size-[34px] flex-none rail-shortcuts-btn max-tablet:hidden"
            onClick={() => setTokensOpen(true)}
          >
            <KeyRound size={16} aria-hidden="true" />
          </IconButton>
          {signedInUser && (
            <IconButton
              variant="soft"
              label={signedInUser.display_name}
              tooltip={`${t("Account")}: ${signedInUser.display_name}`}
              tooltipPlacement="right"
              className="theme-toggle size-[34px] flex-none"
              onClick={() => setAccountOpen(true)}
            >
              <UserRound size={16} aria-hidden="true" />
            </IconButton>
          )}
          <ThemeToggle theme={theme} onToggle={toggleTheme} />
        </div>
      </aside>

      <div className="app-shell__stage flex flex-col min-w-0">
        <header className="topbar">
          <div className="topbar__inner">
            <div className="topbar__lead flex items-center gap-2.5 min-w-0 flex-none">
              <span className="text-base font-semibold tracking-[-0.02em] text-ink whitespace-nowrap">
                {t(activeItem.label)}
              </span>
            </div>
            <div className="topbar__notices">{notices}</div>
            <MobileLanguageButton />
            {status}
          </div>
        </header>

        <main
          id="main-content"
          className={`main-content main-content--${view}`}
          tabIndex={-1}
        >
          <div className="view-swap">
            {children}
          </div>
        </main>
      </div>

      {overlay}
      <KeyboardShortcutsModal
        open={shortcutsOpen}
        onClose={() => setShortcutsOpen(false)}
      />
      <AccessTokensModal
        open={tokensOpen}
        onClose={() => setTokensOpen(false)}
        userRole={signedInUser?.role}
      />
      {auth && signedInUser && (
        <AccountModal
          open={accountOpen}
          auth={auth}
          onClose={() => setAccountOpen(false)}
          onSignedOut={onSignedOut ?? (() => {})}
        />
      )}
    </div>
  );
}
