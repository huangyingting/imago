import {
  GitCompareArrows,
  Images,
  Keyboard,
  Layers,
  MessagesSquare,
  Moon,
  Sparkles,
  Sun,
} from "lucide-react";
import { type ComponentType, type ReactNode, useEffect, useState } from "react";

import { useTheme } from "../hooks/useTheme";
import { type MessageKey, useI18n } from "../i18n";
import { isEditableTarget } from "../lib/keyboard";
import type { ViewId } from "../types/api";
import { KeyboardShortcutsModal } from "./KeyboardShortcutsModal";
import { Tooltip } from "./Tooltip";

interface AppShellProps {
  view: ViewId;
  onNavigate: (view: ViewId) => void;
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
    <button
      type="button"
      className="brand"
      aria-label="Imago Studio"
      onClick={() => onNavigate("studio")}
    >
      <span className="brand__mark" aria-hidden="true">
        <svg width="22" height="22" viewBox="0 0 24 24" role="presentation">
          <path
            d="M7 4h3v16H7z"
            fill="currentColor"
          />
          <circle cx="19" cy="5.5" r="2.2" fill="currentColor" />
        </svg>
      </span>
      <span className="brand__text">
        <strong>Imago</strong>
        <span>Studio</span>
      </span>
    </button>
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
        return (
          <button
            type="button"
            key={item.id}
            className={`topnav__item ${active ? "is-active" : ""}`}
            onClick={() => onNavigate(item.id)}
            aria-current={active ? "page" : undefined}
          >
            <Icon size={18} aria-hidden={true} />
            <span>{t(item.label)}</span>
          </button>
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
    <Tooltip label={label} placement="right">
      <button
        type="button"
        className="theme-toggle"
        onClick={onToggle}
        aria-label={label}
      >
        {theme === "light" ? (
          <Moon size={16} aria-hidden="true" />
        ) : (
          <Sun size={16} aria-hidden="true" />
        )}
      </button>
    </Tooltip>
  );
}

function LanguageSwitch() {
  const { locale, setLocale, t } = useI18n();

  return (
    <div
      className="language-switch segmented segmented--tight"
      role="group"
      aria-label={t("Language")}
    >
      <button
        type="button"
        className={`segmented__option ${
          locale === "zh-CN" ? "is-active" : ""
        }`}
        onClick={() => setLocale("zh-CN")}
        aria-pressed={locale === "zh-CN"}
        lang="zh-CN"
      >
        中文
        <span className="sr-only">（{t("Simplified Chinese")}）</span>
      </button>
      <button
        type="button"
        className={`segmented__option ${
          locale === "en-US" ? "is-active" : ""
        }`}
        onClick={() => setLocale("en-US")}
        aria-pressed={locale === "en-US"}
        lang="en"
      >
        EN
        <span className="sr-only">（{t("English")}）</span>
      </button>
    </div>
  );
}

function MobileLanguageButton() {
  const { locale, setLocale, t } = useI18n();
  const nextLocale = locale === "zh-CN" ? "en-US" : "zh-CN";

  return (
    <button
      type="button"
      className="topbar__lang"
      onClick={() => setLocale(nextLocale)}
      aria-label={t("Switch language")}
      title={t("Switch language")}
    >
      {locale === "zh-CN" ? "EN" : "中文"}
    </button>
  );
}

export function AppShell({
  view,
  onNavigate,
  status,
  overlay,
  children,
}: AppShellProps) {
  const { theme, toggleTheme } = useTheme();
  const { t } = useI18n();
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const activeItem = NAVIGATION.find((item) => item.id === view) ?? NAVIGATION[0];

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
        <div className="app-rail__utility">
          <LanguageSwitch />
          <Tooltip label={`${t("Keyboard shortcuts")} (?)`} placement="right">
            <button
              type="button"
              className="theme-toggle rail-shortcuts-btn"
              onClick={() => setShortcutsOpen(true)}
              aria-label={t("Keyboard shortcuts")}
            >
              <Keyboard size={16} aria-hidden="true" />
            </button>
          </Tooltip>
          <ThemeToggle theme={theme} onToggle={toggleTheme} />
        </div>
      </aside>

      <div className="app-shell__stage">
        <header className="topbar">
          <div className="topbar__inner">
            <div className="topbar__identity">
              <span className="topbar__view-title">{t(activeItem.label)}</span>
            </div>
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
    </div>
  );
}
