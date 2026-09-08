import {
  GitCompareArrows,
  Images,
  Moon,
  Sparkles,
  Sun,
} from "lucide-react";
import type { ComponentType, ReactNode } from "react";

import { useTheme } from "../hooks/useTheme";
import { type MessageKey, useI18n } from "../i18n";
import type { ViewId } from "../types/api";
import { Tooltip } from "./Tooltip";

interface AppShellProps {
  view: ViewId;
  onNavigate: (view: ViewId) => void;
  /** Service readout that shares the top bar with navigation. */
  status?: ReactNode;
  /** Transient application feedback shown in flow below the main bar. */
  notification?: ReactNode;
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
  { id: "studio", label: "Studio", icon: Sparkles },
  { id: "gallery", label: "Gallery", icon: Images },
  { id: "compare", label: "Compare", icon: GitCompareArrows },
];

function Brand() {
  return (
    <div className="brand" aria-label="Krea2 Studio">
      <span className="brand__mark" aria-hidden="true">
        <svg width="22" height="22" viewBox="0 0 24 24" role="presentation">
          <path
            d="M4 20V4h3v6.6L13.1 4H17l-6.5 7.1L17.6 20h-3.8L8.6 12.9 7 14.6V20H4z"
            fill="currentColor"
          />
          <circle cx="19" cy="5.5" r="2.2" fill="currentColor" />
        </svg>
      </span>
      <span className="brand__text">
        <strong>Krea2</strong>
        <span>Studio</span>
      </span>
    </div>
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
            <Icon size={16} aria-hidden={true} />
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
    <Tooltip label={label} placement="bottom">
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

export function AppShell({
  view,
  onNavigate,
  status,
  notification,
  overlay,
  children,
}: AppShellProps) {
  const { theme, toggleTheme } = useTheme();
  const { t } = useI18n();

  return (
    <div className={`app-shell app-shell--${view}`}>
      <a className="skip-link" href="#main-content">
        {t("Skip to content")}
      </a>

      {/* Navigation, service health, and the queue handle share one bar so
          the workspace below is nothing but canvas. */}
      <header className="topbar">
        <div className="topbar__inner">
          <Brand />
          <Navigation view={view} onNavigate={onNavigate} />
          {status}
          <LanguageSwitch />
          <ThemeToggle theme={theme} onToggle={toggleTheme} />
        </div>
        {notification}
      </header>

      <main
        id="main-content"
        className={`main-content main-content--${view}`}
        tabIndex={-1}
      >
        <div className="view-swap" key={view}>
          {children}
        </div>
      </main>

      {overlay}
    </div>
  );
}
