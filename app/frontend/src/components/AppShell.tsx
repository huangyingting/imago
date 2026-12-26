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
} from "lucide-react";
import {
  type ComponentType,
  type ReactNode,
  type RefObject,
  useEffect,
  useRef,
  useState,
} from "react";

import { useTheme } from "../hooks/useTheme";
import { type MessageKey, useI18n } from "../i18n";
import { isEditableTarget } from "../lib/keyboard";
import type { ViewId } from "../types/api";
import { AccessTokensModal } from "./AccessTokensModal";
import { KeyboardShortcutsModal } from "./KeyboardShortcutsModal";
import { Tooltip } from "./Tooltip";

/** Notifications drop into the free stretch of the top bar between the view
 * title and the service status. The stretch moves with the title, the
 * status readout and the window, so it is measured and published as CSS
 * variables; when it is too narrow, notifications hang below the bar. */
const MIN_NOTICE_GAP = 260;

function useNoticeGap(gapRef: RefObject<HTMLDivElement | null>) {
  useEffect(() => {
    const gap = gapRef.current;
    if (!gap || typeof ResizeObserver === "undefined") return;
    const root = document.documentElement;
    const update = () => {
      const rect = gap.getBoundingClientRect();
      root.style.setProperty("--notice-gap-center", `${Math.round(rect.left + rect.width / 2)}px`);
      root.style.setProperty("--notice-gap-width", `${Math.round(rect.width)}px`);
      root.dataset.noticeGap = rect.width >= MIN_NOTICE_GAP ? "topbar" : "below";
    };
    const observer = new ResizeObserver(update);
    observer.observe(gap);
    window.addEventListener("resize", update);
    update();
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", update);
      root.style.removeProperty("--notice-gap-center");
      root.style.removeProperty("--notice-gap-width");
      delete root.dataset.noticeGap;
    };
  }, [gapRef]);
}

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
    <Tooltip label="Imago Studio" placement="right">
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
              className={`topnav__item ${active ? "is-active" : ""}`}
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
    <Tooltip label={label} placement="right">
      <button
        type="button"
        className="icon-button icon-button--soft theme-toggle"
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
  const nextLocale = locale === "zh-CN" ? "en-US" : "zh-CN";
  const nextName =
    locale === "zh-CN" ? t("English") : t("Simplified Chinese");
  const label = `${t("Switch language")}: ${nextName}`;

  return (
    <Tooltip label={label} placement="right">
      <button
        type="button"
        className="icon-button icon-button--soft theme-toggle language-switch"
        onClick={() => setLocale(nextLocale)}
        aria-label={label}
        lang={nextLocale === "en-US" ? "en" : "zh-CN"}
      >
        {locale === "zh-CN" ? "EN" : "中"}
      </button>
    </Tooltip>
  );
}

function MobileLanguageButton() {
  const { locale, setLocale, t } = useI18n();
  const nextLocale = locale === "zh-CN" ? "en-US" : "zh-CN";

  return (
    <Tooltip label={t("Switch language")} placement="bottom">
      <button
        type="button"
        className="button button--secondary button--compact topbar__lang"
        onClick={() => setLocale(nextLocale)}
        aria-label={t("Switch language")}
      >
        {locale === "zh-CN" ? "EN" : "中文"}
      </button>
    </Tooltip>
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
  const [tokensOpen, setTokensOpen] = useState(false);
  const noticeGapRef = useRef<HTMLDivElement>(null);
  useNoticeGap(noticeGapRef);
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
              className="icon-button icon-button--soft theme-toggle rail-shortcuts-btn"
              onClick={() => setShortcutsOpen(true)}
              aria-label={t("Keyboard shortcuts")}
            >
              <Keyboard size={16} aria-hidden="true" />
            </button>
          </Tooltip>
          <Tooltip label={t("Access tokens")} placement="right">
            <button
              type="button"
              className="icon-button icon-button--soft theme-toggle rail-shortcuts-btn"
              onClick={() => setTokensOpen(true)}
              aria-label={t("Access tokens")}
            >
              <KeyRound size={16} aria-hidden="true" />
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
            <div className="topbar__notices" ref={noticeGapRef} aria-hidden="true" />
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
      <AccessTokensModal open={tokensOpen} onClose={() => setTokensOpen(false)} />
    </div>
  );
}
