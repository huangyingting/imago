import { Images, Moon, Sparkles, Sun } from "lucide-react";
import type { ComponentType, ReactNode } from "react";

import { useTheme } from "../hooks/useTheme";
import type { ViewId } from "../types/api";

interface AppShellProps {
  view: ViewId;
  onNavigate: (view: ViewId) => void;
  /** Fixed console pinned to the foot of the workspace. */
  dock?: ReactNode;
  /** Drawers and lightboxes that float above the shell. */
  overlay?: ReactNode;
  children: ReactNode;
}

interface NavigationItem {
  id: ViewId;
  label: string;
  shortLabel: string;
  icon: ComponentType<{ size?: number; "aria-hidden"?: boolean }>;
}

const NAVIGATION: NavigationItem[] = [
  { id: "studio", label: "Studio", shortLabel: "Studio", icon: Sparkles },
  { id: "gallery", label: "Gallery", shortLabel: "Gallery", icon: Images },
];

function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <div className={`brand ${compact ? "brand--compact" : ""}`} aria-label="Krea2 Studio">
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
  mobile = false,
}: Pick<AppShellProps, "view" | "onNavigate"> & { mobile?: boolean }) {
  return (
    <nav
      className={mobile ? "mobile-nav" : "sidebar-nav"}
      aria-label="Primary"
    >
      {NAVIGATION.map((item) => {
        const Icon = item.icon;
        const active = view === item.id;
        return (
          <button
            type="button"
            key={item.id}
            className={`${mobile ? "mobile-nav__item" : "sidebar-nav__item"} ${
              active ? "is-active" : ""
            }`}
            onClick={() => onNavigate(item.id)}
            aria-current={active ? "page" : undefined}
            title={item.label}
          >
            <Icon size={mobile ? 18 : 19} aria-hidden={true} />
            <span>{mobile ? item.shortLabel : item.label}</span>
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
  const label = theme === "light" ? "Switch to dark theme" : "Switch to light theme";
  return (
    <button
      type="button"
      className="theme-toggle"
      onClick={onToggle}
      aria-label={label}
      title={label}
    >
      {theme === "light" ? (
        <Moon size={16} aria-hidden="true" />
      ) : (
        <Sun size={16} aria-hidden="true" />
      )}
    </button>
  );
}

export function AppShell({
  view,
  onNavigate,
  dock,
  overlay,
  children,
}: AppShellProps) {
  const { theme, toggleTheme } = useTheme();

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <aside className="sidebar">
        <Brand compact />
        <Navigation view={view} onNavigate={onNavigate} />
        <div className="sidebar__foot">
          <ThemeToggle theme={theme} onToggle={toggleTheme} />
        </div>
      </aside>

      <header className="mobile-header">
        <Brand />
        <ThemeToggle theme={theme} onToggle={toggleTheme} />
      </header>

      <main id="main-content" className="main-content" tabIndex={-1}>
        <div className="view-swap" key={view}>
          {children}
        </div>
      </main>

      {dock && <div className="dock-slot">{dock}</div>}

      <Navigation view={view} onNavigate={onNavigate} mobile />
      {overlay}
    </div>
  );
}
