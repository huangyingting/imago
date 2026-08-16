import {
  Images,
  ListTodo,
  Sparkles,
  WandSparkles,
} from "lucide-react";
import type { ComponentType, ReactNode } from "react";

import type { ViewId } from "../types/api";

interface AppShellProps {
  view: ViewId;
  onNavigate: (view: ViewId) => void;
  serviceReady: boolean | null;
  children: ReactNode;
}

interface NavigationItem {
  id: ViewId;
  label: string;
  shortLabel: string;
  icon: ComponentType<{ size?: number; "aria-hidden"?: boolean }>;
}

const NAVIGATION: NavigationItem[] = [
  { id: "create", label: "Create", shortLabel: "Create", icon: Sparkles },
  { id: "queue", label: "Queue", shortLabel: "Queue", icon: ListTodo },
  { id: "gallery", label: "Gallery", shortLabel: "Gallery", icon: Images },
];

function Brand() {
  return (
    <div className="brand" aria-label="Krea2 Studio">
      <span className="brand__mark" aria-hidden="true">
        <WandSparkles size={20} />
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
          >
            <Icon size={mobile ? 20 : 18} aria-hidden={true} />
            <span>{mobile ? item.shortLabel : item.label}</span>
          </button>
        );
      })}
    </nav>
  );
}

export function AppShell({
  view,
  onNavigate,
  serviceReady,
  children,
}: AppShellProps) {
  const serviceLabel =
    serviceReady === null
      ? "Connecting"
      : serviceReady
        ? "Service ready"
        : "Service degraded";

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <aside className="sidebar">
        <Brand />
        <Navigation view={view} onNavigate={onNavigate} />
        <div className="sidebar__footer">
          <span
            className={`connection-dot ${
              serviceReady === true
                ? "is-ready"
                : serviceReady === false
                  ? "is-degraded"
                  : ""
            }`}
            aria-hidden="true"
          />
          <span>
            <small>Local service</small>
            <strong>{serviceLabel}</strong>
          </span>
        </div>
      </aside>

      <header className="mobile-header">
        <Brand />
        <span
          className={`connection-dot ${
            serviceReady === true
              ? "is-ready"
              : serviceReady === false
                ? "is-degraded"
                : ""
          }`}
          title={serviceLabel}
          aria-label={serviceLabel}
        />
      </header>

      <main id="main-content" className="main-content" tabIndex={-1}>
        {children}
      </main>

      <Navigation view={view} onNavigate={onNavigate} mobile />
    </div>
  );
}
