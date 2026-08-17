import { useCallback, useEffect, useState } from "react";

import type { ViewId } from "../types/api";

const STORAGE_KEY = "krea2-studio:view";
const VIEWS = new Set<ViewId>(["studio", "gallery", "label"]);

/** Older links used a page per task; both now land on the studio. */
const ALIASES: Record<string, ViewId> = {
  create: "studio",
  queue: "studio",
};

function readHash(): string {
  return window.location.hash.replace(/^#\/?/, "");
}

function viewFromHash(): ViewId | null {
  const candidate = readHash();
  if (VIEWS.has(candidate as ViewId)) {
    return candidate as ViewId;
  }
  return ALIASES[candidate] ?? null;
}

/** True when the entry URL pointed at the standalone queue page. */
export function queueRequestedByHash(): boolean {
  return readHash() === "queue";
}

function initialView(): ViewId {
  const hashView = viewFromHash();
  if (hashView) {
    return hashView;
  }
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved && VIEWS.has(saved as ViewId)) {
      return saved as ViewId;
    }
    if (saved && ALIASES[saved]) {
      return ALIASES[saved];
    }
  } catch {
    // Storage can be disabled; hash navigation still works.
  }
  return "studio";
}

export function useViewNavigation() {
  const [view, setViewState] = useState<ViewId>(initialView);

  const setView = useCallback((next: ViewId) => {
    setViewState(next);
    window.history.replaceState(null, "", `#${next}`);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore unavailable local storage.
    }
  }, []);

  useEffect(() => {
    const handleHashChange = () => {
      const next = viewFromHash();
      if (next) {
        setViewState(next);
      }
    };
    window.addEventListener("hashchange", handleHashChange);
    if (!VIEWS.has(readHash() as ViewId)) {
      window.history.replaceState(null, "", `#${view}`);
    }
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, [view]);

  return { view, setView };
}
