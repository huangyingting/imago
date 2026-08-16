import { useCallback, useEffect, useState } from "react";

import type { ViewId } from "../types/api";

const STORAGE_KEY = "krea2-studio:view";
const VIEWS = new Set<ViewId>(["create", "queue", "gallery"]);

function viewFromHash(): ViewId | null {
  const candidate = window.location.hash.replace(/^#\/?/, "") as ViewId;
  return VIEWS.has(candidate) ? candidate : null;
}

function initialView(): ViewId {
  const hashView = viewFromHash();
  if (hashView) {
    return hashView;
  }
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY) as ViewId | null;
    if (saved && VIEWS.has(saved)) {
      return saved;
    }
  } catch {
    // Storage can be disabled; hash navigation still works.
  }
  return "create";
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
    if (!window.location.hash) {
      window.history.replaceState(null, "", `#${view}`);
    }
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, [view]);

  return { view, setView };
}
