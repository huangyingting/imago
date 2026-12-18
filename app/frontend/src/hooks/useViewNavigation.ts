import { useCallback, useEffect, useState } from "react";

import type { ViewId } from "../types/api";

const STORAGE_KEY = "imago-studio:view";
const VIEWS = new Set<ViewId>([
  "studio",
  "gallery",
  "compare",
]);

function readHash(): string {
  return window.location.hash.replace(/^#\/?/, "");
}

function viewFromHash(): ViewId | null {
  const candidate = readHash();
  if (VIEWS.has(candidate as ViewId)) {
    return candidate as ViewId;
  }
  return null;
}

function initialView(): ViewId {
  const hashView = viewFromHash();
  if (hashView) {
    return hashView;
  }
  if (readHash() === "label") {
    return "studio";
  }
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved && VIEWS.has(saved as ViewId)) {
      return saved as ViewId;
    }
  } catch {
    // Storage can be disabled; hash navigation still works.
  }
  return "studio";
}

export function useViewNavigation() {
  const [view, setViewState] = useState<ViewId>(initialView);

  const setView = useCallback((next: ViewId) => {
    if (next === view) {
      if (viewFromHash() !== next) {
        window.history.replaceState(null, "", `#${next}`);
      }
      return;
    }
    setViewState(next);
    window.history.pushState(null, "", `#${next}`);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore unavailable local storage.
    }
  }, [view]);

  useEffect(() => {
    const handleLocationChange = () => {
      const next = viewFromHash();
      if (next) {
        setViewState(next);
        try {
          window.localStorage.setItem(STORAGE_KEY, next);
        } catch {
          // Ignore unavailable local storage.
        }
      } else {
        window.history.replaceState(null, "", `#${view}`);
      }
    };
    window.addEventListener("hashchange", handleLocationChange);
    window.addEventListener("popstate", handleLocationChange);
    if (!VIEWS.has(readHash() as ViewId)) {
      window.history.replaceState(null, "", `#${view}`);
    }
    return () => {
      window.removeEventListener("hashchange", handleLocationChange);
      window.removeEventListener("popstate", handleLocationChange);
    };
  }, [view]);

  return { view, setView };
}
