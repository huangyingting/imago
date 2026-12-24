import { useCallback, useEffect, useState } from "react";

import type { ViewId } from "../types/api";
import { readStored, writeStored } from "../lib/storage";

const STORAGE_KEY = "imago-studio:view";
const VIEWS = new Set<ViewId>([
  "studio",
  "edit",
  "workflows",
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
  const saved = readStored(STORAGE_KEY);
  return saved && VIEWS.has(saved as ViewId) ? (saved as ViewId) : "studio";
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
    writeStored(STORAGE_KEY, next);
  }, [view]);

  useEffect(() => {
    const handleLocationChange = () => {
      const next = viewFromHash();
      if (next) {
        setViewState(next);
        writeStored(STORAGE_KEY, next);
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
