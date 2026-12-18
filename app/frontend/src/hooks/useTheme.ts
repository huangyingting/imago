import { useCallback, useEffect, useState } from "react";

export type ThemePreference = "light" | "dark";

const STORAGE_KEY = "imago-studio-theme";

function systemPreference(): ThemePreference {
  if (typeof window === "undefined" || !window.matchMedia) {
    return "dark";
  }
  return window.matchMedia("(prefers-color-scheme: light)").matches
    ? "light"
    : "dark";
}

function storedPreference(): ThemePreference | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    const value = window.localStorage.getItem(STORAGE_KEY);
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null;
  }
}

export function useTheme() {
  const [theme, setTheme] = useState<ThemePreference>(
    () => storedPreference() ?? systemPreference(),
  );
  const [followsSystem, setFollowsSystem] = useState(
    () => storedPreference() === null,
  );

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", theme === "light" ? "#f6f5f1" : "#151c19");
  }, [theme]);

  useEffect(() => {
    if (!followsSystem || !window.matchMedia) {
      return;
    }
    const query = window.matchMedia("(prefers-color-scheme: light)");
    const sync = (event: MediaQueryListEvent) => {
      setTheme(event.matches ? "light" : "dark");
    };
    query.addEventListener("change", sync);
    return () => query.removeEventListener("change", sync);
  }, [followsSystem]);

  const toggleTheme = useCallback(() => {
    setFollowsSystem(false);
    setTheme((current) => {
      const next = current === "light" ? "dark" : "light";
      try {
        window.localStorage.setItem(STORAGE_KEY, next);
      } catch {
        /* Private browsing modes may reject persistence. */
      }
      return next;
    });
  }, []);

  return { theme, toggleTheme };
}
