import { useCallback, useEffect, useState } from "react";
import { readStored, writeStored } from "../lib/storage";
import { STORAGE_KEYS } from "../lib/storageKeys";

export type ThemePreference = "light" | "dark";

const STORAGE_KEY = STORAGE_KEYS.theme;

function storedPreference(): ThemePreference | null {
  if (typeof window === "undefined") {
    return null;
  }
  const value = readStored(STORAGE_KEY);
  return value === "light" || value === "dark" ? value : null;
}

function initialThemePreference(): ThemePreference {
  return storedPreference() ?? "dark";
}

export function useTheme() {
  const [theme, setTheme] = useState<ThemePreference>(initialThemePreference);
  const [followsSystem, setFollowsSystem] = useState(
    () => storedPreference() === null,
  );

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", theme === "light" ? "#f6f5f1" : "#0b0d11");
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
      writeStored(STORAGE_KEY, next);
      return next;
    });
  }, []);

  return { theme, toggleTheme };
}
