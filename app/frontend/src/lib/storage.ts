// Browser storage is best effort: private browsing modes and quotas may reject
// it, and every preference still works for the page without it.

export function readStored(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

/** Store ``value`` under ``key``; ``null`` or an empty string removes it. */
export function writeStored(key: string, value: string | null): void {
  try {
    if (value) {
      window.localStorage.setItem(key, value);
    } else {
      window.localStorage.removeItem(key);
    }
  } catch {
    // The in-page state still applies.
  }
}
