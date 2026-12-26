// Browser storage is best effort: private browsing modes and quotas may reject
// it, and every preference still works for the page without it.

export type StorageArea = "local" | "session";

function storageArea(area: StorageArea): Storage {
  return area === "session" ? window.sessionStorage : window.localStorage;
}

export function readStored(key: string, area: StorageArea = "local"): string | null {
  if (typeof window === "undefined") return null;
  try {
    return storageArea(area).getItem(key);
  } catch {
    return null;
  }
}

/** Store ``value`` under ``key``; ``null`` or an empty string removes it. */
export function writeStored(
  key: string,
  value: string | null,
  area: StorageArea = "local",
): void {
  if (typeof window === "undefined") return;
  try {
    const store = storageArea(area);
    if (value) {
      store.setItem(key, value);
    } else {
      store.removeItem(key);
    }
  } catch {
    // The in-page state still applies.
  }
}

/** A JSON value read from browser storage. */
export type StoredJson =
  | { status: "missing" }
  | { status: "found"; value: unknown }
  /** The browser refused access, or the stored text is not JSON. */
  | { status: "unreadable" };

export function readStoredJson(key: string, area: StorageArea = "local"): StoredJson {
  if (typeof window === "undefined") return { status: "missing" };
  try {
    const raw = storageArea(area).getItem(key);
    return raw === null ? { status: "missing" } : { status: "found", value: JSON.parse(raw) };
  } catch (error) {
    if (!(error instanceof DOMException || error instanceof SyntaxError)) throw error;
    return { status: "unreadable" };
  }
}

/** Store ``value`` as JSON; false when the browser rejected the write. */
export function writeStoredJson(
  key: string,
  value: unknown,
  area: StorageArea = "local",
): boolean {
  if (typeof window === "undefined") return false;
  try {
    storageArea(area).setItem(key, JSON.stringify(value));
    return true;
  } catch (error) {
    if (!(error instanceof DOMException)) throw error;
    return false;
  }
}
