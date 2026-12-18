import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { runInNewContext } from "node:vm";
import { beforeEach, describe, expect, it, vi } from "vitest";

const scriptPath = [resolve(process.cwd(), "deploy/migrate-browser.js"), resolve(process.cwd(), "../deploy/migrate-browser.js")].find(existsSync)!;
const script = readFileSync(scriptPath, "utf8");

interface MigrationData {
  schema: number;
  local: Record<string, string>;
  session: Record<string, string>;
}

interface BrowserMigration {
  migrate: () => void;
  exportData: () => MigrationData;
  importData: (data: MigrationData) => void;
}

function load(): BrowserMigration {
  const context: { localStorage: Storage; sessionStorage: Storage; imagoBrowserMigration?: BrowserMigration } = {
    localStorage, sessionStorage,
  };
  runInNewContext(script, context);
  return context.imagoBrowserMigration!;
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
});

describe("browser migration", () => {
  it("migrates same-origin keys without overwriting new values", () => {
    localStorage.setItem("krea2-studio-draft-v7", "old draft");
    localStorage.setItem("imago-studio-draft-v7", "new draft");
    localStorage.setItem("krea2-studio-theme", "dark");
    localStorage.setItem("unrelated", "keep");
    sessionStorage.setItem("krea2-studio-comparison", "selected");
    const api = load();
    api.migrate();
    expect(localStorage.getItem("imago-studio-draft-v7")).toBe("new draft");
    expect(localStorage.getItem("imago-studio-theme")).toBe("dark");
    expect(localStorage.getItem("krea2-studio-theme")).toBeNull();
    expect(localStorage.getItem("unrelated")).toBe("keep");
    expect(sessionStorage.getItem("imago-studio-comparison")).toBe("selected");
  });

  it("exports and imports across origins while preserving current values", () => {
    localStorage.setItem("krea2-studio-draft-v7", "old");
    localStorage.setItem("imago-studio-theme", "dark");
    sessionStorage.setItem("krea2-studio-comparison", "selected");
    const exported = load().exportData();
    localStorage.clear();
    sessionStorage.clear();
    localStorage.setItem("imago-studio-draft-v7", "new");
    load().importData(exported);
    expect(localStorage.getItem("imago-studio-draft-v7")).toBe("new");
    expect(localStorage.getItem("imago-studio-theme")).toBe("dark");
    expect(sessionStorage.getItem("imago-studio-comparison")).toBe("selected");
  });

  it("validates the whole import before writing anything", () => {
    const api = load();
    expect(() => api.importData({
      schema: 1,
      local: { "imago-studio-theme": "dark", unrelated: "invalid" },
      session: {},
    })).toThrow("Invalid Imago browser storage entry");
    expect(localStorage.getItem("imago-studio-theme")).toBeNull();
  });

  it("rolls back keys already imported when browser storage fails", () => {
    const api = load();
    const original = Storage.prototype.setItem;
    const spy = vi.spyOn(Storage.prototype, "setItem").mockImplementation(function (this: Storage, key: string, value: string) {
      if (this === sessionStorage) throw new DOMException("Storage full", "QuotaExceededError");
      original.call(this, key, value);
    });
    expect(() => api.importData({
      schema: 1, local: { "imago-studio-theme": "dark" }, session: { "imago-studio-comparison": "selected" },
    })).toThrow("Storage full");
    expect(localStorage.getItem("imago-studio-theme")).toBeNull();
    spy.mockRestore();
  });
});
