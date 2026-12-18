import { stat, utimes } from "node:fs/promises";
import { resolve } from "node:path";
import { gunzipSync } from "node:zlib";
import { describe, expect, it, vi } from "vitest";
import { gzipAssets } from "../gzipAssets";

vi.mock("node:fs/promises", () => {
  const methods = { stat: vi.fn(), utimes: vi.fn() };
  return { ...methods, default: methods };
});

describe("gzip build sidecars", () => {
  it("emits original.ext.gz only for hashed JS/CSS with lossless content", () => {
    const plugin = gzipAssets();
    const emitFile = vi.fn();
    const bundle = {
      "assets/index-abc123.js": { type: "chunk", code: "export const text = 'café';" },
      "assets/index-def456.css": { type: "asset", source: new TextEncoder().encode("body{color:red}") },
      "assets/image-abc123.png": { type: "asset", source: new Uint8Array([1, 2]) },
      "assets/font-abc123.woff2": { type: "asset", source: new Uint8Array([3]) },
      "assets/plain.js": { type: "chunk", code: "unhashed" },
      "index.html": { type: "asset", source: "<html></html>" },
    };
    expect(plugin.apply).toBe("build");
    expect(plugin.enforce).toBe("post");
    if (typeof plugin.generateBundle !== "function") throw new Error("Expected bundle hook");
    Reflect.apply(plugin.generateBundle, { emitFile }, [{}, bundle]);
    expect(emitFile).toHaveBeenCalledTimes(2);
    expect(emitFile.mock.calls.map(([file]) => file.fileName)).toEqual([
      "assets/index-abc123.js.gz", "assets/index-def456.css.gz",
    ]);
    expect(gunzipSync(emitFile.mock.calls[0][0].source).toString()).toBe(bundle["assets/index-abc123.js"].code);
    expect(gunzipSync(emitFile.mock.calls[1][0].source).toString()).toBe("body{color:red}");
  });

  it("makes sidecars newer than originals after concurrent bundle writes", async () => {
    const plugin = gzipAssets();
    const atime = new Date(1000);
    vi.mocked(stat).mockResolvedValue({
      atime, mtimeMs: 2000.875,
    } as Awaited<ReturnType<typeof stat>>);
    vi.mocked(utimes).mockResolvedValue(undefined);
    const directory = resolve("frontend/build-output");
    const bundle = {
      "assets/index-abc123.js": {},
      "assets/index-abc123.js.gz": {},
      "assets/index-def456.css": {},
      "assets/index-def456.css.gz": {},
      "assets/image-abc123.png": {},
      "assets/image-abc123.png.gz": {},
    };
    if (typeof plugin.writeBundle !== "function") throw new Error("Expected write hook");
    await Reflect.apply(plugin.writeBundle, {}, [{ dir: directory }, bundle]);
    expect(stat).toHaveBeenCalledTimes(2);
    expect(utimes).toHaveBeenCalledTimes(2);
    expect(utimes).toHaveBeenCalledWith(
      resolve(directory, "assets/index-abc123.js.gz"), atime, new Date(2002),
    );
    expect(utimes).toHaveBeenCalledWith(
      resolve(directory, "assets/index-def456.css.gz"), atime, new Date(2002),
    );
  });
});
