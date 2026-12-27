import { mkdtemp, mkdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { brotliDecompressSync, gunzipSync } from "node:zlib";
import { afterEach, describe, expect, it } from "vitest";
import { gzipAssets } from "../../gzipAssets";

const directories: string[] = [];

async function writtenBundle(files: Record<string, string>) {
  const directory = await mkdtemp(join(tmpdir(), "gzip-assets-"));
  directories.push(directory);
  await mkdir(join(directory, "assets"));
  for (const [name, content] of Object.entries(files)) {
    await writeFile(join(directory, name), content);
  }
  return directory;
}

async function runWriteBundle(directory: string, bundle: Record<string, unknown>) {
  const plugin = gzipAssets();
  if (typeof plugin.writeBundle !== "function") throw new Error("Expected write hook");
  await Reflect.apply(plugin.writeBundle, {}, [{ dir: directory }, bundle]);
}

afterEach(async () => {
  await Promise.all(directories.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
});

describe("gzip build sidecars", () => {
  it("writes lossless original.ext.gz only for hashed JS/CSS", async () => {
    const files = {
      "assets/index-abc123.js": "export const text = 'café';",
      "assets/index-def456.css": "body{color:red}",
      "assets/image-abc123.png": "png",
      "assets/plain.js": "unhashed",
      "index.html": "<html></html>",
    };
    const directory = await writtenBundle(files);
    const plugin = gzipAssets();
    expect(plugin.apply).toBe("build");
    expect(plugin.enforce).toBe("post");
    await runWriteBundle(directory, Object.fromEntries(Object.keys(files).map((name) => [name, {}])));

    for (const name of ["assets/index-abc123.js", "assets/index-def456.css"]) {
      const gzSidecar = await readFile(join(directory, `${name}.gz`));
      const brSidecar = await readFile(join(directory, `${name}.br`));
      expect(gunzipSync(gzSidecar).toString()).toBe(files[name as keyof typeof files]);
      expect(brotliDecompressSync(brSidecar).toString()).toBe(files[name as keyof typeof files]);
      const [original, gzStat, brStat] = await Promise.all([
        stat(join(directory, name)),
        stat(join(directory, `${name}.gz`)),
        stat(join(directory, `${name}.br`)),
      ]);
      // The server only serves sidecars that are not older than the original.
      expect(gzStat.mtimeMs).toBeGreaterThan(original.mtimeMs);
      expect(brStat.mtimeMs).toBeGreaterThan(original.mtimeMs);
    }
    for (const name of ["assets/image-abc123.png", "assets/plain.js", "index.html"]) {
      await expect(stat(join(directory, `${name}.gz`))).rejects.toThrow();
      await expect(stat(join(directory, `${name}.br`))).rejects.toThrow();
    }
  });

  it("compresses the finalized file on disk, not the in-memory chunk", async () => {
    // Vite rewrites dynamic-import preload markers after other plugins'
    // generateBundle; a sidecar built from that earlier code blanked the UI.
    const directory = await writtenBundle({
      "assets/index-abc123.js": "const deps = [\"assets/GalleryView-1.js\"];",
    });
    await runWriteBundle(directory, {
      "assets/index-abc123.js": { type: "chunk", code: "const deps = __VITE_PRELOAD__abc;" },
    });
    const gzSidecar = await readFile(join(directory, "assets/index-abc123.js.gz"));
    const brSidecar = await readFile(join(directory, "assets/index-abc123.js.br"));
    expect(gunzipSync(gzSidecar).toString()).toBe("const deps = [\"assets/GalleryView-1.js\"];");
    expect(brotliDecompressSync(brSidecar).toString()).toBe("const deps = [\"assets/GalleryView-1.js\"];");
  });
});
