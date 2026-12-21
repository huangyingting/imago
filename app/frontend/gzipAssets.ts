import { readFile, stat, utimes, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { gzipSync } from "node:zlib";
import type { Plugin } from "vite";

const HASHED_ASSET = /^assets\/.+-[\w-]+\.(?:js|css)$/;

/** Sidecars are served as negotiated representations of the original URL.
 *
 * Compress the files as written rather than in ``generateBundle``: Vite
 * finalizes chunks (e.g. replacing ``__VITE_PRELOAD__`` markers for dynamic
 * imports) after other plugins' ``generateBundle`` runs, so a sidecar built
 * there can differ from the file it stands for and break every browser that
 * accepts gzip.
 */
export function gzipAssets(): Plugin {
  return {
    name: "gzip-hashed-assets",
    apply: "build",
    enforce: "post",
    async writeBundle(options, bundle) {
      const directory = options.dir ?? (options.file ? dirname(options.file) : null);
      if (!directory) return;
      await Promise.all(Object.keys(bundle).filter((name) =>
        HASHED_ASSET.test(name),
      ).map(async (name) => {
        const path = resolve(directory, name);
        const sidecar = `${path}.gz`;
        await writeFile(sidecar, gzipSync(await readFile(path), { level: 9 }));
        const original = await stat(path);
        // The server rejects sidecars older than their original; leave a
        // millisecond margin for filesystem time rounding.
        await utimes(
          sidecar,
          original.atime,
          new Date(Math.ceil(original.mtimeMs) + 1),
        );
      }));
    },
  };
}
