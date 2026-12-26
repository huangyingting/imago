import { readFile, stat, utimes, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { brotliCompressSync, constants, gzipSync } from "node:zlib";
import type { Plugin } from "vite";

const HASHED_ASSET = /^assets\/.+-[\w-]+\.(?:js|css)$/;

/** Sidecars are served as negotiated representations of the original URL.
 *
 * Compress the files as written rather than in ``generateBundle``: Vite
 * finalizes chunks (e.g. replacing ``__VITE_PRELOAD__`` markers for dynamic
 * imports) after other plugins' ``generateBundle`` runs, so a sidecar built
 * there can differ from the file it stands for and break every browser that
 * accepts gzip or brotli.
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
        const content = await readFile(path);
        const gzSidecar = `${path}.gz`;
        const brSidecar = `${path}.br`;
        await Promise.all([
          writeFile(gzSidecar, gzipSync(content, { level: 9 })),
          writeFile(
            brSidecar,
            brotliCompressSync(content, {
              params: {
                [constants.BROTLI_PARAM_MODE]: constants.BROTLI_MODE_TEXT,
                [constants.BROTLI_PARAM_QUALITY]: constants.BROTLI_MAX_QUALITY,
                [constants.BROTLI_PARAM_SIZE_HINT]: content.byteLength,
              },
            }),
          ),
        ]);
        const original = await stat(path);
        const mtime = new Date(Math.ceil(original.mtimeMs) + 1);
        // The server rejects sidecars older than their original; leave a
        // millisecond margin for filesystem time rounding.
        await Promise.all([
          utimes(gzSidecar, original.atime, mtime),
          utimes(brSidecar, original.atime, mtime),
        ]);
      }));
    },
  };
}
