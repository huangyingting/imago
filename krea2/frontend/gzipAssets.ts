import { stat, utimes } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { gzipSync } from "node:zlib";
import type { Plugin } from "vite";

const HASHED_ASSET = /^assets\/.+-[\w-]+\.(?:js|css)$/;

/** Sidecars are served as negotiated representations of the original URL. */
export function gzipAssets(): Plugin {
  return {
    name: "gzip-hashed-assets",
    apply: "build",
    enforce: "post",
    generateBundle(_options, bundle) {
      for (const [fileName, output] of Object.entries(bundle)) {
        if (!HASHED_ASSET.test(fileName)) continue;
        const source = output.type === "chunk" ? output.code : output.source;
        this.emitFile({
          type: "asset",
          fileName: `${fileName}.gz`,
          source: gzipSync(source, { level: 9 }),
        });
      }
    },
    async writeBundle(options, bundle) {
      const directory = options.dir ?? (options.file ? dirname(options.file) : null);
      if (!directory) return;
      await Promise.all(Object.keys(bundle).filter((name) =>
        HASHED_ASSET.test(name) && `${name}.gz` in bundle,
      ).map(async (name) => {
        const original = await stat(resolve(directory, name));
        // Bundle files can be written concurrently. The server rejects stale
        // sidecars; leave a millisecond margin for filesystem time rounding.
        await utimes(
          resolve(directory, `${name}.gz`),
          original.atime,
          new Date(Math.ceil(original.mtimeMs) + 1),
        );
      }));
    },
  };
}
