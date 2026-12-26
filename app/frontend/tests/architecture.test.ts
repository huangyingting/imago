import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";

const SRC_ROOT = resolve("frontend/src");
const STYLES_ROOT = resolve("frontend/src/styles");

function collectFiles(dir: string, predicate: (path: string) => boolean): string[] {
  const results: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = resolve(dir, entry);
    if (statSync(full).isDirectory()) {
      results.push(...collectFiles(full, predicate));
    } else if (predicate(full)) {
      results.push(full);
    }
  }
  return results.sort();
}

function resolveRelativeModule(importer: string, specifier: string): string | null {
  if (!specifier.startsWith(".")) {
    return null;
  }
  const base = resolve(dirname(importer), specifier);
  const candidates = [
    base,
    `${base}.ts`,
    `${base}.tsx`,
    resolve(base, "index.ts"),
    resolve(base, "index.tsx"),
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate) && statSync(candidate).isFile()) {
      return candidate;
    }
  }
  return null;
}

function extractImportSpecifiers(source: string): string[] {
  const specs: string[] = [];
  const regex =
    /(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]|import\(\s*['"]([^'"]+)['"]\s*\)/g;
  for (const match of source.matchAll(regex)) {
    const spec = match[1] ?? match[2];
    if (spec) {
      specs.push(spec);
    }
  }
  return specs;
}

function toPosixRelative(filePath: string): string {
  return relative(SRC_ROOT, filePath).replace(/\\/g, "/");
}

const tsFiles = collectFiles(
  SRC_ROOT,
  (file) => (file.endsWith(".ts") || file.endsWith(".tsx")) && !file.endsWith(".d.ts"),
);

const cssFiles = collectFiles(STYLES_ROOT, (file) => file.endsWith(".css"));

describe("frontend architecture boundaries", () => {
  it("prevents reverse and cross-view imports into src/views/", () => {
    const violations: string[] = [];
    for (const file of tsFiles) {
      const fromRel = toPosixRelative(file);
      if (fromRel === "App.tsx") {
        continue;
      }
      const source = readFileSync(file, "utf8");
      for (const spec of extractImportSpecifiers(source)) {
        const target = resolveRelativeModule(file, spec);
        if (!target) continue;
        const targetRel = toPosixRelative(target);
        if (targetRel.startsWith("views/")) {
          violations.push(`${fromRel} -> ${targetRel}`);
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("keeps feature domains isolated from one another", () => {
    const violations: string[] = [];
    for (const file of tsFiles) {
      const fromRel = toPosixRelative(file);
      if (!fromRel.startsWith("features/")) {
        continue;
      }
      const fromDomain = fromRel.split("/")[1];
      const source = readFileSync(file, "utf8");
      for (const spec of extractImportSpecifiers(source)) {
        const target = resolveRelativeModule(file, spec);
        if (!target) continue;
        const targetRel = toPosixRelative(target);
        if (targetRel.startsWith("features/")) {
          const targetDomain = targetRel.split("/")[1];
          if (targetDomain !== fromDomain) {
            violations.push(`${fromRel} -> ${targetRel}`);
          }
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("routes all HTTP fetch calls through src/lib/api/", () => {
    const violations: string[] = [];
    const fetchPattern = /(?<![.\w$])fetch\s*\(/;
    for (const file of tsFiles) {
      const rel = toPosixRelative(file);
      if (rel.startsWith("lib/api/")) {
        continue;
      }
      const source = readFileSync(file, "utf8")
        .replace(/\/\/[^\n]*/g, "")
        .replace(/\/\*[\s\S]*?\*\//g, "");
      if (fetchPattern.test(source)) {
        violations.push(rel);
      }
    }
    expect(violations).toEqual([]);
  });

  it("keeps types/api.ts compile-time anchored to generated OpenAPI types", () => {
    const apiTypes = readFileSync(resolve(SRC_ROOT, "types/api.ts"), "utf8");
    expect(apiTypes).toContain("./api.generated");
  });

  it("keeps CSS custom properties and keyframes free of dead definitions", () => {
    const allCss = cssFiles
      .map((file) => readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, ""))
      .join("\n");
    const allTs = tsFiles.map((file) => readFileSync(file, "utf8")).join("\n");

    const definedVars = new Set<string>();
    for (const match of allCss.matchAll(/(--[a-zA-Z0-9_-]+)\s*:/g)) {
      definedVars.add(match[1]);
    }
    const usedVars = new Set<string>();
    for (const match of allCss.matchAll(/var\(\s*(--[a-zA-Z0-9_-]+)/g)) {
      usedVars.add(match[1]);
    }
    const unusedVars = [...definedVars]
      .filter((name) => !usedVars.has(name) && !allTs.includes(name))
      .sort();
    expect(unusedVars).toEqual([]);

    const unusedKeyframes: string[] = [];
    for (const match of allCss.matchAll(/@keyframes\s+([a-zA-Z_-][a-zA-Z0-9_-]*)/g)) {
      const name = match[1];
      const withoutDef = allCss.replace(
        new RegExp(`@keyframes\\s+${name}\\b`, "g"),
        "",
      );
      if (
        !new RegExp(`\\b${name}\\b`).test(withoutDef) &&
        !allTs.includes(name)
      ) {
        unusedKeyframes.push(name);
      }
    }
    expect(unusedKeyframes).toEqual([]);
  });
});
