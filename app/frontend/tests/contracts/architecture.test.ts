import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";

const SRC_ROOT = resolve("frontend/src");
const STYLES_ROOT = resolve("frontend/src/styles");

function toPosix(path: string): string {
  return path.replaceAll("\\", "/");
}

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
    const nonBridgeCssFiles = cssFiles.filter(
      (file) => toPosix(relative(SRC_ROOT, file)) !== "styles/tokens/tailwind.css",
    );
    const allCss = nonBridgeCssFiles
      .map((file) => readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, ""))
      .join("\n");
    const bridgeCss = readFileSync(
      resolve(SRC_ROOT, "styles/tokens/tailwind.css"),
      "utf8",
    ).replace(/\/\*[\s\S]*?\*\//g, "");
    const allTs = tsFiles.map((file) => readFileSync(file, "utf8")).join("\n");

    const definedVars = new Set<string>();
    for (const match of allCss.matchAll(/(?:^|[\s{;])(--[a-zA-Z0-9_-]+)\s*:/gm)) {
      definedVars.add(match[1]);
    }
    const usedVars = new Set<string>();
    for (const match of `${allCss}\n${bridgeCss}`.matchAll(/var\(\s*(--[a-zA-Z0-9_-]+)/g)) {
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

  it("declares CSS @layer order and maps every styles.css import to its layer", () => {
    const entry = readFileSync(resolve(SRC_ROOT, "styles.css"), "utf8");
    const layerOrder =
      "@layer reset, theme, tokens, base, primitives, layout, features, utilities;";
    const orderIdx = entry.indexOf(layerOrder);
    expect(orderIdx).toBeGreaterThanOrEqual(0);

    const imports = [...entry.matchAll(/@import\s+["']([^"']+)["']([^;]*);/g)];
    expect(imports.length).toBeGreaterThan(0);

    const expectedLayer = (specifier: string): string | null => {
      if (specifier === "tailwindcss/theme.css") return "theme";
      if (specifier === "tailwindcss/utilities.css") return "utilities";
      if (specifier === "./styles/base/reset.css") return "reset";
      if (specifier.startsWith("./styles/tokens/")) return "tokens";
      if (specifier.startsWith("./styles/base/")) return "base";
      if (specifier.startsWith("./styles/primitives/")) return "primitives";
      if (specifier.startsWith("./styles/layout/")) return "layout";
      if (specifier.startsWith("./styles/features/")) return "features";
      return null;
    };

    const violations: string[] = [];
    for (const match of imports) {
      const [full, specifier, tail] = match;
      if ((match.index ?? 0) < orderIdx) {
        violations.push(`import before @layer order: ${full}`);
      }
      if (specifier === "./styles/tokens/tailwind.css") {
        if (tail.trim() !== "") {
          violations.push(`${specifier} must be a top-level import (no layer wrapper)`);
        }
        continue;
      }
      const expected = expectedLayer(specifier);
      if (!expected || tail.trim() !== `layer(${expected})`) {
        violations.push(`${specifier} -> "${tail.trim()}" (expected layer(${expected ?? "?"}))`);
      }
      if (specifier.endsWith("/responsive.css")) {
        violations.push(`forbidden monolithic responsive.css: ${specifier}`);
      }
    }
    expect(violations).toEqual([]);
  });

  it("keeps literal colors strictly inside styles/tokens/", () => {
    const violations: string[] = [];
    for (const file of cssFiles) {
      const rel = toPosix(relative(SRC_ROOT, file));
      if (rel.startsWith("styles/tokens/")) continue;
      const body = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      const colorMatches = [
        ...body.matchAll(/#[0-9a-fA-F]{3,8}\b|rgba?\s*\(/g),
      ];
      for (const match of colorMatches) {
        violations.push(`${rel}: ${match[0]}`);
      }
    }
    expect(violations).toEqual([]);
  });

  it("prevents undefined CSS custom property references without fallbacks", () => {
    const definedVars = new Set<string>();
    for (const file of cssFiles) {
      const body = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      for (const match of body.matchAll(/(?:^|[\s{;])(--[a-zA-Z0-9_-]+)\s*:/gm)) {
        definedVars.add(match[1]);
      }
    }
    for (const file of tsFiles) {
      const body = readFileSync(file, "utf8");
      for (const match of body.matchAll(/["'`](--[a-zA-Z0-9_-]+)["'`]/g)) {
        definedVars.add(match[1]);
      }
    }

    const undefinedRefs: string[] = [];
    for (const file of cssFiles) {
      const rel = toPosix(relative(SRC_ROOT, file));
      const body = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      for (const match of body.matchAll(/var\(\s*(--[a-zA-Z0-9_-]+)\s*([,)])/g)) {
        const [, name, delimiter] = match;
        if (delimiter === ")" && !definedVars.has(name)) {
          undefinedRefs.push(`${rel}: ${name}`);
        }
      }
    }
    expect(undefinedRefs).toEqual([]);
  });

  it("enforces typography tokens for font-size outside styles/tokens/", () => {
    const violations: string[] = [];
    for (const file of cssFiles) {
      const rel = toPosix(relative(SRC_ROOT, file));
      if (rel.startsWith("styles/tokens/")) continue;
      const body = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      for (const match of body.matchAll(/font-size\s*:\s*([^;{}]+);/g)) {
        const value = match[1].trim();
        if (value !== "inherit" && !value.startsWith("var(--")) {
          violations.push(`${rel}: font-size: ${value}`);
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("enforces z-index stacking tokens outside styles/tokens/", () => {
    const violations: string[] = [];
    for (const file of cssFiles) {
      const rel = toPosix(relative(SRC_ROOT, file));
      if (rel.startsWith("styles/tokens/")) continue;
      const body = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      for (const match of body.matchAll(/z-index\s*:\s*([^;{}]+);/g)) {
        const value = match[1].trim();
        if (value === "auto" || value.includes("var(--z-")) continue;
        const parsed = Number(value);
        if (!Number.isInteger(parsed) || parsed > 8) {
          violations.push(`${rel}: z-index: ${value}`);
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("restricts @media width breakpoints to the three canonical tiers (1180, 760, 480)", () => {
    const allowedWidths = new Set([480, 760, 761, 1180, 1181]);
    const violations: string[] = [];
    for (const file of cssFiles) {
      const rel = toPosix(relative(SRC_ROOT, file));
      const body = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      for (const media of body.matchAll(/@media\s*([^{]+)\{/g)) {
        for (const width of media[1].matchAll(/(?:min|max)-width\s*:\s*(\d+)px/g)) {
          const px = Number(width[1]);
          if (!allowedWidths.has(px)) {
            violations.push(`${rel}: @media ... ${width[0]}`);
          }
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("locks Tailwind CSS v4 utilities to design tokens, forbids self-referencing CSS vars, and orders responsive variants", () => {
    const tailwindBridge = readFileSync(
      resolve(SRC_ROOT, "styles/tokens/tailwind.css"),
      "utf8",
    );

    // 1. Token-lock: all raw Tailwind palette/scale namespaces must be reset to initial.
    const themeBlock = tailwindBridge.match(/@theme\s*\{([\s\S]*?)\}/)?.[1] ?? "";
    for (const resetToken of [
      "--color-*: initial;",
      "--text-*: initial;",
      "--radius-*: initial;",
      "--shadow-*: initial;",
      "--font-*: initial;",
      "--breakpoint-*: initial;",
    ]) {
      expect(themeBlock).toContain(resetToken);
    }

    // 2. Breakpoint variant cascade order: desktop (1180) -> tablet (760) -> mobile (480).
    const desktopIdx = tailwindBridge.indexOf("@custom-variant max-desktop (@media (max-width: 1180px));");
    const tabletIdx = tailwindBridge.indexOf("@custom-variant max-tablet (@media (max-width: 760px));");
    const mobileIdx = tailwindBridge.indexOf("@custom-variant max-mobile (@media (max-width: 480px));");
    expect(desktopIdx).toBeGreaterThanOrEqual(0);
    expect(tabletIdx).toBeGreaterThan(desktopIdx);
    expect(mobileIdx).toBeGreaterThan(tabletIdx);

    // 3. Zero self-referencing CSS custom properties (--foo: ... var(--foo) ...).
    const selfRefs: string[] = [];
    for (const file of cssFiles) {
      const rel = toPosix(relative(SRC_ROOT, file));
      const body = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      for (const match of body.matchAll(/(?:^|[\s{;])(--[a-zA-Z0-9_-]+)\s*:\s*([^;{}]+);/gm)) {
        const [, prop, value] = match;
        if (new RegExp(`var\\(\\s*${prop}(?=[\\s,)])`).test(value)) {
          selfRefs.push(`${rel}: ${prop}: ${value.trim()}`);
        }
      }
    }
    expect(selfRefs).toEqual([]);

    // 4. Require explicit Tailwind v4 data-type hints when passing non-color
    // CSS custom properties (gradients, font sizes) to ambiguous bg-/text- utilities.
    const mistypedArbitraryVars: string[] = [];
    for (const file of tsFiles) {
      const rel = toPosixRelative(file);
      const body = readFileSync(file, "utf8");
      for (const match of body.matchAll(/\b(?:bg-\[var\(--[a-z0-9_-]*grad[a-z0-9_-]*\)\]|text-\[var\(--[a-z0-9_-]*(?:font-size|step-|text-)[a-z0-9_,-]*\)\])/gi)) {
        mistypedArbitraryVars.push(`${rel}: ${match[0]}`);
      }
    }
    expect(mistypedArbitraryVars).toEqual([]);
  });

  it("ensures every exported UI primitive and CSS primitive family is actively used", () => {
    const uiIndex = readFileSync(resolve(SRC_ROOT, "components/ui/index.ts"), "utf8");
    const sharedBarrel = readFileSync(resolve(SRC_ROOT, "ui/index.ts"), "utf8");
    const exportedComponents: string[] = [];
    for (const match of uiIndex.matchAll(/export\s*\{([^}]+)\}/g)) {
      for (const part of match[1].split(",")) {
        const trimmed = part.trim();
        if (!trimmed || trimmed.startsWith("type ")) continue;
        const name = trimmed.split(/\s+as\s+/).pop()!.trim();
        if (/^[A-Z]/.test(name)) {
          exportedComponents.push(name);
        }
      }
    }
    expect(exportedComponents.length).toBeGreaterThan(0);

    if (!sharedBarrel.includes('export * from "../components/ui"')) {
      const missingFromSharedBarrel = exportedComponents.filter(
        (name) => !new RegExp(`\\b${name}\\b`).test(sharedBarrel),
      );
      expect(missingFromSharedBarrel).toEqual([]);
    }

    const appTs = tsFiles
      .filter((file) => {
        const rel = toPosixRelative(file);
        return !rel.startsWith("components/ui/") && rel !== "ui/index.ts";
      })
      .map((file) => readFileSync(file, "utf8"))
      .join("\n");

    const unusedComponents = exportedComponents.filter(
      (name) => !new RegExp(`\\b${name}\\b`).test(appTs),
    );
    expect(unusedComponents).toEqual([]);

    const primitiveClasses = [
      "button",
      "icon-button--soft",
      "badge",
      "chip",
      "dropzone",
      "empty-state",
      "notice",
      "field-control",
      "field-control--compact",
      "field-control--mono",
      "field-control--translucent",
      "field-checkbox",
      "field-checkbox-card",
      "search-input",
      "surface-card",
      "surface-card--compact",
      "surface-card--flat",
      "surface-item",
      "surface-accent-rail",
      "surface-finishing-card",
      "surface-translucent-panel",
      "surface-danger-strip",
      "surface-header-subtle",
      "surface-row",
      "surface-row--tight",
      "surface-row--between",
      "surface-row--end",
      "surface-row--wrap",
      "surface-stack",
      "surface-panel",
      "surface-toolbar",
      "surface-toolbar--accent",
      "surface-toolbar__label",
      "surface-disclosure__chevron",
      "media-stage",
      "media-hud",
      "media-cover",
      "media-card__overlay",
      "media-thumb-btn",
      "media-select-check",
      "media-frame-bordered",
      "before-after",
      "modal",
      "drawer-backdrop",
      "drawer-panel",
      "progress-bar",
      "header-popover",
      "tooltip",
    ];
    const primitivesCss = cssFiles
      .filter((file) => toPosix(relative(SRC_ROOT, file)).startsWith("styles/primitives/"))
      .map((file) => readFileSync(file, "utf8"))
      .join("\n");
    const baseCss = cssFiles
      .filter((file) => toPosix(relative(SRC_ROOT, file)).startsWith("styles/base/"))
      .map((file) => readFileSync(file, "utf8"))
      .join("\n");
    const allTs = tsFiles.map((file) => readFileSync(file, "utf8")).join("\n");

    const missingInCss = primitiveClasses.filter(
      (cls) => !new RegExp(`\\.${cls}(?![a-zA-Z0-9_-])`).test(primitivesCss),
    );
    expect(missingInCss).toEqual([]);

    const utilityClasses = ["u-eyebrow", "u-truncate", "u-mono-meta"];
    const missingUtilities = utilityClasses.filter(
      (cls) => !new RegExp(`\\.${cls}(?![a-zA-Z0-9_-])`).test(baseCss),
    );
    expect(missingUtilities).toEqual([]);

    const unusedPrimitives = [...primitiveClasses, ...utilityClasses].filter(
      (cls) => !new RegExp(`["'\`\\s]${cls}(?:["'\`\\s]|$)`).test(allTs),
    );
    expect(unusedPrimitives).toEqual([]);

    const featureScrollbarViolations: string[] = [];
    for (const file of cssFiles) {
      const rel = toPosix(relative(SRC_ROOT, file));
      if (!rel.startsWith("styles/features/")) continue;
      const body = readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      if (body.includes("::-webkit-scrollbar")) {
        featureScrollbarViolations.push(rel);
      }
    }
    expect(featureScrollbarViolations).toEqual([]);
  });

  it("forbids raw primitive markup outside src/components/ui/", () => {
    const forbiddenButtonClasses: Record<string, string> = {
      button: "use <Button>",
      "text-button": "use <Button variant='text'>",
      "icon-button": "use <IconButton>",
      "image-detail__rail-btn": "use <IconButton variant='rail'>",
      "surface-item": "use <SelectableItem>",
      "media-thumb-btn": "use <MediaThumb>",
      "media-hud__btn": "use <HudButton>",
      "media-hud__chip": "use <HudChip>",
      "media-btn--pill": "use <MediaPillButton>",
    };
    const forbiddenElementClasses: Record<string, string> = {
      "text-button": "use <Button variant='text'>",
      chip: "use <Chip>",
      badge: "use <Badge>",
      "popover-menu": "use <PopoverMenu>",
      "popover-menu__item": "use <MenuItem>",
      "popover-menu__sep": "use <MenuDivider>",
      "empty-state": "use <EmptyState>",
      notice: "use <Notice>",
      "search-input": "use <SearchInput>",
      field__switch: "use <Switch>",
      field__info: "use <HelpTip>",
      "field-checkbox": "use <Checkbox>",
      "field-checkbox-card": "use <CheckboxCard>",
      slider: "use <RangeField>",
      segmented__option: "use <SegmentedControl>",
      "progress-bar": "use <ProgressBar>",
      "drawer-backdrop": "use <Drawer>",
      "drawer-panel": "use <Drawer>",
      "modal-layer": "use <Modal>",
    };

    const extractTokens = (raw: string): string[] =>
      raw
        .replace(/\$\{[^}]*\}/g, " ")
        .replace(/\[[^\]]*\]/g, " ")
        .split(/\s+/)
        .filter(Boolean);

    const violations: string[] = [];
    for (const file of tsFiles) {
      if (!file.endsWith(".tsx")) continue;
      const rel = toPosixRelative(file);
      if (rel.startsWith("components/ui/")) continue;
      const body = readFileSync(file, "utf8");

      // Catch raw native disclosure/form/status elements that have shared UI primitives.
      for (const match of body.matchAll(/<details\b/g)) {
        const line = body.slice(0, match.index ?? 0).split("\n").length;
        violations.push(`${rel}:${line} -> raw <details> (use <Disclosure as='details'>)`);
      }
      for (const match of body.matchAll(/<input\b[^>]*type=["']checkbox["']/g)) {
        const line = body.slice(0, match.index ?? 0).split("\n").length;
        violations.push(`${rel}:${line} -> raw <input type='checkbox'> (use <Checkbox>, <CheckboxCard>, or <Switch>)`);
      }
      if (rel !== "components/ImageFileInput.tsx") {
        for (const match of body.matchAll(/<input\b[^>]*type=["']file["']/g)) {
          const line = body.slice(0, match.index ?? 0).split("\n").length;
          violations.push(`${rel}:${line} -> raw <input type='file'> (use <FileButton> or <ImageFileInput>)`);
        }
      }
      for (const match of body.matchAll(/<input\b[^>]*type=["']range["']/g)) {
        const line = body.slice(0, match.index ?? 0).split("\n").length;
        violations.push(`${rel}:${line} -> raw <input type='range'> (use <RangeField>)`);
      }
      for (const match of body.matchAll(/role=["']progressbar["']/g)) {
        const line = body.slice(0, match.index ?? 0).split("\n").length;
        violations.push(`${rel}:${line} -> raw role='progressbar' (use <ProgressBar>)`);
      }
      if (rel !== "components/Select.tsx") {
        for (const match of body.matchAll(/<select\b/g)) {
          const line = body.slice(0, match.index ?? 0).split("\n").length;
          violations.push(`${rel}:${line} -> raw <select> (use <Select>)`);
        }
      }

      // Catch raw <label> acting as a file-upload button outside FileButton.
      for (const match of body.matchAll(
        /<label\b[^>]*className=(?:"([^"]*)"|\{`([^`]*)`\})/g,
      )) {
        const tokens = extractTokens(match[1] ?? match[2] ?? "");
        if (tokens.includes("button") || tokens.includes("icon-button")) {
          const line = body.slice(0, match.index ?? 0).split("\n").length;
          violations.push(`${rel}:${line} -> raw <label className='... button ...'> (use <FileButton>)`);
        }
      }

      // Catch raw <button> using primitive button/icon-button/text-button/rail-btn/surface-item/media classes
      // (semantic <a download> links stay allowed).
      for (const match of body.matchAll(
        /<button\b[^>]*className=(?:"([^"]*)"|\{`([^`]*)`\})/g,
      )) {
        const tokens = extractTokens(match[1] ?? match[2] ?? "");
        for (const token of tokens) {
          const hint = forbiddenButtonClasses[token];
          if (hint) {
            const line = body.slice(0, match.index ?? 0).split("\n").length;
            violations.push(`${rel}:${line} -> raw <button className='... ${token} ...'> (${hint})`);
          }
        }
      }

      // Catch any other raw primitive class token on any element.
      for (const match of body.matchAll(/className=(?:"([^"]*)"|\{`([^`]*)`\})/g)) {
        const tokens = extractTokens(match[1] ?? match[2] ?? "");
        for (const token of tokens) {
          if (token === "segmented__option" && rel === "components/SegmentedControl.tsx") {
            continue;
          }
          if (token === "modal-layer" && rel === "components/Modal.tsx") {
            continue;
          }
          const hint = forbiddenElementClasses[token];
          if (hint) {
            const line = body.slice(0, match.index ?? 0).split("\n").length;
            violations.push(`${rel}:${line} -> raw .${token} (${hint})`);
          }
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("ensures every Tailwind background color token in TSX maps to tailwind.css", () => {
    const tailwindCss = readFileSync(
      resolve(SRC_ROOT, "styles/tokens/tailwind.css"),
      "utf8",
    );
    const validColors = new Set([
      ...[...tailwindCss.matchAll(/--color-([a-z0-9-]+):/g)].map((m) => m[1]),
      "transparent",
      "current",
      "inherit",
      "none",
      "auto",
      "cover",
      "contain",
      "fixed",
      "local",
      "scroll",
      "center",
      "top",
      "bottom",
      "left",
      "right",
      "repeat",
      "no-repeat",
      "repeat-x",
      "repeat-y",
      "clip-border",
      "clip-padding",
      "clip-content",
      "clip-text",
      "origin-border",
      "origin-padding",
      "origin-content",
    ]);
    const violations: string[] = [];
    for (const file of tsFiles) {
      if (!file.endsWith(".tsx")) continue;
      const rel = toPosixRelative(file);
      const body = readFileSync(file, "utf8");
      for (const match of body.matchAll(
        /className=(?:"([^"]*)"|\{`([^`]*)`\})/g,
      )) {
        const raw = (match[1] ?? match[2] ?? "")
          .replace(/\$\{[^}]*\}/g, " ")
          .replace(/\[[^\]]*\]/g, " ");
        for (const token of raw.split(/\s+/).filter(Boolean)) {
          const base = token.split(":").pop() ?? "";
          const bgMatch = base.match(/^bg-([a-z][a-z0-9-]*)(?:\/\d+)?$/);
          if (!bgMatch) continue;
          const colorName = bgMatch[1];
          if (colorName.startsWith("linear-") || colorName.startsWith("radial-") || colorName.startsWith("conic-")) {
            continue;
          }
          if (!validColors.has(colorName)) {
            const line = body.slice(0, match.index ?? 0).split("\n").length;
            violations.push(
              `${rel}:${line} -> unmapped Tailwind background token '${base}' (add to styles/tokens/tailwind.css or use an existing token)`,
            );
          }
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("forbids inline color-mix() and arbitrary [&...] selector hacks in TSX", () => {
    const violations: string[] = [];
    for (const file of tsFiles) {
      if (!file.endsWith(".tsx")) continue;
      const rel = toPosixRelative(file);
      const body = readFileSync(file, "utf8");
      for (const match of body.matchAll(/color-mix\(/g)) {
        const line = body.slice(0, match.index ?? 0).split("\n").length;
        violations.push(`${rel}:${line} -> inline color-mix() in TSX (use Tailwind /opacity tokens or a primitive class in styles/primitives/)`);
      }
      for (const match of body.matchAll(/\[&[^\]]*\]/g)) {
        const line = body.slice(0, match.index ?? 0).split("\n").length;
        violations.push(`${rel}:${line} -> arbitrary deep selector ${match[0]} in TSX (style children directly or expose a primitive slot prop)`);
      }
    }
    expect(violations).toEqual([]);
  });

  it("prevents shared UI primitives from importing feature modules", () => {
    const sharedFiles = new Set([
      "components/Modal.tsx",
      "components/Select.tsx",
      "components/SegmentedControl.tsx",
      "components/SettingsSection.tsx",
      "components/Tooltip.tsx",
    ]);
    const violations: string[] = [];
    for (const file of tsFiles) {
      const rel = toPosixRelative(file);
      if (
        !rel.startsWith("components/ui/") &&
        !rel.startsWith("ui/") &&
        !sharedFiles.has(rel)
      ) {
        continue;
      }
      const body = readFileSync(file, "utf8");
      for (const match of body.matchAll(/from\s+["']((?:\.\.\/)+features\/[^"']+)["']/g)) {
        const line = body.slice(0, match.index ?? 0).split("\n").length;
        violations.push(`${rel}:${line} -> shared UI module imports feature path "${match[1]}"`);
      }
    }
    expect(violations).toEqual([]);
  });
});
