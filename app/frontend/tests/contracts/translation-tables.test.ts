import { readdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { describe, expect, it } from "vitest";

// Every translation must serve a string the Studio renders: a literal in the
// Studio source, or a label the service publishes (a string constant in the
// backend or in the exported descriptors, possibly capitalized the way
// `workflowLabel` turns IDs into labels).

const SRC = resolve("frontend/src");
const BACKEND = resolve("backend/imago");
const TABLES = {
  composer: { file: "features/studio/text.ts", start: "const ZH_COMPOSER_TEXT", end: "\n};\n" },
  messages: { file: "i18n/en-US.ts", start: "export const EN_US = {", end: "\n} as const;" },
  zhMessages: { file: "i18n/zh-CN.ts", start: "export const ZH_CN:", end: "\n};\n" },
};
// A quoted key, or a bare identifier key.
const ENTRY_KEY = /^ {2}(?:"((?:[^"\\]|\\.)*)"|([A-Za-z_$][\w$]*)):/gm;

function files(directory: string, suffixes: string[]): string[] {
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) return files(path, suffixes);
    return suffixes.some((suffix) => entry.name.endsWith(suffix)) ? [path] : [];
  });
}

function tableRange(source: string, start: string, end: string): [number, number] {
  const from = source.indexOf(start);
  expect(from, start).toBeGreaterThanOrEqual(0);
  const to = source.indexOf(end, from);
  expect(to, start).toBeGreaterThan(from);
  return [from, to];
}

function tableKeys(source: string, [from, to]: [number, number]): string[] {
  return [...source.slice(from, to).matchAll(ENTRY_KEY)].map((match) =>
    match[2] ?? (JSON.parse(`"${match[1]}"`) as string));
}

const PYTHON_ESCAPES: Record<string, string> = { n: "\n", t: "\t", "\\": "\\", "'": "'", '"': '"' };

/** The string constants in a Python module, with implicitly concatenated
 * neighbours joined the way Python joins them. */
function pythonStrings(source: string): string[] {
  const strings: string[] = [];
  const literal = /([rRbBuUfF]{0,2})("""|'''|"|')/y;
  let pending: string | null = null;
  let index = 0;
  while (index < source.length) {
    const char = source[index];
    if (char === "#") {
      const newline = source.indexOf("\n", index);
      index = newline < 0 ? source.length : newline;
      continue;
    }
    if (/\s|\\/.test(char)) {
      index += 1;
      continue;
    }
    literal.lastIndex = index;
    const match = /[A-Za-z_0-9]/.test(source[index - 1] ?? "") ? null : literal.exec(source);
    if (!match) {
      if (pending !== null) strings.push(pending);
      pending = null;
      index += 1;
      continue;
    }
    const raw = /r/i.test(match[1]);
    const quote = match[2];
    let cursor = index + match[0].length;
    let value = "";
    while (cursor < source.length && !source.startsWith(quote, cursor)) {
      if (source[cursor] === "\\" && cursor + 1 < source.length) {
        const next = source[cursor + 1];
        value += raw ? `\\${next}` : next === "\n" ? "" : (PYTHON_ESCAPES[next] ?? `\\${next}`);
        cursor += 2;
      } else {
        value += source[cursor];
        cursor += 1;
      }
    }
    pending = (pending ?? "") + value;
    index = cursor + quote.length;
  }
  if (pending !== null) strings.push(pending);
  return strings;
}

const tableSources = new Map<string, string>();
for (const { file } of Object.values(TABLES)) {
  tableSources.set(file, readFileSync(join(SRC, file), "utf8"));
}

/** The Studio source with the translation tables cut out. */
const studioSource = files(SRC, [".ts", ".tsx"])
  .map((path) => {
    const relative = path.slice(SRC.length + 1);
    let source = readFileSync(path, "utf8");
    const ranges = Object.values(TABLES)
      .filter((table) => table.file === relative)
      .map((table) => tableRange(source, table.start, table.end))
      .sort((a, b) => b[0] - a[0]);
    for (const [from, to] of ranges) source = source.slice(0, from) + source.slice(to);
    return source;
  })
  .join("\n");

// A model's own labels and hints are translated by its descriptor, so the
// Studio tables may only translate text from the service's shared modules.
const MODEL_BACKENDS: Record<string, { id: string; family: string }> = JSON.parse(
  readFileSync(resolve("frontend/tests/fixtures/model-backends.json"), "utf8"),
);
const FAMILIES = [...new Set(Object.values(MODEL_BACKENDS).flatMap((backend) => [backend.id, backend.family]))];
function modelModule(path: string): boolean {
  const relative = path.slice(BACKEND.length + 1);
  if (relative.startsWith("models/")) return true;
  const [directory, name] = relative.split("/");
  return directory === "backends" && FAMILIES.some((family) => name.startsWith(family));
}

const serviceStrings = new Set(
  files(BACKEND, [".py"])
    .filter((path) => !modelModule(path))
    .flatMap((path) => pythonStrings(readFileSync(path, "utf8"))),
);
for (const value of [...serviceStrings]) {
  serviceStrings.add(value.charAt(0).toUpperCase() + value.slice(1));
}

function keysOf(table: keyof typeof TABLES): string[] {
  const { file, start, end } = TABLES[table];
  const source = tableSources.get(file) ?? "";
  return tableKeys(source, tableRange(source, start, end));
}

function unused(keys: string[]): string[] {
  return keys.filter((key) => {
    const written = JSON.stringify(key).slice(1, -1);
    const quoted = ['"', "'", "`"].some((quote) => studioSource.includes(`${quote}${written}${quote}`));
    return !quoted && !serviceStrings.has(key);
  });
}

describe("translation tables", () => {
  it("reads the service's string constants", () => {
    expect(serviceStrings.size).toBeGreaterThan(1000);
    expect(pythonStrings('x = ("Split " \'across\'\n  " lines")  # "comment"\ny = f"a{b}"')).toEqual([
      "Split across lines",
      "a{b}",
    ]);
  });

  it("translates only strings the Studio renders", () => {
    expect(unused(keysOf("composer"))).toEqual([]);
    expect(unused(keysOf("messages"))).toEqual([]);
  });

  it("keeps the Chinese catalog in step with the English one", () => {
    expect(new Set(keysOf("zhMessages"))).toEqual(new Set(keysOf("messages")));
  });

  it("translates each string in one table only", () => {
    // The composer falls back to the app's message table, so a string both
    // translate would be translated twice, possibly differently.
    const messages = new Set(keysOf("messages"));
    expect(keysOf("composer").filter((key) => messages.has(key))).toEqual([]);
    for (const table of ["composer", "messages", "zhMessages"] as const) {
      const keys = keysOf(table);
      expect(keys.filter((key, index) => keys.indexOf(key) !== index), table).toEqual([]);
    }
  });
});
