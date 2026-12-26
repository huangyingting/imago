#!/usr/bin/env node
/**
 * Generate TypeScript API contract types from backend/imago/openapi.json.
 *
 * Usage:
 *   node tools/generate_api_types.mjs          # write frontend/src/types/api.generated.ts
 *   node tools/generate_api_types.mjs --check  # fail if generated file is out of date
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP_ROOT = path.resolve(HERE, "..");
const OPENAPI_PATH = path.join(APP_ROOT, "backend", "imago", "openapi.json");
const OUTPUT_PATH = path.join(APP_ROOT, "frontend", "src", "types", "api.generated.ts");

function quoteKey(key) {
  return /^[A-Za-z_$][A-Za-z0-9_$]*$/.test(key) ? key : JSON.stringify(key);
}

function refToType(ref) {
  const prefix = "#/components/schemas/";
  if (typeof ref === "string" && ref.startsWith(prefix)) {
    const name = ref.slice(prefix.length);
    return `components["schemas"][${JSON.stringify(name)}]`;
  }
  return "unknown";
}

function renderSchema(schema, indent = 0) {
  if (!schema || typeof schema !== "object") {
    return "unknown";
  }
  if (typeof schema.$ref === "string") {
    return refToType(schema.$ref);
  }
  if (Object.prototype.hasOwnProperty.call(schema, "const")) {
    return JSON.stringify(schema.const);
  }
  if (Array.isArray(schema.enum) && schema.enum.length > 0) {
    return schema.enum.map((v) => JSON.stringify(v)).join(" | ");
  }
  if (Array.isArray(schema.anyOf) && schema.anyOf.length > 0) {
    const parts = schema.anyOf.map((branch) => renderSchema(branch, indent));
    return [...new Set(parts)].join(" | ");
  }
  if (Array.isArray(schema.oneOf) && schema.oneOf.length > 0) {
    const parts = schema.oneOf.map((branch) => renderSchema(branch, indent));
    return [...new Set(parts)].join(" | ");
  }
  if (Array.isArray(schema.allOf) && schema.allOf.length > 0) {
    return schema.allOf.map((branch) => `(${renderSchema(branch, indent)})`).join(" & ");
  }
  if (Array.isArray(schema.type)) {
    const parts = schema.type.map((t) => renderSchema({ ...schema, type: t }, indent));
    return [...new Set(parts)].join(" | ");
  }

  switch (schema.type) {
    case "string":
      return "string";
    case "integer":
    case "number":
      return "number";
    case "boolean":
      return "boolean";
    case "null":
      return "null";
    case "array": {
      if (Array.isArray(schema.prefixItems) && schema.prefixItems.length > 0) {
        const tuple = schema.prefixItems.map((item) => renderSchema(item, indent));
        return `[${tuple.join(", ")}]`;
      }
      const itemType = renderSchema(schema.items, indent);
      const needsParens = itemType.includes(" | ") || itemType.includes(" & ");
      return needsParens ? `(${itemType})[]` : `${itemType}[]`;
    }
    case "object":
    default: {
      const hasProps = schema.properties && typeof schema.properties === "object";
      const addl = schema.additionalProperties;
      if (!hasProps) {
        if (addl && typeof addl === "object") {
          return `Record<string, ${renderSchema(addl, indent)}>`;
        }
        if (addl === false) {
          return "Record<string, never>";
        }
        if (schema.type === "object" || addl === true) {
          return "Record<string, unknown>";
        }
        return "unknown";
      }

      const required = new Set(Array.isArray(schema.required) ? schema.required : []);
      const pad = "  ".repeat(indent + 1);
      const closePad = "  ".repeat(indent);
      const lines = ["{"];
      for (const propName of Object.keys(schema.properties).sort()) {
        const propSchema = schema.properties[propName];
        const optional = required.has(propName) ? "" : "?";
        const rendered = renderSchema(propSchema, indent + 1);
        lines.push(`${pad}${quoteKey(propName)}${optional}: ${rendered};`);
      }
      if (addl && typeof addl === "object") {
        lines.push(`${pad}[key: string]: ${renderSchema(addl, indent + 1)} | unknown;`);
      } else if (addl === true) {
        lines.push(`${pad}[key: string]: unknown;`);
      }
      lines.push(`${closePad}}`);
      return lines.join("\n");
    }
  }
}

function renderContent(content, indent) {
  if (!content || typeof content !== "object") {
    return "never";
  }
  const pad = "  ".repeat(indent + 1);
  const closePad = "  ".repeat(indent);
  const lines = ["{"];
  for (const mediaType of Object.keys(content).sort()) {
    const entry = content[mediaType];
    const schema = entry?.schema;
    const typeStr = schema ? renderSchema(schema, indent + 1) : "unknown";
    lines.push(`${pad}${JSON.stringify(mediaType)}: ${typeStr};`);
  }
  lines.push(`${closePad}}`);
  return lines.join("\n");
}

function renderOperation(op, indent) {
  const pad = "  ".repeat(indent + 1);
  const closePad = "  ".repeat(indent);
  const lines = ["{"];
  if (typeof op.operationId === "string") {
    lines.push(`${pad}operationId: ${JSON.stringify(op.operationId)};`);
  }
  if (Array.isArray(op.parameters) && op.parameters.length > 0) {
    const byLocation = new Map();
    for (const param of op.parameters) {
      const loc = param.in ?? "query";
      if (!byLocation.has(loc)) byLocation.set(loc, []);
      byLocation.get(loc).push(param);
    }
    lines.push(`${pad}parameters: {`);
    for (const loc of [...byLocation.keys()].sort()) {
      const params = byLocation.get(loc).sort((a, b) => a.name.localeCompare(b.name));
      lines.push(`${pad}  ${quoteKey(loc)}: {`);
      for (const param of params) {
        const opt = param.required ? "" : "?";
        const typeStr = renderSchema(param.schema ?? { type: "string" }, indent + 3);
        lines.push(`${pad}    ${quoteKey(param.name)}${opt}: ${typeStr};`);
      }
      lines.push(`${pad}  };`);
    }
    lines.push(`${pad}};`);
  }
  if (op.requestBody?.content) {
    const opt = op.requestBody.required ? "" : "?";
    lines.push(`${pad}requestBody${opt}: {`);
    lines.push(`${pad}  content: ${renderContent(op.requestBody.content, indent + 2)};`);
    lines.push(`${pad}};`);
  }
  if (op.responses && typeof op.responses === "object") {
    lines.push(`${pad}responses: {`);
    for (const statusCode of Object.keys(op.responses).sort()) {
      const resp = op.responses[statusCode];
      if (resp?.content) {
        lines.push(`${pad}  ${quoteKey(statusCode)}: {`);
        lines.push(`${pad}    content: ${renderContent(resp.content, indent + 3)};`);
        lines.push(`${pad}  };`);
      } else {
        lines.push(`${pad}  ${quoteKey(statusCode)}: { content?: never };`);
      }
    }
    lines.push(`${pad}};`);
  }
  lines.push(`${closePad}}`);
  return lines.join("\n");
}

export function generateApiTypes(doc) {
  const schemas = doc.components?.schemas ?? {};
  const paths = doc.paths ?? {};
  const operationIds = [];

  const out = [
    "// Auto-generated from backend/imago/openapi.json by tools/generate_api_types.mjs.",
    "// Do not edit manually; regenerate with `cd app && npm run api:types`.",
    "",
    `export const OPENAPI_VERSION = ${JSON.stringify(doc.openapi ?? "3.1.0")} as const;`,
    "",
    "export interface components {",
    "  schemas: {",
  ];

  for (const name of Object.keys(schemas).sort()) {
    const rendered = renderSchema(schemas[name], 2);
    out.push(`    ${quoteKey(name)}: ${rendered};`);
  }

  out.push("  };", "}", "", "export interface paths {");

  const HTTP_METHODS = ["get", "post", "put", "patch", "delete", "head", "options"];
  for (const routePath of Object.keys(paths).sort()) {
    const pathItem = paths[routePath] ?? {};
    out.push(`  ${JSON.stringify(routePath)}: {`);
    for (const method of HTTP_METHODS) {
      if (!pathItem[method]) continue;
      const op = pathItem[method];
      if (typeof op.operationId === "string") {
        operationIds.push(op.operationId);
      }
      out.push(`    ${method}: ${renderOperation(op, 2)};`);
    }
    out.push("  };");
  }

  out.push("}", "");
  out.push(
    'export type ApiSchema<K extends keyof components["schemas"]> = components["schemas"][K];',
    "export type ApiPath = keyof paths;",
    operationIds.length > 0
      ? `export type ApiOperationId =\n${[...new Set(operationIds)]
          .sort()
          .map((id) => `  | ${JSON.stringify(id)}`)
          .join("\n")};`
      : "export type ApiOperationId = never;",
    "",
  );

  return out.join("\n");
}

function main() {
  const check = process.argv.includes("--check");
  const doc = JSON.parse(fs.readFileSync(OPENAPI_PATH, "utf8"));
  const generated = generateApiTypes(doc);

  if (check) {
    const existing = fs.existsSync(OUTPUT_PATH)
      ? fs.readFileSync(OUTPUT_PATH, "utf8")
      : "";
    if (existing !== generated) {
      console.error(
        `Out-of-date TypeScript API contract: ${path.relative(APP_ROOT, OUTPUT_PATH)}.\n` +
          "Run `cd app && npm run api:types` to regenerate it from backend/imago/openapi.json.",
      );
      process.exit(1);
    }
    console.log("api.generated.ts is in sync with backend/imago/openapi.json.");
    return;
  }

  fs.mkdirSync(path.dirname(OUTPUT_PATH), { recursive: true });
  fs.writeFileSync(OUTPUT_PATH, generated, "utf8");
  console.log(`Wrote ${path.relative(APP_ROOT, OUTPUT_PATH)} (${generated.length} bytes).`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
