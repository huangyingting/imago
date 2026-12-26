import { registerServiceTranslations } from "../i18n";
import type {
  ComposerOptions,
  GenerationDefaults,
  LoraCollection,
  ModelBackend,
  ModelBackendRef,
  ServiceStatus,
} from "../types/api";
import type { ApiSchema } from "../types/api.generated";

export type ComposerOptionsWire = Omit<
  ComposerOptions,
  "model_backends" | "lora_collections"
> & {
  backend_families: Record<string, ModelBackend>;
  model_backends: Record<string, ModelBackendRef>;
  lora_collections?: LoraCollection[];
};

export type GenerationDefaultsWire = Omit<GenerationDefaults, "options"> & {
  options: ComposerOptionsWire;
};

// Compile-time guard verifying our wire defaults structure stays aligned with
// the generated OpenAPI contract (`GenerationDefaultsWireResponse`).
type _AssertDefaultsWireContract = ApiSchema<"GenerationDefaultsWireResponse"> extends {
  options: Record<string, unknown>;
}
  ? true
  : never;
export const _DEFAULTS_WIRE_CONTRACT_CHECK: _AssertDefaultsWireContract = true;

function findJsonStringEnd(text: string, openQuote: number): number {
  let cursor = openQuote + 1;
  while (cursor < text.length) {
    const close = text.indexOf('"', cursor);
    if (close < 0) return text.length;
    let backslashes = 0;
    for (let i = close - 1; i > openQuote && text.charCodeAt(i) === 92; i -= 1) {
      backslashes += 1;
    }
    if ((backslashes & 1) === 0) {
      return close + 1;
    }
    cursor = close + 1;
  }
  return text.length;
}

function isWhitespaceCode(code: number): boolean {
  return code === 32 || code === 9 || code === 10 || code === 13;
}

function preserveLargeSeedIntegers(text: string): string {
  let chunks: string[] | null = null;
  let lastCopied = 0;
  let cursor = 0;

  while (cursor < text.length) {
    const quote = text.indexOf('"', cursor);
    if (quote < 0) break;
    const end = findJsonStringEnd(text, quote);
    cursor = end;
    if (end - quote !== 6 || !text.startsWith('"seed"', quote)) {
      continue;
    }

    let valueStart = end;
    while (valueStart < text.length && isWhitespaceCode(text.charCodeAt(valueStart))) {
      valueStart += 1;
    }
    if (text.charCodeAt(valueStart) !== 58) { // ':'
      continue;
    }
    valueStart += 1;
    while (valueStart < text.length && isWhitespaceCode(text.charCodeAt(valueStart))) {
      valueStart += 1;
    }

    let valueEnd = valueStart;
    while (valueEnd < text.length) {
      const code = text.charCodeAt(valueEnd);
      if (code < 48 || code > 57) break;
      valueEnd += 1;
    }
    if (valueEnd === valueStart) {
      continue;
    }
    const trailing = text.charCodeAt(valueEnd);
    if (trailing === 46 || trailing === 101 || trailing === 69) { // '.', 'e', 'E'
      continue;
    }

    const digits = valueEnd - valueStart;
    if (digits < 16) {
      continue;
    }
    const integer = text.slice(valueStart, valueEnd);
    if (BigInt(integer) <= BigInt(Number.MAX_SAFE_INTEGER)) {
      continue;
    }
    if (!chunks) chunks = [];
    chunks.push(text.slice(lastCopied, valueStart), `"${integer}"`);
    lastCopied = valueEnd;
    cursor = valueEnd;
  }

  if (!chunks) return text;
  chunks.push(text.slice(lastCopied));
  return chunks.join("");
}

/**
 * A seed exactly as a 64-bit integer: typed digits, or a seed the API
 * returned (which `parseApiJson` leaves as a string past 2^53, where a
 * number would round). `undefined` unless it is an unsigned integer.
 */
export function exactSeed(value: unknown): bigint | undefined {
  if (typeof value === "bigint") return value >= 0n ? value : undefined;
  if (typeof value === "number") {
    return Number.isSafeInteger(value) && value >= 0 ? BigInt(value) : undefined;
  }
  if (typeof value === "string" && /^\d+$/.test(value.trim())) {
    return BigInt(value.trim());
  }
  return undefined;
}

export function parseApiJson(text: string): unknown {
  if (!text.includes('"seed"')) {
    return JSON.parse(text);
  }
  return JSON.parse(preserveLargeSeedIntegers(text));
}

/** `payload` as JSON with every bigint written as an exact integer. */
export function serializeExactJson(payload: unknown): string {
  const markers = new Map<string, string>();
  let index = 0;
  const serialized = JSON.stringify(payload, (_key, value) => {
    if (typeof value !== "bigint") {
      return value;
    }
    const marker = `__IMAGO_EXACT_INTEGER_${index++}__`;
    markers.set(marker, value.toString());
    return marker;
  });
  return [...markers].reduce(
    (body, [marker, integer]) => body.replace(`"${marker}"`, integer),
    serialized,
  );
}

function expandModelBackends(
  rawBackends: Record<string, ModelBackendRef>,
  families: Record<string, ModelBackend>,
): Record<string, ModelBackend> {
  const expanded: Record<string, ModelBackend> = {};
  for (const [modelId, entry] of Object.entries(rawBackends)) {
    const family = families[entry.backend_id];
    if (!family) {
      throw new Error(`Unknown backend family: ${entry.backend_id}`);
    }
    expanded[modelId] = {
      ...family,
      ...(entry.model_label !== undefined ? { model_label: entry.model_label } : {}),
      ...(entry.model_badge !== undefined ? { model_badge: entry.model_badge } : {}),
    };
  }
  return expanded;
}

/**
 * Single Wire -> Domain decoder for `GET /v1/defaults` and `PUT /v1/defaults`.
 *
 * Hydrating normalized `backend_families` + `model_backends` references and
 * registering published model translations at this single boundary guarantees
 * every reader and mutation returns an identically hydrated `GenerationDefaults`.
 */
export function decodeGenerationDefaults(
  raw: GenerationDefaultsWire,
): GenerationDefaults {
  const { backend_families, model_backends, lora_collections, ...restOptions } =
    raw.options;
  const hydrated: GenerationDefaults = {
    ...raw,
    options: {
      ...restOptions,
      model_backends: expandModelBackends(model_backends, backend_families),
      lora_collections: lora_collections ?? [],
    },
  };
  for (const backend of Object.values(hydrated.options.model_backends)) {
    registerServiceTranslations(backend.translations);
  }
  return hydrated;
}

/** Merge incremental status updates without dropping cached storage diagnostics. */
export function mergeServiceStatus(
  previous: ServiceStatus | null | undefined,
  next: ServiceStatus,
): ServiceStatus {
  return {
    ...next,
    storage: next.storage ?? previous?.storage,
  };
}
