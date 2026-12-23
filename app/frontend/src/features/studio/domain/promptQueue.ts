import type { Locale } from "../../../i18n";
import { formatBytes } from "../../../lib/format";
import { composerText } from "../text";
import {
  validateGenerationForm,
  type GenerationFormValues,
  type GenerationValidation,
  type GenerationValidationContext,
} from "../../../lib/generation";
import type { JobSubmission } from "../../../types/api";

interface PromptQueueEntry {
  line: number;
  prompt: string;
}

export interface PromptQueuePlan {
  prompts: string[];
  payloads: JobSubmission[];
  sourceLines: number[];
  totalBytes: number;
  validation: GenerationValidation;
  invalidLine: number | null;
}

function utf8ByteLength(value: string): number {
  return new TextEncoder().encode(value).byteLength;
}

function multilineSizeError(locale: Locale, maxBytes: number): string {
  return composerText(locale, "Multiline prompt text must be at most {size}.", {
    size: formatBytes(maxBytes),
  });
}

function promptQueueEntries(value: string): PromptQueueEntry[] {
  return value.split(/\r\n?|\n/).flatMap((line, index) => {
    const prompt = line.trim();
    return prompt ? [{ line: index + 1, prompt }] : [];
  });
}

export function planPromptQueue(
  values: GenerationFormValues,
  enabled: boolean,
  locale: Locale,
  context: GenerationValidationContext = {},
): PromptQueuePlan {
  const totalBytes = utf8ByteLength(values.prompt);
  if (!enabled) {
    const validation = validateGenerationForm(values, locale, context);
    return {
      prompts: validation.payload
        ? [validation.payload.prompt]
        : [],
      payloads: validation.payload
        ? [validation.payload]
        : [],
      sourceLines: validation.payload ? [1] : [],
      totalBytes,
      validation,
      invalidLine: null,
    };
  }

  const maxBytes = context.limits?.max_multiline_prompt_bytes;
  if (maxBytes !== undefined && totalBytes > maxBytes) {
    const validation = validateGenerationForm(
      { ...values, prompt: "multiline prompt" },
      locale,
      context,
    );
    return {
      prompts: [],
      payloads: [],
      sourceLines: [],
      totalBytes,
      validation: {
        errors: {
          ...validation.errors,
          prompt: multilineSizeError(locale, maxBytes),
        },
        payload: null,
      },
      invalidLine: null,
    };
  }

  const entries = promptQueueEntries(values.prompt);
  if (entries.length === 0) {
    const validation = validateGenerationForm(values, locale, context);
    return {
      prompts: entries.map((entry) => entry.prompt),
      payloads: [],
      sourceLines: [],
      totalBytes,
      validation,
      invalidLine: null,
    };
  }

  const validations = entries.map((entry) => ({
    entry,
    result: validateGenerationForm(
      { ...values, prompt: entry.prompt },
      locale,
      context,
    ),
  }));
  const invalid = validations.find(({ result }) => !result.payload);
  if (invalid) {
    return {
      prompts: entries.map((entry) => entry.prompt),
      payloads: [],
      sourceLines: [],
      totalBytes,
      validation: invalid.result,
      invalidLine: invalid.entry.line,
    };
  }

  return {
    prompts: entries.map((entry) => entry.prompt),
    payloads: validations.map(({ result }) => result.payload!),
    sourceLines: entries.map((entry) => entry.line),
    totalBytes,
    validation: validations[0].result,
    invalidLine: null,
  };
}
