import type { Locale } from "../../../i18n";
import {
  validateGenerationForm,
  type GenerationFormValues,
  type GenerationValidation,
} from "../../../lib/generation";
import type { JobSubmission } from "../../../types/api";

interface PromptQueueEntry {
  line: number;
  prompt: string;
}

export interface PromptQueuePlan {
  prompts: string[];
  payloads: JobSubmission[];
  validation: GenerationValidation;
  invalidLine: number | null;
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
): PromptQueuePlan {
  const wholePromptValidation = validateGenerationForm(values, locale);
  if (!enabled) {
    return {
      prompts: wholePromptValidation.payload
        ? [wholePromptValidation.payload.prompt]
        : [],
      payloads: wholePromptValidation.payload
        ? [wholePromptValidation.payload]
        : [],
      validation: wholePromptValidation,
      invalidLine: null,
    };
  }

  const entries = promptQueueEntries(values.prompt);
  if (entries.length === 0) {
    return {
      prompts: entries.map((entry) => entry.prompt),
      payloads: [],
      validation: wholePromptValidation,
      invalidLine: null,
    };
  }

  const validations = entries.map((entry) => ({
    entry,
    result: validateGenerationForm(
      { ...values, prompt: entry.prompt },
      locale,
    ),
  }));
  const invalid = validations.find(({ result }) => !result.payload);
  if (invalid) {
    return {
      prompts: entries.map((entry) => entry.prompt),
      payloads: [],
      validation: invalid.result,
      invalidLine: invalid.entry.line,
    };
  }

  return {
    prompts: entries.map((entry) => entry.prompt),
    payloads: validations.map(({ result }) => result.payload!),
    validation: validations[0].result,
    invalidLine: null,
  };
}
