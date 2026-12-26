import {
  type Locale,
  type MessageKey,
  serviceLabel,
  type Translate,
  translate,
  workflowLabel,
} from "../../i18n";
import { formatSeed } from "../../lib/format";
import { previewSource } from "../../lib/images";
import type { GenerationData, ImageRecord } from "../../types/api";

const preloadedPreviewUrls = new Set<string>();

export function preloadImagePreview(record: ImageRecord | undefined) {
  if (!record || typeof window === "undefined" || typeof Image === "undefined") {
    return;
  }
  const url = previewSource(record).src;
  if (preloadedPreviewUrls.has(url)) {
    return;
  }
  if (preloadedPreviewUrls.size >= 120) {
    const oldest = preloadedPreviewUrls.values().next().value;
    if (oldest) {
      preloadedPreviewUrls.delete(oldest);
    }
  }
  preloadedPreviewUrls.add(url);
  const img = new Image();
  img.decoding = "async";
  img.src = url;
}

export type PromptTab = "recorded" | "described";
export type DetailSection = "information" | "prompt" | "raw";

export const PROMPT_TABS: Array<{ id: PromptTab; label: MessageKey }> = [
  { id: "recorded", label: "Recorded" },
  { id: "described", label: "Described" },
];

export interface MetadataSummary {
  positivePrompt: string | null;
  negativePrompt: string | null;
  negativeApplied: boolean;
  negativeDetail: string;
  renderedSize: string | null;
  rows: Array<{ label: string; value: string; wide?: boolean }>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function stringValue(value: unknown): string | null {
  if (typeof value === "string" && value.trim()) {
    return value;
  }
  return null;
}

function displayValue(value: unknown, locale: string, t: Translate): string {
  if (value === null || value === undefined || value === "") {
    return "—";
  }
  if (typeof value === "boolean") {
    return value ? t("On") : t("Off");
  }
  if (typeof value === "number") {
    return value.toLocaleString(locale);
  }
  if (typeof value === "string") {
    return value;
  }
  return JSON.stringify(value);
}

function numberValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function describeNegativeUse(
  base: Record<string, unknown> | null,
  t: Translate = (key, params) => translate("en-US", key, params),
): {
  applied: boolean;
  detail: string;
} {
  const guidance =
    base && isRecord(base.negative_guidance) ? base.negative_guidance : null;
  const cfg = numberValue(base?.cfg);
  const strength = numberValue(guidance?.strength) ?? 0;
  const steps = numberValue(guidance?.effective_steps) ?? 0;

  if (guidance?.enabled === true && strength > 0 && steps > 0) {
    return {
      applied: true,
      detail: t(
        steps === 1
          ? "Negative guidance {strength} for the first {steps} step"
          : "Negative guidance {strength} for the first {steps} steps",
        { strength, steps },
      ),
    };
  }
  if (cfg !== null && cfg > 1) {
    return {
      applied: true,
      detail: t("Classifier-free guidance at CFG {cfg}", { cfg }),
    };
  }
  return {
    applied: false,
    detail: t(
      "Stored with the image but not applied: CFG is 1 and negative guidance is off.",
    ),
  };
}

export function summarizeMetadata(
  data: GenerationData | null,
  image: ImageRecord,
  locale: Locale,
  t: Translate,
): MetadataSummary {
  const prompt = data && isRecord(data.prompt) ? data.prompt : null;
  const base = data && isRecord(data.base) ? data.base : null;
  const models = data && isRecord(data.models) ? data.models : null;
  const imageData = data && isRecord(data.image) ? data.image : null;
  const executionPlan =
    data && isRecord(data.execution_plan) ? data.execution_plan : null;
  const intent =
    executionPlan && isRecord(executionPlan.intent)
      ? executionPlan.intent
      : null;
  const seed = base?.seed;
  const width = imageData?.width ?? base?.width ?? image.width;
  const height = imageData?.height ?? base?.height ?? image.height;
  const negative = describeNegativeUse(base, t);
  const references =
    base && isRecord(base.references) ? base.references : null;
  const referenceCount = isRecord(references?.images)
    ? Object.keys(references.images).length
    : 0;
  const referenceLabel = typeof references?.label === "string" ? references.label : "";

  return {
    positivePrompt: stringValue(prompt?.positive),
    negativePrompt: stringValue(prompt?.negative),
    negativeApplied: negative.applied,
    negativeDetail: negative.detail,
    renderedSize:
      width !== image.width || height !== image.height
        ? `${width} × ${height}`
        : null,
    rows: [
      ...(typeof intent?.workflow === "string"
        ? [
            {
              label: t("Workflow"),
              value: workflowLabel(intent.workflow, locale, t),
            },
          ]
        : []),
      ...(referenceLabel && referenceCount
        ? [
            {
              label: t("Conditioning"),
              value: t(
                referenceCount === 1 ? "{mode} · {count} reference" : "{mode} · {count} references",
                { mode: serviceLabel(referenceLabel, locale, t), count: referenceCount },
              ),
            },
          ]
        : []),
      {
        label: t("Seed"),
        value:
          typeof seed === "number" || typeof seed === "string"
            ? formatSeed(seed)
            : "—",
      },
      { label: t("Steps"), value: displayValue(base?.steps, locale, t) },
      { label: t("CFG"), value: displayValue(base?.cfg, locale, t) },
      { label: t("Sampler"), value: displayValue(base?.sampler, locale, t) },
      { label: t("Scheduler"), value: displayValue(base?.scheduler, locale, t) },
      {
        label: t("Model"),
        value: displayValue(models?.diffusion, locale, t),
        wide: true,
      },
    ],
  };
}
