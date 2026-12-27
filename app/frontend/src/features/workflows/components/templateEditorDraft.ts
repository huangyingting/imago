import type { Translate } from "../../../i18n";
import type {
  WorkflowExecutionMode,
  WorkflowTemplateI18n,
  WorkflowTemplateVariableOption,
  WorkflowVariableKind,
} from "../../../types/api";

/** The template defaults this editor shows; it saves every other one as it was. */
export const EDITED_DEFAULTS = new Set([
  "use_source_size",
  "width",
  "height",
  "reference_variant",
  "reference_strength",
  "seed_strategy",
]);

export interface SlotDraft {
  key: string;
  label: string;
  role: string;
  overflow_role: string;
  required: boolean;
  multiple: boolean;
  max_items: number;
  mask: boolean;
  fallback_text: string;
  description: string;
  i18n?: WorkflowTemplateI18n;
}

export interface VariableDraft {
  key: string;
  label: string;
  kind: WorkflowVariableKind;
  default: string;
  optionsText: string;
  originalOptions?: WorkflowTemplateVariableOption[];
  placeholder: string;
  description: string;
  required: boolean;
  i18n?: WorkflowTemplateI18n;
}

export interface ShotDraft {
  id: string;
  label: string;
  prompt: string;
  width?: number;
  height?: number;
  use_source_size?: boolean;
  enabled: boolean;
  i18n?: WorkflowTemplateI18n;
}

export function serializeOptionsText(options?: WorkflowTemplateVariableOption[]): string {
  if (!options?.length) return "";
  return options
    .map((opt) =>
      opt.label && opt.label !== opt.value
        ? `${opt.label} | ${opt.value}`
        : opt.value,
    )
    .join("\n");
}

export function parseOptionsText(
  raw: string,
  originalOptions?: WorkflowTemplateVariableOption[],
): WorkflowTemplateVariableOption[] {
  const byValue = new Map(
    (originalOptions ?? []).map((opt) => [opt.value, opt]),
  );
  const seen = new Set<string>();
  const result: WorkflowTemplateVariableOption[] = [];
  for (const rawLine of raw.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const sep = line.indexOf("|");
    let label: string;
    let value: string;
    if (sep !== -1) {
      label = line.slice(0, sep).trim();
      value = line.slice(sep + 1).trim();
      if (!value) continue;
      if (!label) label = value;
    } else {
      label = line;
      value = line;
    }
    if (seen.has(value)) continue;
    seen.add(value);
    const preserved = byValue.get(value);
    result.push({
      value,
      label,
      ...(preserved?.i18n ? { i18n: preserved.i18n } : {}),
    });
  }
  return result;
}

export function parseTagList(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(",")) {
    const tag = part
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9_-]/g, "_");
    if (!tag || seen.has(tag)) continue;
    seen.add(tag);
    out.push(tag);
  }
  return out;
}

export function defaultSlotsForMode(
  executionMode: WorkflowExecutionMode,
  roles: Array<{ role: string; min: number; max: number; mask: boolean }>,
  maxSlotItems: number,
  t: Translate = (key) => key,
): SlotDraft[] {
  const primaryRole = roles.find((r) => !r.mask)?.role ?? "source";
  const secondaryRole = roles.find((r) => !r.mask && r.role !== primaryRole)?.role ?? "";
  if (executionMode === "per_image") {
    return [
      {
        key: "photos",
        label: t("Photos to process"),
        role: primaryRole,
        overflow_role: "",
        required: true,
        multiple: true,
        max_items: maxSlotItems,
        mask: false,
        fallback_text: "the photo",
        description: t("Upload one or more photos; each photo runs as a separate job."),
      },
    ];
  }
  if (executionMode === "prompt_file") {
    return [
      {
        key: "refs",
        label: t("Reference images"),
        role: primaryRole,
        overflow_role: secondaryRole,
        required: true,
        multiple: true,
        // As many images as the mode's image roles take together.
        max_items: Math.max(1, Math.min(
          maxSlotItems,
          roles.filter((role) => !role.mask).reduce((total, role) => total + role.max, 0),
        )),
        mask: false,
        fallback_text: "the reference image",
        description: t("Upload shared reference photos and cite them as {{ref1}}, {{ref2}}, etc."),
      },
    ];
  }
  return [
    {
      key: "subject",
      label: t("Subject portrait"),
      role: primaryRole,
      overflow_role: "",
      required: true,
      multiple: false,
      max_items: 1,
      mask: false,
      fallback_text: "the person",
      description: t("Primary reference image reused across every shot."),
    },
  ];
}

