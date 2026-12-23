import type {
  ModelBackend,
  ReferenceMode,
  WorkflowRun,
  WorkflowRunStatus,
  WorkflowTemplate,
  WorkflowTemplateCategory,
  WorkflowTemplateShot,
  WorkflowTemplateSlot,
} from "../../types/api";

const STORAGE_RUN_KEY = "imago-studio:workflow-run";

export const WORKFLOW_CATEGORIES: ReadonlyArray<{
  id: "all" | WorkflowTemplateCategory;
  label: string;
}> = [
  { id: "all", label: "All templates" },
  { id: "portrait-set", label: "Portrait sets" },
  { id: "ecommerce", label: "E-commerce" },
  { id: "restoration", label: "Restoration" },
  { id: "cutout", label: "Cutout" },
  { id: "style-structure", label: "Style & structure" },
  { id: "creative", label: "Creative & IP" },
  { id: "batch-edit", label: "Batch edit" },
  { id: "custom", label: "Custom" },
];

export function categoryLabelKey(category: WorkflowTemplateCategory): string {
  return (
    WORKFLOW_CATEGORIES.find((item) => item.id === category)?.label ?? "Custom"
  );
}

/** Route an uploaded file to the backend endpoint matching the slot's role. */
export function uploadKindForSlot(
  slot: Pick<WorkflowTemplateSlot, "role" | "mask">,
  requiredReferenceMode: string | null,
): "mask" | "source" | "identity" {
  if (slot.mask) {
    return "mask";
  }
  if (
    requiredReferenceMode === "instruction" ||
    requiredReferenceMode === "remove_background" ||
    slot.role === "source" ||
    slot.role === "reference"
  ) {
    return "source";
  }
  return "identity";
}

export function referenceModeForTemplate(
  template: WorkflowTemplate | null,
  backend: ModelBackend | undefined,
): ReferenceMode | undefined {
  if (!template?.required_reference_mode || !backend?.reference_modes) {
    return undefined;
  }
  return backend.reference_modes.find(
    (mode) => mode.id === template.required_reference_mode,
  );
}

export interface DiscoveredReferenceMode {
  id: string;
  label: string;
  roles: Array<{ role: string; min: number; max: number; mask: boolean }>;
  source_canvas: boolean;
  alpha_output: boolean;
  variants: string[];
  variant_text?: Record<string, { label: string; description: string }>;
  strength: [number, number] | null;
}

/** Collect every reference mode declared by currently installed backends. */
export function availableReferenceModes(
  modelBackends: Record<string, ModelBackend>,
): DiscoveredReferenceMode[] {
  const byId = new Map<string, DiscoveredReferenceMode>();
  for (const backend of Object.values(modelBackends)) {
    for (const mode of backend.reference_modes ?? []) {
      const existing = byId.get(mode.id);
      if (!existing) {
        byId.set(mode.id, {
          id: mode.id,
          label: mode.label || mode.id,
          roles: mode.roles.map((role) => ({ ...role })),
          source_canvas: mode.source_canvas,
          alpha_output: mode.alpha_output,
          variants: [...(mode.variants ?? [])],
          ...(mode.variant_text ? { variant_text: { ...mode.variant_text } } : {}),
          strength: mode.strength ? [mode.strength[0], mode.strength[1]] : null,
        });
      }
    }
  }
  return [...byId.values()];
}

export function parsePromptFileLines(raw: string): string[] {
  const lines: string[] = [];
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) {
      continue;
    }
    lines.push(trimmed);
  }
  return lines;
}

export function defaultVariableValues(
  template: WorkflowTemplate,
  overrides?: Record<string, string>,
): Record<string, string> {
  const values: Record<string, string> = {};
  for (const variable of template.variables ?? []) {
    const candidate = overrides?.[variable.key];
    values[variable.key] =
      candidate !== undefined ? candidate : (variable.default ?? "");
  }
  return values;
}

export function slotValidationIssues(
  template: WorkflowTemplate,
  slotBindings: Record<string, string[]>,
  promptText: string,
  perImagePrompt: string,
  variableValues: Record<string, string> = {},
): string[] {
  const issues: string[] = [];
  for (const slot of template.slots) {
    const count = (slotBindings[slot.key] ?? []).length;
    if (slot.required && count === 0) {
      issues.push(slot.label);
    }
  }
  for (const variable of template.variables ?? []) {
    const val = (variableValues[variable.key] ?? variable.default ?? "").trim();
    if (variable.required && !val) {
      issues.push(variable.label);
    }
  }
  if (template.execution_mode === "prompt_file") {
    if (parsePromptFileLines(promptText).length === 0) {
      issues.push("Prompt lines");
    }
  }
  if (
    template.execution_mode === "per_image" &&
    template.required_reference_mode !== "remove_background" &&
    !perImagePrompt.trim()
  ) {
    issues.push("Batch prompt");
  }
  return issues;
}

/** Suggest logical next-stage templates when chaining outputs from a completed run. */
export function chainTargetTemplates(
  run: WorkflowRun,
  templates: WorkflowTemplate[],
): WorkflowTemplate[] {
  const available = templates.filter((tpl) => tpl.eligible_models.length > 0 && tpl.slots.length > 0);
  const preferredIdsBySourceCategory: Record<string, string[]> = {
    cutout: ["ecommerce-product-scenes", "batch-studio-relight", "fashion-lookbook-set"],
    restoration: ["batch-photo-colorize", "batch-relight-atmosphere", "batch-object-cleanup", "batch-remove-background"],
    "portrait-set": ["batch-relight-atmosphere", "subtle-photo-cleanup", "batch-remove-background"],
    ecommerce: ["batch-remove-background", "batch-relight-atmosphere", "batch-text-localize"],
  };
  const preferred = preferredIdsBySourceCategory[run.category] ?? [];
  return [...available].sort((a, b) => {
    const aRank = preferred.indexOf(a.id);
    const bRank = preferred.indexOf(b.id);
    const aScore = aRank === -1 ? 999 : aRank;
    const bScore = bRank === -1 ? 999 : bRank;
    if (aScore !== bScore) return aScore - bScore;
    if (a.id === run.template_id && b.id !== run.template_id) return 1;
    if (b.id === run.template_id && a.id !== run.template_id) return -1;
    return 0;
  });
}

export function estimateItemCount(
  template: WorkflowTemplate,
  slotBindings: Record<string, string[]>,
  shots: WorkflowTemplateShot[],
  promptText: string,
): number {
  if (template.execution_mode === "fanout") {
    return shots.filter((shot) => shot.enabled).length;
  }
  if (template.execution_mode === "per_image") {
    const batchSlot = template.slots.find((slot) => slot.multiple);
    return batchSlot ? (slotBindings[batchSlot.key] ?? []).length : 0;
  }
  return parsePromptFileLines(promptText).length;
}

export function isActiveRunStatus(status: WorkflowRunStatus): boolean {
  return status === "queued" || status === "running";
}

export function runCompletedCount(run: WorkflowRun): number {
  const { succeeded, failed, cancelled, missing } = run.counts;
  return succeeded + failed + cancelled + missing;
}

export function readStoredWorkflowRunId(): string | null {
  try {
    return window.localStorage.getItem(STORAGE_RUN_KEY) || null;
  } catch {
    return null;
  }
}

export function writeStoredWorkflowRunId(runId: string | null): void {
  try {
    if (runId) {
      window.localStorage.setItem(STORAGE_RUN_KEY, runId);
    } else {
      window.localStorage.removeItem(STORAGE_RUN_KEY);
    }
  } catch {
    // Ignore storage failures in private browsing modes.
  }
}

export function modelDisplayName(
  modelId: string,
  backends: Record<string, ModelBackend>,
): string {
  const backend = backends[modelId];
  if (!backend) {
    return modelId;
  }
  return backend.model_label && backend.model_label !== backend.display_name
    ? `${backend.display_name} · ${backend.model_label}`
    : backend.display_name;
}

export function referenceThumbnailUrl(refId: string): string {
  return `/v1/identity-references/${encodeURIComponent(refId)}/thumbnail`;
}

export function referenceFullUrl(refId: string): string {
  return `/v1/identity-references/${encodeURIComponent(refId)}`;
}
