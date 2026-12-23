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
  { id: "restoration", label: "Restoration" },
  { id: "cutout", label: "Cutout" },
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

export function slotValidationIssues(
  template: WorkflowTemplate,
  slotBindings: Record<string, string[]>,
  promptText: string,
  perImagePrompt: string,
): string[] {
  const issues: string[] = [];
  for (const slot of template.slots) {
    const count = (slotBindings[slot.key] ?? []).length;
    if (slot.required && count === 0) {
      issues.push(slot.label);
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
