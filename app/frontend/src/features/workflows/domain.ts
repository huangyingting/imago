import type {
  ModelBackend,
  ReferenceMode,
  WorkflowRun,
  WorkflowRunSettings,
  WorkflowRunStatus,
  WorkflowSeedStrategy,
  WorkflowTemplate,
  WorkflowTemplateCategory,
  WorkflowTemplateDefaults,
  WorkflowTemplateDraft,
  WorkflowTemplateI18n,
  WorkflowTemplateShot,
  WorkflowTemplateSlot,
  WorkflowTemplateVariable,
  WorkflowTemplateVariableOption,
} from "../../types/api";

const STORAGE_RUN_KEY = "imago-studio:workflow-run";

/** The run settings the wizard edits, as form values. */
export interface RunSettingsDraft {
  useSourceSize: boolean;
  width: string;
  height: string;
  steps: string;
  referenceResolution: string;
  referenceVariant: string;
  referenceStrength: string;
  seedStrategy: WorkflowSeedStrategy;
  baseSeed: string;
  toggles: Record<string, boolean>;
  draft: boolean;
  enhancementPreset: string;
  seedvr2: boolean;
  tonalBalance: boolean;
}

/** A run's settings: what the user chose (``settings``) over the
 * template's defaults. */
export function runSettingsDraft(
  defaults: WorkflowTemplateDefaults = {},
  settings: WorkflowRunSettings = {},
): RunSettingsDraft {
  const strength = settings.reference_strength ?? defaults.reference_strength;
  const steps = settings.steps ?? defaults.steps;
  const refRes = settings.reference_resolution ?? defaults.reference_resolution;
  return {
    useSourceSize: Boolean(settings.use_source_size ?? defaults.use_source_size),
    width: String(settings.width ?? defaults.width ?? 1024),
    height: String(settings.height ?? defaults.height ?? 1536),
    steps: steps != null ? String(steps) : "",
    referenceResolution: refRes != null ? String(refRes) : "",
    referenceVariant: String(settings.reference_variant ?? defaults.reference_variant ?? ""),
    referenceStrength: strength != null ? String(strength) : "",
    seedStrategy: settings.seed_strategy ?? defaults.seed_strategy ?? "incremental",
    baseSeed: settings.seed != null ? String(settings.seed) : "",
    toggles: { ...(defaults.toggles ?? {}), ...(settings.toggles ?? {}) },
    draft: Boolean(settings.draft ?? defaults.draft),
    enhancementPreset: String(
      settings.enhancement_preset ?? defaults.enhancement_preset ?? "default",
    ),
    seedvr2: Boolean(settings.seedvr2 ?? defaults.seedvr2),
    tonalBalance: Boolean(settings.tonal_balance ?? defaults.tonal_balance),
  };
}

export interface ShotAspectPreset {
  id: string;
  label: string;
  width?: number;
  height?: number;
  use_source_size?: boolean;
}

export const SHOT_ASPECT_PRESETS: ReadonlyArray<ShotAspectPreset> = [
  { id: "default", label: "Template default" },
  { id: "source", label: "Keep source size", use_source_size: true },
  { id: "1024x1024", label: "1:1 (1024×1024)", width: 1024, height: 1024 },
  { id: "1024x1280", label: "4:5 (1024×1280)", width: 1024, height: 1280 },
  { id: "1280x1024", label: "5:4 (1280×1024)", width: 1280, height: 1024 },
  { id: "1024x1536", label: "2:3 (1024×1536)", width: 1024, height: 1536 },
  { id: "1536x1024", label: "3:2 (1536×1024)", width: 1536, height: 1024 },
];

/** ``shot`` with the size of the aspect preset ``presetId``, or ``shot``
 * unchanged for an unknown preset. */
export function withShotAspect<T extends WorkflowTemplateShot>(shot: T, presetId: string): T {
  const preset = SHOT_ASPECT_PRESETS.find((candidate) => candidate.id === presetId);
  if (!preset) return shot;
  return {
    ...shot,
    width: preset.width,
    height: preset.height,
    use_source_size: Boolean(preset.use_source_size),
  };
}

export function shotAspectPresetId(
  shot: Pick<WorkflowTemplateShot, "width" | "height" | "use_source_size">,
): string {
  if (shot.use_source_size) return "source";
  if (shot.width && shot.height) {
    const key = `${shot.width}x${shot.height}`;
    if (SHOT_ASPECT_PRESETS.some((preset) => preset.id === key)) {
      return key;
    }
    return "custom";
  }
  return "default";
}

/** Resolve a localized catalog field with exact-locale and prefix fallback. */
export function localizedField(
  i18n: WorkflowTemplateI18n | undefined,
  locale: string,
  field: string,
  fallback: string,
): string {
  if (!i18n || !locale || locale === "en") return fallback;
  const exact = i18n[locale]?.[field];
  if (typeof exact === "string" && exact.trim()) return exact;
  const prefix = locale.split("-")[0];
  if (prefix) {
    for (const [key, entry] of Object.entries(i18n)) {
      if (key === prefix || key.startsWith(`${prefix}-`)) {
        const candidate = entry?.[field];
        if (typeof candidate === "string" && candidate.trim()) return candidate;
      }
    }
  }
  return fallback;
}

export function templateTitle(
  template: Pick<WorkflowTemplate, "name" | "i18n">,
  locale: string,
): string {
  return localizedField(template.i18n, locale, "name", template.name);
}

export function templateDescription(
  template: Pick<WorkflowTemplate, "description" | "i18n">,
  locale: string,
): string {
  return localizedField(
    template.i18n,
    locale,
    "description",
    template.description,
  );
}

/** The slot photos staged from the gallery fill when a template opens: a
 * required multi-photo slot, else a required one, else any photo slot. */
export function primaryPhotoSlot(template: WorkflowTemplate): WorkflowTemplateSlot | undefined {
  return (
    template.slots.find((slot) => !slot.mask && slot.multiple && slot.required) ??
    template.slots.find((slot) => !slot.mask && slot.required) ??
    template.slots.find((slot) => !slot.mask) ??
    template.slots[0]
  );
}

export function slotLabel(
  slot: Pick<WorkflowTemplateSlot, "label" | "i18n">,
  locale: string,
): string {
  return localizedField(slot.i18n, locale, "label", slot.label);
}

export function slotDescription(
  slot: Pick<WorkflowTemplateSlot, "description" | "i18n">,
  locale: string,
): string {
  return localizedField(slot.i18n, locale, "description", slot.description);
}

export function variableLabel(
  variable: Pick<WorkflowTemplateVariable, "label" | "i18n">,
  locale: string,
): string {
  return localizedField(variable.i18n, locale, "label", variable.label);
}

export function variableDescription(
  variable: Pick<WorkflowTemplateVariable, "description" | "i18n">,
  locale: string,
): string {
  return localizedField(
    variable.i18n,
    locale,
    "description",
    variable.description,
  );
}

export function variablePlaceholder(
  variable: Pick<WorkflowTemplateVariable, "placeholder" | "i18n">,
  locale: string,
): string {
  return localizedField(
    variable.i18n,
    locale,
    "placeholder",
    variable.placeholder,
  );
}

export function variableOptionLabel(
  option: WorkflowTemplateVariableOption,
  locale: string,
): string {
  return localizedField(option.i18n, locale, "label", option.label);
}

export function shotLabel(
  shot: Pick<WorkflowTemplateShot, "label" | "i18n">,
  locale: string,
): string {
  return localizedField(shot.i18n, locale, "label", shot.label);
}

/** Route an uploaded file to the backend endpoint matching the slot's role:
 * a mode that keeps the source canvas edits its images, any other mode
 * conditions on them as references. */
export function uploadKindForSlot(
  slot: Pick<WorkflowTemplateSlot, "role" | "mask">,
  referenceMode: Pick<ReferenceMode, "source_canvas"> | undefined,
): "mask" | "source" | "identity" {
  if (slot.mask) {
    return "mask";
  }
  if (
    referenceMode?.source_canvas ||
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

/** A reference mode as the installed models declare it; a mode id means the
 * same thing on every model that declares it. */
export function declaredReferenceMode(
  modelBackends: Record<string, ModelBackend>,
  modeId: string | null | undefined,
): ReferenceMode | undefined {
  if (!modeId) return undefined;
  for (const backend of Object.values(modelBackends)) {
    const mode = backend.reference_modes?.find((item) => item.id === modeId);
    if (mode) return mode;
  }
  return undefined;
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
  locale = "en",
): string[] {
  const issues: string[] = [];
  for (const slot of template.slots) {
    const count = (slotBindings[slot.key] ?? []).length;
    if (slot.required && count === 0) {
      issues.push(slotLabel(slot, locale));
    }
  }
  for (const variable of template.variables ?? []) {
    const val = (variableValues[variable.key] ?? variable.default ?? "").trim();
    if (variable.required && !val) {
      issues.push(variableLabel(variable, locale));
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

/** Rank next-stage templates declaratively by matching run.produces against template.accepts. */
export function chainTargetTemplates(
  run: WorkflowRun,
  templates: WorkflowTemplate[],
): WorkflowTemplate[] {
  const available = templates.filter(
    (tpl) => tpl.eligible_models.length > 0 && tpl.slots.length > 0,
  );
  const sourceTemplate = templates.find((tpl) => tpl.id === run.template_id);
  const producedTags = new Set(
    (run.produces && run.produces.length > 0
      ? run.produces
      : sourceTemplate?.produces) ?? [],
  );

  const scoreFor = (tpl: WorkflowTemplate): number => {
    const accepts = tpl.accepts ?? [];
    let exactMatches = 0;
    let acceptsAny = false;
    for (const tag of accepts) {
      if (tag === "any") {
        acceptsAny = true;
      } else if (producedTags.has(tag)) {
        exactMatches += 1;
      }
    }
    const selfPenalty = tpl.id === run.template_id ? -100 : 0;
    if (exactMatches > 0) {
      return 1000 + exactMatches * 100 + selfPenalty;
    }
    if (acceptsAny) {
      return 200 + selfPenalty;
    }
    return selfPenalty;
  };

  return [...available].sort((a, b) => scoreFor(b) - scoreFor(a));
}

/** Serialize a template into a portable JSON string for sharing/importing. */
export function templateToExportJson(template: WorkflowTemplate): string {
  const payload: WorkflowTemplateDraft = {
    name: template.name,
    description: template.description,
    category: template.category,
    execution_mode: template.execution_mode,
    required_reference_mode: template.required_reference_mode,
    ...(template.produces?.length ? { produces: [...template.produces] } : {}),
    ...(template.accepts?.length ? { accepts: [...template.accepts] } : {}),
    ...(template.i18n ? { i18n: template.i18n } : {}),
    slots: template.slots.map((slot) => ({
      key: slot.key,
      label: slot.label,
      role: slot.role,
      required: slot.required,
      multiple: slot.multiple,
      max_items: slot.max_items,
      ...(slot.overflow_role ? { overflow_role: slot.overflow_role } : {}),
      ...(slot.mask ? { mask: true } : {}),
      ...(slot.fallback_text ? { fallback_text: slot.fallback_text } : {}),
      ...(slot.description ? { description: slot.description } : {}),
      ...(slot.i18n ? { i18n: slot.i18n } : {}),
    })),
    ...(template.variables?.length
      ? {
          variables: template.variables.map((v) => ({
            key: v.key,
            label: v.label,
            kind: v.kind,
            default: v.default,
            required: v.required,
            ...(v.placeholder ? { placeholder: v.placeholder } : {}),
            ...(v.description ? { description: v.description } : {}),
            ...(v.options?.length ? { options: v.options } : {}),
            ...(v.i18n ? { i18n: v.i18n } : {}),
          })),
        }
      : {}),
    ...(template.shots.length
      ? {
          shots: template.shots.map((shot) => ({
            id: shot.id,
            label: shot.label,
            prompt: shot.prompt,
            ...(shot.width ? { width: shot.width } : {}),
            ...(shot.height ? { height: shot.height } : {}),
            ...(shot.use_source_size ? { use_source_size: true } : {}),
            enabled: shot.enabled,
            ...(shot.i18n ? { i18n: shot.i18n } : {}),
          })),
        }
      : {}),
    ...(template.default_prompt ? { default_prompt: template.default_prompt } : {}),
    defaults: template.defaults,
  };
  return JSON.stringify(payload, null, 2);
}

/** Parse and validate an imported template JSON file into a draft for the editor modal. */
/** Parse an exported template; a category the service does not list
 * becomes "custom". */
export function parseImportedTemplateJson(
  raw: string,
  categories: ReadonlyArray<{ id: WorkflowTemplateCategory }>,
): WorkflowTemplateDraft {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new Error("Invalid JSON syntax.");
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Template JSON must be an object.");
  }
  const obj = parsed as Record<string, unknown>;
  const name = typeof obj.name === "string" ? obj.name.trim() : "";
  if (!name) {
    throw new Error("Template JSON must include a non-empty 'name'.");
  }
  const executionMode = obj.execution_mode;
  if (
    executionMode !== "fanout" &&
    executionMode !== "per_image" &&
    executionMode !== "prompt_file"
  ) {
    throw new Error(
      "Template JSON 'execution_mode' must be 'fanout', 'per_image', or 'prompt_file'.",
    );
  }
  if (!Array.isArray(obj.slots) || obj.slots.length === 0) {
    throw new Error("Template JSON must declare at least one slot in 'slots'.");
  }
  const category =
    typeof obj.category === "string" &&
    categories.some((c) => c.id === obj.category)
      ? (obj.category as WorkflowTemplateCategory)
      : "custom";

  return {
    name,
    description: typeof obj.description === "string" ? obj.description : "",
    category,
    execution_mode: executionMode,
    required_reference_mode:
      typeof obj.required_reference_mode === "string"
        ? obj.required_reference_mode
        : null,
    ...(Array.isArray(obj.produces)
      ? { produces: obj.produces.filter((v): v is string => typeof v === "string") }
      : {}),
    ...(Array.isArray(obj.accepts)
      ? { accepts: obj.accepts.filter((v): v is string => typeof v === "string") }
      : {}),
    ...(obj.i18n && typeof obj.i18n === "object"
      ? { i18n: obj.i18n as WorkflowTemplateI18n }
      : {}),
    slots: obj.slots as WorkflowTemplateDraft["slots"],
    ...(Array.isArray(obj.variables)
      ? { variables: obj.variables as WorkflowTemplateDraft["variables"] }
      : {}),
    ...(Array.isArray(obj.shots)
      ? { shots: obj.shots as WorkflowTemplateDraft["shots"] }
      : {}),
    ...(typeof obj.default_prompt === "string"
      ? { default_prompt: obj.default_prompt }
      : {}),
    ...(obj.defaults && typeof obj.defaults === "object"
      ? { defaults: obj.defaults as WorkflowTemplateDraft["defaults"] }
      : {}),
  };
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
