import type {
  LoraCollection,
  ModelBackend,
  WorkflowOption,
} from "../../types/api";

/** UI capabilities read from the server's description of the selected
 * model. Without one, every control stays available and the service, which
 * owns all per-model presets, validates the submission. */
export interface BackendCapabilities {
  /** The model offers workflows beyond "standard". */
  hasWorkflows: boolean;
  supportsRefine: boolean;
  supportsLoras: boolean;
  supportsCfg: boolean;
  supportsNegativeGuidance: boolean;
  supportsPromptAdherence: boolean;
  supportsDecodeVae: boolean;
  supportsVaeDegrid: boolean;
  supportsMagicPrompt: boolean;
  supportsSnapback: boolean;
}

export function resolveBackendCapabilities(backend?: ModelBackend): BackendCapabilities {
  if (!backend) {
    return {
      hasWorkflows: false,
      supportsRefine: true,
      supportsLoras: true,
      supportsCfg: true,
      supportsNegativeGuidance: true,
      supportsPromptAdherence: false,
      supportsDecodeVae: true,
      supportsVaeDegrid: true,
      supportsMagicPrompt: false,
      supportsSnapback: false,
    };
  }
  return {
    hasWorkflows: backend.workflows.length > 1,
    supportsRefine: backend.tasks.includes("refine"),
    supportsLoras: supportsLoras(backend),
    supportsCfg: backend.guidance_modes.includes("cfg"),
    supportsNegativeGuidance: backend.features.includes("negative_guidance"),
    supportsPromptAdherence: backend.features.includes("prompt_adherence"),
    supportsDecodeVae: backend.features.includes("decode_vae"),
    supportsVaeDegrid: backend.backend_params.includes("vae_degrid"),
    supportsMagicPrompt: backend.backend_params.includes("magic_prompt"),
    supportsSnapback: backend.backend_params.includes("snapback"),
  };
}

/** Whether the selected model runs finishing stage ``stage`` (e.g.
 * "tiled-redraw") itself. Without a server description every stage stays
 * available and the service validates the submission. */
export function offersFinishStage(backend: ModelBackend | undefined, stage: string): boolean {
  return !backend || backend.capabilities.includes(`finish.${stage}`);
}

/** The first of ``candidates`` the selected model decodes with, or "" for
 * the service's default. A model without a separate decode VAE takes none;
 * without a server description the first candidate stands. */
export function compatibleDecodeVae(
  backend: ModelBackend | undefined,
  ...candidates: Array<string | undefined>
): string {
  const wanted = candidates.filter((name): name is string => Boolean(name));
  if (!backend) return wanted[0] ?? "";
  if (!backend.features.includes("decode_vae")) return "";
  const allowed = backend.decode_vaes;
  return wanted.find((name) => allowed.includes(name)) ?? "";
}

/** Whether ``backend`` renders with LoRAs. */
export function supportsLoras(backend: ModelBackend): boolean {
  return backend.features.includes("loras");
}

/** Whether LoRAs chosen for ``from`` still apply on ``to``: both models take
 * LoRAs and share a LoRA family. */
export function lorasCarryOver(from: ModelBackend | undefined, to: ModelBackend | undefined): boolean {
  if (!from || !to || !supportsLoras(from) || !supportsLoras(to)) return false;
  return to.lora_families.some((family) => from.lora_families.includes(family));
}

/** The LoRA collections with only the items ``backend`` can load (every item
 * when it names no family), leaving out collections that end up empty. */
export function loraCollectionsFor(
  collections: readonly LoraCollection[],
  backend: ModelBackend | undefined,
): LoraCollection[] {
  const families = backend?.lora_families ?? [];
  if (families.length === 0) return [...collections];
  return collections
    .map((collection) => ({
      ...collection,
      items: collection.items.filter((item) => item.families.some((family) => families.includes(family))),
    }))
    .filter((collection) => collection.items.length > 0);
}

/** The composer workflow preset with ``workflowId``, as the service publishes it. */
export function composerWorkflow(backend: ModelBackend | undefined, workflowId: string | undefined) {
  return backend?.composer.workflows.find((item) => item.id === workflowId);
}

/** How the selected model and workflow constrain steps and CFG, read from
 * the composer policy the service publishes. */
export interface StepPolicy {
  /** The selected workflow when it is a complete, fixed sampling program. */
  fixedWorkflow: WorkflowOption | null;
  /** The step count the workflow or the model pins; null when steps are free. */
  fixedSteps: number | null;
  minimum: number;
  /** The model's published maximum; null before the model is known. */
  maximum: number | null;
  /** Steps a form without a value takes; null before the model is known. */
  defaultSteps: number | null;
  /** A distilled model protocol: fixed steps without classifier-free guidance. */
  distilled: boolean;
  /** The CFG the workflow or the distilled protocol pins; null when CFG is free.
   * A model without classifier-free guidance runs at CFG 1, the value that
   * disables it; the service holds every such model to it. */
  fixedCfg: number | null;
}

/** The step policy of ``workflow`` on the selected model. Without a server
 * description the range stays open and the service validates the steps. */
export function stepPolicy(backend: ModelBackend | undefined, workflow: string = "standard"): StepPolicy {
  const option = composerWorkflow(backend, workflow);
  const fixedWorkflow = option?.fixed_steps ? option : null;
  const modelSteps = backend?.composer.fixed_steps ?? null;
  const fixedSteps = fixedWorkflow?.steps ?? modelSteps;
  const distilled = modelSteps != null && !backend?.guidance_modes.includes("cfg");
  return {
    fixedWorkflow,
    fixedSteps,
    minimum: fixedSteps ?? backend?.composer.steps_min ?? 1,
    maximum: fixedSteps ?? backend?.composer.steps_max ?? null,
    defaultSteps: fixedSteps ?? option?.steps ?? backend?.default_steps ?? null,
    distilled,
    fixedCfg: fixedWorkflow?.cfg ?? (distilled ? 1 : null),
  };
}

/** Clamp steps to the selected model's published range; a missing value
 * takes the workflow's published steps. */
export function clampSteps(value: number, backend?: ModelBackend, workflow: string = "standard"): number {
  const policy = stepPolicy(backend, workflow);
  const steps = Number.isFinite(value) ? Math.round(value) : (policy.defaultSteps ?? policy.minimum);
  return Math.min(policy.maximum ?? steps, Math.max(policy.minimum, steps));
}
