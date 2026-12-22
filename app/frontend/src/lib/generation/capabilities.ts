import type {
  OutputFormat,
  RestorationMode,
  VisualRelayMode,
  ModelBackend,
  WorkflowOption,
} from "../../types/api";

export const MAX_PROMPT_LENGTH = 32_768;
export const MAX_DIMENSION = 4_096;
export const MAX_PIXELS = 16_777_216;
export const MAX_VISUAL_RELAY_PIXELS = 4_300_000;
export const MIN_STRUCTURE_CONTROL_STRENGTH = 0.01;
export const MAX_STRUCTURE_CONTROL_STRENGTH = 2;
export const MAX_STEPS = 100;
export const MAX_UINT64 = 18_446_744_073_709_551_615n;
export const MAX_VISUAL_RELAY_PREFIX_LENGTH = 4_096;
export const DEFAULT_VISUAL_RELAY_SOURCE_PREFIX =
  "Flat 2D editorial satirical caricature, bold contours, deliberately " +
  "distorted faces and bodies, muted print colors, minimal shading.";
export const DEFAULT_VISUAL_RELAY_TARGET_PREFIX =
  "A realistic cinematic photograph of the same scene, preserving the exact " +
  "composition, character count, poses, gestures, expressions, framing, and " +
  "deliberately exaggerated proportions from the reference.";

export const MAX_LORAS = 16;
export const MAX_LORA_STRENGTH = 10;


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
  supportsDecodeVae: boolean;
  supportsVaeDegrid: boolean;
  supportsMagicPrompt: boolean;
}

export function resolveBackendCapabilities(backend?: ModelBackend): BackendCapabilities {
  if (!backend) {
    return {
      hasWorkflows: false,
      supportsRefine: true,
      supportsLoras: true,
      supportsCfg: true,
      supportsNegativeGuidance: true,
      supportsDecodeVae: true,
      supportsVaeDegrid: true,
      supportsMagicPrompt: false,
    };
  }
  return {
    hasWorkflows: backend.workflows.length > 1,
    supportsRefine: backend.tasks.includes("refine"),
    supportsLoras: supportsLoras(backend),
    supportsCfg: backend.guidance_modes.includes("cfg"),
    supportsNegativeGuidance: backend.features.includes("negative_guidance"),
    supportsDecodeVae: backend.features.includes("decode_vae"),
    supportsVaeDegrid: backend.backend_params.includes("vae_degrid"),
    supportsMagicPrompt: backend.backend_params.includes("magic_prompt"),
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
  const allowed = backend.decode_vaes ?? [];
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
  maximum: number;
  /** Steps a form without a value takes; null before the model is known. */
  defaultSteps: number | null;
  /** A distilled model protocol: fixed steps without classifier-free guidance. */
  distilled: boolean;
  /** The CFG the workflow or the distilled protocol pins; null when CFG is free. */
  fixedCfg: number | null;
}

/** The step policy of ``workflow`` on the selected model. Without a server
 * description only the service's global bound applies. */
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
    maximum: fixedSteps ?? backend?.composer.steps_max ?? MAX_STEPS,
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
  return Math.min(policy.maximum, Math.max(policy.minimum, steps));
}


export const OUTPUT_FORMATS: readonly OutputFormat[] = [
  "png",
  "jpg",
  "webp",
];
export const VISUAL_RELAY_MODES: readonly VisualRelayMode[] = [
  "off",
  "fast",
  "fidelity",
];
export const RESTORATION_MODES: readonly RestorationMode[] = [
  "off",
  "smart-sharpen",
  "scunet-real-psnr",
  "scunet-real-gan",
  "dncnn-color-blind",
];
