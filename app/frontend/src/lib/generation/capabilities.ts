import type {
  OutputFormat,
  RestorationMode,
  VisualRelayMode,
  Sampler,
  Scheduler,
  ModelBackend,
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

/**
 * The composer offers a step slider rather than a number field, so it exposes
 * the band this pipeline is actually tuned for instead of the service's own
 * 1-100 safety limit.
 */
export const MIN_COMPOSER_STEPS = 6;
export const MAX_COMPOSER_STEPS = 12;
export const DEFAULT_COMPOSER_STEPS = 8;

export const MAX_LORAS = 16;
export const MAX_LORA_STRENGTH = 10;


/** UI capabilities read from the server's description of the selected
 * model. Without one, every control stays available and the service, which
 * owns all per-model presets, validates the submission. */
export interface BackendCapabilities {
  /** The backend accepts MOSS workflows (``moss_workflow``). */
  usesMossWorkflow: boolean;
  /** A distilled protocol: one fixed step count and no CFG. */
  fixedProtocol: boolean;
  supportsRefine: boolean;
  supportsLoras: boolean;
  supportsCfg: boolean;
  supportsNegativeGuidance: boolean;
  supportsAnatomyReview: boolean;
  supportsDecodeVae: boolean;
  supportsVaeDegrid: boolean;
  supportsMagicPrompt: boolean;
  supportsFast: boolean;
  supportsExplore: boolean;
  usesFullStepRange: boolean;
}

/** A distilled protocol: one fixed step count and no classifier-free guidance. */
export function isFixedProtocol(backend: ModelBackend): boolean {
  const fixed = backend.composer?.fixed_steps ?? backend.fixed_steps;
  return Boolean(fixed) && !backend.guidance_modes.includes("cfg");
}

export function resolveBackendCapabilities(backend?: ModelBackend): BackendCapabilities {
  if (!backend) {
    return {
      usesMossWorkflow: false,
      fixedProtocol: false,
      supportsRefine: true,
      supportsLoras: true,
      supportsCfg: true,
      supportsNegativeGuidance: true,
      supportsAnatomyReview: true,
      supportsDecodeVae: true,
      supportsVaeDegrid: true,
      supportsMagicPrompt: false,
      supportsFast: true,
      supportsExplore: true,
      usesFullStepRange: true,
    };
  }
  return {
    usesMossWorkflow: backend.composer?.workflow_param === "moss_workflow",
    fixedProtocol: isFixedProtocol(backend),
    supportsRefine: backend.tasks.includes("refine"),
    supportsLoras: backend.lora_formats.length > 0,
    supportsCfg: backend.guidance_modes.includes("cfg"),
    supportsNegativeGuidance: backend.guidance_modes.includes("krea2_negative"),
    supportsAnatomyReview: backend.capabilities.includes("review.anatomy"),
    supportsDecodeVae: backend.backend_params.includes("decode_vae"),
    supportsVaeDegrid: backend.backend_params.includes("vae_degrid"),
    supportsMagicPrompt: backend.backend_params.includes("magic_prompt"),
    supportsFast: backend.capabilities.includes("denoise.fast-4"),
    supportsExplore: backend.capabilities.includes("denoise.explore-8"),
    usesFullStepRange: backend.composer
      ? backend.composer.steps_max > MAX_COMPOSER_STEPS
      : !backend.capabilities.includes("denoise.fast-4"),
  };
}

/** The composer workflow preset with ``workflowId``, as the service publishes it. */
export function composerWorkflow(backend: ModelBackend | undefined, workflowId: string | undefined) {
  return backend?.composer?.workflows.find((item) => item.id === workflowId);
}

/** Clamp steps to the selected model's published range. Without a server
 * description only the global bound applies. */
export function clampSteps(value: number, backend?: ModelBackend, workflow: string = "standard"): number {
  const policy = backend?.composer;
  const option = composerWorkflow(backend, workflow);
  if (option?.fixed_steps && option.steps != null) return option.steps;
  const fixed = policy ? policy.fixed_steps : backend?.fixed_steps;
  if (fixed != null) return fixed;
  if (!Number.isFinite(value)) {
    return option?.steps ?? backend?.default_steps ?? DEFAULT_COMPOSER_STEPS;
  }
  const fullRange = resolveBackendCapabilities(backend).usesFullStepRange;
  return Math.min(
    policy?.steps_max ?? (fullRange ? MAX_STEPS : MAX_COMPOSER_STEPS),
    Math.max(policy?.steps_min ?? (fullRange ? 1 : MIN_COMPOSER_STEPS), Math.round(value)),
  );
}

export const SAMPLERS: readonly Sampler[] = [
  "dpm_2_ancestral",
  "dpmpp_2s_ancestral",
  "dpmpp_sde_gpu",
  "er_sde",
  "euler",
  "euler_ancestral",
  "exp_heun_2_x0",
  "heun",
  "heunpp2",
  "res_multistep",
  "sa_solver_pece",
];

export const SCHEDULERS: readonly Scheduler[] = [
  "beta",
  "normal",
  "sgm_uniform",
  "simple",
  "moss",
  "logit_normal",
];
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
