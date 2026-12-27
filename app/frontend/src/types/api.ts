import type { ApiSchema } from "./api.generated";

export * from "./ids";
export type ViewId = "studio" | "edit" | "workflows" | "gallery" | "compare";

export type JobState = ApiSchema<"JobRecordWire">["state"];

export interface StatusQueue {
  total?: number;
  completed?: number;
  pending?: number;
  queued?: number;
  running?: number;
  [key: string]: unknown;
}

export interface ServiceStatus {
  instance_id: string;
  mode: string;
  state: string;
  ready: boolean;
  uptime_seconds: number;
  stage: string | null;
  current: Record<string, unknown> | null;
  queue: StatusQueue | null;
  idle_queue?: StatusQueue | null;
  last_error: string | null;
  last_outputs: string[];
  source_paused?: boolean;
  cancel_job_id?: string | null;
  eta_seconds?: number | null;
  storage?: Array<{path:string; total:number; free:number; used:number; level:string}>;
}

export type Sampler = string;
export type Scheduler = string;
/** An image format the service writes (``options.limits.output_formats``). */
export type OutputFormat = string;
/** ``off`` or a visual relay mode a model declares (composer options list them). */
export type VisualRelayMode = string;

export interface VisualRelayPresetOption {
  id: string;
  label: string;
  description: string;
  prefix: string;
}

export interface LoraSelection {
  name: string;
  strength: number;
  triggers: string[];
  trigger_disabled?: boolean;
}

export interface ComposerChoiceOption<T extends string = string> {
  id: T;
  label: string;
  native_label?: string;
  description: string;
  available?: boolean;
  compatible_models?: string[];
}

export type LoraCollectionKind = "style" | "character" | "control";
export type LoraCollectionSelection = "single" | "multiple" | "sliders";

export interface LoraCollectionItem {
  id: string;
  label: string;
  native_label?: string;
  path: string;
  version: string;
  description: string;
  default_strength: number;
  min_strength: number;
  max_strength: number;
  recommended_min_strength?: number;
  recommended_max_strength?: number;
  step: number;
  default_visible?: boolean;
  low_label?: string;
  high_label?: string;
  category?: string;
  trigger_words?: string[];
  trigger_policy?: "optional" | "required_one";
  guidance?: string;
  translations?: Record<string, LoraCollectionItemTranslation>;
  source?: {
    url: string;
    sha256: string;
    original_filename?: string;
  };
  sensitive: boolean;
  compatibility: Record<string, unknown>;
  /** Model families a registered backend validated this LoRA for. */
  families: string[];
}

export interface LoraCollectionItemTranslation {
  label?: string;
  description?: string;
  category?: string;
  low_label?: string;
  high_label?: string;
  guidance?: string;
}

export interface LoraCollection {
  schema: 1;
  id: string;
  label: string;
  category?: string;
  kind: LoraCollectionKind;
  selection: LoraCollectionSelection;
  description: string;
  translations?: Record<
    string,
    {
      label?: string;
      category?: string;
      description?: string;
      guidance?: string;
    }
  >;
  items: LoraCollectionItem[];
}

export interface TiledRedrawSettings {
  enabled: boolean;
  model: string | null;
  loras?: LoraSelection[];
  upscale_model: string;
  upscale_by: number;
  steps: number;
  sampler: string;
  scheduler: string;
  denoise: number;
  cfg: number;
  traversal: string;
  seed: number | string;
}

export interface ColorMatchSettings {
  enabled: boolean;
  method: string;
  strength: number;
}

export interface SeedVR2Settings {
  enabled: boolean;
  model: string;
  resolution: number;
  max_resolution: number;
  color_correction: string;
  seed: number;
}

export interface BlendSettings {
  enabled: boolean;
  upscale_model: string;
  refiner_model: string | null;
  factor: number;
  mode: string;
}

export interface EnhancementSettings {
  preset: string;
  revision?: number;
  tiled_redraw: TiledRedrawSettings;
  color_match: ColorMatchSettings;
  seedvr2: SeedVR2Settings;
  blend: BlendSettings;
  model_upscale: {
    enabled: boolean;
    model: string;
    resolution: number;
  };
  dlss5: Dlss5Preset & {
    enabled: boolean;
    position: string;
  };
}

/** DLSS 5's response settings, as a stage records them and as the service
 * publishes its bright natural preset. */
export interface Dlss5Preset {
  intensity: number;
  style: number;
  tone: number;
  structure: number;
  skin: number;
  auto_mask: boolean;
  seed: number | "generation";
}

export type AccelerationMode = "standard" | "turbo";
/** A restoration mode the service offers (``options.limits.restoration_modes``). */
export type RestorationMode = string;

export interface JobSubmitParams {
  seed?: number | bigint | "random";
  acceleration_mode?: AccelerationMode;
  workflow?: string;
  width?: number;
  height?: number;
  steps?: number;
  model?: string;
  decode_vae?: string;
  vae_degrid?: boolean;
  magic_prompt?: boolean;
  snapback?: boolean;
  negative_prompt?: string;
  negative_guidance_strength?: number;
  negative_guidance_steps?: number;
  prompt_adherence_strength?: number;
  cfg?: number;
  sampler?: Sampler;
  scheduler?: Scheduler;
  final_cleanup?: boolean;
  final_cleanup_strength?: number;
  restoration_mode?: RestorationMode;
  restoration_strength?: number;
  tonal_balance?: boolean;
  prompt_style?: string;
  prompt_prefix?: string;
  visual_relay_mode?: VisualRelayMode;
  visual_relay_source_prefix?: string;
  visual_relay_target_prefix?: string;
  loras?: LoraSelection[];
}

/** A structure reference mode variant, as the selected model declares it. */
export type StructureControlMode = string;

/** Uploaded images for one of the model's reference modes, by role. */
export interface JobReferences {
  mode: string;
  images: Record<string, string[]>;
  strength?: number;
  variant?: string;
  resolution?: number;
  use_source_size?: boolean;
}

/** One kind of input image a reference mode takes. */
export interface ReferenceRole {
  role: string;
  min: number;
  max: number;
  mask: boolean;
}

/** A way a model conditions on uploaded images, as its descriptor declares it. */
export interface ReferenceMode {
  id: string;
  task: string;
  label: string;
  roles: ReferenceRole[];
  strength: [number, number] | null;
  variants: string[];
  variant_text?: Record<string, { label: string; description: string }>;
  source_canvas: boolean;
  default_prompt: string;
  /** The prompt instructs an operation on the source, so prompt styles do not apply. */
  instructs: boolean;
  prompt_reference_template?: string;
  alpha_output: boolean;
  keeps_loras: boolean;
  vision_conditioned?: boolean;
  /** Configuration selecting the mode fixes (workflow, steps, CFG, ...). */
  settings: Record<string, string | number | boolean>;
}

export interface JobSubmission {
  prompt: string;
  draft?: boolean;
  promote?: string;
  params?: JobSubmitParams;
  enhancement?: EnhancementSettings;
  references?: JobReferences;
  output?: {
    subdir: string;
    format?: OutputFormat;
  };
}

export interface JobRequestParams
  extends Omit<JobSubmitParams, "seed"> {
  seed?: number | string;
}

export interface JobRequest {
  prompt: string;
  draft?: boolean;
  promote?: string;
  params?: JobRequestParams;
  enhancement?: EnhancementSettings;
  references?: JobReferences;
  output?: {
    subdir: string;
    format?: OutputFormat;
  };
}

/** The generation parameters the defaults, a recipe and a job's effective
 * settings share. */
export interface GenerationParams {
  seed: number | string;
  acceleration_mode?: AccelerationMode;
  workflow?: string;
  width: number;
  height: number;
  steps: number;
  model: string;
  decode_vae?: string;
  vae_degrid?: boolean;
  magic_prompt?: boolean;
  snapback?: boolean;
  negative_prompt: string;
  negative_guidance_strength: number;
  negative_guidance_steps: number;
  prompt_adherence_strength?: number;
  cfg: number;
  sampler: Sampler;
  scheduler: Scheduler;
  final_cleanup: boolean;
  final_cleanup_strength: number;
  restoration_mode: RestorationMode;
  restoration_strength: number;
  tonal_balance: boolean;
  prompt_style?: string;
  prompt_prefix?: string;
  visual_relay_mode: VisualRelayMode;
  visual_relay_source_prefix?: string;
  visual_relay_target_prefix?: string;
  loras: LoraSelection[];
}

export interface EffectiveJob {
  params: GenerationParams;
  /** The reference mode the job used, as the model declares it. */
  references?: ReferenceMode;
  enhancement?: EnhancementSettings;
  /** The format and the size the job writes, as the service computes it. */
  output: {
    subdir: string;
    format: OutputFormat;
    width: number;
    height: number;
  };
}

export interface Job {
  id: string;
  draft?: boolean;
  promote_job_id?: string | null;
  state: JobState;
  request: JobRequest;
  attempts: number;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  result: {
    paths: string[];
    timings?: Record<string, number>;
  } | null;
  error: string | null;
  url: string;
  effective?: EffectiveJob;
  program?: { version: number; fingerprint: string; backend: string; bundle: string; stages: string[] };
}

export interface JobCounts {
  queued: number;
  running: number;
  succeeded: number;
  failed: number;
}

export interface SizePresetOption {
  ratio: string;
  label: string;
  width: number;
  height: number;
  orientation: "square" | "portrait" | "landscape";
}

export interface WorkflowOption {
  id: string;
  label: string;
  description: string;
  steps?: number | null;
  sampler?: string | null;
  scheduler?: string | null;
  cfg?: number | null;
  fixed_steps?: boolean;
  creative_adapters?: boolean;
  unsupported?: string[];
}

export interface ModelComposerPolicy {
  steps_min: number;
  steps_max: number;
  fixed_steps?: number | null;
  workflow_param?: string | null;
  workflow_label: string;
  workflow_hint: string;
  workflows: WorkflowOption[];
  steps_hint: string;
  steps_hints: Record<string, string>;
}

export interface RefineDefaults {
  steps: number;
  denoise: number;
  sampler: string;
  scheduler: string;
  upscale_by: number;
  large_canvas_upscale_by: number;
  large_canvas_threshold: number;
  color_match: boolean;
  cfg: number;
}

export interface ModelPresetLoraOption {
  name: string;
  strength: number;
}

export interface ModelPresetOption {
  id: string;
  label: string;
  description: string;
  workflow: string | null;
  steps: number | null;
  cfg: number | null;
  sampler: Sampler | null;
  scheduler: Scheduler | null;
  megapixels: number | null;
  long_side: number | null;
  negative_prompt: string | null;
  prompt_adherence_strength?: number | null;
  loras: ModelPresetLoraOption[] | null;
  missing_loras?: string[];
  enhancement_preset: string | null;
  toggles: Record<string, boolean>;
  sizes: SizePresetOption[] | null;
}

export interface ModelBackend {
  /** The visual relay modes the model declares (``off`` is implied). */
  visual_relay_modes: string[];
  id: string;
  family: string;
  family_label: string;
  model_label: string;
  model_badge: string;
  latent_arch: string;
  decode_vaes: string[];
  /** Display labels the server publishes for ``decode_vaes``. */
  decode_vae_labels: Record<string, string>;
  variant: string;
  display_name: string;
  /** Concise capability summary (strengths, caveats, prompting tips). */
  description?: string;
  tasks: string[];
  /** Optional generation features the backend implements (loras, decode_vae, ...). */
  features: string[];
  /** Model workflows a request may select; always includes "standard". */
  workflows: string[];
  capabilities: string[];
  guidance_modes: string[];
  backend_params: string[];
  samplers: Sampler[];
  schedulers: Scheduler[];
  default_steps: number;
  default_cfg: number;
  default_negative_prompt: string;
  default_prompt_adherence_strength?: number;
  /** Whether the model reads `(concept:weight)` negative syntax; the
   * service rejects weighted negatives for models that do not. */
  weighted_negative_prompt: boolean;
  refine_defaults: RefineDefaults | null;
  /** A redraw on this model scales to multiples of this. */
  redraw_multiple: number;
  /** Tasks (visual_relay or a reference mode's task) the model renders
   * without classifier-free guidance: they require CFG 1. */
  cfg_free_tasks: string[];
  /** Translations of the model's labels and hints, by locale then English text. */
  translations: Record<string, Record<string, string>>;
  minimum_cfg?: number | null;
  default_sampler: Sampler;
  default_scheduler: Scheduler;
  composer: ModelComposerPolicy;
  output_alpha?: boolean;
  reference_modes?: ReferenceMode[];
  lora_families: string[];
  lora_formats: string[];
  sizes?: SizePresetOption[];
  model_presets?: ModelPresetOption[];
  /** Canvas constraints of the model's renderer. */
  resolution: {
    multiple: number;
    min_dimension: number;
    max_dimension: number;
    max_pixels: number;
    /** Longest over shortest side; null allows any aspect ratio. */
    max_aspect: number | null;
    /** Tighter pixel budgets by task (visual_relay, edit, ...). */
    task_max_pixels: Record<string, number>;
  };
}

export interface StudioWorkflowDefinition {
  id: string;
  label: string;
  description: string;
  canvas:
    | "prompt"
    | "multi-reference-prompt"
    | "single-source-cutout"
    | "identity-references"
    | "guidance-references";
  allowed_families: string[];
  models: string[];
  sections: string[];
  edit_mode: string | null;
  prompt_optional: boolean;
  supports_alpha: boolean;
  forces_png: boolean;
  supports_refine: boolean;
  supports_finishing: boolean;
}

/** What this deployment can actually offer, read from its model library. */
export interface PromptStyleOption {
  id: string;
  label: string;
  group: string;
  description: string;
  prefix: string;
  suffix?: string;
  negative_append?: string;
}

/** An inclusive bound; without ``max`` only the minimum applies. */
export interface NumericRange {
  min: number;
  max?: number;
}

/** The request bounds and choices the service's job validation enforces,
 * and the size rules of its finishing stages. */
export interface ComposerLimits {
  max_prompt_length: number;
  max_prompt_prefix_length: number;
  max_steps: number;
  max_loras: number;
  max_lora_strength: number;
  max_visual_relay_prefix_length: number;
  max_output_subdir_length: number;
  max_model_id_length: number;
  /** How many "/"-separated parts each kind of model ID may have. */
  max_model_id_parts: number;
  max_lora_id_parts: number;
  max_decode_vae_id_parts: number;
  output_formats: OutputFormat[];
  restoration_modes: RestorationMode[];
  /** The thumbnail sides the service encodes ahead of requests. */
  thumbnail_sides: number[];
  /** The English name of each restoration mode. */
  restoration_mode_labels: Record<string, string>;
  /** The finishing stages a job's program lists, with their English names. */
  finish_stages: Record<string, string>;
  /** The stages a job's timing summary shows, with their English names. */
  timing_stages: Record<string, string>;
  /** Sizes reference images are prepared at; 0 keeps the source size, and
   * ``choices`` are the sizes the Studio offers. */
  reference_resolution: Required<NumericRange> & { multiple: number; default: number; choices: number[] };
  /** Chat Edit's canvas sizes; 0 keeps the source's own size. */
  edit_resolution: Required<NumericRange> & { multiple: number; default: number; choices: number[] };
  /** Labels of the backend toggles a request may set. */
  toggle_labels: Record<string, string>;
  /** Largest generation seed, as an exact decimal string. */
  max_seed: string;
  /** Prompt text one multiline paste may queue, in UTF-8 bytes. */
  max_multiline_prompt_bytes: number;
  /** The size and media types of an uploaded image: one to describe, or a
   * style or structure reference. */
  max_image_upload_bytes: number;
  image_upload_types: string[];
  /** The longest side ``GET /v1/images/{id}/thumbnail`` renders. */
  max_thumbnail_side: number;
  /** Maximum jobs accepted in a single ``POST /v1/jobs/batch`` call. */
  max_batch_jobs: number;
  /** Regular expression an uploaded reference's ID matches. */
  reference_id_pattern: string;
  /** The CFG negative guidance runs at. */
  negative_guidance_cfg: number;
  /** The format images with an alpha channel are written in. */
  alpha_output_format: OutputFormat;
  negative_guidance_strength: Required<NumericRange>;
  prompt_adherence_strength: Required<NumericRange>;
  final_cleanup_strength: Required<NumericRange> & { recommended: number };
  restoration_strength: Required<NumericRange>;
  min_dlss5_input_side: number;
  /** Keyed like the request's enhancement stages and their fields. */
  enhancement: {
    tiled_redraw: { denoise: Required<NumericRange>; cfg: NumericRange; traversals: string[] };
    color_match: { strength: Required<NumericRange> };
    /** SeedVR2 crops its output to multiples of ``output_multiple``. */
    seedvr2: { seed: Required<NumericRange>; output_multiple: number };
    blend: { factor: Required<NumericRange> };
    model_upscale: { resolution: Required<NumericRange> };
    dlss5: {
      positions: string[];
      /** The English name of each position. */
      position_labels: Record<string, string>;
      intensity: Required<NumericRange>;
      style: Required<NumericRange>;
      tone: Required<NumericRange>;
      structure: Required<NumericRange>;
      skin: Required<NumericRange>;
      seed: Required<NumericRange>;
    };
  };
}

export interface ModelBackendRef {
  backend_id: string;
  model_label?: string;
  model_badge?: string;
}

export interface LorasResponse {
  lora_collections: LoraCollection[];
}

export interface JobBatchItemError {
  index: number;
  code: string;
  message: string;
}

export type JobBatchRequest =
  | { job: JobSubmission; repeat: number }
  | { items: JobSubmission[] };

export interface JobBatchResponse {
  jobs: Job[];
  errors: JobBatchItemError[];
}

export interface ComposerOptions {
  limits: ComposerLimits;
  sizes: SizePresetOption[];
  models: string[];
  model_backends: Record<string, ModelBackend>;
  workflows: StudioWorkflowDefinition[];
  prompt_styles: PromptStyleOption[];
  decode_vaes: string[];
  lora_collections: LoraCollection[];
  visual_relay_modes: ComposerChoiceOption<VisualRelayMode>[];
  visual_relay_presets: {
    source: VisualRelayPresetOption[];
    target: VisualRelayPresetOption[];
  };
  style_reference: {
    available: boolean;
    min_images: number;
    max_images: number;
    max_upload_bytes: number;
  };
  structure_control: {
    available: boolean;
    compatible_models: string[];
    modes: Array<
      ComposerChoiceOption<StructureControlMode> & {
        compatible_models: string[];
      }
    >;
    default_mode: StructureControlMode | null;
    default_strength: number;
    min_strength: number;
    max_strength: number;
    max_upload_bytes: number;
  };
  enhancement: {
    presets: Array<{
      id: string;
      revision: number;
      label: string;
      description: string;
      sizes?: SizePresetOption[];
      settings: EnhancementSettings;
    }>;
    refinement_models: string[];
    upscale_models: string[];
    refiner_models: string[];
    blend_presets: Array<{
      id: string;
      label: string;
      description: string;
      upscale_model: string;
      refiner_model: string | null;
      mode: string;
    }>;
    upscale_model_options: Array<{
      id: string;
      label: string;
      description: string;
    }>;
    seedvr2_models: string[];
    samplers: string[];
    schedulers: string[];
    color_match_methods: string[];
    color_corrections: string[];
    blend_modes: string[];
    /** DLSS 5's recommended settings, which "Restore recommended" applies. */
    dlss5_bright_natural: Dlss5Preset;
  };
}

export type ImageQualityGrade = "good" | "fair" | "poor";

export interface ImageQualityWarning {
  code: string;
  severity: "info" | "warn";
  message: string;
  params?: Record<string, unknown>;
  suggestion?: string;
}

export interface ImageQualityMetrics {
  width: number;
  height: number;
  source_width?: number;
  source_height?: number;
  aspect_ratio: number;
  sharpness?: number;
  brightness?: number;
  contrast?: number;
  has_alpha?: boolean;
  mask_coverage?: number;
}

export interface ImageQualityReport {
  grade: ImageQualityGrade;
  warnings: ImageQualityWarning[];
  metrics: ImageQualityMetrics;
}

export interface IdentityReference {
  id: string;
  url: string;
  thumbnail_url?: string;
  width?: number;
  height?: number;
  source_width?: number;
  source_height?: number;
  resized?: boolean;
  quality?: ImageQualityReport;
}

export interface IdentityReferenceResponse {
  reference: IdentityReference;
}

export interface IdentityReferencesResponse {
  references: IdentityReference[];
}

export interface GenerationDefaults {
  default_recipe_id: string;
  original_recipe_id: string;
  prompt: string;
  params: GenerationParams;
  /** Every backend toggle's configured value, which a model taking a toggle
   * the default model does not starts from. */
  toggles: { vae_degrid: boolean; magic_prompt: boolean; snapback?: boolean };
  enhancement: EnhancementSettings;
  output: {
    subdir: string;
    format: OutputFormat;
    root: string;
  };
  options: ComposerOptions;
}

export interface RecipeSettings {
  /** A recipe keeps its seed exact (a 64-bit value) or as ``random``. */
  params: Omit<GenerationParams, "seed"> & { seed: number | bigint | "random" };
  enhancement: EnhancementSettings;
  output: {
    subdir: string;
    format?: OutputFormat;
  };
}

export interface RecipeDraft extends RecipeSettings {
  name: string;
  description: string;
  workflow?: string;
}

export interface Recipe
  extends Omit<RecipeDraft, "params" | "enhancement"> {
  id: string;
  enhancement: EnhancementSettings;
  params: Omit<RecipeSettings["params"], "seed"> & {
    seed: number | string;
  };
  created_at: string;
  updated_at: string;
}

export interface RecipesResponse {
  recipes: Recipe[];
  total: number;
  default_recipe_id: string;
  original_recipe_id: string;
}

export interface RecipeResponse {
  recipe: Recipe;
}

export type AppliedGenerationDefaults = GenerationDefaults;

export interface JobResponse {
  job: Job;
}

export interface JobsResponse {
  jobs: Job[];
  counts: JobCounts;
  next_cursor: string | null;
}

export interface BulkDeleteResponse {
  deleted: string[];
  missing: string[];
  failed: string[];
}

export interface ClearedJobsResponse {
  cleared: number;
  counts: JobCounts;
}

export type ImageUrls = Pick<
  ApiSchema<"ImageUrlsWire">,
  "image" | "thumbnail" | "generation_data"
>;

export type ImageOrigin = ApiSchema<"ImageRecordWire">["origin"];

export interface ImageRecord {
  id: string;
  revision: string;
  origin: ImageOrigin;
  path: string;
  width: number;
  height: number;
  format: string;
  size: number;
  modified_at: string;
  urls: ImageUrls;
  /** Omitted by servers without a favourites store. */
  favorite?: boolean;
}

export interface ImagesResponse {
  images: ImageRecord[];
  next_cursor: string | null;
  total: number;
  /** Marked images across the whole catalog. */
  favorites: number;
  /** How many image IDs one bulk delete or archive request may name. */
  max_bulk_ids: number;
}

export interface ImageFilters {
  query?: string;
  origin?: ImageOrigin;
  favorite?: boolean;
}

export interface FavoriteResponse {
  image: ImageRecord;
  favorites: number;
}

export interface ImageResponse {
  image: ImageRecord;
}

export type TrashEntry = ApiSchema<"TrashEntryWire">;
export type TrashListResponse = ApiSchema<"TrashListResponse">;
export type TrashRestoreResponse = ApiSchema<"TrashRestoreResponse">;
export type TrashPurgeResponse = ApiSchema<"TrashPurgeResponse">;

export type AccessToken = ApiSchema<"AccessTokenWire">;
export type AccessTokenScope = AccessToken["scopes"][number];
export type AccessTokensResponse = ApiSchema<"AccessTokensListResponse">;
export type AccessTokenCreateResponse = ApiSchema<"AccessTokenCreateResponse">;

export type AuthProviderSummary = ApiSchema<"AuthProviderSummaryWire">;
export type AuthUser = ApiSchema<"AuthUserWire">;
export type AuthMeResponse = ApiSchema<"AuthMeResponse">;
export type AuthIdentity = ApiSchema<"AuthIdentityWire">;
export type AuthIdentitiesResponse = ApiSchema<"AuthIdentitiesResponse">;
export type AuthLinkStartResponse = ApiSchema<"AuthLinkStartResponse">;

export type AdminUser = ApiSchema<"AdminUserWire">;
export type AdminUsersResponse = ApiSchema<"AdminUsersListResponse">;
export type AdminInvitation = ApiSchema<"AdminInvitationWire">;
export type AdminInvitationsResponse = ApiSchema<"AdminInvitationsListResponse">;
export type AdminInvitationCreateResponse = ApiSchema<"AdminInvitationCreateResponse">;
export type AdminSettings = ApiSchema<"AdminSettingsWire">;
export type AdminSettingsEnvelope = ApiSchema<"AdminSettingsEnvelope">;

export interface ImageDescriptionResponse {
  description: string;
  image: {
    width: number;
    height: number;
  };
  model: string;
}

export type GenerationData = Record<string, unknown>;

export type StreamState = "connecting" | "live" | "reconnecting" | "offline";

export interface JobEventScope {
  kind: "comparison" | "workflow" | "edit";
  id: string;
}

export interface JobEvent {
  event: JobState | "cancelled" | "cleared";
  job?: Job;
  scope?: JobEventScope | null;
  cleared?: number;
  comparison_ids?: string[];
  workflow_run_ids?: string[];
  edit_session_ids?: string[];
  counts?: JobCounts;
}

export interface ImagesEvent {
  outputs: string[];
  count: number;
  deleted?: string[];
}

export type ComparisonKind = "suite" | "sweep";
export type ComparisonLoraCategory =
  | "style"
  | "character"
  | "human-control"
  | "image-control"
  | "other";
export type ComparisonCategory =
  | "suite"
  | "sweep"
  | ComparisonLoraCategory;
export type ComparisonSuite = "quick" | "standard" | "deep";
export type ComparisonSamplingProfile = "canonical" | "robustness";
export type ComparisonRunState = JobState | "cancelled" | "missing";

export interface ComparisonPrompt {
  id: string;
  label: string;
  native_label: string;
  prompt: string;
  language: "en" | "zh";
  people: "none" | "one" | "two" | "group";
  shot: "close" | "medium" | "wide";
  framing: "detail" | "headshot" | "half-body" | "full-body";
  era: "ancient" | "early-modern" | "contemporary";
  wardrobe: "bondage" | "clothed" | "lingerie" | "nude" | "partial";
  time: "dawn" | "day" | "afternoon" | "dusk" | "night";
  scene: string;
  occasion: string;
  viewpoint: string;
  intensity: "neutral" | "aesthetic" | "erotic" | "explicit";
  sensitive: boolean;
  blueprint: string;
  components: Record<string, string>;
  attributes: Record<string, string>;
  purpose: string;
  purpose_zh: string;
  checks: string[];
  evaluation_concepts?: string[];
}

export interface ComparisonEvaluationProfile {
  id: string;
  label: string;
  native_label: string;
  /** What the profile covers; empty for profiles without a description. */
  description: string;
  native_description: string;
  category: string;
  effect_mode: string;
  protocols: ComparisonSuite[];
  supports_sensitive: boolean;
  requires_sensitive: boolean;
  target_metrics: string[];
  invariants: string[];
  artifact_checks: string[];
  scenario_ids?: string[];
  recommended_scenario_ids?: string[];
}

export interface ComparisonTemplate extends ComparisonEvaluationProfile {
  scenario_count: number;
  budgets: Record<ComparisonSuite, number>;
}

export interface ComparisonEvaluationContract {
  status: "profiled" | "unprofiled" | "invalid";
  error?: string;
  profile?: ComparisonEvaluationProfile;
  effect_mode?: string;
  trigger_strategy?: string;
  strength_protocol?: string;
  target_axis?: string | null;
  polarity?: Record<string, string>;
  prompt_contract?: {
    required_concepts?: Array<Partial<Record<"en" | "zh", string>>>;
  };
  applicability?: Record<string, unknown>;
  sampling?: Partial<{
    sampler: Sampler;
    scheduler: Scheduler;
    steps: number;
  }>;
}

export interface ComparisonLoraTarget {
  id: string;
  item_id: string;
  label: string;
  native_label?: string;
  collection_id: string;
  collection_label: string;
  category: ComparisonLoraCategory;
  description: string;
  default_strength: number;
  min_strength: number;
  max_strength: number;
  recommended_min_strength: number;
  recommended_max_strength: number;
  strength_step: number;
  trigger_words: string[];
  trigger_policy: "optional" | "required_one";
  sensitive: boolean;
  source_sha256?: string;
  evaluation: ComparisonEvaluationContract;
  translations?: Record<
    string,
    {
      label?: string;
      description?: string;
      category?: string;
    }
  >;
}

export interface ComparisonRunLoraTarget extends ComparisonLoraTarget {
  strengths?: number[];
}

export interface ComparisonProgress {
  state: ComparisonRunState;
  completed: number;
  total: number;
  succeeded: number;
  failed: number;
}

export interface ComparisonVariant {
  id: string;
  label: string;
  model: string;
  loras: LoraSelection[];
  active_lora_count?: number;
  job_id: string | null;
  state: ComparisonRunState;
  job: Job | null;
  image: ImageRecord | null;
  effective_prompt?: string;
}

export interface ComparisonCase {
  id: string;
  scenario_id?: string;
  seed_batch?: number;
  review_pair?: {
    a_variant_id: string;
    b_variant_id: string;
    reference_variant_id?: string;
  };
  review_order?: string[];
  prompt: ComparisonPrompt;
  purpose?: string;
  purpose_zh?: string;
  checks?: string[];
  coverage_reason?: string[];
  trigger?: string | null;
  triggers?: Array<{
    lora_id: string;
    triggers: string[];
  }>;
  seed: number | string;
  sampler: Sampler;
  scheduler: Scheduler;
  variants: ComparisonVariant[];
}

export interface ComparisonRunSummary {
  id: string;
  name: string;
  kind: ComparisonKind;
  protocol: ComparisonSuite;
  catalog_version?: string;
  profile?: ComparisonEvaluationProfile;
  effect_mode?: string;
  coverage?: {
    axes: Record<string, string[]>;
    pair_count: number;
    reasons: Record<string, string[]>;
    member_profiles?: Array<{
      id: string;
      scenarios: string[];
    }>;
    lora_triggers?: Array<{
      lora_id: string;
      triggers: string[];
    }>;
    trigger_count?: number;
    triggers?: string[];
  };
  fingerprint?: string;
  base_model: string;
  base_loras: ComparisonRunLoraTarget[];
  target_model: string | null;
  target_loras: ComparisonRunLoraTarget[];
  configurations?: ComparisonConfiguration[];
  template_id?: string;
  strict_attribution?: boolean;
  seed_batches?: number;
  sweep?: {
    lora_id: string;
    mode?: ComparisonSweepMode;
    strengths?: number[];
    strength_start?: number;
    strength_end?: number;
    strength_step?: number;
    trigger_strength?: number;
    trigger_word?: string | null;
    seed_batches: number;
    prompt_source: "scenario" | "custom";
    scenario_id: string | null;
    prompt: string | null;
  };
  include_sensitive: boolean;
  sampling_profile: ComparisonSamplingProfile;
  width: number;
  height: number;
  steps: number;
  render_count?: number;
  pixel_count?: number;
  difference?: ComparisonDifference;
  differences?: ComparisonConfigurationDifference[];
  warnings?: ComparisonWarning[];
  review_summary: ComparisonReviewSummary;
  created_at: string;
  case_count: number;
  job_count: number;
  progress: ComparisonProgress;
}

export interface ComparisonRun
  extends Omit<ComparisonRunSummary, "case_count" | "job_count"> {
  schema: 3;
  cases: ComparisonCase[];
  review: ComparisonReview;
}

export interface ComparisonPlanVariant
  extends Omit<ComparisonVariant, "state" | "job" | "image"> {}

export interface ComparisonPlanCase
  extends Omit<ComparisonCase, "variants"> {
  variants: ComparisonPlanVariant[];
}

export interface ComparisonPlan
  extends Omit<ComparisonRun, "progress" | "cases" | "review" | "review_summary"> {
  fingerprint: string;
  cases: ComparisonPlanCase[];
}

/** A sampler, scheduler and size benchmarked on one model. */
export interface ComparisonSamplingPreset {
  id: string;
  label: string;
  native_label: string;
  description: string;
  native_description: string;
  sampler: Sampler;
  scheduler: Scheduler;
  size: number;
}

/** One model's sampling choices for comparisons based on it. */
export interface ComparisonModelSampling {
  /** The model's own preset, used unless the comparison overrides it. */
  default: { sampler: Sampler; scheduler: Scheduler; steps: number };
  samplers: Sampler[];
  schedulers: Scheduler[];
  presets: ComparisonSamplingPreset[];
  /** Whether the model declares robustness pairs. */
  robustness: boolean;
}

export interface ComparisonOptions {
  models: string[];
  default_model: string;
  loras: ComparisonLoraTarget[];
  catalog_version: string;
  scenarios: ComparisonPrompt[];
  profiles: ComparisonEvaluationProfile[];
  templates: ComparisonTemplate[];
  limits: {
    max_lora_stack: number;
    max_configurations: number;
    max_renders: number;
    max_pixels: number;
    max_sweep_strengths: number;
    max_sweep_batches: number;
    max_suite_seed_batches: number;
    /** The most sampling steps a comparison may override. */
    max_steps: number;
    /** Square render sizes offered; the first is the default. */
    sizes: number[];
    /** Configurations each trigger-isolation batch renders. */
    trigger_isolation_variants: number;
  };
  protocols: Array<{
    id: ComparisonSuite;
    label: string;
    native_label?: string;
    description: string;
    budget?: number;
  }>;
  sampling_profiles: Array<{
    id: ComparisonSamplingProfile;
    label: string;
    native_label?: string;
    description: string;
  }>;
  model_sampling: Record<string, ComparisonModelSampling>;
  review: {
    schema: 1;
    decisions: Array<Exclude<ComparisonReviewDecision, null>>;
    overall: Array<Exclude<ComparisonOverallDecision, null>>;
    defect_tags: string[];
    hard_failure_defect_tags: string[];
    max_case_note: number;
    max_note: number;
  };
}

export interface ComparisonsResponse {
  runs: ComparisonRunSummary[];
}

export interface ComparisonOptionsResponse {
  options: ComparisonOptions;
}

export interface ComparisonRunResponse {
  run: ComparisonRun;
}

export interface ComparisonPreviewResponse {
  preview: ComparisonPlan;
}

interface ComparisonSubmissionBase {
  name?: string;
  scenario_ids?: string[];
  include_sensitive?: boolean;
  sampling_profile?: ComparisonSamplingProfile;
  sampler?: Sampler;
  scheduler?: Scheduler;
  width?: number;
  height?: number;
  steps?: number;
  preview_fingerprint?: string;
}

export type ComparisonSweepMode = "strength" | "trigger-isolation";

export interface ComparisonDifference {
  status: "none" | "single" | "multiple";
  count: number;
  variables: Array<{
    kind: string;
    label: string;
  }>;
}

export interface ComparisonConfiguration {
  id: string;
  label: string;
  model: string;
  loras: ComparisonRunLoraTarget[];
}

export interface ComparisonConfigurationSubmission {
  model: string;
  loras?: Array<{
    id: string;
    strength: number;
  }>;
}

export interface ComparisonConfigurationDifference
  extends ComparisonDifference {
  configuration_id: string;
  configuration_label: string;
}

export interface ComparisonWarning {
  code: string;
  message: string;
}

export interface ComparisonReviewSummary {
  reviewed_cases: number;
  unreviewed_cases: number;
  completed_cases: number;
  remaining_cases: number;
  total_cases: number;
  decision_counts: {
    a: number;
    b: number;
    same: number;
  };
  defect_count: number;
  defect_case_count: number;
  defect_counts: Record<string, number>;
  hard_failure_count: number;
  hard_failure_case_count: number;
  hard_failure_defect_tags: string[];
  overall: ComparisonOverallDecision;
  updated_at?: string;
  revision: number;
}

export type ComparisonReviewDecision = "a" | "b" | "same" | null;
export type ComparisonOverallDecision = "candidate" | "hold" | "reject" | null;

export interface ComparisonCaseReview {
  decision: ComparisonReviewDecision;
  preferred_variant_id: string | null;
  defects: Record<string, string[]>;
  notes: string;
}

export interface ComparisonReview {
  schema: 1;
  run_id: string;
  revision: number;
  updated_at: string;
  blind: boolean;
  cases: Record<string, ComparisonCaseReview>;
  overall: ComparisonOverallDecision;
  notes: string;
}

export interface ComparisonReviewUpdate {
  expected_revision: number;
  blind: boolean;
  cases: Record<string, ComparisonCaseReview>;
  overall: ComparisonOverallDecision;
  notes: string;
}

export interface ComparisonReviewResponse {
  review: ComparisonReview;
  review_summary: ComparisonReviewSummary;
}

export type ComparisonExportFormat = "json" | "markdown";

export type ComparisonSubmission = ComparisonSubmissionBase & (
  | {
      kind: "suite";
      protocol: ComparisonSuite;
      seed_batches?: number;
      strict_attribution?: boolean;
      template_id: string;
      configurations: ComparisonConfigurationSubmission[];
    }
  | {
      kind: "sweep";
      base_model: string;
      base_loras?: Array<{
        id: string;
        strength: number;
      }>;
      sweep_lora: string;
      prompt?: string;
      seed_batches: number;
    } & (
      | {
          sweep_mode?: "strength";
          strength_start: number;
          strength_end: number;
          strength_step: number;
        }
      | {
          sweep_mode: "trigger-isolation";
          trigger_strength: number;
          trigger_word?: string;
        }
    )
);

/* ----------------------------------------------------- workflow templates */

export type WorkflowTemplateCategory =
  | "portrait-set"
  | "ecommerce"
  | "restoration"
  | "cutout"
  | "style-structure"
  | "creative"
  | "batch-edit"
  | "custom";

export type WorkflowExecutionMode = "fanout" | "per_image" | "prompt_file";
export type WorkflowSeedStrategy = "incremental" | "random" | "fixed";
export type WorkflowVariableKind = "text" | "select";

export type WorkflowTemplateI18n = Record<string, Record<string, string>>;

export interface WorkflowTemplateVariableOption {
  value: string;
  label: string;
  i18n?: WorkflowTemplateI18n;
}

export interface WorkflowTemplateVariable {
  key: string;
  label: string;
  kind: WorkflowVariableKind;
  default: string;
  required: boolean;
  placeholder: string;
  description: string;
  options?: WorkflowTemplateVariableOption[];
  i18n?: WorkflowTemplateI18n;
}

export interface WorkflowTemplateSlot {
  key: string;
  label: string;
  role: string;
  required: boolean;
  multiple: boolean;
  max_items: number;
  overflow_role?: string;
  mask: boolean;
  fallback_text: string;
  description: string;
  i18n?: WorkflowTemplateI18n;
}

export interface WorkflowTemplateShot {
  id: string;
  label: string;
  prompt: string;
  width?: number;
  height?: number;
  use_source_size?: boolean;
  enabled: boolean;
  i18n?: WorkflowTemplateI18n;
}

export interface WorkflowTemplateDefaults {
  model?: string;
  use_source_size?: boolean;
  width?: number;
  height?: number;
  steps?: number;
  reference_resolution?: number;
  reference_variant?: string;
  reference_strength?: number;
  seed_strategy?: WorkflowSeedStrategy;
  output_format?: OutputFormat;
  toggles?: Record<string, boolean>;
  draft?: boolean;
  enhancement_preset?: string;
  restoration_mode?: RestorationMode;
  restoration_strength?: number;
  tonal_balance?: boolean;
  seedvr2?: boolean;
}

export interface TemplatePreviewFrame {
  file: string;
  label?: string;
  url?: string;
  i18n?: WorkflowTemplateI18n;
}

export interface TemplatePreview {
  kind: "before_after" | "multi_shot" | "single";
  aspect_ratio?: string;
  before?: TemplatePreviewFrame;
  after?: TemplatePreviewFrame;
  input?: TemplatePreviewFrame;
  frames?: TemplatePreviewFrame[];
  transparent?: boolean;
}

export interface WorkflowTemplate {
  id: string;
  name: string;
  description: string;
  category: WorkflowTemplateCategory;
  execution_mode: WorkflowExecutionMode;
  required_reference_mode: string | null;
  slots: WorkflowTemplateSlot[];
  variables?: WorkflowTemplateVariable[];
  shots: WorkflowTemplateShot[];
  default_prompt: string;
  defaults: WorkflowTemplateDefaults;
  produces?: string[];
  accepts?: string[];
  preview?: TemplatePreview;
  i18n?: WorkflowTemplateI18n;
  builtin: boolean;
  created_at: string;
  updated_at: string;
  eligible_models: string[];
  recommended_model: string | null;
}

/** ``T`` with the ``K`` fields optional: the service fills them in. */
type Optional<T, K extends keyof T> = Omit<T, K> & Partial<Pick<T, K>>;

/** A shot as a template or run submits it. */
export type WorkflowShotDraft = Optional<WorkflowTemplateShot, "id" | "enabled">;

export interface WorkflowTemplateDraft {
  id?: string;
  name: string;
  description?: string;
  category: WorkflowTemplateCategory;
  execution_mode: WorkflowExecutionMode;
  required_reference_mode: string | null;
  produces?: string[];
  accepts?: string[];
  i18n?: WorkflowTemplateI18n;
  slots: Array<Optional<
    WorkflowTemplateSlot,
    "required" | "multiple" | "max_items" | "mask" | "fallback_text" | "description"
  >>;
  variables?: Array<Optional<
    WorkflowTemplateVariable,
    "kind" | "default" | "required" | "placeholder" | "description"
  >>;
  shots?: WorkflowShotDraft[];
  default_prompt?: string;
  defaults?: WorkflowTemplateDefaults;
}

export interface WorkflowTemplatesResponse {
  version: number;
  templates: WorkflowTemplate[];
  installed_models: string[];
  /** The most images one template slot may take. */
  max_slot_items: number;
  /** Bounds of a requested output width or height. */
  output_side: Required<NumericRange>;
  /** Template categories in display order. */
  categories: Array<{ id: WorkflowTemplateCategory; label: string }>;
}

export interface SaveWorkflowTemplatePreviewRequest {
  kind?: "before_after" | "multi_shot" | "single";
  image_ids?: string[];
  labels?: string[];
  before_image_id?: string;
  before_reference_id?: string;
  after_image_id?: string;
  input_image_id?: string;
  input_reference_id?: string;
  aspect_ratio?: string;
}

export interface WorkflowTemplateResponse {
  template: WorkflowTemplate;
}

/** A run's settings: the template defaults it may override (the model is
 * chosen separately) and the run's seed. */
export interface WorkflowRunSettings extends Omit<WorkflowTemplateDefaults, "model"> {
  seed?: number | bigint;
}

export interface WorkflowRunSubmission {
  template_id: string;
  name?: string;
  model?: string;
  slots: Record<string, string[]>;
  variables?: Record<string, string>;
  shots?: Array<Omit<WorkflowShotDraft, "i18n">>;
  prompt?: string;
  prompt_text?: string;
  prompts?: string[];
  settings?: WorkflowRunSettings;
}

export interface WorkflowRunPreviewItem {
  index: number;
  shot_id: string;
  label: string;
  prompt: string;
  seed: number | string;
  width?: number;
  height?: number;
  use_source_size?: boolean;
  source_reference_id?: string;
  references: Record<string, string[]>;
}

export interface WorkflowRunPreview {
  name: string;
  template_id: string;
  template_name: string;
  execution_mode: WorkflowExecutionMode;
  model: string;
  variables?: Record<string, string>;
  settings: WorkflowRunSettings;
  item_count: number;
  reference_count: number;
  items: WorkflowRunPreviewItem[];
}

export interface WorkflowRunPreviewResponse {
  preview: WorkflowRunPreview;
}

export type WorkflowRunItemState =
  | "queued"
  | "running"
  | "succeeded"
  | "failed"
  | "cancelled"
  | "missing";

export interface WorkflowRunItemOutput {
  path: string;
  image?: ImageRecord;
}

export interface PromotedJobSummary {
  job_id: string;
  state: WorkflowRunItemState;
  error: string | null;
  created_at: string | null;
  finished_at: string | null;
  outputs: WorkflowRunItemOutput[];
}

export interface WorkflowRunItem {
  index: number;
  shot_id: string;
  label: string;
  prompt: string;
  template_prompt: string;
  seed: number | string;
  source_reference_id?: string;
  references: Record<string, string[]>;
  job_id: string | null;
  attempts: number;
  state: WorkflowRunItemState;
  error: string | null;
  created_at: string | null;
  finished_at: string | null;
  outputs: WorkflowRunItemOutput[];
  draft?: boolean;
  promoted_jobs?: PromotedJobSummary[];
}

export type WorkflowRunStatus =
  | "queued"
  | "running"
  | "completed"
  | "completed_with_errors"
  | "failed"
  | "cancelled";

export interface WorkflowRunCounts {
  total: number;
  queued: number;
  running: number;
  succeeded: number;
  failed: number;
  cancelled: number;
  missing: number;
}

export interface WorkflowRun {
  id: string;
  name: string;
  template_id: string;
  template_name: string;
  category: WorkflowTemplateCategory;
  execution_mode: WorkflowExecutionMode;
  required_reference_mode: string | null;
  produces?: string[];
  model: string;
  output_subdir: string;
  created_at: string;
  slots: Record<string, string[]>;
  variables?: Record<string, string>;
  reference_ids: string[];
  settings: WorkflowRunSettings;
  status: WorkflowRunStatus;
  counts: WorkflowRunCounts;
  items?: WorkflowRunItem[];
}

export interface WorkflowRunsResponse {
  runs: WorkflowRun[];
}

export interface WorkflowRunResponse {
  run: WorkflowRun;
}

export interface WorkflowRunCancelResponse {
  run: WorkflowRun;
  cancelled_job_ids: string[];
}

export interface WorkflowRunExportedReference extends IdentityReference {
  source_item_index: number;
  source_label: string;
}

export interface WorkflowRunExportReferencesRequest {
  kind?: "source" | "identity";
  item_indices?: number[];
}

export interface WorkflowRunExportReferencesResponse {
  run_id: string;
  kind: "source" | "identity";
  references: WorkflowRunExportedReference[];
  skipped_indices: number[];
}

export interface WorkflowImportedCatalogReference extends IdentityReference {
  source_image_id: string;
  source_label: string;
}

export interface WorkflowReferencesFromImagesRequest {
  image_ids: string[];
  kind?: "source" | "identity" | "mask";
}

export interface WorkflowReferencesFromImagesResponse {
  kind: "source" | "identity" | "mask";
  references: WorkflowImportedCatalogReference[];
  skipped_ids: string[];
}

export interface WorkflowRunRetryRequest {
  prompt?: string;
  seed?: number | bigint;
}

export interface EnhancementOverride {
  preset?: string;
  upscale?: boolean;
  run_seedvr2?: boolean;
  blend?: boolean;
  [key: string]: unknown;
}

export interface WorkflowRunPromoteRequest {
  item_indices?: number[];
  enhancement?: EnhancementOverride;
}

export interface WorkflowRunPromoteResponse {
  run: WorkflowRun;
  promoted_job_ids: string[];
  skipped_indices: number[];
}

export interface WorkflowRunRetryFailedResponse {
  run: WorkflowRun;
  retried_indices: number[];
  skipped_indices: number[];
}

/* ----------------------------------------------------- conversational edit sessions */

export interface EditSessionTurn {
  id: string;
  index: number;
  parent_turn_id: string | null;
  retried_from_turn_id?: string | null;
  chain_depth: number;
  instruction: string;
  compiled_prompt: string;
  model: string;
  mode: string;
  reference_resolution: number;
  steps: number | null;
  seed: number | string;
  toggles: Record<string, boolean>;
  draft: boolean;
  input_reference_id: string;
  extra_reference_ids: string[];
  mask_reference_id?: string | null;
  result_reference_id: string | null;
  job_id: string | null;
  state: WorkflowRunItemState;
  error: string | null;
  created_at: string | null;
  finished_at: string | null;
  outputs: WorkflowRunItemOutput[];
  promoted_jobs: PromotedJobSummary[];
}

export interface EditSession {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  source_reference_id: string;
  source_image_id: string | null;
  source_width: number | null;
  source_height: number | null;
  original_width: number | null;
  original_height: number | null;
  base_recovered: boolean;
  source_downscaled?: boolean;
  recovered_from_job_id: string | null;
  source_quality?: ImageQualityReport | null;
  model: string;
  mode: string;
  reference_resolution: number;
  toggles: Record<string, boolean>;
  output_subdir: string;
  turn_count: number;
  succeeded_count: number;
  active_count: number;
  latest_image?: ImageRecord;
  turns?: EditSessionTurn[];
}

export interface EditSessionsResponse {
  sessions: EditSession[];
}

export interface EditSessionResponse {
  session: EditSession;
}

export interface CreateEditSessionRequest {
  source_image_id?: string;
  source_reference_id?: string;
  title?: string;
  model?: string;
  mode?: string;
  reference_resolution?: number;
  toggles?: Record<string, boolean>;
}

export interface SubmitEditTurnRequest {
  instruction: string;
  parent_turn_id?: string | null;
  extra_reference_ids?: string[];
  mask_reference_id?: string | null;
  model?: string;
  mode?: string;
  reference_resolution?: number;
  steps?: number;
  seed?: number | bigint;
  toggles?: Record<string, boolean>;
  draft?: boolean;
  enhancement_preset?: string;
}

export interface SubmitEditTurnResponse {
  session: EditSession;
  turn: EditSessionTurn;
}

export interface PromoteEditTurnRequest {
  enhancement?: EnhancementOverride;
}

export interface PromoteEditTurnResponse {
  session: EditSession;
  job: Job;
}

export interface RetryEditTurnRequest {
  instruction?: string;
  seed?: number | bigint;
  model?: string;
  mode?: string;
  reference_resolution?: number;
  steps?: number;
  toggles?: Record<string, boolean>;
  draft?: boolean;
}

/* ----------------------------------------------------- targeted region redraw */

export type RegionLabel = "face" | "hand" | "person";
export type RedrawMode = "refine" | "edit" | "identity";

export interface DetectedRegion {
  id: string;
  label: RegionLabel;
  score: number;
  bbox: [number, number, number, number];
  area_ratio: number;
  mask_png?: string | null;
}

export interface RegionDetectRequest {
  image_id?: string;
  preview_id?: string;
  reference_id?: string;
  image_data_url?: string;
  labels?: RegionLabel[];
  threshold?: number;
  max_regions?: number;
  refine_masks?: boolean;
}

export interface RegionDetectResponse {
  image: { width: number; height: number };
  regions: DetectedRegion[];
  elapsed_ms: number;
}

export interface RegionSegmentPoint {
  x: number;
  y: number;
  label: 0 | 1;
}

export interface RegionSegmentRequest {
  image_id?: string;
  preview_id?: string;
  reference_id?: string;
  image_data_url?: string;
  points?: RegionSegmentPoint[];
  box?: [number, number, number, number];
}

export interface RegionSegmentResponse {
  image: { width: number; height: number };
  bbox: [number, number, number, number];
  score: number;
  area_ratio: number;
  mask_png: string;
  elapsed_ms: number;
}

export interface RegionRedrawModelInfo {
  model: string;
  backend: string;
  family_label: string;
  display_name: string;
  modes: RedrawMode[];
  default_steps: number;
  refine_steps: number;
  refine_denoise: number;
  multiple: number;
}

export interface RegionCapabilitiesResponse {
  detector_available: boolean;
  segmenter_available: boolean;
  detector_name: string;
  segmenter_name: string;
  supported_labels: RegionLabel[];
  modes: RedrawMode[];
  models: RegionRedrawModelInfo[];
  recommended: Record<RedrawMode, string | null>;
  defaults: {
    guide_size: number;
    context_scale: number;
    dilate_px: number;
    feather_px: number;
    color_match: boolean;
    color_match_strength: number;
  };
  max_regions: number;
}

export interface RegionRedrawItemRequest {
  mask_png?: string;
  bbox?: [number, number, number, number];
  label?: RegionLabel | "custom";
  mode?: RedrawMode;
  model?: string;
  prompt?: string;
  negative_prompt?: string;
  reference_id?: string;
  reference_image_id?: string;
  denoise?: number;
  steps?: number;
  cfg?: number;
  /** Exact up to 2^64 - 1: sent as a bigint when it exceeds 2^53. */
  seed?: number | bigint;
  context_scale?: number;
  guide_size?: number;
  dilate_px?: number;
  feather_px?: number;
  color_match?: boolean;
  color_match_strength?: number;
}

export interface RegionRedrawRequest {
  image_id?: string;
  preview_id?: string;
  reference_id?: string;
  image_data_url?: string;
  regions: RegionRedrawItemRequest[];
  save_to_gallery?: boolean;
  format?: OutputFormat;
  quality?: number;
}

export interface AppliedRegionSummary {
  index: number;
  label: string;
  mode: RedrawMode;
  model: string;
  seed: number;
  crop: {
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    target_w: number;
    target_h: number;
  };
  mask_coverage: number;
  elapsed_ms: number;
}

export interface RegionRedrawResponse {
  preview_id: string;
  preview_url: string;
  width: number;
  height: number;
  total_ms: number;
  regions_applied: AppliedRegionSummary[];
  image?: ImageRecord;
}

export interface RegionSaveRequest {
  preview_id?: string;
  image_data_url?: string;
  source_image_id?: string;
  source_prompt?: string;
  format?: OutputFormat;
  quality?: number;
}

export interface RegionSaveResponse {
  image: ImageRecord;
}

/* ----------------------------------------------------- OpenAPI contract guard */

type _AssertExtends<Sub, Super> = Sub extends Super ? true : never;

/**
 * Compile-time contract guard ensuring hand-crafted domain response envelopes
 * stay structurally compatible with the schemas emitted from `backend/imago/openapi.json`.
 */
export type _OpenApiContractGuard = [
  _AssertExtends<ApiSchema<"RuntimeStatusResponse">, Pick<ServiceStatus, "instance_id" | "mode" | "state" | "ready" | "uptime_seconds">>,
  _AssertExtends<ApiSchema<"JobsListResponse">, { jobs: unknown[]; counts: Record<string, unknown>; next_cursor?: string | null }>,
  _AssertExtends<ApiSchema<"JobEnvelope">, { job: Record<string, unknown> }>,
  _AssertExtends<ApiSchema<"ClearQueuedJobsResponse">, { cleared: number; counts: Record<string, unknown> }>,
  _AssertExtends<ApiSchema<"ImagesListResponse">, { images: unknown[]; next_cursor?: string | null; total: number; favorites: number; max_bulk_ids: number }>,
  _AssertExtends<ApiSchema<"ImageEnvelope">, { image: Record<string, unknown> }>,
  _AssertExtends<ApiSchema<"FavoriteUpdateResponse">, { image: Record<string, unknown>; favorites: number }>,
  _AssertExtends<ApiSchema<"BulkDeleteImagesResponse">, { deleted: string[]; missing: string[]; failed: unknown[] }>,
  _AssertExtends<ApiSchema<"RecipesListResponse">, { recipes: unknown[]; total: number; default_recipe_id: string; original_recipe_id: string }>,
  _AssertExtends<ApiSchema<"RecipeEnvelope">, { recipe: Record<string, unknown> }>,
  _AssertExtends<ApiSchema<"LorasCatalogResponse">, { lora_collections: unknown[] }>,
  _AssertExtends<ApiSchema<"ComparisonsListResponse">, { runs: unknown[] }>,
  _AssertExtends<ApiSchema<"ComparisonEnvelope">, { run: Record<string, unknown> }>,
  _AssertExtends<ApiSchema<"WorkflowTemplatesResponse">, { templates: unknown[]; categories: string[] }>,
  _AssertExtends<ApiSchema<"WorkflowRunsListResponse">, { runs: unknown[] }>,
  _AssertExtends<ApiSchema<"WorkflowRunEnvelope">, { run: Record<string, unknown> }>,
  _AssertExtends<ApiSchema<"EditSessionsListResponse">, { sessions: unknown[] }>,
  _AssertExtends<ApiSchema<"EditSessionEnvelope">, { session: Record<string, unknown> }>,
];


