export type ViewId = "studio" | "gallery" | "compare";

export type JobState = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface StatusQueue {
  total?: number;
  completed?: number;
  pending?: number;
  queued?: number;
  running?: number;
  [key: string]: unknown;
}

export interface ServiceStatus {
  instance_id?: string;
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

export interface HealthResponse {
  status: string;
  ready: boolean;
}

export type Sampler = string;
export type Scheduler = string;
export type OutputFormat = "png" | "jpg" | "webp";
export type VisualRelayMode = "off" | "fast" | "fidelity";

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
  model?: string | null;
  loras?: LoraSelection[];
  upscale_model: string;
  upscale_by: number;
  steps: number;
  sampler: string;
  scheduler: string;
  denoise: number;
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
  degrid?: boolean;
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
  model_upscale?: {
    enabled: boolean;
    model: string;
    resolution: number;
  };
  dlss5?: {
    enabled: boolean;
    position?: string;
    intensity: number;
    style?: number;
    tone?: number;
    structure?: number;
    skin?: number;
    auto_mask?: boolean;
    seed?: number | "generation";
  };
}

export type PerformanceMode = "standard" | "fast";
export type AccelerationMode = "standard" | "turbo";
export type VariationMode = "stable" | "explore";
export type MossWorkflow = string;
export type RestorationMode =
  | "off"
  | "smart-sharpen"
  | "scunet-real-psnr"
  | "scunet-real-gan"
  | "dncnn-color-blind";

export interface JobSubmitParams {
  seed?: number | bigint | "random";
  performance_mode?: PerformanceMode;
  acceleration_mode?: AccelerationMode;
  variation_mode?: VariationMode;
  moss_workflow?: MossWorkflow;
  workflow?: string;
  width?: number;
  height?: number;
  steps?: number;
  model?: string;
  decode_vae?: string;
  vae_degrid?: boolean;
  negative_prompt?: string;
  negative_guidance_strength?: number;
  negative_guidance_steps?: number;
  cfg?: number;
  sampler?: Sampler;
  scheduler?: Scheduler;
  anatomy_review?: boolean;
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

export type StructureControlType = "depth";
export type StructureControlMode = "fast" | "fidelity";

export interface ImageControlReference {
  image: string;
  type: StructureControlType;
  mode?: StructureControlMode;
  strength: number;
}

export interface StyleReferenceRequest {
  images: string[];
}

export interface JobEditRequest {
  source: string;
  mode: string;
  mask?: string;
  strength?: number;
  references?: string[];
  resolution?: number;
  use_source_size?: boolean;
}

export interface JobSubmission {
  prompt: string;
  draft?: boolean;
  promote?: string;
  params?: JobSubmitParams;
  enhancement?: EnhancementSettings;
  identity?: {
    subject: string;
    scene?: string;
  };
  control?: ImageControlReference;
  style_reference?: StyleReferenceRequest;
  edit?: JobEditRequest;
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
  identity?: {
    subject: string;
    scene?: string;
  };
  control?: ImageControlReference;
  style_reference?: StyleReferenceRequest;
  edit?: JobEditRequest;
  output?: {
    subdir: string;
    format?: OutputFormat;
  };
}

export interface EffectiveJob {
  params: {
    seed: number | string;
    performance_mode?: PerformanceMode;
    acceleration_mode?: AccelerationMode;
    variation_mode?: VariationMode;
    moss_workflow?: MossWorkflow;
    width: number;
    height: number;
    steps: number;
    model: string;
    decode_vae?: string;
    vae_degrid?: boolean;
    negative_prompt: string;
    negative_guidance_strength: number;
    negative_guidance_steps: number;
    cfg: number;
    sampler: Sampler;
    scheduler: Scheduler;
    anatomy_review: boolean;
    final_cleanup?: boolean;
    final_cleanup_strength?: number;
    restoration_mode?: RestorationMode;
    restoration_strength?: number;
    tonal_balance: boolean;
    prompt_style?: string;
    prompt_prefix?: string;
    visual_relay_mode: VisualRelayMode;
    visual_relay_source_prefix?: string;
    visual_relay_target_prefix?: string;
    loras: LoraSelection[];
  };
  enhancement?: EnhancementSettings;
  output: {
    subdir: string;
    format?: OutputFormat;
    width?: number;
    height?: number;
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

export interface ModelCatalogEntry {
  id: string; name: string; model: string; backend: string; family: string; variant: string;
  installed: boolean; selectable: boolean; missing: string[]; tasks: string[]; edit_modes: string[]; render_stages: string[];
  license: { id?: string | null; commercial_use?: boolean | null; url?: string | null };
  components: Array<{ role: string; asset: string; optional?: boolean }>;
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
  fixed_steps?: boolean;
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

export interface StageRef {
  node: string;
  port: string;
}

export interface StageGraph {
  inputs: Record<string, string>;
  nodes: Array<{ id: string; stage: string; revision: number; inputs: Record<string, StageRef> }>;
  outputs: Record<string, StageRef>;
}

export interface GenerationPlanPreview {
  fingerprint: string;
  program_version?: number;
  finish: Array<{ id: string }>;
  render_graph?: StageGraph;
  finish_graph?: StageGraph;
  program_graph?: StageGraph;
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
}

export interface ModelBackend {
  id: string;
  family: string;
  family_label?: string;
  model_label?: string;
  model_badge?: string;
  latent_arch?: string;
  decode_vaes?: string[];
  variant: string;
  display_name: string;
  tasks: string[];
  capabilities: string[];
  guidance_modes: string[];
  backend_params: string[];
  samplers: Sampler[];
  schedulers: Scheduler[];
  default_steps: number;
  default_cfg: number;
  default_negative_prompt?: string | null;
  refine_defaults?: RefineDefaults | null;
  minimum_cfg?: number | null;
  fixed_steps?: number | null;
  sampling_profile?: string;
  default_sampler: Sampler;
  default_scheduler: Scheduler;
  composer?: ModelComposerPolicy;
  max_references?: Record<string, number>;
  output_alpha?: boolean;
  edit_modes?: string[];
  edit_mask?: boolean;
  edit_preserve_unedited?: boolean;
  render_stages?: string[];
  lora_families?: string[];
  lora_formats: string[];
  sizes?: SizePresetOption[];
  resolution: {
    multiple: number;
    max_dimension: number;
    max_pixels: number;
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
  max_references: number;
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
}

export interface ComposerOptions {
  sizes: SizePresetOption[];
  models: string[];
  model_backends?: Record<string, ModelBackend>;
  workflows?: StudioWorkflowDefinition[];
  prompt_styles?: PromptStyleOption[];
  program_preview?: boolean;
  decode_vaes?: string[];
  lora_collections: LoraCollection[];
  visual_relay_modes: ComposerChoiceOption<VisualRelayMode>[];
  visual_relay_presets?: {
    source: VisualRelayPresetOption[];
    target: VisualRelayPresetOption[];
  };
  identity_edit: {
    available: boolean;
    sizes: SizePresetOption[];
    max_upload_bytes: number;
  };
  style_reference?: {
    available: boolean;
    min_images: number;
    max_images: number;
    max_upload_bytes: number;
  };
  structure_control?: {
    available: boolean;
    compatible_models: string[];
    modes?: Array<
      ComposerChoiceOption<StructureControlMode> & {
        compatible_models: string[];
      }
    >;
    types: Array<ComposerChoiceOption<StructureControlType>>;
    default_type: StructureControlType;
    default_mode?: StructureControlMode;
    default_strength: number;
    min_strength: number;
    max_strength: number;
    max_upload_bytes: number;
  };
  enhancement?: {
    presets: Array<{
      id: string;
      revision: number;
      label: string;
      description: string;
      sizes?: SizePresetOption[];
      settings: EnhancementSettings;
    }>;
    refinement_models?: string[];
    upscale_models: string[];
    refiner_models?: string[];
    blend_presets?: Array<{
      id: string;
      label: string;
      description: string;
      upscale_model: string;
      refiner_model: string | null;
    }>;
    upscale_model_options?: Array<{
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
  };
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
  params: {
    seed: number | string;
    performance_mode?: PerformanceMode;
    acceleration_mode?: AccelerationMode;
    variation_mode?: VariationMode;
    moss_workflow?: MossWorkflow;
    workflow?: string;
    width: number;
    height: number;
    steps: number;
    model: string;
    decode_vae?: string;
    vae_degrid?: boolean;
    negative_prompt: string;
    negative_guidance_strength: number;
    negative_guidance_steps: number;
    cfg: number;
    sampler: Sampler;
    scheduler: Scheduler;
    anatomy_review: boolean;
    final_cleanup?: boolean;
    final_cleanup_strength?: number;
    restoration_mode?: RestorationMode;
    restoration_strength?: number;
    tonal_balance: boolean;
    prompt_style?: string;
    prompt_prefix?: string;
    visual_relay_mode: VisualRelayMode;
    visual_relay_source_prefix?: string;
    visual_relay_target_prefix?: string;
    loras: LoraSelection[];
  };
  enhancement?: EnhancementSettings;
  output: {
    subdir: string;
    format: OutputFormat;
    root: string;
  };
  options: ComposerOptions;
}

export interface RecipeSettings {
  params: {
    seed: number | bigint | "random";
    performance_mode?: PerformanceMode;
    acceleration_mode?: AccelerationMode;
    variation_mode?: VariationMode;
    moss_workflow?: MossWorkflow;
    workflow?: string;
    width: number;
    height: number;
    steps: number;
    model: string;
    decode_vae?: string;
    vae_degrid?: boolean;
    negative_prompt: string;
    negative_guidance_strength: number;
    negative_guidance_steps: number;
    cfg: number;
    sampler: Sampler;
    scheduler: Scheduler;
    anatomy_review: boolean;
    final_cleanup?: boolean;
    final_cleanup_strength?: number;
    restoration_mode?: RestorationMode;
    restoration_strength?: number;
    tonal_balance: boolean;
    prompt_style?: string;
    prompt_prefix?: string;
    visual_relay_mode: VisualRelayMode;
    visual_relay_source_prefix?: string;
    visual_relay_target_prefix?: string;
    loras: LoraSelection[];
  };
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
  enhancement?: EnhancementSettings;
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

export interface ImageUrls {
  image: string;
  thumbnail: string;
  generation_data: string;
}

export type ImageOrigin = "source" | "job" | "idle";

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
  /** Omitted by older servers. */
  total?: number;
  /** Marked images across the whole catalog; omitted by older servers. */
  favorites?: number;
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

export interface ImageDescriptionResponse {
  description: string;
  image: {
    width: number;
    height: number;
  };
  model: string;
}

export type LabelVerdict = "defect" | "clean" | "skip";

export interface LabelRecord {
  path: string;
  verdict: LabelVerdict;
  note: string;
  labelled_at: string;
  thumbnail: string;
}

export interface LabelSummary {
  defect: number;
  clean: number;
  skip: number;
  total: number;
}

/** A batch image is a catalog record plus any verdict already recorded. */
export interface LabelCandidate extends ImageRecord {
  verdict: LabelVerdict | null;
}

export interface LabelBatchResponse {
  images: LabelCandidate[];
  remaining: number;
  total: number;
  summary: LabelSummary;
}

export interface LabelsResponse {
  labels: LabelRecord[];
  summary: LabelSummary;
}

export interface LabelSaveResponse {
  saved: number;
  captured: number;
  summary: LabelSummary;
}

export type GenerationData = Record<string, unknown>;

export type StreamState = "connecting" | "live" | "reconnecting" | "offline";

export interface JobEvent {
  event: JobState | "cancelled" | "cleared";
  job?: Job;
  cleared?: number;
  comparison_ids?: string[];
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
  canonical_sampling: {
    sampler: Sampler;
    scheduler: Scheduler;
    steps: number;
  };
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
  category: ComparisonCategory;
  suite: ComparisonSuite;
  protocol?: ComparisonSuite;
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
  review_summary?: ComparisonReviewSummary;
  created_at: string;
  case_count: number;
  job_count: number;
  progress: ComparisonProgress;
}

export interface ComparisonRun
  extends Omit<ComparisonRunSummary, "case_count" | "job_count"> {
  schema: 1 | 2;
  cases: ComparisonCase[];
  review?: ComparisonReview;
}

export interface ComparisonPlanVariant
  extends Omit<ComparisonVariant, "state" | "job" | "image"> {}

export interface ComparisonPlanCase
  extends Omit<ComparisonCase, "variants"> {
  variants: ComparisonPlanVariant[];
}

export interface ComparisonPlan
  extends Omit<ComparisonRun, "progress" | "cases" | "review"> {
  fingerprint: string;
  cases: ComparisonPlanCase[];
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
    max_configurations?: number;
    max_renders: number;
    max_pixels: number;
    max_sweep_strengths: number;
    max_sweep_batches: number;
    max_suite_seed_batches?: number;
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
  sampling_presets?: Array<{
    id: string;
    label: string;
    native_label: string;
    description: string;
    native_description: string;
    sampler: Sampler;
    scheduler: Scheduler;
    size: 1024 | 2048;
  }>;
  review?: {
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
  options: ComparisonOptions;
  runs: ComparisonRunSummary[];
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
      seed_batches?: 1 | 2 | 3 | 4;
      strict_attribution?: boolean;
      template_id: string;
    } & (
      | {
          configurations: ComparisonConfigurationSubmission[];
          base_model?: never;
          base_loras?: never;
          target_model?: never;
          target_loras?: never;
        }
      | {
          configurations?: never;
          base_model: string;
          base_loras?: Array<{
            id: string;
            strength: number;
          }>;
          target_model?: string;
          target_loras?: Array<{
            id: string;
            strength: number;
          }>;
        }
    )
  | {
      kind: "sweep";
      base_model: string;
      base_loras?: Array<{
        id: string;
        strength: number;
      }>;
      target_model?: never;
      target_loras?: never;
      configurations?: never;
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
