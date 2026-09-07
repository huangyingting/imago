export type ViewId = "studio" | "gallery" | "label";

export type JobState = "queued" | "running" | "succeeded" | "failed";

export interface StatusQueue {
  total?: number;
  completed?: number;
  pending?: number;
  queued?: number;
  running?: number;
  [key: string]: unknown;
}

export interface ServiceStatus {
  mode: string;
  state: string;
  ready: boolean;
  uptime_seconds: number;
  stage: string | null;
  current: Record<string, unknown> | null;
  queue: StatusQueue | null;
  last_error: string | null;
  last_outputs: string[];
}

export interface HealthResponse {
  status: string;
  ready: boolean;
}

export type Sampler = "er_sde" | "euler" | "euler_ancestral" | "heunpp2";
export type Scheduler = "beta" | "normal" | "sgm_uniform" | "simple";
export type OutputFormat = "png" | "jpg" | "webp";

export interface LoraSelection {
  name: string;
  strength: number;
  triggers: string[];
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
}

export interface JobSubmitParams {
  seed?: number | bigint | "random";
  width?: number;
  height?: number;
  steps?: number;
  model?: string;
  negative_prompt?: string;
  negative_guidance_strength?: number;
  negative_guidance_steps?: number;
  cfg?: number;
  sampler?: Sampler;
  scheduler?: Scheduler;
  anatomy_review?: boolean;
  loras?: LoraSelection[];
}

export interface JobSubmission {
  prompt: string;
  params?: JobSubmitParams;
  enhancement?: EnhancementSettings;
  identity?: {
    subject: string;
    scene?: string;
  };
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
  params?: JobRequestParams;
  enhancement?: EnhancementSettings;
  identity?: {
    subject: string;
    scene?: string;
  };
  output?: {
    subdir: string;
    format?: OutputFormat;
  };
}

export interface EffectiveJob {
  params: {
    seed: number | string;
    width: number;
    height: number;
    steps: number;
    model: string;
    negative_prompt: string;
    negative_guidance_strength: number;
    negative_guidance_steps: number;
    cfg: number;
    sampler: Sampler;
    scheduler: Scheduler;
    anatomy_review: boolean;
    loras: LoraSelection[];
  };
  enhancement?: EnhancementSettings;
  output: {
    subdir: string;
    format?: OutputFormat;
  };
}

export interface Job {
  id: string;
  state: JobState;
  request: JobRequest;
  attempts: number;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  result: {
    paths: string[];
  } | null;
  error: string | null;
  url: string;
  effective?: EffectiveJob;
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

/** What this deployment can actually offer, read from its model library. */
export interface ComposerOptions {
  sizes: SizePresetOption[];
  models: string[];
  loras: string[];
  lora_collections?: LoraCollection[];
  identity_edit: {
    available: boolean;
    sizes: SizePresetOption[];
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
    upscale_models: string[];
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
  prompt: string;
  params: {
    seed: number | string;
    width: number;
    height: number;
    steps: number;
    model: string;
    negative_prompt: string;
    negative_guidance_strength: number;
    negative_guidance_steps: number;
    cfg: number;
    sampler: Sampler;
    scheduler: Scheduler;
    anatomy_review: boolean;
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

export interface GenerationTemplateSettings {
  params: {
    seed: number | bigint | "random";
    width: number;
    height: number;
    steps: number;
    model: string;
    negative_prompt: string;
    negative_guidance_strength: number;
    negative_guidance_steps: number;
    cfg: number;
    sampler: Sampler;
    scheduler: Scheduler;
    anatomy_review: boolean;
    loras: LoraSelection[];
  };
  enhancement: EnhancementSettings;
  output: {
    subdir: string;
    format?: OutputFormat;
  };
}

export interface GenerationTemplateDraft extends GenerationTemplateSettings {
  name: string;
  description: string;
  prompt: string;
}

export interface DefaultRecipeDraft extends GenerationTemplateSettings {
  prompt: string;
}

export interface GenerationTemplate
  extends Omit<GenerationTemplateDraft, "params" | "enhancement"> {
  id: string;
  enhancement?: EnhancementSettings;
  params: Omit<GenerationTemplateSettings["params"], "seed"> & {
    seed: number | string;
  };
  created_at: string;
  updated_at: string;
}

export interface GenerationTemplatesResponse {
  templates: GenerationTemplate[];
  total: number;
  default_recipe_id: string;
}

export interface GenerationTemplateResponse {
  template: GenerationTemplate;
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

export type ImageOrigin = "source" | "job";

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
  counts?: JobCounts;
}

export interface ImagesEvent {
  outputs: string[];
  count: number;
  deleted?: string[];
}
