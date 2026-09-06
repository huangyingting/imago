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

export type Sampler = "er_sde" | "euler" | "euler_ancestral";
export type Scheduler = "beta" | "normal" | "sgm_uniform" | "simple";

export interface LoraSelection {
  name: string;
  strength: number;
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
  output?: {
    subdir: string;
  };
}

export interface JobRequestParams
  extends Omit<JobSubmitParams, "seed"> {
  seed?: number | string;
}

export interface JobRequest {
  prompt: string;
  params?: JobRequestParams;
  output?: {
    subdir: string;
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
  output: {
    subdir: string;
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
}

export interface GenerationDefaults {
  params: {
    seed: number;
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
  output: {
    subdir: string;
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
  output: {
    subdir: string;
  };
}

export interface GenerationTemplateDraft extends GenerationTemplateSettings {
  name: string;
  description: string;
  prompt: string;
}

export interface GenerationTemplate
  extends Omit<GenerationTemplateDraft, "params"> {
  id: string;
  params: Omit<GenerationTemplateSettings["params"], "seed"> & {
    seed: number | string;
  };
  created_at: string;
  updated_at: string;
}

export interface GenerationTemplatesResponse {
  templates: GenerationTemplate[];
  total: number;
}

export interface GenerationTemplateResponse {
  template: GenerationTemplate;
}

export interface AppliedGenerationDefaults extends GenerationDefaults {
  backup: string;
}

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
