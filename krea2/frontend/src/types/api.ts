export type ViewId = "studio" | "gallery";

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
    sampler: string;
    scheduler: string;
    anatomy_review: boolean;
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
    sampler: string;
    scheduler: string;
    anatomy_review: boolean;
  };
  output: {
    subdir: string;
  };
}

export interface JobResponse {
  job: Job;
}

export interface JobsResponse {
  jobs: Job[];
  counts: JobCounts;
  next_cursor: string | null;
}

export interface ImageUrls {
  image: string;
  thumbnail: string;
  generation_data: string;
}

export interface ImageRecord {
  id: string;
  origin: "source" | "job";
  path: string;
  width: number;
  height: number;
  format: string;
  size: number;
  modified_at: string;
  urls: ImageUrls;
}

export interface ImagesResponse {
  images: ImageRecord[];
  next_cursor: string | null;
}

export type GenerationData = Record<string, unknown>;

export type StreamState = "connecting" | "live" | "reconnecting" | "offline";

export interface JobEvent {
  event: JobState;
  job: Job;
  counts?: JobCounts;
}

export interface ImagesEvent {
  outputs: string[];
  count: number;
}
