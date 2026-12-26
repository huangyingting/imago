/** Cross-view workspace intents and live catalog update contracts. */

export interface GalleryFocus {
  /** Absolute path reported by the job that produced the image. */
  path: string;
  /** Distinguishes repeat requests for the same path. */
  token: number;
}

export interface GalleryUpdate {
  /** Distinguishes each live catalog mutation. */
  token: number;
  /** True while this mutation still needs a catalog refresh. */
  pending: boolean;
  /** False when reconnect recovery requires an authoritative first page. */
  preserveTail: boolean;
  /** Image IDs deleted in this or another browser tab. */
  deletedIds: string[];
}

export interface EditLaunch {
  imageId?: string;
  sessionId?: string;
  token: number;
}

export interface WorkflowFocus {
  runId: string;
  token: number;
}

export interface WorkflowStagedImages {
  imageIds: string[];
  token: number;
}

/** A request to open one comparison run, e.g. from a job notification. */
export interface ComparisonFocus {
  runId: string;
  token: number;
}
