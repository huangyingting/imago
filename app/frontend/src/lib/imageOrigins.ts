import type { MessageKey } from "../i18n";
import type { ImageOrigin } from "../types/api";

/** How an image was made: the first directory of its key in its storage area. */
interface OriginInfo {
  id: ImageOrigin;
  label: MessageKey;
  /** Badge colors on gallery cards and in the image details. */
  tone: string;
}

const ORIGIN_INFO: Record<ImageOrigin, OriginInfo> = {
  create: { id: "create", label: "Create", tone: "bg-accent text-accent-contrast" },
  workflow: { id: "workflow", label: "Workflow", tone: "bg-accent text-accent-contrast" },
  edit: { id: "edit", label: "Chat edit", tone: "bg-accent text-accent-contrast" },
  redraw: { id: "redraw", label: "Region redraw", tone: "bg-accent text-accent-contrast" },
  compare: { id: "compare", label: "Compare", tone: "bg-media/72" },
  batch: { id: "batch", label: "Batch", tone: "bg-media/72" },
  source: { id: "source", label: "Prompt files", tone: "bg-media/72" },
  idle: { id: "idle", label: "Idle", tone: "bg-ink text-paper" },
};

/** The origins the gallery lists, in filter order; comparison results have their own page. */
export const GALLERY_ORIGINS: readonly OriginInfo[] = [
  ORIGIN_INFO.create,
  ORIGIN_INFO.workflow,
  ORIGIN_INFO.edit,
  ORIGIN_INFO.redraw,
  ORIGIN_INFO.batch,
  ORIGIN_INFO.source,
  ORIGIN_INFO.idle,
];

export function originLabel(origin: ImageOrigin): MessageKey {
  return ORIGIN_INFO[origin]?.label ?? "Create";
}

export function originTone(origin: ImageOrigin): string {
  return ORIGIN_INFO[origin]?.tone ?? ORIGIN_INFO.create.tone;
}

export function isGalleryOrigin(value: unknown): value is ImageOrigin {
  return GALLERY_ORIGINS.some((origin) => origin.id === value);
}
