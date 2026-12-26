import {
  ExternalLink,
  MessagesSquare,
  Pencil,
  RotateCcw,
  Sparkles,
} from "lucide-react";

import { Tooltip } from "../../../components/Tooltip";
import { Badge, type BadgeTone, Notice } from "../../../components/ui";
import { useI18n } from "../../../i18n";
import type { WorkflowRunItem, WorkflowRunStatus } from "../../../types/api";
import { referenceThumbnailUrl } from "../domain";

export function statusLabelKey(status: WorkflowRunStatus | string): string {
  switch (status) {
    case "queued":
      return "Queued";
    case "running":
      return "Running";
    case "completed":
    case "succeeded":
      return "Completed";
    case "completed_with_errors":
      return "Partial";
    case "failed":
      return "Failed";
    case "cancelled":
      return "Cancelled";
    default:
      return "Queued";
  }
}

export function statusTone(status: string): BadgeTone {
  switch (status) {
    case "completed":
    case "succeeded":
      return "teal";
    case "running":
      return "accent";
    case "completed_with_errors":
      return "amber";
    case "failed":
      return "danger";
    case "cancelled":
    default:
      return "neutral";
  }
}


interface WorkflowRunOutputGridProps {
  items: WorkflowRunItem[];
  busyKey: string | null;
  canPromote: boolean;
  editingIndex: number | null;
  editingPrompt: string;
  selectedItemIndices: number[];
  onToggleItemSelection: (index: number) => void;
  onOpenLightbox: (item: WorkflowRunItem) => void;
  onStartEdit: (index: number, prompt: string) => void;
  onChangeEditingPrompt: (prompt: string) => void;
  onCancelEdit: () => void;
  onRetry: (index: number, prompt?: string) => void;
  onPromote: (indices: number[], busyKey: string) => void;
  onOpenGallery: (outputPath: string) => void;
  onOpenChatEdit?: (imageId: string) => void;
}

export function WorkflowRunOutputGrid({
  items,
  busyKey,
  canPromote,
  editingIndex,
  editingPrompt,
  selectedItemIndices,
  onToggleItemSelection,
  onOpenLightbox,
  onStartEdit,
  onChangeEditingPrompt,
  onCancelEdit,
  onRetry,
  onPromote,
  onOpenGallery,
  onOpenChatEdit,
}: WorkflowRunOutputGridProps) {
  const { t } = useI18n();
  return (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(250px,1fr))] gap-3.5">
              {items.map((item) => {
                const latestPromoted =
                  item.promoted_jobs && item.promoted_jobs.length > 0
                    ? item.promoted_jobs[item.promoted_jobs.length - 1]
                    : null;
                const promotedOutput =
                  latestPromoted?.state === "succeeded"
                    ? latestPromoted.outputs[0]
                    : undefined;
                const primaryOutput = promotedOutput ?? item.outputs[0];
                const imageUrl =
                  primaryOutput?.image?.urls.thumbnail ??
                  primaryOutput?.image?.urls.image;
                const fullUrl = primaryOutput?.image?.urls.image;
                const retrying = busyKey === `retry:${item.index}`;
                const promotingThis = busyKey === `promote:${item.index}`;
                const canPromoteItem =
                  canPromote &&
                  item.state === "succeeded" &&
                  Boolean(item.draft) &&
                  Boolean(item.job_id) &&
                  latestPromoted?.state !== "queued" &&
                  latestPromoted?.state !== "running";
                const isEditing = editingIndex === item.index;
                const canSelect =
                  item.state === "succeeded" && item.outputs.length > 0;
                const isSelected = selectedItemIndices.includes(item.index);
                return (
                  <article
                    key={item.index}
                    className={`surface-card gap-0 p-0 overflow-hidden ${isSelected ? "is-selected border-accent shadow-[0_0_0_2px_color-mix(in_srgb,var(--accent)_28%,transparent)]" : ""}`}
                  >
                    <div className="relative aspect-[4/5] bg-media">
                      {canSelect && (
                        <label
                          className="workflow-output-card__select top-2 left-2 size-[26px] absolute z-2 inline-flex items-center justify-center rounded-xs border border-line-strong bg-[color-mix(in_srgb,var(--surface)_88%,transparent)] cursor-pointer shadow-md"
                          onClick={(event) => event.stopPropagation()}
                        >
                          <input
                            type="checkbox"
                            className="size-[15px] m-0 accent-accent-fill cursor-pointer"
                            checked={isSelected}
                            aria-label={t("Select {label}", {
                              label: item.label,
                            })}
                            onChange={() => onToggleItemSelection(item.index)}
                          />
                        </label>
                      )}
                      {imageUrl ? (
                        <button
                          type="button"
                          className="workflow-output-card__preview-btn size-full p-0 border-0 bg-transparent cursor-zoom-in block"
                          onClick={() => onOpenLightbox(item)}
                          aria-label={t("Preview {label}", { label: item.label })}
                        >
                          <img className="media-cover" src={imageUrl} alt={item.label} />
                        </button>
                      ) : (
                        <div className="size-full flex items-center justify-center bg-surface-2">
                          <Badge tone={statusTone(item.state)} live={item.state === "running"}>
                            {t(
                              statusLabelKey(item.state) as Parameters<
                                typeof t
                              >[0],
                            )}
                          </Badge>
                        </div>
                      )}
                      {item.source_reference_id && (
                        <Tooltip label={t("Source photo")} placement="top">
                          <img
                            className="media-cover left-2 bottom-2 size-11 absolute rounded-xs border-2 border-media-line-strong shadow-media"
                            src={referenceThumbnailUrl(item.source_reference_id)}
                            alt={t("Source photo")}
                          />
                        </Tooltip>
                      )}
                    </div>

                    <div className="flex flex-col gap-2 p-3 flex-1">
                      <div className="surface-row surface-row--between workflow-output-card__head">
                        <strong className="u-truncate text-sm text-ink">
                          {item.label}
                        </strong>
                        <Badge tone={statusTone(item.state)} live={item.state === "running"}>
                          {t(
                            statusLabelKey(item.state) as Parameters<typeof t>[0],
                          )}
                        </Badge>
                      </div>

                      <div className="flex gap-2.5 font-mono text-2xs text-muted">
                        <span>
                          {t("Seed")} {item.seed}
                        </span>
                        {item.attempts > 1 && (
                          <span>
                            {t("Attempt {count}", { count: item.attempts })}
                          </span>
                        )}
                        {item.draft && !latestPromoted && (
                          <Badge tone="accent">
                            {t("Base draft")}
                          </Badge>
                        )}
                        {latestPromoted && (
                          <Badge
                            tone={
                              latestPromoted.state === "succeeded"
                                ? "teal"
                                : latestPromoted.state === "failed"
                                  ? "danger"
                                  : "accent"
                            }
                            live={latestPromoted.state === "running"}
                          >
                            {latestPromoted.state === "succeeded"
                              ? t("4K Ready")
                              : latestPromoted.state === "running"
                                ? t("4K Upscaling…")
                                : latestPromoted.state === "queued"
                                  ? t("4K Queued")
                                  : t("4K Failed")}
                          </Badge>
                        )}
                      </div>

                      {item.error && (
                        <Notice tone="danger" compact role="alert">
                          {item.error}
                        </Notice>
                      )}

                      {isEditing ? (
                        <div className="surface-stack gap-1.5">
                          <textarea
                            className="field-control field-control--compact"
                            rows={3}
                            value={editingPrompt}
                            onChange={(event) =>
                              onChangeEditingPrompt(event.target.value)
                            }
                          />
                          <div className="flex justify-end gap-1.5">
                            <button
                              type="button"
                              className="button button--secondary button--small"
                              onClick={() => onCancelEdit()}
                            >
                              {t("Cancel")}
                            </button>
                            <button
                              type="button"
                              className="button button--primary button--small"
                              disabled={retrying}
                              onClick={() =>
                                onRetry(item.index, editingPrompt)
                              }
                            >
                              {retrying ? t("Retrying…") : t("Submit retry")}
                            </button>
                          </div>
                        </div>
                      ) : (
                        <p className="line-clamp-3 m-0 text-xs text-ink-soft leading-[1.4] overflow-hidden flex-1">
                          {item.prompt || t("(Automatic background removal)")}
                        </p>
                      )}

                      <div className="flex items-center gap-1.5 flex-wrap pt-1.5 border-t border-t-line">
                        {canPromoteItem && !promotedOutput && (
                          <button
                            type="button"
                            className="button button--primary button--small"
                            disabled={promotingThis}
                            onClick={() =>
                              onPromote(
                                [item.index],
                                `promote:${item.index}`,
                              )
                            }
                          >
                            <Sparkles size={13} aria-hidden="true" />
                            <span>
                              {promotingThis
                                ? t("Queueing 4K…")
                                : t("Finish in 4K")}
                            </span>
                          </button>
                        )}
                        {onOpenChatEdit && primaryOutput?.image?.id && (
                          <Tooltip label={t("Chat edit")} placement="top">
                            <button
                              type="button"
                              className="icon-button"
                              aria-label={t("Chat edit")}
                              onClick={() =>
                                onOpenChatEdit(primaryOutput.image!.id)
                              }
                            >
                              <MessagesSquare size={13} aria-hidden="true" />
                            </button>
                          </Tooltip>
                        )}
                        <button
                          type="button"
                          className="button button--secondary button--small"
                          disabled={retrying || item.state === "running"}
                          onClick={() => onRetry(item.index)}
                        >
                          <RotateCcw size={13} aria-hidden="true" />
                          <span>{retrying ? t("Retrying…") : t("Retry")}</span>
                        </button>
                        <Tooltip label={t("Edit prompt & retry")} placement="top">
                          <button
                            type="button"
                            className="icon-button"
                            aria-label={t("Edit prompt & retry")}
                            disabled={retrying || item.state === "running"}
                            onClick={() => {
                              onStartEdit(item.index, item.prompt);
                            }}
                          >
                            <Pencil size={13} aria-hidden="true" />
                          </button>
                        </Tooltip>
                        {primaryOutput && (
                          <Tooltip label={t("Open in Gallery")} placement="top">
                            <button
                              type="button"
                              className="icon-button"
                              aria-label={t("Open in Gallery")}
                              onClick={() => onOpenGallery(primaryOutput.path)}
                            >
                              <ExternalLink size={13} aria-hidden="true" />
                            </button>
                          </Tooltip>
                        )}
                        {fullUrl && (
                          <a
                            className="button button--secondary button--small"
                            href={fullUrl}
                            target="_blank"
                            rel="noreferrer"
                          >
                            {t("Full size")}
                          </a>
                        )}
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
  );
}
