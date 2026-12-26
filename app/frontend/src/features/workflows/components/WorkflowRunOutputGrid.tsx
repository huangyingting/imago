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
            <div className="workflow-output-grid">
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
                    className={`surface-card workflow-output-card ${isSelected ? "is-selected" : ""}`}
                  >
                    <div className="workflow-output-card__media">
                      {canSelect && (
                        <label
                          className="workflow-output-card__select"
                          onClick={(event) => event.stopPropagation()}
                        >
                          <input
                            type="checkbox"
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
                          className="workflow-output-card__preview-btn"
                          onClick={() => onOpenLightbox(item)}
                          aria-label={t("Preview {label}", { label: item.label })}
                        >
                          <img className="media-cover" src={imageUrl} alt={item.label} />
                        </button>
                      ) : (
                        <div className="workflow-output-card__placeholder">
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
                            className="media-cover workflow-output-card__source-pip"
                            src={referenceThumbnailUrl(item.source_reference_id)}
                            alt={t("Source photo")}
                          />
                        </Tooltip>
                      )}
                    </div>

                    <div className="workflow-output-card__body">
                      <div className="surface-row surface-row--between workflow-output-card__head">
                        <strong className="u-truncate workflow-output-card__label">
                          {item.label}
                        </strong>
                        <Badge tone={statusTone(item.state)} live={item.state === "running"}>
                          {t(
                            statusLabelKey(item.state) as Parameters<typeof t>[0],
                          )}
                        </Badge>
                      </div>

                      <div className="workflow-output-card__meta">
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
                        <div className="surface-stack workflow-retry-editor">
                          <textarea
                            className="field-control field-control--compact"
                            rows={3}
                            value={editingPrompt}
                            onChange={(event) =>
                              onChangeEditingPrompt(event.target.value)
                            }
                          />
                          <div className="workflow-retry-editor__actions">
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
                        <p className="workflow-output-card__prompt">
                          {item.prompt || t("(Automatic background removal)")}
                        </p>
                      )}

                      <div className="workflow-output-card__actions">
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
