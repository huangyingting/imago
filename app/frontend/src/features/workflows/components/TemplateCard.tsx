import { AlertCircle, ArrowRight, Copy, Download, Pencil, Sparkles, Star, Trash2 } from "lucide-react";

import { Tooltip } from "../../../components/Tooltip";
import { serviceLabel, useI18n, type Translate } from "../../../i18n";
import type { ModelBackend, WorkflowTemplate } from "../../../types/api";
import { modelDisplayName, shotLabel, slotLabel, templateDescription, templateTitle } from "../domain";
import { TemplatePreviewMedia } from "./TemplatePreviewMedia";

function modeBadgeText(
  template: WorkflowTemplate,
  t: Translate,
): string {
  if (template.execution_mode === "fanout") {
    return t("{count} shots", { count: template.shots.length });
  }
  if (template.execution_mode === "per_image") {
    return t("Per photo");
  }
  return t("Prompt file");
}

/** One template in the workflow gallery: what it takes and makes, and its
 * actions. A custom template asks before it is deleted. */
export function TemplateCard({
  template,
  categoryLabel,
  modelBackends,
  busy,
  confirmingDelete,
  isFavorite = false,
  onToggleFavorite,
  onUse,
  onExport,
  onDuplicate,
  onEdit,
  onAskDelete,
  onDelete,
}: {
  template: WorkflowTemplate;
  categoryLabel: string;
  modelBackends: Record<string, ModelBackend>;
  /** A staged import is loading; templates cannot be used meanwhile. */
  busy: boolean;
  confirmingDelete: boolean;
  isFavorite?: boolean;
  onToggleFavorite?: () => void;
  onUse: () => void;
  onExport: () => void;
  onDuplicate: () => void;
  onEdit: () => void;
  onAskDelete: () => void;
  onDelete: () => void;
}) {
  const { locale, t } = useI18n();
  const eligibleCount = template.eligible_models.length;
  const unavailable = eligibleCount === 0;
  const title = templateTitle(template, locale);
  const description = templateDescription(template, locale);
  const shotsSummary =
    template.execution_mode === "fanout" && template.shots.length > 0
      ? template.shots.map((shot) => shotLabel(shot, locale)).join(" · ")
      : null;
  return (
    <article
      key={template.id}
      className={`workflow-card ${unavailable ? "is-unavailable" : ""}`}
    >
      {template.preview && (
        <TemplatePreviewMedia preview={template.preview} title={title} />
      )}
      <div className="workflow-card__top">
        <span className="workflow-badge">
          {serviceLabel(categoryLabel, locale, t)}
        </span>
        {shotsSummary ? (
          <Tooltip label={shotsSummary} placement="top">
            <span className="workflow-badge workflow-badge--muted" tabIndex={0}>
              {modeBadgeText(template, t)}
            </span>
          </Tooltip>
        ) : (
          <span className="workflow-badge workflow-badge--muted">
            {modeBadgeText(template, t)}
          </span>
        )}
        {!template.builtin && (
          <span className="workflow-badge workflow-badge--custom">
            {t("Custom")}
          </span>
        )}
        {onToggleFavorite && (
          <Tooltip
            label={isFavorite ? t("Unpin template") : t("Pin template")}
            placement="top"
          >
            <button
              type="button"
              className={`icon-button workflow-card__favorite ${isFavorite ? "is-active" : ""}`}
              aria-pressed={isFavorite}
              aria-label={isFavorite ? t("Unpin template") : t("Pin template")}
              onClick={onToggleFavorite}
            >
              <Star
                size={14}
                fill={isFavorite ? "currentColor" : "none"}
                aria-hidden="true"
              />
            </button>
          </Tooltip>
        )}
      </div>

      <h3 className="workflow-card__title">{title}</h3>
      <Tooltip label={description} placement="top">
        <p className="workflow-card__desc">{description}</p>
      </Tooltip>
      {shotsSummary && (
        <Tooltip label={shotsSummary} placement="top">
          <p
            className="workflow-card__shots"
            aria-label={t("Included shots")}
            tabIndex={0}
          >
            {shotsSummary}
          </p>
        </Tooltip>
      )}

      <div className="workflow-card__slots">
        {template.slots.map((slot) => (
          <span
            key={slot.key}
            className={`workflow-slot-chip ${slot.required ? "is-required" : ""}`}
          >
            {slotLabel(slot, locale)}
            {slot.multiple ? ` (1–${slot.max_items})` : ""}
          </span>
        ))}
      </div>

      <div className="workflow-card__meta">
        {unavailable ? (
          <span className="workflow-card__warn">
            <AlertCircle size={13} aria-hidden="true" />
            {t("No compatible model installed")}
          </span>
        ) : (
          <span className="workflow-card__ready">
            <Sparkles size={13} aria-hidden="true" />
            {template.recommended_model
              ? modelDisplayName(template.recommended_model, modelBackends)
              : t("{count} compatible models", {
                  count: eligibleCount,
                })}
          </span>
        )}
      </div>

      <div className="workflow-card__foot">
        <button
          type="button"
          className="button button--primary button--small"
          disabled={unavailable || busy}
          onClick={onUse}
        >
          <span>
            {busy ? t("Loading…") : t("Use template")}
          </span>
          <ArrowRight size={14} aria-hidden="true" />
        </button>

        <div className="workflow-card__icon-actions">
          <Tooltip label={t("Export template JSON")} placement="top">
            <button
              type="button"
              className="icon-button"
              aria-label={t("Export template JSON")}
              onClick={onExport}
            >
              <Download size={14} aria-hidden="true" />
            </button>
          </Tooltip>
          <Tooltip label={t("Duplicate as custom")} placement="top">
            <button
              type="button"
              className="icon-button"
              aria-label={t("Duplicate as custom")}
              onClick={onDuplicate}
            >
              <Copy size={14} aria-hidden="true" />
            </button>
          </Tooltip>
          {!template.builtin && (
            <>
              <Tooltip label={t("Edit template")} placement="top">
                <button
                  type="button"
                  className="icon-button"
                  aria-label={t("Edit template")}
                  onClick={onEdit}
                >
                  <Pencil size={14} aria-hidden="true" />
                </button>
              </Tooltip>
              {confirmingDelete ? (
                <button
                  type="button"
                  className="button button--danger button--small"
                  onClick={onDelete}
                >
                  {t("Confirm delete")}
                </button>
              ) : (
                <Tooltip label={t("Delete template")} placement="top">
                  <button
                    type="button"
                    className="icon-button"
                    aria-label={t("Delete template")}
                    onClick={onAskDelete}
                  >
                    <Trash2 size={14} aria-hidden="true" />
                  </button>
                </Tooltip>
              )}
            </>
          )}
        </div>
      </div>
    </article>
  );
}
