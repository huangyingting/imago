import { AlertCircle, ArrowRight, Copy, Download, Pencil, Sparkles, Star, Trash2 } from "lucide-react";

import { Tooltip } from "../../../components/Tooltip";
import { Badge, Button, IconButton } from "../../../components/ui";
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
      className={`surface-card gap-1.5 p-2.5 ${unavailable ? "opacity-[0.72]" : "surface-card--interactive"}`}
    >
      {template.preview && (
        <TemplatePreviewMedia preview={template.preview} title={title} />
      )}
      <div className="surface-row surface-row--wrap surface-row--tight workflow-card__top">
        <Badge tone="accent">
          {serviceLabel(categoryLabel, locale, t)}
        </Badge>
        {shotsSummary ? (
          <Tooltip label={shotsSummary} placement="top">
            <Badge tone="neutral" tabIndex={0}>
              {modeBadgeText(template, t)}
            </Badge>
          </Tooltip>
        ) : (
          <Badge tone="neutral">
            {modeBadgeText(template, t)}
          </Badge>
        )}
        {!template.builtin && (
          <Badge tone="amber">
            {t("Custom")}
          </Badge>
        )}
        {onToggleFavorite && (
          <IconButton
            label={isFavorite ? t("Unpin template") : t("Pin template")}
            tooltipPlacement="top"
            active={isFavorite}
            className={`workflow-card__favorite ml-auto ${isFavorite ? "text-amber" : "text-ink-soft"}`}
            aria-pressed={isFavorite}
            onClick={onToggleFavorite}
          >
            <Star
              size={14}
              fill={isFavorite ? "currentColor" : "none"}
              aria-hidden="true"
            />
          </IconButton>
        )}
      </div>

      <h3 className="workflow-card__title m-0 text-base font-semibold text-ink">{title}</h3>
      <Tooltip label={description} placement="top">
        <p className="line-clamp-2 m-0 text-xs text-ink-soft leading-[1.45] overflow-hidden flex-1">{description}</p>
      </Tooltip>
      {shotsSummary && (
        <Tooltip label={shotsSummary} placement="top">
          <p
            className="u-truncate m-0 text-muted text-2xs leading-[1.4]"
            aria-label={t("Included shots")}
            tabIndex={0}
          >
            {shotsSummary}
          </p>
        </Tooltip>
      )}

      <div className="surface-row surface-row--wrap surface-row--tight workflow-card__slots">
        {template.slots.map((slot) => (
          <Badge
            key={slot.key}
            tone={slot.required ? "accent" : "neutral"}
          >
            {slotLabel(slot, locale)}
            {slot.multiple ? ` (1–${slot.max_items})` : ""}
          </Badge>
        ))}
      </div>

      <div className="text-xs">
        {unavailable ? (
          <span className="inline-flex items-center gap-[5px] text-hot">
            <AlertCircle size={13} aria-hidden="true" />
            {t("No compatible model installed")}
          </span>
        ) : (
          <span className="inline-flex items-center gap-[5px] text-teal">
            <Sparkles size={13} aria-hidden="true" />
            {template.recommended_model
              ? modelDisplayName(template.recommended_model, modelBackends)
              : t("{count} compatible models", {
                  count: eligibleCount,
                })}
          </span>
        )}
      </div>

      <div className="surface-row surface-row--between pt-1.5 border-t border-t-line">
        <Button
          variant="primary"
          size="small"
          disabled={unavailable || busy}
          onClick={onUse}
        >
          <span>
            {busy ? t("Loading…") : t("Use template")}
          </span>
          <ArrowRight size={14} aria-hidden="true" />
        </Button>

        <div className="surface-row flex-none gap-1">
          <IconButton
            label={t("Export template JSON")}
            tooltipPlacement="top"
            onClick={onExport}
          >
            <Download size={14} aria-hidden="true" />
          </IconButton>
          <IconButton
            label={t("Duplicate as custom")}
            tooltipPlacement="top"
            onClick={onDuplicate}
          >
            <Copy size={14} aria-hidden="true" />
          </IconButton>
          {!template.builtin && (
            <>
              <IconButton
                label={t("Edit template")}
                tooltipPlacement="top"
                onClick={onEdit}
              >
                <Pencil size={14} aria-hidden="true" />
              </IconButton>
              {confirmingDelete ? (
                <Button
                  variant="danger"
                  size="small"
                  onClick={onDelete}
                >
                  {t("Confirm delete")}
                </Button>
              ) : (
                <IconButton
                  label={t("Delete template")}
                  tooltipPlacement="top"
                  onClick={onAskDelete}
                >
                  <Trash2 size={14} aria-hidden="true" />
                </IconButton>
              )}
            </>
          )}
        </div>
      </div>
    </article>
  );
}
