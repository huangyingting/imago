import {
  ArrowLeft,
  ArrowRight,
  Brush,
  FileText,
  ImagePlus,
  Images,
  Play,
  Upload,
  X,
} from "lucide-react";

import { ImageQualityNotice } from "../../../components/ImageQualityNotice";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
import { Dropzone, Notice } from "../../../components/ui";
import type { WorkflowTemplate } from "../../../types/api";
import {
  referenceThumbnailUrl,
  slotDescription,
  slotLabel,
  templateDescription,
  templateTitle,
  variableDescription,
  variableLabel,
  variableOptionLabel,
  variablePlaceholder,
} from "../domain";
import type { WorkflowWizardState } from "./useWorkflowWizard";

/** Step 2: bind the template's photos, prompts and variables. */
export function InputsStep({ wizard, template: selectedTemplate }: { wizard: WorkflowWizardState; template: WorkflowTemplate }) {
  const {
    recentReferences,
    locale,
    t,
    setStep,
    slotBindings,
    referenceQualityById,
    variableValues,
    setVariableValues,
    uploadingSlot,
    uploadError,
    pickerSlot,
    setPickerSlot,
    setGalleryPickerSlot,
    setMaskPainterSlot,
    promptText,
    setPromptText,
    perImagePrompt,
    setPerImagePrompt,
    promptTextareaRef,
    activeRefMode,
    validationIssues,
    handleUploadFiles,
    handleAttachExisting,
    handleRemoveRef,
    handleImportPromptFile,
    insertTokenIntoPrompt,
    totalUploadedRefs,
    promptLineCount,
    selectedModel,
    estimatedItems,
    submitting,
    submitError,
    handleLaunch,
  } = wizard;
  return (
    <section className="workflow-stage">
      <div className="surface-row surface-row--between surface-row--wrap workflow-stage__head">
        <div>
          <h2>{templateTitle(selectedTemplate, locale)}</h2>
          <p>{templateDescription(selectedTemplate, locale)}</p>
        </div>
        <button
          type="button"
          className="button button--secondary button--small"
          onClick={() => setStep(1)}
        >
          <ArrowLeft size={14} aria-hidden="true" />
          <span>{t("Change template")}</span>
        </button>
      </div>

      {uploadError && (
        <Notice tone="danger" compact role="alert">
          {uploadError}
        </Notice>
      )}

      <div className="workflow-slots-grid">
        {selectedTemplate.slots.map((slot) => {
          const boundIds = slotBindings[slot.key] ?? [];
          const canAddMore = slot.multiple
            ? boundIds.length < slot.max_items
            : boundIds.length === 0;
          const isUploading = uploadingSlot === slot.key;
          const displaySlotLabel = slotLabel(slot, locale);
          const displaySlotDesc = slotDescription(slot, locale);
          return (
            <div key={slot.key} className="surface-card workflow-slot-card">
              <div className="workflow-slot-card__head">
                <div>
                  <h3>
                    {displaySlotLabel}
                    <span
                      className={`badge workflow-slot-req ${slot.required ? "badge--accent is-required" : "badge--neutral"}`}
                    >
                      {slot.required ? t("Required") : t("Optional")}
                    </span>
                  </h3>
                  {displaySlotDesc && (
                    <p className="workflow-slot-card__desc">
                      {displaySlotDesc}
                    </p>
                  )}
                </div>
                <span className="u-mono-meta workflow-slot-count">
                  {boundIds.length} / {slot.max_items}
                </span>
              </div>

              {boundIds.length > 0 && (
                <div className="workflow-thumb-grid">
                  {boundIds.map((refId, index) => (
                    <div key={`${refId}-${index}`} className="workflow-thumb">
                      <img
                        className="media-cover"
                        src={referenceThumbnailUrl(refId)}
                        alt={`${displaySlotLabel} ${index + 1}`}
                      />
                      <span className="media-pill workflow-thumb__index">
                        {index + 1}
                      </span>
                      <button
                        type="button"
                        className="media-btn media-btn--sm workflow-thumb__remove"
                        aria-label={t("Remove photo")}
                        onClick={() => handleRemoveRef(slot.key, index)}
                      >
                        <X size={12} aria-hidden="true" />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              {boundIds.map((refId, index) => {
                const quality = referenceQualityById[refId];
                if (!quality || quality.warnings.length === 0) return null;
                return (
                  <ImageQualityNotice
                    key={`quality-${refId}-${index}`}
                    quality={quality}
                    compact
                    label={boundIds.length > 1 ? `#${index + 1}` : undefined}
                  />
                );
              })}

              <Dropzone
                compact
                className={`workflow-dropzone ${!canAddMore ? "is-full" : ""}`}
                onDragOver={(event) => {
                  event.preventDefault();
                }}
                onDrop={(event) => {
                  event.preventDefault();
                  if (event.dataTransfer.files?.length) {
                    void handleUploadFiles(slot, event.dataTransfer.files);
                  }
                }}
              >
                <label className="workflow-dropzone__trigger">
                  <input
                    type="file"
                    accept="image/*"
                    multiple={slot.multiple}
                    disabled={isUploading}
                    onChange={(event) => {
                      if (event.target.files?.length) {
                        void handleUploadFiles(slot, event.target.files);
                        event.target.value = "";
                      }
                    }}
                  />
                  <Upload size={16} aria-hidden="true" />
                  <span>
                    {isUploading
                      ? t("Uploading…")
                      : slot.multiple
                        ? t("Drop photos here or click to upload")
                        : boundIds.length > 0
                          ? t("Replace photo")
                          : t("Drop a photo here or click to upload")}
                  </span>
                </label>
                <div className="surface-row surface-row--wrap surface-row--tight workflow-dropzone__buttons">
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    onClick={() => setGalleryPickerSlot(slot)}
                  >
                    <Images size={14} aria-hidden="true" />
                    <span>{t("From Gallery")}</span>
                  </button>
                  {slot.mask && (
                    <button
                      type="button"
                      className="button button--secondary button--small"
                      onClick={() => setMaskPainterSlot(slot)}
                    >
                      <Brush size={14} aria-hidden="true" />
                      <span>{t("Paint mask")}</span>
                    </button>
                  )}
                  {recentReferences.length > 0 && (
                    <button
                      type="button"
                      className="button button--secondary button--small"
                      onClick={() =>
                        setPickerSlot((cur) =>
                          cur === slot.key ? null : slot.key,
                        )
                      }
                    >
                      <ImagePlus size={14} aria-hidden="true" />
                      <span>{t("Pick recent")}</span>
                    </button>
                  )}
                </div>
              </Dropzone>

              {pickerSlot === slot.key && recentReferences.length > 0 && (
                <div className="workflow-recent-picker">
                  {recentReferences.slice(0, 12).map((ref) => (
                    <Tooltip key={ref.id} label={ref.id} placement="top">
                      <button
                        type="button"
                        className="workflow-recent-picker__item"
                        onClick={() => handleAttachExisting(slot, ref.id)}
                      >
                        <img
                          className="media-cover"
                          src={ref.thumbnail_url || referenceThumbnailUrl(ref.id)}
                          alt={ref.id}
                        />
                      </button>
                    </Tooltip>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {(selectedTemplate.variables?.length ?? 0) > 0 && (
        <div className="surface-card workflow-prompt-panel workflow-variables-panel">
          <div className="surface-row surface-row--between surface-row--wrap workflow-prompt-panel__head">
            <div>
              <h3>{t("Template options")}</h3>
              <p>
                {t(
                  "Customize the prompt variables applied across every generated shot.",
                )}
              </p>
            </div>
          </div>
          <div className="workflow-variables-grid">
            {(selectedTemplate.variables ?? []).map((variable) => {
              const currentValue =
                variableValues[variable.key] ?? variable.default ?? "";
              const varLabel = variableLabel(variable, locale);
              const varDesc = variableDescription(variable, locale);
              const varPlaceholder = variablePlaceholder(variable, locale);
              const isChoice =
                variable.kind === "select" &&
                (variable.options?.length ?? 0) > 0;
              return (
                <div
                  key={variable.key}
                  className="field workflow-field workflow-variable-field"
                >
                  <span className="surface-row surface-row--between workflow-variable-field__label">
                    <span>{varLabel}</span>
                    <span
                      className={`badge workflow-slot-req ${variable.required ? "badge--accent is-required" : "badge--neutral"}`}
                    >
                      {variable.required ? t("Required") : t("Optional")}
                    </span>
                  </span>
                  {isChoice ? (
                    <Select
                      compact
                      ariaLabel={varLabel}
                      value={currentValue}
                      options={(variable.options ?? []).map((opt) => ({
                        value: opt.value,
                        label: variableOptionLabel(opt, locale),
                      }))}
                      onChange={(next) =>
                        setVariableValues((prev) => ({
                          ...prev,
                          [variable.key]: next,
                        }))
                      }
                    />
                  ) : (
                    <input
                      type="text"
                      aria-label={varLabel}
                      value={currentValue}
                      placeholder={varPlaceholder || ""}
                      onChange={(event) =>
                        setVariableValues((prev) => ({
                          ...prev,
                          [variable.key]: event.target.value,
                        }))
                      }
                    />
                  )}
                  {varDesc && (
                    <small className="workflow-variable-field__desc">
                      {varDesc}
                    </small>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {selectedTemplate.execution_mode === "prompt_file" && (
        <div className="surface-card workflow-prompt-panel">
          <div className="surface-row surface-row--between surface-row--wrap workflow-prompt-panel__head">
            <div>
              <h3>{t("Prompt file")}</h3>
              <p>
                {t(
                  "One prompt per line. Lines starting with # are ignored. Click a reference chip to insert it.",
                )}
              </p>
            </div>
            <label className="button button--secondary button--small workflow-file-button">
              <FileText size={14} aria-hidden="true" />
              <span>{t("Import .txt file")}</span>
              <input
                type="file"
                accept=".txt,.prompt,text/plain"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) {
                    void handleImportPromptFile(file);
                    event.target.value = "";
                  }
                }}
              />
            </label>
          </div>

          {(totalUploadedRefs > 0 ||
            (selectedTemplate.variables?.length ?? 0) > 0) && (
            <div className="surface-row surface-row--wrap surface-row--tight workflow-token-bar">
              <span className="workflow-token-bar__label">
                {t("Insert token:")}
              </span>
              {Array.from({ length: totalUploadedRefs }, (_, idx) => {
                const token = `{{ref${idx + 1}}}`;
                return (
                  <button
                    key={token}
                    type="button"
                    className="chip chip--sm chip--accent chip--mono workflow-token-chip"
                    onClick={() => insertTokenIntoPrompt(token)}
                  >
                    {token}
                  </button>
                );
              })}
              {(selectedTemplate.variables ?? []).map((variable) => {
                const token = `{{${variable.key}}}`;
                return (
                  <button
                    key={token}
                    type="button"
                    className="chip chip--sm chip--accent chip--mono workflow-token-chip"
                    onClick={() => insertTokenIntoPrompt(token)}
                  >
                    {token}
                  </button>
                );
              })}
            </div>
          )}

          <textarea
            ref={promptTextareaRef}
            className="field-control workflow-prompt-textarea"
            rows={7}
            value={promptText}
            onChange={(event) => setPromptText(event.target.value)}
            placeholder={t(
              "# One scene per line\nEditorial portrait of the person in {{ref1}}, golden hour park...\nStudio headshot of {{ref1}} wearing tailored jacket...",
            )}
          />
          <p className="workflow-prompt-panel__count">
            {t("{count} prompt lines ready", { count: promptLineCount })}
          </p>
        </div>
      )}

      {selectedTemplate.execution_mode === "per_image" && (
        <details
          className="surface-card workflow-prompt-panel workflow-prompt-details"
          open={
            !selectedTemplate.default_prompt && !activeRefMode?.default_prompt
          }
        >
          <summary className="workflow-prompt-details__summary">
            <span>{t("Advanced: customize batch edit prompt")}</span>
          </summary>
          <div className="workflow-prompt-details__body">
            <p className="workflow-muted">
              {activeRefMode?.default_prompt
                ? t(
                    "Optional note — this edit runs on each uploaded photo without one.",
                  )
                : t(
                    "Applied to every uploaded photo. Use {{source}} to refer to each photo.",
                  )}
            </p>
            <textarea
              className="field-control workflow-prompt-textarea"
              rows={3}
              value={perImagePrompt}
              onChange={(event) => setPerImagePrompt(event.target.value)}
              placeholder={t("Describe the edit to run on each photo…")}
            />
          </div>
        </details>
      )}

      {submitError && (
        <Notice tone="danger" compact role="alert">
          {submitError}
        </Notice>
      )}

      <footer className="workflow-stage__foot">
        <button
          type="button"
          className="button button--secondary"
          onClick={() => setStep(1)}
        >
          <ArrowLeft size={15} aria-hidden="true" />
          <span>{t("Previous step")}</span>
        </button>
        <div className="workflow-stage__next">
          {validationIssues.length > 0 && (
            <span className="workflow-stage__hint">
              {t("Missing: {items}", {
                items: validationIssues.join(", "),
              })}
            </span>
          )}
          {validationIssues.length === 0 &&
            selectedModel &&
            estimatedItems > 0 && (
              <button
                type="button"
                className="button button--secondary"
                disabled={submitting || uploadingSlot !== null}
                onClick={() => void handleLaunch()}
              >
                <Play size={14} aria-hidden="true" />
                <span>
                  {submitting
                    ? t("Launching…")
                    : t("Quick run ({count})", { count: estimatedItems })}
                </span>
              </button>
            )}
          <button
            type="button"
            className="button button--primary"
            disabled={validationIssues.length > 0 || uploadingSlot !== null}
            onClick={() => setStep(3)}
          >
            <span>{t("Review & configure")}</span>
            <ArrowRight size={15} aria-hidden="true" />
          </button>
        </div>
      </footer>
    </section>
  );
}
