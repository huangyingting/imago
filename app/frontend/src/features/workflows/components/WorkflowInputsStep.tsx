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
    <section className="flex flex-col gap-4.5">
      <div className="surface-row surface-row--between surface-row--wrap workflow-stage__head items-start gap-3">
        <div>
          <h2 className="m-0 text-lg text-ink">{templateTitle(selectedTemplate, locale)}</h2>
          <p className="mt-1 mx-0 mb-0 text-sm text-muted">{templateDescription(selectedTemplate, locale)}</p>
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

      <div className="grid grid-cols-[repeat(auto-fit,minmax(320px,1fr))] gap-3.5">
        {selectedTemplate.slots.map((slot) => {
          const boundIds = slotBindings[slot.key] ?? [];
          const canAddMore = slot.multiple
            ? boundIds.length < slot.max_items
            : boundIds.length === 0;
          const isUploading = uploadingSlot === slot.key;
          const displaySlotLabel = slotLabel(slot, locale);
          const displaySlotDesc = slotDescription(slot, locale);
          return (
            <div key={slot.key} className="surface-card gap-3 p-4">
              <div className="workflow-slot-card__head flex items-start justify-between gap-2.5">
                <div>
                  <h3 className="m-0 text-base text-ink flex items-center gap-2">
                    {displaySlotLabel}
                    <span
                      className={`badge min-h-0 py-px px-[7px] border-transparent ${slot.required ? "badge--accent is-required" : "badge--neutral"}`}
                    >
                      {slot.required ? t("Required") : t("Optional")}
                    </span>
                  </h3>
                  {displaySlotDesc && (
                    <p className="mt-1 mx-0 mb-0 text-xs text-muted">
                      {displaySlotDesc}
                    </p>
                  )}
                </div>
                <span className="u-mono-meta whitespace-nowrap">
                  {boundIds.length} / {slot.max_items}
                </span>
              </div>

              {boundIds.length > 0 && (
                <div className="grid grid-cols-[repeat(auto-fill,minmax(76px,1fr))] gap-2">
                  {boundIds.map((refId, index) => (
                    <div key={`${refId}-${index}`} className="workflow-thumb relative aspect-square rounded-sm overflow-hidden border border-line bg-surface-2">
                      <img
                        className="media-cover"
                        src={referenceThumbnailUrl(refId)}
                        alt={`${displaySlotLabel} ${index + 1}`}
                      />
                      <span className="media-pill left-1 top-1 absolute py-px px-[5px] rounded-xs border-0 font-mono">
                        {index + 1}
                      </span>
                      <button
                        type="button"
                        className="media-btn media-btn--sm border-0 right-1 top-1 absolute"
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
                className={`bg-surface-2 border justify-between gap-2.5 flex-wrap py-3 px-3.5 cursor-default ${!canAddMore ? "is-full" : ""}`}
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
                <label className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer flex-1">
                  <input
                    type="file"
                    className="hidden"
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
                <div className="grid grid-cols-[repeat(auto-fill,minmax(56px,1fr))] gap-1.5 pt-2 border-t border-t-line">
                  {recentReferences.slice(0, 12).map((ref) => (
                    <Tooltip key={ref.id} label={ref.id} placement="top">
                      <button
                        type="button"
                        className="workflow-recent-picker__item p-0 border border-line rounded-xs overflow-hidden aspect-square bg-surface-2 cursor-pointer"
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
        <div className="surface-card p-4 gap-2.5 workflow-variables-panel border-accent-line">
          <div className="surface-row surface-row--between surface-row--wrap items-start gap-3">
            <div>
              <h3 className="m-0 text-base text-ink">{t("Template options")}</h3>
              <p className="mt-1 mx-0 mb-0 text-xs text-muted">
                {t(
                  "Customize the prompt variables applied across every generated shot.",
                )}
              </p>
            </div>
          </div>
          <div className="grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-3">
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
                  className="field gap-1 text-xs text-ink-soft workflow-variable-field"
                >
                  <span className="surface-row surface-row--between workflow-variable-field__label">
                    <span>{varLabel}</span>
                    <span
                      className={`badge min-h-0 py-px px-[7px] border-transparent ${variable.required ? "badge--accent is-required" : "badge--neutral"}`}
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
                    <small className="text-2xs text-muted leading-[1.4] [&_code]:font-mono [&_code]:text-step-0">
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
        <div className="surface-card p-4 gap-2.5">
          <div className="surface-row surface-row--between surface-row--wrap items-start gap-3">
            <div>
              <h3 className="m-0 text-base text-ink">{t("Prompt file")}</h3>
              <p className="mt-1 mx-0 mb-0 text-xs text-muted">
                {t(
                  "One prompt per line. Lines starting with # are ignored. Click a reference chip to insert it.",
                )}
              </p>
            </div>
            <label className="button button--secondary button--small">
              <FileText size={14} aria-hidden="true" />
              <span>{t("Import .txt file")}</span>
              <input
                type="file"
                className="hidden"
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
              <span className="text-xs text-muted">
                {t("Insert token:")}
              </span>
              {Array.from({ length: totalUploadedRefs }, (_, idx) => {
                const token = `{{ref${idx + 1}}}`;
                return (
                  <button
                    key={token}
                    type="button"
                    className="chip chip--sm chip--accent chip--mono min-h-0 py-[3px] px-2 rounded-xs"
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
                    className="chip chip--sm chip--accent chip--mono min-h-0 py-[3px] px-2 rounded-xs"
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
            className="field-control workflow-prompt-textarea text-sm leading-[1.5]"
            rows={7}
            value={promptText}
            onChange={(event) => setPromptText(event.target.value)}
            placeholder={t(
              "# One scene per line\nEditorial portrait of the person in {{ref1}}, golden hour park...\nStudio headshot of {{ref1}} wearing tailored jacket...",
            )}
          />
          <p className="mt-1 mx-0 mb-0 text-xs text-muted">
            {t("{count} prompt lines ready", { count: promptLineCount })}
          </p>
        </div>
      )}

      {selectedTemplate.execution_mode === "per_image" && (
        <details
          className="surface-card gap-2.5 py-3 px-3.5"
          open={
            !selectedTemplate.default_prompt && !activeRefMode?.default_prompt
          }
        >
          <summary className="cursor-pointer text-sm font-medium text-ink-soft select-none">
            <span>{t("Advanced: customize batch edit prompt")}</span>
          </summary>
          <div className="flex flex-col gap-2 mt-2.5">
            <p className="text-muted text-sm">
              {activeRefMode?.default_prompt
                ? t(
                    "Optional note — this edit runs on each uploaded photo without one.",
                  )
                : t(
                    "Applied to every uploaded photo. Use {{source}} to refer to each photo.",
                  )}
            </p>
            <textarea
              className="field-control workflow-prompt-textarea text-sm leading-[1.5]"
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

      <footer className="flex items-center justify-between flex-wrap gap-2.5 pt-3 border-t border-t-line">
        <button
          type="button"
          className="button button--secondary"
          onClick={() => setStep(1)}
        >
          <ArrowLeft size={15} aria-hidden="true" />
          <span>{t("Previous step")}</span>
        </button>
        <div className="flex items-center flex-wrap gap-2.5 ml-auto">
          {validationIssues.length > 0 && (
            <span className="text-xs text-hot">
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
