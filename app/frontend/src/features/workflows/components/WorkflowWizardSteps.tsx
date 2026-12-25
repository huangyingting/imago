import {
  ArrowLeft,
  ArrowRight,
  Brush,
  FileJson2,
  FileText,
  ImagePlus,
  Images,
  Play,
  Plus,
  RotateCcw,
  Upload,
  X,
} from "lucide-react";

import { ImageQualityNotice } from "../../../components/ImageQualityNotice";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
import { serviceLabel } from "../../../i18n";
import type { WorkflowSeedStrategy, WorkflowTemplate } from "../../../types/api";
import {
  modelDisplayName,
  referenceThumbnailUrl,
  shotLabel,
  slotDescription,
  slotLabel,
  templateDescription,
  templateTitle,
  variableDescription,
  variableLabel,
  variableOptionLabel,
  variablePlaceholder,
} from "../domain";
import { ShotAspectSelect } from "./ShotAspectSelect";

import type { WorkflowWizardState } from "./useWorkflowWizard";
import { editResolutionSelectOptions } from "../../../components/EditResolutionOptions";
import { stepPolicy } from "../../../lib/generation/capabilities";

/** Step 1: choose a template from the catalog. */
export function TemplateStep({ wizard }: { wizard: WorkflowWizardState }) {
  const {
    categories,
    stagedImageIds,
    onClearStagedImages,
    onCreateTemplate,
    onImportTemplate,
    locale,
    t,
    categoryFilter,
    setCategoryFilter,
    favoriteCount,
    searchQuery,
    setSearchQuery,
    handleImportTemplateFile,
    filteredTemplates,
    availableTemplates,
    unavailableTemplates,
    renderTemplateCard,
  } = wizard;
  return (
    <section className="workflow-catalog">
      <div className="workflow-catalog__bar">
        <div
          className="workflow-category-pills"
          role="tablist"
          aria-label={t("Template categories")}
        >
          {[
            { id: "all" as const, label: t("All templates") },
            ...(favoriteCount > 0 || categoryFilter === "favorites"
              ? [
                  {
                    id: "favorites" as const,
                    label: t("Favorites ({count})", { count: favoriteCount }),
                  },
                ]
              : []),
            ...categories.map((cat) => ({
              id: cat.id,
              label: serviceLabel(cat.label, locale, t),
            })),
          ].map((cat) => (
            <button
              key={cat.id}
              type="button"
              role="tab"
              aria-selected={categoryFilter === cat.id}
              className={`workflow-pill ${categoryFilter === cat.id ? "is-active" : ""}`}
              onClick={() => setCategoryFilter(cat.id)}
            >
              {cat.label}
            </button>
          ))}
        </div>
        <div className="workflow-catalog__actions">
          <input
            type="search"
            className="workflow-search"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder={t("Search templates…")}
            aria-label={t("Search templates…")}
          />
          {onImportTemplate && (
            <label className="button button--secondary workflow-file-button">
              <FileJson2 size={15} aria-hidden="true" />
              <span>{t("Import JSON")}</span>
              <input
                type="file"
                accept=".json,application/json"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) {
                    void handleImportTemplateFile(file);
                    event.target.value = "";
                  }
                }}
              />
            </label>
          )}
          <button
            type="button"
            className="button button--primary"
            onClick={onCreateTemplate}
          >
            <Plus size={15} aria-hidden="true" />
            <span>{t("New template")}</span>
          </button>
        </div>
      </div>

      {stagedImageIds.length > 0 && (
        <div className="workflow-staged-banner">
          <div className="workflow-staged-banner__text">
            <Images size={15} aria-hidden="true" />
            <span>
              {t(
                "{count} photo(s) selected from Gallery — pick a template below to auto-fill them.",
                { count: stagedImageIds.length },
              )}
            </span>
          </div>
          {onClearStagedImages && (
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={onClearStagedImages}
            >
              {t("Clear")}
            </button>
          )}
        </div>
      )}

      {filteredTemplates.length === 0 ? (
        <div className="workflow-empty">
          <p>{t("No templates match your filter.")}</p>
        </div>
      ) : (
        <>
          {availableTemplates.length > 0 && (
            <div className="workflow-card-grid">
              {availableTemplates.map((template) =>
                renderTemplateCard(template),
              )}
            </div>
          )}

          {unavailableTemplates.length > 0 && (
            <details
              className="workflow-unavailable-group"
              open={availableTemplates.length === 0}
            >
              <summary className="workflow-unavailable-group__summary">
                <span>
                  {t("Unavailable templates ({count}) — missing required model", {
                    count: unavailableTemplates.length,
                  })}
                </span>
              </summary>
              <div className="workflow-card-grid">
                {unavailableTemplates.map((template) =>
                  renderTemplateCard(template),
                )}
              </div>
            </details>
          )}
        </>
      )}
    </section>
  );
}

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
      <div className="workflow-stage__head">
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
        <p className="workflow-inline-error" role="alert">
          {uploadError}
        </p>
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
            <div key={slot.key} className="workflow-slot-card">
              <div className="workflow-slot-card__head">
                <div>
                  <h3>
                    {displaySlotLabel}
                    <span
                      className={`workflow-slot-req ${slot.required ? "is-required" : ""}`}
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
                <span className="workflow-slot-count">
                  {boundIds.length} / {slot.max_items}
                </span>
              </div>

              {boundIds.length > 0 && (
                <div className="workflow-thumb-grid">
                  {boundIds.map((refId, index) => (
                    <div key={`${refId}-${index}`} className="workflow-thumb">
                      <img
                        src={referenceThumbnailUrl(refId)}
                        alt={`${displaySlotLabel} ${index + 1}`}
                      />
                      <span className="workflow-thumb__index">
                        {index + 1}
                      </span>
                      <button
                        type="button"
                        className="workflow-thumb__remove"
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

              <div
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
                <div className="workflow-dropzone__buttons">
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
              </div>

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
        <div className="workflow-prompt-panel workflow-variables-panel">
          <div className="workflow-prompt-panel__head">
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
                  className="workflow-field workflow-variable-field"
                >
                  <span className="workflow-variable-field__label">
                    <span>{varLabel}</span>
                    <span
                      className={`workflow-slot-req ${variable.required ? "is-required" : ""}`}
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
        <div className="workflow-prompt-panel">
          <div className="workflow-prompt-panel__head">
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
            <div className="workflow-token-bar">
              <span className="workflow-token-bar__label">
                {t("Insert token:")}
              </span>
              {Array.from({ length: totalUploadedRefs }, (_, idx) => {
                const token = `{{ref${idx + 1}}}`;
                return (
                  <button
                    key={token}
                    type="button"
                    className="workflow-token-chip"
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
                    className="workflow-token-chip"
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
            className="workflow-prompt-textarea"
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
          className="workflow-prompt-panel workflow-prompt-details"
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
              className="workflow-prompt-textarea"
              rows={3}
              value={perImagePrompt}
              onChange={(event) => setPerImagePrompt(event.target.value)}
              placeholder={t("Describe the edit to run on each photo…")}
            />
          </div>
        </details>
      )}

      {submitError && (
        <p className="workflow-inline-error" role="alert">
          {submitError}
        </p>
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

/** Step 3: review the shots and settings, then launch the run. */
export function ReviewStep({ wizard, template: selectedTemplate }: { wizard: WorkflowWizardState; template: WorkflowTemplate }) {
  const {
    modelBackends,
    sizes,
    enhancementPresets,
    outputSide,
    toggleLabels,
    editResolution,
    locale,
    t,
    setStep,
    shots,
    setShots,
    runName,
    setRunName,
    selectedModel,
    setSelectedModel,
    run,
    updateRun,
    preview,
    previewLoading,
    previewError,
    submitting,
    submitError,
    selectedBackend,
    activeRefMode,
    handleLaunch,
    estimatedItems,
  } = wizard;
  // The selected model's published step range; a distilled model fixes it.
  const steps = stepPolicy(selectedBackend);
  return (
    <section className="workflow-review">
      <div className="workflow-review__main">
        <div className="workflow-stage__head">
          <div>
            <h2>{t("Review shots & compiled prompts")}</h2>
            <p>
              {selectedTemplate.execution_mode === "fanout"
                ? t(
                    "Toggle individual shots or customize any prompt before queuing.",
                  )
                : t(
                    "Each row below will be queued as a standard image job using the selected model.",
                  )}
            </p>
          </div>
          <button
            type="button"
            className="button button--secondary button--small"
            onClick={() => setStep(2)}
          >
            <ArrowLeft size={14} aria-hidden="true" />
            <span>{t("Edit inputs")}</span>
          </button>
        </div>

        {previewError && (
          <p className="workflow-inline-error" role="alert">
            {previewError}
          </p>
        )}

        {selectedTemplate.execution_mode === "fanout" ? (
          <div className="workflow-shot-list">
            {shots.length > 1 && (
              <div className="workflow-shot-head-tools">
                <span>
                  {t("{enabled} of {total} shots enabled", {
                    enabled: shots.filter((shot) => shot.enabled).length,
                    total: shots.length,
                  })}
                </span>
                <div className="workflow-shot-head-tools__actions">
                  <button
                    type="button"
                    className="text-button"
                    onClick={() =>
                      setShots((prev) =>
                        prev.map((shot) => ({ ...shot, enabled: true })),
                      )
                    }
                  >
                    {t("Select all")}
                  </button>
                  <button
                    type="button"
                    className="text-button"
                    onClick={() =>
                      setShots((prev) =>
                        prev.map((shot) => ({ ...shot, enabled: false })),
                      )
                    }
                  >
                    {t("Clear all")}
                  </button>
                </div>
              </div>
            )}
            {shots.map((shot, idx) => {
              const compiled = preview?.items.find(
                (item) => item.shot_id === shot.id,
              );
              const originalShot = selectedTemplate.shots.find(
                (item) => item.id === shot.id,
              );
              const promptModified =
                originalShot != null && shot.prompt !== originalShot.prompt;
              const dimsText = compiled?.use_source_size
                ? t("Source size")
                : compiled?.width && compiled?.height
                  ? `${compiled.width}×${compiled.height}`
                  : null;
              return (
                <div
                  key={shot.id}
                  className={`workflow-shot-row ${shot.enabled ? "" : "is-disabled"}`}
                >
                  <div className="workflow-shot-row__head">
                    <label className="workflow-check">
                      <input
                        type="checkbox"
                        checked={shot.enabled}
                        onChange={(event) =>
                          setShots((prev) =>
                            prev.map((item, i) =>
                              i === idx
                                ? { ...item, enabled: event.target.checked }
                                : item,
                            ),
                          )
                        }
                      />
                      <strong>{shotLabel(shot, locale)}</strong>
                    </label>
                    <div className="workflow-shot-row__controls">
                      <ShotAspectSelect
                        shot={shot}
                        disabled={!shot.enabled}
                        allowSourceSize={Boolean(activeRefMode?.source_canvas)}
                        onChange={(next) =>
                          setShots((prev) => prev.map((item, i) => (i === idx ? next : item)))
                        }
                      />
                      {promptModified && originalShot && (
                        <Tooltip label={t("Reset prompt to default")} placement="top">
                          <button
                            type="button"
                            className="icon-button"
                            aria-label={t("Reset prompt to default")}
                            onClick={() =>
                              setShots((prev) =>
                                prev.map((item, i) =>
                                  i === idx
                                    ? { ...item, prompt: originalShot.prompt }
                                    : item,
                                ),
                              )
                            }
                          >
                            <RotateCcw size={13} aria-hidden="true" />
                          </button>
                        </Tooltip>
                      )}
                      {dimsText && (
                        <span className="workflow-shot-row__seed">
                          {dimsText}
                        </span>
                      )}
                      {compiled && (
                        <span className="workflow-shot-row__seed">
                          {t("Seed")} {compiled.seed}
                        </span>
                      )}
                    </div>
                  </div>
                  <textarea
                    rows={2}
                    disabled={!shot.enabled}
                    value={shot.prompt}
                    onChange={(event) =>
                      setShots((prev) =>
                        prev.map((item, i) =>
                          i === idx
                            ? { ...item, prompt: event.target.value }
                            : item,
                        ),
                      )
                    }
                  />
                  {shot.enabled && compiled && (
                    <p className="workflow-shot-row__compiled">
                      <span>{t("Compiled:")}</span> {compiled.prompt}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        ) : (
          <div className="workflow-preview-list">
            {previewLoading && !preview && (
              <p className="workflow-muted">{t("Building job preview…")}</p>
            )}
            {(preview?.items ?? []).map((item) => {
              const dimsText = item.use_source_size
                ? t("Source size")
                : item.width && item.height
                  ? `${item.width}×${item.height}`
                  : null;
              return (
                <div key={item.index} className="workflow-preview-row">
                  {item.source_reference_id && (
                    <img
                      className="workflow-preview-row__thumb"
                      src={referenceThumbnailUrl(item.source_reference_id)}
                      alt={item.label}
                    />
                  )}
                  <div className="workflow-preview-row__body">
                    <div className="workflow-preview-row__head">
                      <strong>
                        #{item.index + 1} · {item.label}
                      </strong>
                      <div className="workflow-shot-row__controls">
                        {dimsText && (
                          <span className="workflow-shot-row__seed">
                            {dimsText}
                          </span>
                        )}
                        <span className="workflow-shot-row__seed">
                          {t("Seed")} {item.seed}
                        </span>
                      </div>
                    </div>
                    <p className="workflow-preview-row__prompt">
                      {item.prompt || t("(Automatic background removal)")}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <aside className="workflow-review__rail">
        <h3>{t("Run settings")}</h3>

        <label className="workflow-field">
          <span>{t("Run name")}</span>
          <input
            type="text"
            value={runName}
            onChange={(event) => setRunName(event.target.value)}
          />
        </label>

        <div className="workflow-field">
          <span>{t("Model")}</span>
          <Select
            compact
            ariaLabel={t("Model")}
            value={selectedModel}
            options={selectedTemplate.eligible_models.map((modelId) => ({
              value: modelId,
              label: modelDisplayName(modelId, modelBackends),
            }))}
            onChange={setSelectedModel}
          />
        </div>

        {activeRefMode &&
          ((activeRefMode.variants?.length ?? 0) > 0 ||
            activeRefMode.strength != null) && (
            <div className="workflow-editor__grid">
              {(activeRefMode.variants?.length ?? 0) > 0 && (
                <div className="workflow-field">
                  <span>{t("Reference variant")}</span>
                  <Select
                    compact
                    ariaLabel={t("Reference variant")}
                    value={
                      activeRefMode.variants.includes(run.referenceVariant)
                        ? run.referenceVariant
                        : activeRefMode.variants[0]
                    }
                    options={activeRefMode.variants.map((variant) => ({
                      value: variant,
                      label: activeRefMode.variant_text?.[variant]?.label ?? variant,
                    }))}
                    onChange={(next) => updateRun("referenceVariant", next)}
                  />
                </div>
              )}
              {activeRefMode.strength != null && (
                <label className="workflow-field">
                  <span>{t("Reference strength")}</span>
                  <input
                    type="number"
                    min={activeRefMode.strength[0]}
                    max={activeRefMode.strength[1]}
                    step={0.05}
                    value={run.referenceStrength || "1.0"}
                    onChange={(event) =>
                      updateRun("referenceStrength", event.target.value)
                    }
                  />
                </label>
              )}
            </div>
          )}

        {!activeRefMode?.alpha_output && (
          <div className="workflow-field">
            <span>{t("Output quality mode")}</span>
            <Select
              compact
              ariaLabel={t("Output quality mode")}
              value={run.draft ? "draft" : "final"}
              options={[
                {
                  value: "draft",
                  label: t("Fast base drafts (promote winners to 4K)"),
                },
                { value: "final", label: t("Full 4K final images") },
              ]}
              onChange={(next) => {
                const isDraft = next === "draft";
                updateRun("draft", isDraft);
                if (!isDraft && !run.seedvr2) {
                  updateRun("seedvr2", true);
                }
              }}
            />
          </div>
        )}

        {!activeRefMode?.alpha_output &&
          !run.draft &&
          enhancementPresets.length > 0 && (
            <div className="workflow-field">
              <span>{t("Refinish pipeline")}</span>
              <Select
                compact
                ariaLabel={t("Refinish pipeline")}
                value={run.enhancementPreset}
                options={[
                  { value: "default", label: t("Default 4K") },
                  ...enhancementPresets.map((preset) => ({
                    value: preset.id,
                    label: serviceLabel(preset.label, locale, t),
                  })),
                ]}
                onChange={(next) => updateRun("enhancementPreset", next)}
              />
            </div>
          )}

        {activeRefMode?.source_canvas && (
          <div className="workflow-field">
            <span>{t("Edit working resolution")}</span>
            <Select
              compact
              ariaLabel={t("Edit working resolution")}
              value={run.referenceResolution}
              options={[
                { value: "", label: t("Auto") },
                ...(editResolution
                  ? editResolutionSelectOptions(editResolution, t)
                  : []),
              ]}
              onChange={(next) => updateRun("referenceResolution", next)}
            />
          </div>
        )}

        {activeRefMode?.source_canvas && (
          <label className="workflow-check">
            <input
              type="checkbox"
              checked={run.useSourceSize}
              onChange={(event) => updateRun("useSourceSize", event.target.checked)}
            />
            <span>{t("Match source photo size")}</span>
          </label>
        )}

        {(!activeRefMode?.source_canvas || !run.useSourceSize) && (
          <div className="workflow-size-group">
            {sizes.length > 0 && (
              <div className="workflow-field">
                <span>{t("Canvas preset")}</span>
                <Select
                  compact
                  ariaLabel={t("Canvas preset")}
                  value=""
                  options={[
                    { value: "", label: t("Custom dimensions") },
                    ...sizes.map((preset, index) => ({
                      value: String(index),
                      label: `${serviceLabel(preset.label, locale, t)} (${preset.width}×${preset.height})`,
                    })),
                  ]}
                  onChange={(next) => {
                    const preset = sizes[Number(next)];
                    if (preset) {
                      updateRun("width", String(preset.width));
                      updateRun("height", String(preset.height));
                    }
                  }}
                />
              </div>
            )}
            <div className="workflow-editor__grid">
              <label className="workflow-field">
                <span>{t("Width")}</span>
                <input
                  type="number"
                  min={outputSide?.min}
                  max={outputSide?.max}
                  step={16}
                  value={run.width}
                  onChange={(event) => updateRun("width", event.target.value)}
                />
              </label>
              <label className="workflow-field">
                <span>{t("Height")}</span>
                <input
                  type="number"
                  min={outputSide?.min}
                  max={outputSide?.max}
                  step={16}
                  value={run.height}
                  onChange={(event) => updateRun("height", event.target.value)}
                />
              </label>
            </div>
          </div>
        )}

        <div className="workflow-editor__grid">
          <div className="workflow-field">
            <span>{t("Seed strategy")}</span>
            <Select
              compact
              ariaLabel={t("Seed strategy")}
              value={run.seedStrategy}
              options={[
                { value: "incremental", label: t("Incremental") },
                { value: "random", label: t("Random") },
                { value: "fixed", label: t("Fixed") },
              ]}
              onChange={(next) =>
                updateRun("seedStrategy", next as WorkflowSeedStrategy)
              }
            />
          </div>
          <label className="workflow-field">
            <span>{t("Base seed")}</span>
            <input
              type="number"
              min={0}
              value={run.baseSeed}
              placeholder={t("Auto")}
              onChange={(event) => updateRun("baseSeed", event.target.value)}
            />
          </label>
        </div>

        <label className="workflow-field">
          <span>{t("Sampling steps")}</span>
          <input
            type="number"
            min={steps.minimum}
            max={steps.maximum ?? undefined}
            value={steps.fixedSteps ?? run.steps}
            disabled={steps.fixedSteps !== null}
            placeholder={t("Model default")}
            onChange={(event) => updateRun("steps", event.target.value)}
          />
        </label>

        {(selectedBackend?.backend_params ?? []).length > 0 && (
          <div className="workflow-toggles">
            {(selectedBackend?.backend_params ?? []).map((paramId) => (
              <label key={paramId} className="workflow-check">
                <input
                  type="checkbox"
                  checked={Boolean(run.toggles[paramId])}
                  onChange={(event) =>
                    updateRun("toggles", {
                      ...run.toggles,
                      [paramId]: event.target.checked,
                    })
                  }
                />
                <span>
                  {serviceLabel(toggleLabels[paramId] ?? paramId, locale, t)}
                </span>
              </label>
            ))}
          </div>
        )}

        <div className="workflow-toggles">
          {!run.draft && !activeRefMode?.alpha_output && (
            <label className="workflow-check">
              <input
                type="checkbox"
                checked={run.seedvr2}
                onChange={(event) => updateRun("seedvr2", event.target.checked)}
              />
              <span>{t("SeedVR2 4K upscale")}</span>
            </label>
          )}
          <label className="workflow-check">
            <input
              type="checkbox"
              checked={run.tonalBalance}
              onChange={(event) =>
                updateRun("tonalBalance", event.target.checked)
              }
            />
            <span>{t("Tonal balance")}</span>
          </label>
        </div>

        {submitError && (
          <p className="workflow-inline-error" role="alert">
            {submitError}
          </p>
        )}

        <button
          type="button"
          className="button button--primary workflow-launch-btn"
          disabled={
            submitting ||
            previewLoading ||
            Boolean(previewError) ||
            !selectedModel ||
            (preview?.item_count ?? estimatedItems) === 0
          }
          onClick={handleLaunch}
        >
          <Play size={15} aria-hidden="true" />
          <span>
            {submitting
              ? t("Launching…")
              : t("Launch {count} jobs", {
                  count: preview?.item_count ?? estimatedItems,
                })}
          </span>
        </button>
      </aside>
    </section>
  );
}
