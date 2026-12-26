import {
  Brush,
  ChevronDown,
  ChevronsLeftRight,
  Eraser,
  Eye,
  Hand,
  LoaderCircle,
  MousePointerClick,
  RotateCcw,
  ScanFace,
  Sparkles,
  Trash2,
  Undo2,
  Upload,
  UserCheck,
  Users,
  Wand2,
} from "lucide-react";

import { ImageFileInput } from "../../components/ImageFileInput";
import { SegmentedControl } from "../../components/SegmentedControl";
import { Select } from "../../components/Select";
import { Tooltip } from "../../components/Tooltip";
import { Notice } from "../../components/ui";

import { REGION_COLORS } from "./useRedrawEditor";
import type { RedrawEditorState } from "./useRedrawEditor";

/** The tools above the canvas: brush, eraser, smart click, detection, undo, presets. */
export function RedrawToolbars({ editor }: { editor: RedrawEditorState }) {
  const {
    t,
    capabilities,
    stageMode,
    setStageMode,
    detectThreshold,
    setDetectThreshold,
    detecting,
    detectedRegions,
    selectedRegionIds,
    setSelectedRegionIds,
    tool,
    setTool,
    smartPolarity,
    setSmartPolarity,
    smartPoints,
    setSmartPoints,
    segmenting,
    brushSize,
    setBrushSize,
    peekOriginal,
    setPeekOriginal,
    customMaskDirty,
    setCustomMaskDirty,
    undoCount,
    samBaseRef,
    handleUndo,
    handleClearMask,
    handleInvertMask,
    handleDetect,
    toggleRegionSelected,
  } = editor;
  return (
    <div className="redraw-editor__toolbars">
      <div className="redraw-editor__detect-bar">
        <span className="u-eyebrow redraw-editor__group-label">{t("Auto-detect")}</span>
        <div className="redraw-editor__detect-group">
          <button
            type="button"
            className="button button--ghost button--compact redraw-editor__detect-btn"
            disabled={detecting || capabilities?.detector_available === false}
            aria-busy={detecting}
            onClick={() => void handleDetect(["face", "hand"])}
          >
            {detecting ? (
              <LoaderCircle size={13} className="spin" aria-hidden="true" />
            ) : (
              <ScanFace size={13} aria-hidden="true" />
            )}
            <span>{t("Faces & hands")}</span>
          </button>
          <button
            type="button"
            className="button button--ghost button--compact redraw-editor__detect-btn"
            disabled={detecting || capabilities?.detector_available === false}
            onClick={() => void handleDetect(["face"])}
          >
            <span>{t("Faces")}</span>
          </button>
          <button
            type="button"
            className="button button--ghost button--compact redraw-editor__detect-btn"
            disabled={detecting || capabilities?.detector_available === false}
            onClick={() => void handleDetect(["hand"])}
          >
            <Hand size={13} aria-hidden="true" />
            <span>{t("Hands")}</span>
          </button>
          <button
            type="button"
            className="button button--ghost button--compact redraw-editor__detect-btn"
            disabled={detecting || capabilities?.detector_available === false}
            onClick={() => void handleDetect(["person"])}
          >
            <Users size={13} aria-hidden="true" />
            <span>{t("People")}</span>
          </button>
        </div>

        <label className="redraw-editor__inline-slider">
          <span className="u-eyebrow redraw-editor__inline-label">{t("Threshold")}</span>
          <input
            type="range"
            className="slider"
            min={0.25}
            max={0.85}
            step={0.05}
            value={detectThreshold}
            aria-label={t("Detection threshold")}
            onChange={(event) => setDetectThreshold(Number(event.target.value))}
          />
          <span className="redraw-editor__inline-readout">
            {Math.round(detectThreshold * 100)}%
          </span>
        </label>
      </div>

      <div className="redraw-editor__draw-bar">
        <SegmentedControl
          className="segmented--tight redraw-editor__tools"
          ariaLabel={t("Mask tools")}
          value={tool}
          onChange={(next) => {
            setTool(next);
            setStageMode("edit");
          }}
          options={[
            {
              id: "smart",
              disabled: capabilities?.segmenter_available === false,
              label: (
                <>
                  <MousePointerClick size={13} aria-hidden="true" />
                  <span>{t("Smart click")}</span>
                </>
              ),
            },
            {
              id: "brush",
              label: (
                <>
                  <Brush size={13} aria-hidden="true" />
                  <span>{t("Brush")}</span>
                </>
              ),
            },
            {
              id: "eraser",
              label: (
                <>
                  <Eraser size={13} aria-hidden="true" />
                  <span>{t("Eraser")}</span>
                </>
              ),
            },
          ]}
        />

        {tool === "smart" ? (
          <div className="surface-row surface-row--wrap surface-row--tight redraw-editor__smart-opts">
            <SegmentedControl
              className="segmented--tight"
              ariaLabel={t("Smart click")}
              value={smartPolarity}
              onChange={setSmartPolarity}
              options={[
                { id: 1, label: t("+ Include") },
                { id: 0, label: t("− Exclude") },
              ]}
            />
            {smartPoints.length > 0 && (
              <button
                type="button"
                className="button button--secondary button--small redraw-editor__lock-btn"
                onClick={() => {
                  samBaseRef.current = null;
                  setSmartPoints([]);
                }}
              >
                {t("Lock selection")}
              </button>
            )}
            {segmenting && <LoaderCircle size={14} className="spin" aria-hidden="true" />}
          </div>
        ) : (
          <label className="redraw-editor__inline-slider redraw-editor__inline-slider--brush">
            <span className="u-eyebrow redraw-editor__inline-label">{t("Brush size")}</span>
            <input
              type="range"
              className="slider"
              min={8}
              max={160}
              step={2}
              value={brushSize}
              aria-label={t("Brush size")}
              onChange={(event) => setBrushSize(Number(event.target.value))}
            />
            <span className="redraw-editor__inline-readout">{brushSize}px</span>
          </label>
        )}

        <div className="redraw-editor__mask-actions">
          <Tooltip label={t("Undo")} placement="bottom">
            <button
              type="button"
              className="icon-button icon-button--quiet icon-button--sm"
              disabled={undoCount === 0}
              aria-label={t("Undo")}
              onClick={handleUndo}
            >
              <Undo2 size={15} aria-hidden="true" />
            </button>
          </Tooltip>
          <Tooltip label={t("Invert")} placement="bottom">
            <button
              type="button"
              className="icon-button icon-button--quiet icon-button--sm"
              aria-label={t("Invert")}
              onClick={handleInvertMask}
            >
              <RotateCcw size={15} aria-hidden="true" />
            </button>
          </Tooltip>
          <Tooltip label={t("Clear")} placement="bottom">
            <button
              type="button"
              className="icon-button icon-button--quiet icon-button--sm icon-button--danger"
              aria-label={t("Clear")}
              onClick={handleClearMask}
            >
              <Trash2 size={15} aria-hidden="true" />
            </button>
          </Tooltip>
          <span className="redraw-editor__divider" aria-hidden="true" />
          <Tooltip label={t("Peek original")} placement="bottom">
            <button
              type="button"
              className={`icon-button icon-button--quiet icon-button--sm icon-button--soft ${
                peekOriginal ? "is-active" : ""
              }`}
              aria-label={t("Peek original")}
              aria-pressed={peekOriginal}
              onClick={() => setPeekOriginal((prev) => !prev)}
            >
              <Eye size={15} aria-hidden="true" />
            </button>
          </Tooltip>
        </div>
      </div>

      {detectedRegions.length > 0 && stageMode === "edit" && (
        <div className="redraw-editor__chips" aria-label={t("Detected regions")}>
          {detectedRegions.map((region) => {
            const checked = !customMaskDirty && selectedRegionIds.has(region.id);
            return (
              <button
                key={region.id}
                type="button"
                className={`chip chip--sm chip--surface redraw-editor__chip ${checked ? "is-selected" : ""}`}
                aria-pressed={checked}
                onClick={() => toggleRegionSelected(region.id)}
              >
                <span
                  className="redraw-editor__chip-dot"
                  style={{ background: REGION_COLORS[region.label] ?? "#38bdf8" }}
                />
                <span>{region.id}</span>
                <span className="redraw-editor__chip-score">
                  {Math.round(region.score * 100)}%
                </span>
              </button>
            );
          })}
          <button
            type="button"
            className="chip chip--sm chip--surface redraw-editor__chip redraw-editor__chip--action"
            onClick={() => {
              setCustomMaskDirty(false);
              setSelectedRegionIds(new Set(detectedRegions.map((r) => r.id)));
            }}
          >
            {t("Select all")}
          </button>
        </div>
      )}
    </div>
  );
}

/** The canvas: the image with its mask or regions, or the before/after comparison. */
export function RedrawStage({ editor }: { editor: RedrawEditorState }) {
  const {
    t,
    steps,
    stageMode,
    compareSplit,
    setCompareSplit,
    tool,
    displayCanvasRef,
    canvasSize,
    activeStep,
    handleCanvasPointerDown,
    handleCanvasPointerMove,
    handleCanvasPointerUp,
    handleCanvasContextMenu,
    compareDraggingRef,
    updateCompareFromPointer,
  } = editor;
  return (
    <div className="redraw-editor__stage scroll-thin">
      {stageMode === "compare" && activeStep.previewId ? (
        <div className="redraw-editor__compare">
          <div
            className="redraw-editor__compare-frame"
            onPointerDown={(event) => {
              compareDraggingRef.current = true;
              event.currentTarget.setPointerCapture(event.pointerId);
              updateCompareFromPointer(event);
            }}
            onPointerMove={(event) => {
              if (!compareDraggingRef.current) return;
              updateCompareFromPointer(event);
            }}
            onPointerUp={(event) => {
              compareDraggingRef.current = false;
              if (event.currentTarget.hasPointerCapture(event.pointerId)) {
                event.currentTarget.releasePointerCapture(event.pointerId);
              }
            }}
            onPointerCancel={() => {
              compareDraggingRef.current = false;
            }}
          >
            <img
              className="redraw-editor__compare-img"
              src={steps[0].previewUrl}
              alt={t("Original image")}
              draggable={false}
            />
            <div
              className="redraw-editor__compare-after"
              style={{ clipPath: `inset(0 ${100 - compareSplit}% 0 0)` }}
            >
              <img
                className="redraw-editor__compare-img"
                src={activeStep.previewUrl}
                alt={activeStep.label}
                draggable={false}
              />
            </div>
            <div
              className="redraw-editor__compare-divider"
              style={{ left: `${compareSplit}%` }}
            >
              <span className="redraw-editor__compare-handle" aria-hidden="true">
                <ChevronsLeftRight size={13} />
              </span>
            </div>
            <span className="media-pill redraw-editor__compare-badge redraw-editor__compare-badge--left">
              {activeStep.label}
            </span>
            <span className="media-pill redraw-editor__compare-badge redraw-editor__compare-badge--right">
              {t("Original image")}
            </span>
          </div>
          <label className="redraw-editor__compare-slider">
            <span className="u-eyebrow redraw-editor__inline-label">{t("Compare split")}</span>
            <input
              type="range"
              className="slider"
              min={0}
              max={100}
              value={compareSplit}
              aria-label={t("Compare split")}
              onChange={(event) => setCompareSplit(Number(event.target.value))}
            />
            <span className="redraw-editor__inline-readout">{compareSplit}%</span>
          </label>
        </div>
      ) : (
        <canvas
          ref={displayCanvasRef}
          width={canvasSize.width}
          height={canvasSize.height}
          className={`redraw-editor__canvas redraw-editor__canvas--${tool}`}
          onPointerDown={handleCanvasPointerDown}
          onPointerMove={handleCanvasPointerMove}
          onPointerUp={handleCanvasPointerUp}
          onPointerCancel={handleCanvasPointerUp}
          onContextMenu={handleCanvasContextMenu}
        />
      )}
    </div>
  );
}

/** The redraw steps, each selectable. */
export function RedrawHistory({ editor }: { editor: RedrawEditorState }) {
  const {
    steps,
    activeStepIndex,
    setActiveStepIndex,
    setStageMode,
    selectionStatusText,
  } = editor;
  return (
    <div className="redraw-editor__history">
      <div className="surface-row surface-row--wrap surface-row--tight redraw-editor__history-steps" role="list">
        {steps.map((step, index) => (
          <button
            key={step.id}
            type="button"
            className={`button button--secondary button--compact redraw-editor__step ${
              index === activeStepIndex ? "is-active" : ""
            }`}
            onClick={() => {
              setActiveStepIndex(index);
              setStageMode(step.previewId ? "compare" : "edit");
            }}
          >
            <span>{step.label}</span>
            {step.totalMs ? (
              <span className="redraw-editor__step-meta">
                {(step.totalMs / 1000).toFixed(1)}s
              </span>
            ) : null}
          </button>
        ))}
      </div>
      <span className="redraw-editor__status-note">{selectionStatusText}</span>
    </div>
  );
}

/** The settings and the redraw action. */
export function RedrawInspector({ editor }: { editor: RedrawEditorState }) {
  const {
    t,
    capabilities,
    capabilitiesError,
    references,
    customMaskDirty,
    mode,
    setMode,
    model,
    setModel,
    prompt,
    setPrompt,
    identityReferenceId,
    setIdentityReferenceId,
    uploadingRef,
    showAdvanced,
    setShowAdvanced,
    denoise,
    setDenoise,
    stepsCount,
    setStepsCount,
    guideSize,
    setGuideSize,
    dilatePx,
    setDilatePx,
    featherPx,
    setFeatherPx,
    colorMatch,
    setColorMatch,
    seedInput,
    setSeedInput,
    redrawing,
    refUploadInputRef,
    modelsForMode,
    selectedDetectedRegions,
    canRedraw,
    applyPreset,
    handleReferenceUpload,
    handleRedraw,
    modelOptions,
    cropSizeOptions,
  } = editor;
  return (
    <aside className="redraw-editor__inspector">
      <div className="redraw-editor__inspector-scroll scroll-thin">
        {capabilitiesError && (
          <Notice tone="danger" compact role="alert">
            {capabilitiesError}
          </Notice>
        )}

        <section className="redraw-editor__section">
          <span className="u-eyebrow redraw-editor__section-title">{t("Quick presets")}</span>
          <div className="redraw-editor__presets">
            <button
              type="button"
              className="button button--secondary button--compact redraw-editor__preset-btn"
              onClick={() => applyPreset("face-detail")}
            >
              <ScanFace size={14} aria-hidden="true" />
              <span>{t("Fix face")}</span>
            </button>
            <button
              type="button"
              className="button button--secondary button--compact redraw-editor__preset-btn"
              onClick={() => applyPreset("fix-hand")}
            >
              <Hand size={14} aria-hidden="true" />
              <span>{t("Fix hand")}</span>
            </button>
            <button
              type="button"
              className="button button--secondary button--compact redraw-editor__preset-btn"
              onClick={() => applyPreset("face-rescue")}
            >
              <UserCheck size={14} aria-hidden="true" />
              <span>{t("Face rescue")}</span>
            </button>
            <button
              type="button"
              className="button button--secondary button--compact redraw-editor__preset-btn"
              onClick={() => applyPreset("clean-edit")}
            >
              <Wand2 size={14} aria-hidden="true" />
              <span>{t("Clean / edit")}</span>
            </button>
          </div>
        </section>

        <section className="redraw-editor__section">
          <span className="u-eyebrow redraw-editor__section-title">{t("Redraw mode")}</span>
          <SegmentedControl
            className="redraw-editor__modes"
            ariaLabel={t("Redraw mode")}
            options={(
              [
                { id: "refine", label: t("Detail refine") },
                { id: "edit", label: t("Semantic edit") },
                { id: "identity", label: t("Identity rescue") },
              ] as const
            ).map((item) => ({
              ...item,
              disabled: !capabilities?.models.some((m) => m.modes.includes(item.id)),
            }))}
            value={mode}
            onChange={setMode}
          />
        </section>

        <section className="redraw-editor__section">
          <label className="u-eyebrow redraw-editor__section-title" htmlFor="redraw-model-select">
            {t("Model")}
          </label>
          <Select
            id="redraw-model-select"
            value={model}
            options={modelOptions}
            compact
            showHintInTrigger
            disabled={modelsForMode.length === 0}
            ariaLabel={t("Model")}
            onChange={(nextId) => {
              setModel(nextId);
              const found = modelsForMode.find((m) => m.model === nextId);
              if (found) {
                setStepsCount(mode === "refine" ? found.refine_steps : found.default_steps);
                if (mode === "refine") setDenoise(found.refine_denoise);
              }
            }}
          />
        </section>

        {(mode === "identity" || mode === "edit") && (
          <section className="redraw-editor__section">
            <div className="surface-row surface-row--between redraw-editor__row">
              <span className="u-eyebrow redraw-editor__section-title">
                {mode === "identity"
                  ? t("Reference face (required)")
                  : t("Reference image (optional)")}
              </span>
              <button
                type="button"
                className="button button--secondary button--small redraw-editor__upload-btn"
                disabled={uploadingRef}
                onClick={() => refUploadInputRef.current?.click()}
              >
                {uploadingRef ? (
                  <LoaderCircle size={13} className="spin" aria-hidden="true" />
                ) : (
                  <Upload size={13} aria-hidden="true" />
                )}
                <span>{t("Upload")}</span>
              </button>
              <ImageFileInput
                ref={refUploadInputRef}
                hidden
                className=""
                onFiles={(files) => void handleReferenceUpload(files[0])}
              />
            </div>
            {references.length > 0 ? (
              <div className="redraw-editor__ref-grid">
                {mode === "edit" && (
                  <button
                    type="button"
                    className={`redraw-editor__ref-none ${
                      !identityReferenceId ? "is-selected" : ""
                    }`}
                    onClick={() => setIdentityReferenceId("")}
                  >
                    {t("No reference")}
                  </button>
                )}
                {references.slice(0, 8).map((ref) => (
                  <button
                    key={ref.id}
                    type="button"
                    className={`redraw-editor__ref-thumb ${
                      identityReferenceId === ref.id ? "is-selected" : ""
                    }`}
                    aria-pressed={identityReferenceId === ref.id}
                    onClick={() => setIdentityReferenceId(ref.id)}
                  >
                    <img className="media-cover" src={ref.url} alt="" />
                  </button>
                ))}
              </div>
            ) : (
              <p className="redraw-editor__hint">
                {t("Upload a clear portrait photo to preserve facial identity.")}
              </p>
            )}
          </section>
        )}

        <section className="redraw-editor__section">
          <label className="u-eyebrow redraw-editor__section-title" htmlFor="redraw-prompt-input">
            {t("Region prompt")}
          </label>
          <div className="field">
            <textarea
              id="redraw-prompt-input"
              className="redraw-editor__textarea scroll-thin"
              rows={4}
              value={prompt}
              placeholder={t(
                "Describe the desired face, hand, or local repair details…",
              )}
              onChange={(event) => setPrompt(event.target.value)}
            />
          </div>
        </section>

        {mode === "refine" && (
          <section className="redraw-editor__section">
            <div className="surface-row surface-row--between redraw-editor__row">
              <label className="u-eyebrow redraw-editor__section-title" htmlFor="redraw-denoise">
                {t("Denoise strength")}
              </label>
              <span className="badge badge--neutral badge--mono redraw-editor__value">{denoise.toFixed(2)}</span>
            </div>
            <input
              id="redraw-denoise"
              type="range"
              className="slider"
              min={0.1}
              max={0.95}
              step={0.05}
              value={denoise}
              onChange={(event) => setDenoise(Number(event.target.value))}
            />
          </section>
        )}

        <section className="redraw-editor__section redraw-editor__section--disclosure">
          <button
            type="button"
            className="studio-disclosure__toggle u-eyebrow redraw-editor__accordion"
            aria-expanded={showAdvanced}
            onClick={() => setShowAdvanced((prev) => !prev)}
          >
            <span>{t("Redraw parameters")}</span>
            <ChevronDown size={14} aria-hidden="true" />
          </button>

          {showAdvanced && (
            <div className="studio-disclosure__content redraw-editor__advanced">
              <div className="redraw-editor__param-row">
                <label htmlFor="redraw-crop-size">{t("Crop size")}</label>
                <Select
                  id="redraw-crop-size"
                  value={String(guideSize)}
                  options={cropSizeOptions}
                  compact
                  ariaLabel={t("Crop size")}
                  onChange={(next) => setGuideSize(Number(next))}
                />
              </div>
              <div className="redraw-editor__param-row">
                <label htmlFor="redraw-steps">{t("Steps")}</label>
                <input
                  id="redraw-steps"
                  type="number"
                  className="field-control field-control--compact field-control--mono redraw-editor__compact-input"
                  min={1}
                  max={60}
                  value={stepsCount}
                  onChange={(event) =>
                    setStepsCount(Math.max(1, Math.min(60, Number(event.target.value) || 1)))
                  }
                />
              </div>
              <div className="redraw-editor__param-row">
                <label htmlFor="redraw-dilate">{t("Mask expand (px)")}</label>
                <input
                  id="redraw-dilate"
                  type="number"
                  className="field-control field-control--compact field-control--mono redraw-editor__compact-input"
                  min={0}
                  max={48}
                  value={dilatePx}
                  onChange={(event) =>
                    setDilatePx(Math.max(0, Math.min(48, Number(event.target.value) || 0)))
                  }
                />
              </div>
              <div className="redraw-editor__param-row">
                <label htmlFor="redraw-feather">{t("Feather blur (px)")}</label>
                <input
                  id="redraw-feather"
                  type="number"
                  className="field-control field-control--compact field-control--mono redraw-editor__compact-input"
                  min={0}
                  max={48}
                  value={featherPx}
                  onChange={(event) =>
                    setFeatherPx(Math.max(0, Math.min(48, Number(event.target.value) || 0)))
                  }
                />
              </div>
              <div className="redraw-editor__param-row">
                <label htmlFor="redraw-seed">{t("Seed (optional)")}</label>
                <input
                  id="redraw-seed"
                  type="text"
                  inputMode="numeric"
                  className="field-control field-control--compact field-control--mono redraw-editor__compact-input"
                  placeholder={t("Random")}
                  value={seedInput}
                  onChange={(event) => setSeedInput(event.target.value)}
                />
              </div>

              <label className="field__switch redraw-editor__switch">
                <input
                  type="checkbox"
                  checked={colorMatch}
                  onChange={(event) => setColorMatch(event.target.checked)}
                />
                <span>{t("Color match boundary")}</span>
              </label>
            </div>
          )}
        </section>
      </div>

      <div className="redraw-editor__cta">
        <button
          type="button"
          className="button button--primary redraw-editor__run-btn"
          disabled={!canRedraw}
          aria-busy={redrawing}
          onClick={() => void handleRedraw()}
        >
          {redrawing ? (
            <LoaderCircle size={15} className="spin" aria-hidden="true" />
          ) : (
            <Sparkles size={15} aria-hidden="true" />
          )}
          <span>
            {redrawing
              ? t("Redrawing region…")
              : !customMaskDirty && selectedDetectedRegions.length > 1
                ? t("Redraw {count} regions", {
                    count: selectedDetectedRegions.length,
                  })
                : t("Redraw selection")}
          </span>
        </button>
      </div>
    </aside>
  );
}
