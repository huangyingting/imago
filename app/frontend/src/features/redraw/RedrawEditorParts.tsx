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
import { Notice, Switch } from "../../components/ui";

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
    <div className="flex flex-col gap-0 border-b border-b-line bg-chrome shrink-0">
      <div className="flex items-center gap-2 py-[7px] px-3.5 flex-wrap">
        <span className="u-eyebrow whitespace-nowrap">{t("Auto-detect")}</span>
        <div className="inline-flex items-center border border-line rounded-sm bg-panel overflow-hidden">
          <button
            type="button"
            className="button button--ghost button--compact border-0 border-r border-line text-ink-soft hover:enabled:bg-accent-soft hover:enabled:text-accent focus-visible:outline-2 focus-visible:outline-accent-fill focus-visible:-outline-offset-2 rounded-none"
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
            className="button button--ghost button--compact border-0 border-r border-line text-ink-soft hover:enabled:bg-accent-soft hover:enabled:text-accent focus-visible:outline-2 focus-visible:outline-accent-fill focus-visible:-outline-offset-2 rounded-none"
            disabled={detecting || capabilities?.detector_available === false}
            onClick={() => void handleDetect(["face"])}
          >
            <span>{t("Faces")}</span>
          </button>
          <button
            type="button"
            className="button button--ghost button--compact border-0 border-r border-line text-ink-soft hover:enabled:bg-accent-soft hover:enabled:text-accent focus-visible:outline-2 focus-visible:outline-accent-fill focus-visible:-outline-offset-2 rounded-none"
            disabled={detecting || capabilities?.detector_available === false}
            onClick={() => void handleDetect(["hand"])}
          >
            <Hand size={13} aria-hidden="true" />
            <span>{t("Hands")}</span>
          </button>
          <button
            type="button"
            className="button button--ghost button--compact border-0 text-ink-soft hover:enabled:bg-accent-soft hover:enabled:text-accent focus-visible:outline-2 focus-visible:outline-accent-fill focus-visible:-outline-offset-2 rounded-none"
            disabled={detecting || capabilities?.detector_available === false}
            onClick={() => void handleDetect(["person"])}
          >
            <Users size={13} aria-hidden="true" />
            <span>{t("People")}</span>
          </button>
        </div>

        <label className="ml-auto inline-flex items-center gap-2">
          <span className="u-eyebrow whitespace-nowrap">{t("Threshold")}</span>
          <input
            type="range"
            className="slider w-[88px] h-[22px]"
            min={0.25}
            max={0.85}
            step={0.05}
            value={detectThreshold}
            aria-label={t("Detection threshold")}
            onChange={(event) => setDetectThreshold(Number(event.target.value))}
          />
          <span className="min-w-[34px] text-right font-mono text-2xs tabular-nums text-ink-soft">
            {Math.round(detectThreshold * 100)}%
          </span>
        </label>
      </div>

      <div className="flex items-center gap-2 py-[7px] px-3.5 flex-wrap border-t border-t-line bg-panel">
        <SegmentedControl
          className="segmented--tight"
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
          <div className="surface-row surface-row--wrap surface-row--tight">
            <SegmentedControl
              className="segmented--tight segmented--soft"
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
                className="button button--secondary button--small min-h-7 px-[9px] text-2xs"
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
          <label className="ml-1 inline-flex items-center gap-2">
            <span className="u-eyebrow whitespace-nowrap">{t("Brush size")}</span>
            <input
              type="range"
              className="slider w-[88px] h-[22px]"
              min={8}
              max={160}
              step={2}
              value={brushSize}
              aria-label={t("Brush size")}
              onChange={(event) => setBrushSize(Number(event.target.value))}
            />
            <span className="min-w-[34px] text-right font-mono text-2xs tabular-nums text-ink-soft">{brushSize}px</span>
          </label>
        )}

        <div className="inline-flex items-center gap-0.5 ml-auto">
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
          <span className="w-px h-4.5 bg-line flex-none" aria-hidden="true" />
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
        <div className="flex items-center gap-1.5 py-1.5 px-3.5 border-t border-t-line bg-chrome flex-wrap" aria-label={t("Detected regions")}>
          {detectedRegions.map((region) => {
            const checked = !customMaskDirty && selectedRegionIds.has(region.id);
            return (
              <button
                key={region.id}
                type="button"
                className={`chip chip--sm chip--surface chip--mono redraw-editor__chip h-6 ${checked ? "is-selected" : ""}`}
                aria-pressed={checked}
                onClick={() => toggleRegionSelected(region.id)}
              >
                <span
                  className="size-[7px] rounded-full flex-none"
                  style={{ background: REGION_COLORS[region.label] ?? "#38bdf8" }}
                />
                <span>{region.id}</span>
                <span className={`tabular-nums ${checked ? "text-accent-ink" : "text-muted"}`}>
                  {Math.round(region.score * 100)}%
                </span>
              </button>
            );
          })}
          <button
            type="button"
            className="chip chip--sm chip--surface redraw-editor__chip h-6 border-dashed"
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
    <div className="flex-auto min-h-0 flex items-center justify-center p-4.5 overflow-auto scroll-thin">
      {stageMode === "compare" && activeStep.previewId ? (
        <div className="redraw-editor__compare flex flex-col items-center gap-3 max-w-full max-h-full">
          <div
            className="relative inline-block max-w-full max-h-[calc(100%_-_44px)] rounded-xs border border-[color-mix(in_srgb,var(--media-line)_42%,transparent)] overflow-hidden shadow-media select-none touch-none cursor-ew-resize"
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
              className="block w-auto h-auto max-w-full max-h-[60vh]"
              src={steps[0].previewUrl}
              alt={t("Original image")}
              draggable={false}
            />
            <div
              className="absolute inset-0"
              style={{ clipPath: `inset(0 ${100 - compareSplit}% 0 0)` }}
            >
              <img
                className="block size-full max-w-full max-h-[60vh] object-contain"
                src={activeStep.previewUrl}
                alt={activeStep.label}
                draggable={false}
              />
            </div>
            <div
              className="top-0 bottom-0 absolute w-0.5 -ml-px bg-media-ink shadow-sm pointer-events-none"
              style={{ left: `${compareSplit}%` }}
            >
              <span className="top-[50%] left-[50%] -translate-x-1/2 -translate-y-1/2 size-7 absolute inline-grid place-items-center rounded-full bg-media-overlay border border-media-line-strong text-media-ink shadow-media" aria-hidden="true">
                <ChevronsLeftRight size={13} />
              </span>
            </div>
            <span className="media-pill top-2.5 absolute pointer-events-none left-2.5">
              {activeStep.label}
            </span>
            <span className="media-pill top-2.5 absolute pointer-events-none right-2.5">
              {t("Original image")}
            </span>
          </div>
          <label className="inline-flex items-center gap-2.5 py-[5px] px-3.5 rounded-full bg-panel border border-line-strong shadow-media">
            <span className="u-eyebrow whitespace-nowrap">{t("Compare split")}</span>
            <input
              type="range"
              className="slider w-[min(260px,52vw)] h-[22px]"
              min={0}
              max={100}
              value={compareSplit}
              aria-label={t("Compare split")}
              onChange={(event) => setCompareSplit(Number(event.target.value))}
            />
            <span className="min-w-[34px] text-right font-mono text-2xs tabular-nums text-ink-soft">{compareSplit}%</span>
          </label>
        </div>
      ) : (
        <canvas
          ref={displayCanvasRef}
          width={canvasSize.width}
          height={canvasSize.height}
          className={`size-auto block max-w-full max-h-full touch-none rounded-xs border border-[color-mix(in_srgb,var(--media-line)_42%,transparent)] shadow-media ${tool === "smart" ? "cursor-cell" : "cursor-crosshair"}`}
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
    <div className="flex items-center justify-between gap-2.5 min-h-10 py-1.5 px-3.5 border-t border-t-line bg-panel flex-wrap shrink-0">
      <div className="surface-row surface-row--wrap surface-row--tight redraw-editor__history-steps" role="list">
        {steps.map((step, index) => (
          <button
            key={step.id}
            type="button"
            className={`button button--secondary button--compact redraw-editor__step min-h-[26px] ${
              index === activeStepIndex ? "is-active" : ""
            }`}
            onClick={() => {
              setActiveStepIndex(index);
              setStageMode(step.previewId ? "compare" : "edit");
            }}
          >
            <span>{step.label}</span>
            {step.totalMs ? (
              <span className={`font-mono text-2xs tabular-nums ${index === activeStepIndex ? "text-accent-ink" : "text-muted"}`}>
                {(step.totalMs / 1000).toFixed(1)}s
              </span>
            ) : null}
          </button>
        ))}
      </div>
      <span className="font-mono text-2xs text-muted">{selectionStatusText}</span>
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
    <aside className="flex flex-col min-h-0 min-w-0 border-l border-l-line bg-panel overflow-hidden max-desktop:border-l-0 max-desktop:border-t max-desktop:border-t-line max-desktop:overflow-visible">
      <div className="redraw-editor__inspector-scroll flex-auto min-h-0 flex flex-col gap-3.5 pt-3.5 pr-2.5 pb-4 pl-3.5 overflow-y-auto overscroll-contain [scrollbar-gutter:stable] max-desktop:overflow-visible scroll-thin">
        {capabilitiesError && (
          <Notice tone="danger" compact role="alert">
            {capabilitiesError}
          </Notice>
        )}

        <section className="flex flex-col gap-[7px]">
          <span className="u-eyebrow redraw-editor__section-title">{t("Quick presets")}</span>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              className="button button--secondary button--compact redraw-editor__preset-btn justify-start min-h-8 gap-[7px] text-xs text-left"
              onClick={() => applyPreset("face-detail")}
            >
              <ScanFace className="flex-none" size={14} aria-hidden="true" />
              <span>{t("Fix face")}</span>
            </button>
            <button
              type="button"
              className="button button--secondary button--compact redraw-editor__preset-btn justify-start min-h-8 gap-[7px] text-xs text-left"
              onClick={() => applyPreset("fix-hand")}
            >
              <Hand className="flex-none" size={14} aria-hidden="true" />
              <span>{t("Fix hand")}</span>
            </button>
            <button
              type="button"
              className="button button--secondary button--compact redraw-editor__preset-btn justify-start min-h-8 gap-[7px] text-xs text-left"
              onClick={() => applyPreset("face-rescue")}
            >
              <UserCheck className="flex-none" size={14} aria-hidden="true" />
              <span>{t("Face rescue")}</span>
            </button>
            <button
              type="button"
              className="button button--secondary button--compact redraw-editor__preset-btn justify-start min-h-8 gap-[7px] text-xs text-left"
              onClick={() => applyPreset("clean-edit")}
            >
              <Wand2 className="flex-none" size={14} aria-hidden="true" />
              <span>{t("Clean / edit")}</span>
            </button>
          </div>
        </section>

        <section className="flex flex-col gap-[7px]">
          <span className="u-eyebrow">{t("Redraw mode")}</span>
          <SegmentedControl
            className="segmented--tight segmented--fill"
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

        <section className="flex flex-col gap-[7px]">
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
          <section className="flex flex-col gap-[7px]">
            <div className="surface-row surface-row--between redraw-editor__row">
              <span className="u-eyebrow redraw-editor__section-title">
                {mode === "identity"
                  ? t("Reference face (required)")
                  : t("Reference image (optional)")}
              </span>
              <button
                type="button"
                className="button button--secondary button--small min-h-6 px-2 text-2xs"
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
              <div className="grid grid-cols-4 gap-1.5">
                {mode === "edit" && (
                  <button
                    type="button"
                    className={`aspect-square rounded-sm border p-0 overflow-hidden text-2xs cursor-pointer transition-[border-color,box-shadow,color,background] duration-fast ease-standard ${
                      !identityReferenceId
                        ? "border-accent bg-accent-soft text-accent-ink shadow-[0_0_0_1px_var(--accent)]"
                        : "border-line bg-control text-ink-soft hover:border-line-strong"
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
                    className={`redraw-editor__ref-thumb aspect-square rounded-sm border p-0 overflow-hidden text-2xs cursor-pointer transition-[border-color,box-shadow] duration-fast ease-standard ${
                      identityReferenceId === ref.id
                        ? "is-selected border-accent bg-accent-soft text-accent-ink shadow-[0_0_0_1px_var(--accent)]"
                        : "border-line bg-control text-ink-soft hover:border-line-strong"
                    }`}
                    aria-pressed={identityReferenceId === ref.id}
                    onClick={() => setIdentityReferenceId(ref.id)}
                  >
                    <img className="media-cover" src={ref.url} alt="" />
                  </button>
                ))}
              </div>
            ) : (
              <p className="m-0 text-xs leading-[1.45] text-muted">
                {t("Upload a clear portrait photo to preserve facial identity.")}
              </p>
            )}
          </section>
        )}

        <section className="flex flex-col gap-[7px]">
          <label className="u-eyebrow redraw-editor__section-title" htmlFor="redraw-prompt-input">
            {t("Region prompt")}
          </label>
          <div className="field">
            <textarea
              id="redraw-prompt-input"
              className="redraw-editor__textarea min-h-[86px] py-2 px-2.5 resize-y leading-[1.5] text-xs scroll-thin"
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
          <section className="flex flex-col gap-[7px]">
            <div className="surface-row surface-row--between redraw-editor__row">
              <label className="u-eyebrow redraw-editor__section-title" htmlFor="redraw-denoise">
                {t("Denoise strength")}
              </label>
              <span className="badge badge--neutral badge--mono py-px px-1.5 tabular-nums">{denoise.toFixed(2)}</span>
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

        <section className="flex flex-col gap-[7px] pt-1.5 border-t border-t-line">
          <button
            type="button"
            className="studio-disclosure__toggle inline-flex items-center gap-1.5 py-[5px] px-0 border-0 bg-transparent text-2xs font-medium cursor-pointer justify-between w-full min-h-[var(--compact-control-height,_28px)] u-eyebrow redraw-editor__accordion hover:text-ink [&_svg]:transition-transform [&_svg]:duration-fast [&_svg]:ease-standard aria-[expanded=true]:[&_svg]:rotate-180"
            aria-expanded={showAdvanced}
            onClick={() => setShowAdvanced((prev) => !prev)}
          >
            <span>{t("Redraw parameters")}</span>
            <ChevronDown size={14} aria-hidden="true" />
          </button>

          {showAdvanced && (
            <div className="studio-disclosure__content gap-2 pt-2">
              <div className="grid grid-cols-[minmax(0,1fr)_118px] items-center gap-2.5">
                <label className="text-xs text-ink-soft" htmlFor="redraw-crop-size">{t("Crop size")}</label>
                <Select
                  id="redraw-crop-size"
                  value={String(guideSize)}
                  options={cropSizeOptions}
                  compact
                  ariaLabel={t("Crop size")}
                  onChange={(next) => setGuideSize(Number(next))}
                />
              </div>
              <div className="grid grid-cols-[minmax(0,1fr)_118px] items-center gap-2.5">
                <label className="text-xs text-ink-soft" htmlFor="redraw-steps">{t("Steps")}</label>
                <input
                  id="redraw-steps"
                  type="number"
                  className="field-control field-control--compact field-control--mono h-7 min-h-7 py-0 px-2 text-xs"
                  min={1}
                  max={60}
                  value={stepsCount}
                  onChange={(event) =>
                    setStepsCount(Math.max(1, Math.min(60, Number(event.target.value) || 1)))
                  }
                />
              </div>
              <div className="grid grid-cols-[minmax(0,1fr)_118px] items-center gap-2.5">
                <label className="text-xs text-ink-soft" htmlFor="redraw-dilate">{t("Mask expand (px)")}</label>
                <input
                  id="redraw-dilate"
                  type="number"
                  className="field-control field-control--compact field-control--mono h-7 min-h-7 py-0 px-2 text-xs"
                  min={0}
                  max={48}
                  value={dilatePx}
                  onChange={(event) =>
                    setDilatePx(Math.max(0, Math.min(48, Number(event.target.value) || 0)))
                  }
                />
              </div>
              <div className="grid grid-cols-[minmax(0,1fr)_118px] items-center gap-2.5">
                <label className="text-xs text-ink-soft" htmlFor="redraw-feather">{t("Feather blur (px)")}</label>
                <input
                  id="redraw-feather"
                  type="number"
                  className="field-control field-control--compact field-control--mono h-7 min-h-7 py-0 px-2 text-xs"
                  min={0}
                  max={48}
                  value={featherPx}
                  onChange={(event) =>
                    setFeatherPx(Math.max(0, Math.min(48, Number(event.target.value) || 0)))
                  }
                />
              </div>
              <div className="grid grid-cols-[minmax(0,1fr)_118px] items-center gap-2.5">
                <label className="text-xs text-ink-soft" htmlFor="redraw-seed">{t("Seed (optional)")}</label>
                <input
                  id="redraw-seed"
                  type="text"
                  inputMode="numeric"
                  className="field-control field-control--compact field-control--mono h-7 min-h-7 py-0 px-2 text-xs"
                  placeholder={t("Random")}
                  value={seedInput}
                  onChange={(event) => setSeedInput(event.target.value)}
                />
              </div>

              <Switch
                className="redraw-editor__switch mt-0.5 flex items-center gap-2 text-xs text-ink-soft cursor-pointer [&_input]:m-0 [&_input]:accent-accent-fill"
                checked={colorMatch}
                onChange={setColorMatch}
                label={t("Color match boundary")}
              />
            </div>
          )}
        </section>
      </div>

      <div className="py-3 px-3.5 border-t border-t-line bg-panel shrink-0">
        <button
          type="button"
          className="button button--primary redraw-editor__run-btn w-full min-h-[38px] justify-center"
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
