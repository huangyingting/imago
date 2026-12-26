import { useState } from "react";
import { ArrowLeftRight, ChevronDown, Compass, Layers, LoaderCircle, Palette, Upload, X } from "lucide-react";

import { useDropZone } from "../../../hooks/useDropZone";
import { ImageFileInput } from "../../../components/ImageFileInput";
import { SegmentedControl } from "../../../components/SegmentedControl";
import { Select } from "../../../components/Select";
import { Dropzone } from "../../../components/ui";
import type {
  IdentityReference,
  StructureControlMode,
  VisualRelayMode,
  VisualRelayPresetOption,
} from "../../../types/api";
import type { ComposerTranslate } from "../text";

export type GuidanceCanvasMode = "style" | "depth" | "relay";

interface GuidanceCanvasProps {
  mode: GuidanceCanvasMode;
  styleAvailable: boolean;
  /** What the model's Style Reference mode fixes for the base render. */
  styleSettings: { steps?: number; cfg?: number };
  depthAvailable: boolean;
  relayAvailable: boolean;
  onModeChange: (mode: GuidanceCanvasMode) => void;
  // Style reference state
  styleReferences: IdentityReference[];
  /** The most Style Reference images the service accepts. */
  maxStyleReferences: number;
  unavailableStyleReferenceIds?: ReadonlySet<string>;
  styleUploadBusy: boolean;
  styleError?: string;
  onAddStyleReference: (file: File, replaceIndex?: number) => Promise<void>;
  onRemoveStyleReference: (index: number) => void;
  onSwapStyleReferences: () => void;
  onStylePreviewAvailability?: (id: string, available: boolean) => void;
  // Depth structure control state
  depthReference: IdentityReference | null;
  depthUploadBusy: boolean;
  depthError?: string;
  depthMode: StructureControlMode;
  depthModes: Array<{ id: StructureControlMode; label: string; description?: string }>;
  depthStrength: string;
  depthStrengthError?: string;
  depthMinStrength?: number;
  depthMaxStrength?: number;
  onUploadDepthReference: (file: File) => void;
  onRemoveDepthReference: () => void;
  onDepthModeChange: (mode: StructureControlMode) => void;
  onDepthStrengthChange: (value: string) => void;
  // Visual relay state
  relayMode: VisualRelayMode;
  relayModes: Array<{ id: Exclude<VisualRelayMode, "off">; label: string; description?: string }>;
  sourcePreset: string;
  targetPreset: string;
  sourcePrefix: string;
  targetPrefix: string;
  sourcePrefixError?: string;
  targetPrefixError?: string;
  /** The service's instruction length limit; unknown until its options load. */
  prefixMaxLength?: number;
  sourcePresets: VisualRelayPresetOption[];
  targetPresets: VisualRelayPresetOption[];
  onRelayModeChange: (mode: Exclude<VisualRelayMode, "off">) => void;
  onSourcePresetChange: (presetId: string) => void;
  onTargetPresetChange: (presetId: string) => void;
  onSourcePrefixChange: (value: string) => void;
  onTargetPrefixChange: (value: string) => void;
  onBlurSourcePrefix?: () => void;
  onBlurTargetPrefix?: () => void;
  text: ComposerTranslate;
}

export function GuidanceCanvas({
  mode,
  styleAvailable,
  styleSettings,
  depthAvailable,
  relayAvailable,
  onModeChange,
  styleReferences,
  maxStyleReferences,
  unavailableStyleReferenceIds,
  styleUploadBusy,
  styleError,
  onAddStyleReference,
  onRemoveStyleReference,
  onSwapStyleReferences,
  onStylePreviewAvailability,
  depthReference,
  depthUploadBusy,
  depthError,
  depthMode,
  depthModes,
  depthStrength,
  depthStrengthError,
  depthMinStrength,
  depthMaxStrength,
  onUploadDepthReference,
  onRemoveDepthReference,
  onDepthModeChange,
  onDepthStrengthChange,
  relayMode,
  relayModes,
  sourcePreset,
  targetPreset,
  sourcePrefix,
  targetPrefix,
  sourcePrefixError,
  targetPrefixError,
  prefixMaxLength,
  sourcePresets,
  targetPresets,
  onRelayModeChange,
  onSourcePresetChange,
  onTargetPresetChange,
  onSourcePrefixChange,
  onTargetPrefixChange,
  onBlurSourcePrefix,
  onBlurTargetPrefix,
  text: c,
}: GuidanceCanvasProps) {
  const [prefixesOpen, setPrefixesOpen] = useState(false);
  const showPrefixes =
    prefixesOpen ||
    sourcePreset === "custom" ||
    targetPreset === "custom" ||
    Boolean(sourcePrefixError || targetPrefixError);

  const { dragActive, dropHandlers } = useDropZone(async (dropped) => {
    const files = Array.from(dropped);
    if (mode === "style" && !styleUploadBusy) {
      // One at a time, so the busy state covers every upload.
      for (const file of files.slice(0, Math.max(0, maxStyleReferences - styleReferences.length))) {
        await onAddStyleReference(file);
      }
    } else if (mode === "depth" && !depthUploadBusy) {
      onUploadDepthReference(files[0]);
    }
  }, mode !== "relay");

  const tabs: Array<{ id: GuidanceCanvasMode; label: string; icon: React.ReactNode }> = [
    ...(styleAvailable
      ? [{ id: "style" as const, label: c("Style Reference"), icon: <Palette size={13} aria-hidden="true" /> }]
      : []),
    ...(depthAvailable
      ? [{ id: "depth" as const, label: c("Depth"), icon: <Compass size={13} aria-hidden="true" /> }]
      : []),
    ...(relayAvailable
      ? [{ id: "relay" as const, label: c("Two-stage"), icon: <Layers size={13} aria-hidden="true" /> }]
      : []),
  ];

  const numericDepthStrength = Number(depthStrength);
  const strengthLabel = Number.isFinite(numericDepthStrength)
    ? numericDepthStrength.toFixed(2)
    : "—";

  return (
    <section
      className={`workflow-canvas flex flex-col gap-2.5 py-3 px-3.5 rounded-sm guidance-canvas ${dragActive ? "is-dragging" : ""}`.trim()}
      aria-label={c("Visual guidance")}
      {...dropHandlers}
    >
      <div className="flex items-center justify-between gap-2.5 flex-wrap">
        <div className="flex items-center gap-[7px] text-xs font-semibold text-ink">
          <Compass size={15} aria-hidden="true" />
          <strong>{c("Visual guidance")}</strong>
        </div>
        {tabs.length > 1 && (
          <SegmentedControl
            id="guidance-canvas-mode"
            className="segmented--tight"
            ariaLabel={c("Guidance source")}
            options={tabs}
            value={mode}
            onChange={onModeChange}
            disabled={styleUploadBusy || depthUploadBusy}
          />
        )}
      </div>

      {mode === "style" && (
        <>
          <p className="field__hint">
            {c(
              "Style Reference keeps the selected model, sampler, and scheduler while using {steps} steps and CFG {cfg}. One character and compatible Style, Human, or Image adapters can remain active; strong adapters may soften the transferred style.",
              { steps: styleSettings.steps ?? "", cfg: styleSettings.cfg ?? "" },
            )}
          </p>
          {styleError && (
            <p className="field__error" role="alert">
              {styleError}
            </p>
          )}
          {styleReferences.length > 0 ? (
            <div className="flex gap-2.5 overflow-x-auto pb-0.5">
              {styleReferences.map((ref, index) => (
                <div className="surface-card workflow-canvas__card p-1.5 rounded-xs" key={`${ref.id}-${index}`}>
                  <img
                    className="media-cover h-[84px] rounded-xs"
                    src={ref.thumbnail_url ?? ref.url}
                    onLoad={() => onStylePreviewAvailability?.(ref.id, true)}
                    onError={(event) => {
                      if (
                        ref.thumbnail_url &&
                        event.currentTarget.dataset.fallback !== "source"
                      ) {
                        event.currentTarget.dataset.fallback = "source";
                        event.currentTarget.src = ref.url;
                        return;
                      }
                      onStylePreviewAvailability?.(ref.id, false);
                    }}
                    alt={c("Style reference {number} preview", { number: index + 1 })}
                  />
                  <div className="flex items-center justify-between gap-1 text-2xs">
                    <strong>
                      {unavailableStyleReferenceIds?.has(ref.id)
                        ? c("Reference unavailable · replace or remove")
                        : ref.width && ref.height
                          ? `${ref.width} × ${ref.height}`
                          : c("Reference {number}", { number: index + 1 })}
                    </strong>
                    <div className="inline-flex items-center gap-1">
                      <label className="button button--compact workflow-canvas__action-chip h-[var(--compact-control-height,_28px)]">
                        <span>{c("Replace")}</span>
                        <ImageFileInput
                          disabled={styleUploadBusy}
                          onFiles={(files) => onAddStyleReference(files[0], index)}
                        />
                      </label>
                      <button
                        type="button"
                        className="icon-button"
                        disabled={styleUploadBusy}
                        aria-label={c("Remove style reference {number}", { number: index + 1 })}
                        onClick={() => onRemoveStyleReference(index)}
                      >
                        <X size={13} aria-hidden="true" />
                      </button>
                    </div>
                  </div>
                </div>
              ))}
              {styleReferences.length < maxStyleReferences && (
                <label className="surface-card workflow-canvas__card p-1.5 rounded-xs workflow-canvas__card--add flex-col items-center justify-center min-h-[118px] border-dashed text-muted text-2xs text-center cursor-pointer hover:border-accent hover:bg-accent-soft hover:text-accent-ink">
                  {styleUploadBusy ? (
                    <LoaderCircle className="spin" size={16} aria-hidden="true" />
                  ) : (
                    <Upload size={16} aria-hidden="true" />
                  )}
                  <span>{styleUploadBusy ? c("Uploading reference…") : c("Add another reference")}</span>
                  <ImageFileInput
                    id="style-reference-add"
                    disabled={styleUploadBusy}
                    aria-invalid={Boolean(styleError)}
                    onFiles={(files) => onAddStyleReference(files[0])}
                  />
                </label>
              )}
            </div>
          ) : (
            <Dropzone as="label" compact className="workflow-canvas__dropzone">
              {styleUploadBusy ? (
                <LoaderCircle className="spin" size={17} aria-hidden="true" />
              ) : (
                <Upload size={17} aria-hidden="true" />
              )}
              <span className="text-xs leading-[1.5]">
                {styleUploadBusy
                  ? c("Uploading reference…")
                  : c("Add up to {count} Style Reference images.", { count: maxStyleReferences })}
              </span>
              <ImageFileInput
                id="style-reference-add"
                disabled={styleUploadBusy}
                aria-invalid={Boolean(styleError)}
                onFiles={(files) => onAddStyleReference(files[0])}
              />
            </Dropzone>
          )}
          {styleReferences.length === 2 && (
            <div className="workflow-canvas__controls flex flex-wrap items-center gap-y-2 gap-x-4">
              <button
                type="button"
                className="button button--compact workflow-canvas__action-chip h-[var(--compact-control-height,_28px)]"
                disabled={styleUploadBusy}
                onClick={onSwapStyleReferences}
              >
                <ArrowLeftRight size={13} aria-hidden="true" />
                <span>{c("Swap order")}</span>
              </button>
            </div>
          )}
        </>
      )}

      {mode === "depth" && (
        <>
          {depthError && (
            <p className="field__error" role="alert">
              {depthError}
            </p>
          )}
          {depthReference ? (
            <div className="flex gap-2.5 overflow-x-auto pb-0.5">
              <div className="surface-card workflow-canvas__card p-1.5 rounded-xs">
                <img
                  className="media-cover h-[84px] rounded-xs"
                  src={depthReference.thumbnail_url ?? depthReference.url}
                  alt={c("Structure reference preview")}
                />
                <div className="flex items-center justify-between gap-1 text-2xs">
                  <strong>
                    {depthReference.width && depthReference.height
                      ? `${depthReference.width} × ${depthReference.height}`
                      : c("Depth")}
                  </strong>
                  <div className="inline-flex items-center gap-1">
                    <label className="button button--compact workflow-canvas__action-chip h-[var(--compact-control-height,_28px)]">
                      <span>{c("Replace")}</span>
                      <ImageFileInput
                        disabled={depthUploadBusy}
                        onFiles={(files) => onUploadDepthReference(files[0])}
                      />
                    </label>
                    <button
                      type="button"
                      className="icon-button"
                      disabled={depthUploadBusy}
                      aria-label={c("Remove structure reference")}
                      onClick={onRemoveDepthReference}
                    >
                      <X size={13} aria-hidden="true" />
                    </button>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <Dropzone as="label" compact className="workflow-canvas__dropzone">
              {depthUploadBusy ? (
                <LoaderCircle className="spin" size={17} aria-hidden="true" />
              ) : (
                <Upload size={17} aria-hidden="true" />
              )}
              <span className="text-xs leading-[1.5]">
                {depthUploadBusy
                  ? c("Uploading reference…")
                  : c("Depth keeps the reference layout and pose while your prompt controls the new image. Use one reference at a time.")}
              </span>
              <ImageFileInput
                id="structure-reference"
                disabled={depthUploadBusy}
                aria-invalid={Boolean(depthError)}
                onFiles={(files) => onUploadDepthReference(files[0])}
              />
            </Dropzone>
          )}
          <div className="workflow-canvas__controls flex flex-wrap items-center gap-y-2 gap-x-4">
            {depthModes.length > 0 && (
              <div className="workflow-canvas__control inline-flex items-center gap-2">
                <label className="text-ink-soft font-medium whitespace-nowrap" htmlFor="structure-control-mode">{c("Mode")}</label>
                <Select
                  id="structure-control-mode"
                  compact
                  value={depthMode}
                  onChange={(value) => onDepthModeChange(value as StructureControlMode)}
                  options={depthModes.map((item) => ({
                    value: item.id,
                    label: c(item.label),
                    hint: item.description,
                  }))}
                />
              </div>
            )}
            <div className="workflow-canvas__control inline-flex items-center gap-2">
              <label className="text-ink-soft font-medium whitespace-nowrap" htmlFor="structure-control-strength">{c("Strength")}</label>
              <div className="structure-control__strength grid grid-cols-[minmax(0,1fr)_42px] items-center gap-[9px]">
                <input
                  id="structure-control-strength"
                  className="slider"
                  type="range"
                  min={depthMinStrength}
                  max={depthMaxStrength}
                  step="0.05"
                  value={depthStrength}
                  aria-invalid={Boolean(depthStrengthError)}
                  onChange={(event) => onDepthStrengthChange(event.target.value)}
                />
                <output className="text-ink font-mono text-right" htmlFor="structure-control-strength">{strengthLabel}</output>
              </div>
            </div>
          </div>
          {depthStrengthError && (
            <p className="field__error" role="alert">
              {depthStrengthError}
            </p>
          )}
        </>
      )}

      {mode === "relay" && (
        <>
          <div className="workflow-canvas__controls flex flex-wrap items-center gap-y-2 gap-x-4 workflow-canvas__controls--flush">
            {relayModes.length > 0 && (
              <div className="workflow-canvas__control inline-flex items-center gap-2">
                <label className="text-ink-soft font-medium whitespace-nowrap" htmlFor="visual-relay-mode">{c("Mode")}</label>
                <Select
                  id="visual-relay-mode"
                  compact
                  value={relayMode === "off" ? relayModes[0].id : relayMode}
                  onChange={(value) => onRelayModeChange(value as Exclude<VisualRelayMode, "off">)}
                  options={relayModes.map((item) => ({
                    value: item.id,
                    label: c(item.label),
                    hint: item.description,
                  }))}
                />
              </div>
            )}
            {sourcePresets.length > 0 && (
              <div className="workflow-canvas__control inline-flex items-center gap-2">
                <label className="text-ink-soft font-medium whitespace-nowrap" htmlFor="visual-relay-source-preset">{c("Source style")}</label>
                <Select
                  id="visual-relay-source-preset"
                  compact
                  value={sourcePreset}
                  onChange={onSourcePresetChange}
                  options={[
                    ...sourcePresets.map((item) => ({
                      value: item.id,
                      label: c(item.label),
                      hint: item.description ? c(item.description) : undefined,
                    })),
                    { value: "custom", label: c("Custom") },
                  ]}
                />
              </div>
            )}
            {targetPresets.length > 0 && (
              <div className="workflow-canvas__control inline-flex items-center gap-2">
                <label className="text-ink-soft font-medium whitespace-nowrap" htmlFor="visual-relay-target-preset">{c("Target style")}</label>
                <Select
                  id="visual-relay-target-preset"
                  compact
                  value={targetPreset}
                  onChange={onTargetPresetChange}
                  options={[
                    ...targetPresets.map((item) => ({
                      value: item.id,
                      label: c(item.label),
                      hint: item.description ? c(item.description) : undefined,
                    })),
                    { value: "custom", label: c("Custom") },
                  ]}
                />
              </div>
            )}
          </div>
          <div className="studio-disclosure">
            <button
              id="guidance-relay-prefixes-toggle"
              type="button"
              className="studio-disclosure__toggle inline-flex items-center gap-1.5 py-[5px] px-0 border-0 bg-transparent text-2xs font-medium cursor-pointer justify-between w-full min-h-[var(--compact-control-height,_28px)]"
              aria-expanded={showPrefixes}
              aria-controls="guidance-relay-prefixes"
              onClick={() => setPrefixesOpen((open) => !open)}
            >
              {c("Stage instructions")}
              <ChevronDown size={14} aria-hidden="true" />
            </button>
            <div id="guidance-relay-prefixes" className="studio-disclosure__content" hidden={!showPrefixes}>
              <div className="grid grid-cols-2 gap-2.5 pt-2">
                <div className="guidance-canvas__prefix-field grid gap-1">
                  <label className="text-2xs text-muted" htmlFor="visual-relay-source-prefix">{c("Source instructions")}</label>
                  <textarea className="w-full resize-y text-2xs py-1.5 px-2"
                    id="visual-relay-source-prefix"
                    rows={2}
                    maxLength={prefixMaxLength === undefined ? undefined : prefixMaxLength + 1}
                    value={sourcePrefix}
                    onChange={(event) => onSourcePrefixChange(event.target.value)}
                    onBlur={onBlurSourcePrefix}
                    aria-invalid={Boolean(sourcePrefixError)}
                  />
                  {sourcePrefixError && (
                    <p className="field__error" role="alert">
                      {sourcePrefixError}
                    </p>
                  )}
                </div>
                <div className="guidance-canvas__prefix-field grid gap-1">
                  <label className="text-2xs text-muted" htmlFor="visual-relay-target-prefix">{c("Target instructions")}</label>
                  <textarea className="w-full resize-y text-2xs py-1.5 px-2"
                    id="visual-relay-target-prefix"
                    rows={2}
                    maxLength={prefixMaxLength === undefined ? undefined : prefixMaxLength + 1}
                    value={targetPrefix}
                    onChange={(event) => onTargetPrefixChange(event.target.value)}
                    onBlur={onBlurTargetPrefix}
                    aria-invalid={Boolean(targetPrefixError)}
                  />
                  {targetPrefixError && (
                    <p className="field__error" role="alert">
                      {targetPrefixError}
                    </p>
                  )}
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
