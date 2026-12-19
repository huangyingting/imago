import { useState } from "react";
import { ArrowLeftRight, Compass, Layers, Palette, Upload, X } from "lucide-react";

import { Select } from "../../../components/Select";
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
  depthAvailable: boolean;
  relayAvailable: boolean;
  onModeChange: (mode: GuidanceCanvasMode) => void;
  // Style reference state
  styleReferences: IdentityReference[];
  styleUploadBusy: boolean;
  styleError?: string;
  onAddStyleReference: (file: File) => void;
  onRemoveStyleReference: (index: number) => void;
  onSwapStyleReferences: () => void;
  // Depth structure control state
  depthReference: IdentityReference | null;
  depthUploadBusy: boolean;
  depthError?: string;
  depthMode: StructureControlMode;
  depthModes: Array<{ id: StructureControlMode; label: string }>;
  depthStrength: string;
  onUploadDepthReference: (file: File) => void;
  onRemoveDepthReference: () => void;
  onDepthModeChange: (mode: StructureControlMode) => void;
  onDepthStrengthChange: (value: string) => void;
  // Visual relay state
  relayMode: VisualRelayMode;
  relayModes: Array<{ id: Exclude<VisualRelayMode, "off">; label: string }>;
  sourcePreset: string;
  targetPreset: string;
  sourcePresets: VisualRelayPresetOption[];
  targetPresets: VisualRelayPresetOption[];
  onRelayModeChange: (mode: Exclude<VisualRelayMode, "off">) => void;
  onSourcePresetChange: (presetId: string) => void;
  onTargetPresetChange: (presetId: string) => void;
  text: ComposerTranslate;
}

export function GuidanceCanvas({
  mode,
  styleAvailable,
  depthAvailable,
  relayAvailable,
  onModeChange,
  styleReferences,
  styleUploadBusy,
  styleError,
  onAddStyleReference,
  onRemoveStyleReference,
  onSwapStyleReferences,
  depthReference,
  depthUploadBusy,
  depthError,
  depthMode,
  depthModes,
  depthStrength,
  onUploadDepthReference,
  onRemoveDepthReference,
  onDepthModeChange,
  onDepthStrengthChange,
  relayMode,
  relayModes,
  sourcePreset,
  targetPreset,
  sourcePresets,
  targetPresets,
  onRelayModeChange,
  onSourcePresetChange,
  onTargetPresetChange,
  text: c,
}: GuidanceCanvasProps) {
  const [dragActive, setDragActive] = useState(false);

  const handleDrop = (event: React.DragEvent<HTMLElement>) => {
    event.preventDefault();
    setDragActive(false);
    const files = Array.from(event.dataTransfer.files ?? []);
    if (files.length === 0) return;
    if (mode === "style" && !styleUploadBusy) {
      for (const file of files.slice(0, Math.max(0, 2 - styleReferences.length))) {
        onAddStyleReference(file);
      }
    } else if (mode === "depth" && !depthUploadBusy) {
      onUploadDepthReference(files[0]);
    }
  };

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

  return (
    <section
      className={`workflow-canvas guidance-canvas ${dragActive ? "is-dragging" : ""}`.trim()}
      aria-label={c("Visual guidance")}
      onDragOver={(event) => {
        if (mode === "relay") return;
        event.preventDefault();
        if (!dragActive) setDragActive(true);
      }}
      onDragLeave={(event) => {
        if (event.currentTarget === event.target) setDragActive(false);
      }}
      onDrop={handleDrop}
    >
      <div className="workflow-canvas__header">
        <div className="workflow-canvas__title">
          <Compass size={15} aria-hidden="true" />
          <strong>{c("Visual guidance")}</strong>
        </div>
        {tabs.length > 1 && (
          <div
            id="guidance-canvas-mode"
            className="segmented segmented--tight"
            role="group"
            aria-label={c("Guidance source")}
          >
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`segmented__option ${mode === tab.id ? "is-active" : ""}`}
                aria-pressed={mode === tab.id}
                onClick={() => onModeChange(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>
        )}
      </div>

      {mode === "style" && (
        <>
          {styleError && (
            <p className="workflow-canvas__error" role="alert">
              {styleError}
            </p>
          )}
          {styleReferences.length > 0 ? (
            <div className="workflow-canvas__strip">
              {styleReferences.map((ref, index) => (
                <div className="workflow-canvas__card" key={`${ref.id}-${index}`}>
                  <img
                    src={ref.thumbnail_url ?? ref.url}
                    alt={c("Style reference {number} preview", { number: index + 1 })}
                  />
                  <div className="workflow-canvas__card-meta">
                    <strong>{c("Reference {number}", { number: index + 1 })}</strong>
                    <button
                      type="button"
                      className="icon-button"
                      aria-label={c("Remove")}
                      onClick={() => onRemoveStyleReference(index)}
                    >
                      <X size={13} aria-hidden="true" />
                    </button>
                  </div>
                </div>
              ))}
              {styleReferences.length < 2 && (
                <label className="workflow-canvas__card workflow-canvas__card--add">
                  <Upload size={16} aria-hidden="true" />
                  <span>{styleUploadBusy ? c("Uploading…") : c("Add second reference")}</span>
                  <input
                    className="sr-only"
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    disabled={styleUploadBusy}
                    onChange={(event) => {
                      const f = event.target.files?.[0];
                      if (f) onAddStyleReference(f);
                      event.target.value = "";
                    }}
                  />
                </label>
              )}
            </div>
          ) : (
            <label className="workflow-canvas__dropzone workflow-canvas__dropzone--compact">
              <Upload size={17} aria-hidden="true" />
              <span>{c("Add one or two Style Reference images.")}</span>
              <input
                className="sr-only"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                disabled={styleUploadBusy}
                onChange={(event) => {
                  const f = event.target.files?.[0];
                  if (f) onAddStyleReference(f);
                  event.target.value = "";
                }}
              />
            </label>
          )}
          {styleReferences.length === 2 && (
            <div className="workflow-canvas__controls">
              <button
                type="button"
                className="workflow-canvas__action-chip"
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
            <p className="workflow-canvas__error" role="alert">
              {depthError}
            </p>
          )}
          {depthReference ? (
            <div className="workflow-canvas__strip">
              <div className="workflow-canvas__card">
                <img
                  src={depthReference.thumbnail_url ?? depthReference.url}
                  alt={c("Structure reference preview")}
                />
                <div className="workflow-canvas__card-meta">
                  <strong>{c("Depth")}</strong>
                  <button
                    type="button"
                    className="icon-button"
                    aria-label={c("Remove structure reference")}
                    onClick={onRemoveDepthReference}
                  >
                    <X size={13} aria-hidden="true" />
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <label className="workflow-canvas__dropzone workflow-canvas__dropzone--compact">
              <Upload size={17} aria-hidden="true" />
              <span>{c("Depth keeps the reference layout and pose while your prompt controls the new image. Use one reference at a time.")}</span>
              <input
                className="sr-only"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                disabled={depthUploadBusy}
                onChange={(event) => {
                  const f = event.target.files?.[0];
                  if (f) onUploadDepthReference(f);
                  event.target.value = "";
                }}
              />
            </label>
          )}
          <div className="workflow-canvas__controls">
            {depthModes.length > 0 && (
              <div className="workflow-canvas__control">
                <label htmlFor="guidance-depth-mode">{c("Mode")}</label>
                <Select
                  id="guidance-depth-mode"
                  compact
                  value={depthMode}
                  onChange={(value) => onDepthModeChange(value as StructureControlMode)}
                  options={depthModes.map((item) => ({ value: item.id, label: c(item.label) }))}
                />
              </div>
            )}
            <div className="workflow-canvas__control">
              <label htmlFor="guidance-depth-strength">{c("Strength")}</label>
              <input
                id="guidance-depth-strength"
                type="number"
                min="0.05"
                max="2"
                step="0.05"
                className="workflow-canvas__num"
                value={depthStrength}
                onChange={(event) => onDepthStrengthChange(event.target.value)}
              />
            </div>
          </div>
        </>
      )}

      {mode === "relay" && (
        <div className="workflow-canvas__controls workflow-canvas__controls--flush">
          {relayModes.length > 0 && (
            <div className="workflow-canvas__control">
              <label htmlFor="guidance-relay-mode">{c("Mode")}</label>
              <Select
                id="guidance-relay-mode"
                compact
                value={relayMode === "off" ? (relayModes[0]?.id ?? "fast") : relayMode}
                onChange={(value) => onRelayModeChange(value as Exclude<VisualRelayMode, "off">)}
                options={relayModes.map((item) => ({ value: item.id, label: c(item.label) }))}
              />
            </div>
          )}
          {sourcePresets.length > 0 && (
            <div className="workflow-canvas__control">
              <label htmlFor="guidance-relay-source">{c("Source style")}</label>
              <Select
                id="guidance-relay-source"
                compact
                value={sourcePreset}
                onChange={onSourcePresetChange}
                options={sourcePresets.map((item) => ({ value: item.id, label: c(item.label) }))}
              />
            </div>
          )}
          {targetPresets.length > 0 && (
            <div className="workflow-canvas__control">
              <label htmlFor="guidance-relay-target">{c("Target style")}</label>
              <Select
                id="guidance-relay-target"
                compact
                value={targetPreset}
                onChange={onTargetPresetChange}
                options={targetPresets.map((item) => ({ value: item.id, label: c(item.label) }))}
              />
            </div>
          )}
        </div>
      )}
    </section>
  );
}
