import { useState } from "react";
import { ImagePlus, Scissors, Sparkles, Upload, X } from "lucide-react";

import { Select } from "../../../components/Select";
import { maskRole } from "../../../lib/generation/references";
import type { ComposerLimits, ModelBackend, ReferenceMode } from "../../../types/api";
import type { ComposerTranslate } from "../text";
import { StudioField as Field } from "./StudioField";

interface WorkflowCanvasProps {
  /** The selected model's declaration of the edit mode. */
  referenceMode?: ReferenceMode;
  backend?: ModelBackend;
  references: string[];
  maxReferences: number;
  uploadBusy: boolean;
  resolution: string;
  /** The published reference sizes; the size control waits for them. */
  referenceResolution?: ComposerLimits["reference_resolution"];
  useSourceSize: boolean;
  sourceError?: string;
  resolutionError?: string;
  maskError?: string;
  strengthValue?: string;
  strengthError?: string;
  onUploadSource: (files: FileList | null) => void;
  onUploadMask: (files: FileList | null) => void;
  onInsertTag: (tag: string) => void;
  onRemoveReference: (index: number) => void;
  onResolutionChange: (value: string) => void;
  onUseSourceSizeChange: (useSource: boolean) => void;
  onStrengthChange: (value: string) => void;
  onAddTransparentPng: () => void;
  text: ComposerTranslate;
}

export function WorkflowCanvas({
  referenceMode,
  backend,
  references,
  maxReferences,
  uploadBusy,
  resolution,
  referenceResolution,
  useSourceSize,
  sourceError,
  resolutionError,
  maskError,
  strengthValue,
  strengthError,
  onUploadSource,
  onUploadMask,
  onInsertTag,
  onRemoveReference,
  onResolutionChange,
  onUseSourceSizeChange,
  onStrengthChange,
  onAddTransparentPng,
  text: c,
}: WorkflowCanvasProps) {
  const [dragActive, setDragActive] = useState(false);
  // A mode whose result keeps alpha is a cutout of one source image.
  const isCutout = Boolean(referenceMode?.alpha_output);
  const multiRef = maxReferences > 1;
  const supportsSizing = maxReferences > 1 || Boolean(backend?.output_alpha);

  const handleDrop = (event: React.DragEvent<HTMLElement>) => {
    event.preventDefault();
    setDragActive(false);
    if (uploadBusy) return;
    if (event.dataTransfer.files?.length) {
      onUploadSource(event.dataTransfer.files);
    }
  };

  return (
    <section
      className={`workflow-canvas ${isCutout ? "workflow-canvas--cutout" : ""} ${dragActive ? "is-dragging" : ""}`.trim()}
      aria-label={c(isCutout ? "Remove background" : "Image editing")}
      onDragOver={(event) => {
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
          {isCutout ? (
            <Scissors size={15} aria-hidden="true" />
          ) : (
            <ImagePlus size={15} aria-hidden="true" />
          )}
          <strong>
            {c(isCutout ? "Remove background" : "Reference images")}
          </strong>
          {isCutout && backend?.output_alpha && (
            <span className="workflow-canvas__badge">RGBA PNG</span>
          )}
          {multiRef && (
            <span className="workflow-canvas__count">
              {references.length} / {maxReferences}
            </span>
          )}
        </div>
        <label className="workflow-canvas__upload-btn">
          <Upload size={13} aria-hidden="true" />
          <span>
            {uploadBusy
              ? c("Uploading…")
              : multiRef
                ? c("Add references")
                : references.length > 0
                  ? c("Replace image")
                  : c("Upload image")}
          </span>
          <input
            id="edit-source"
            className="sr-only"
            type="file"
            accept="image/png,image/jpeg,image/webp"
            multiple={multiRef}
            disabled={uploadBusy || (multiRef && references.length >= maxReferences)}
            onChange={(event) => {
              onUploadSource(event.target.files);
              event.target.value = "";
            }}
          />
        </label>
      </div>

      {sourceError && (
        <p className="workflow-canvas__error" role="alert">
          {sourceError}
        </p>
      )}

      {isCutout ? (
        references.length > 0 ? (
          <div className="workflow-canvas__cutout-stage">
            <img
              src={`/v1/identity-references/${encodeURIComponent(references[0])}`}
              alt={c("Source image")}
            />
            <button
              type="button"
              className="icon-button workflow-canvas__cutout-remove"
              aria-label={c("Remove")}
              onClick={() => onRemoveReference(0)}
            >
              <X size={15} aria-hidden="true" />
            </button>
          </div>
        ) : (
          <label htmlFor="edit-source" className="workflow-canvas__dropzone">
            <Upload size={22} aria-hidden="true" />
            <strong>{c("Upload image")}</strong>
            <span>
              {c(
                "Upload a source image to extract its subject onto a transparent PNG background. Prompt is optional.",
              )}
            </span>
          </label>
        )
      ) : references.length > 0 ? (
        <div className="workflow-canvas__strip">
          {references.map((refId, index) => (
            <div className="workflow-canvas__card" key={`${refId}-${index}`}>
              <img
                src={`/v1/identity-references/${encodeURIComponent(refId)}/thumbnail`}
                alt={multiRef ? `<image${index + 1}>` : c("Source image")}
              />
              <div className="workflow-canvas__card-meta">
                <strong>
                  {multiRef ? `<image${index + 1}>` : c("Source image")}
                </strong>
                <div className="workflow-canvas__card-actions">
                  {multiRef && (
                    <button
                      type="button"
                      className="workflow-canvas__chip"
                      onClick={() => onInsertTag(`<image${index + 1}>`)}
                    >
                      {c("Insert")}
                    </button>
                  )}
                  <button
                    type="button"
                    className="icon-button"
                    aria-label={c("Remove")}
                    onClick={() => onRemoveReference(index)}
                  >
                    <X size={13} aria-hidden="true" />
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <label htmlFor="edit-source" className="workflow-canvas__dropzone workflow-canvas__dropzone--compact">
          <ImagePlus size={18} aria-hidden="true" />
          <span>
            {c(
              "Upload up to 10 reference images and reference them in your instruction as <image1>, <image2>, etc.",
            )}
          </span>
        </label>
      )}

      <div className="workflow-canvas__controls">
        {supportsSizing && (
          <>
            {referenceResolution && (
            <div className="workflow-canvas__control">
              <label htmlFor="edit-resolution">{c("Reference size")}</label>
              <Select
                id="edit-resolution"
                compact
                invalid={Boolean(resolutionError)}
                value={[...referenceResolution.choices, 0].map(String).includes(resolution)
                  ? resolution
                  : String(referenceResolution.default)}
                onChange={onResolutionChange}
                options={[
                  ...referenceResolution.choices.map((size) => ({ value: String(size), label: `${size} px` })),
                  { value: "0", label: c("Original size") },
                ]}
              />
            </div>
            )}
            <div className="workflow-canvas__control">
              <label htmlFor="edit-canvas-size">{c("Output size")}</label>
              <Select
                id="edit-canvas-size"
                compact
                value={useSourceSize ? "source" : "custom"}
                onChange={(value) => onUseSourceSizeChange(value === "source")}
                options={[
                  { value: "source", label: c("Match source") },
                  { value: "custom", label: c("Custom framing") },
                ]}
              />
            </div>
            {backend?.output_alpha && !isCutout && (
              <button
                type="button"
                id="edit-transparent-png"
                className="workflow-canvas__action-chip"
                onClick={onAddTransparentPng}
              >
                <Sparkles size={13} aria-hidden="true" />
                <span>{c("Add transparent PNG")}</span>
              </button>
            )}
          </>
        )}
        {maskRole(referenceMode) && (
          <Field id="edit-mask" label={c("Mask")} inline error={maskError}>
            <input
              id="edit-mask"
              className="structure-control__file"
              type="file"
              accept="image/png,image/jpeg,image/webp"
              onChange={(event) => onUploadMask(event.target.files)}
            />
          </Field>
        )}
        {referenceMode?.strength && (
          <Field id="edit-strength" label={c("Strength")} inline error={strengthError}>
            <input
              id="edit-strength"
              type="number"
              min={referenceMode.strength[0]}
              max={referenceMode.strength[1]}
              step="0.05"
              value={strengthValue ?? "1"}
              onChange={(event) => onStrengthChange(event.target.value)}
            />
          </Field>
        )}
      </div>
    </section>
  );
}
