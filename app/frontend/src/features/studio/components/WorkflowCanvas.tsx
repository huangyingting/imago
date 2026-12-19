import { ImagePlus, Scissors, Sparkles, X } from "lucide-react";

import { Select } from "../../../components/Select";
import type { ModelBackend } from "../../../types/api";
import type { ComposerTranslate } from "../text";
import { StudioField as Field } from "./StudioField";

interface WorkflowCanvasProps {
  mode: "instruction" | "remove_background" | string;
  backend?: ModelBackend;
  references: string[];
  maxReferences: number;
  uploadBusy: boolean;
  resolution: string;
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
  mode,
  backend,
  references,
  maxReferences,
  uploadBusy,
  resolution,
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
  const isCutout = mode === "remove_background";
  const multiRef = maxReferences > 1 && !isCutout;
  const supportsSizing = maxReferences > 1 || Boolean(backend?.output_alpha);

  return (
    <section
      className="workflow-canvas"
      aria-label={c(isCutout ? "Remove background" : "Image editing")}
    >
      <div className="workflow-canvas__header">
        <div className="workflow-canvas__title">
          {isCutout ? (
            <Scissors size={16} aria-hidden="true" />
          ) : (
            <ImagePlus size={16} aria-hidden="true" />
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
        <label className="button button--secondary button--sm workflow-canvas__upload">
          <ImagePlus size={14} aria-hidden="true" />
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

      {references.length > 0 ? (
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
                      className="button button--ghost button--sm"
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
                    <X size={14} aria-hidden="true" />
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <p className="workflow-canvas__empty">
          {c(
            isCutout
              ? "Upload a source image to extract its subject onto a transparent PNG background. Prompt is optional."
              : "Upload up to 10 reference images and reference them in your instruction as <image1>, <image2>, etc.",
          )}
        </p>
      )}

      <div className="workflow-canvas__controls">
        {supportsSizing && (
          <>
            <Field
              id="edit-resolution"
              label={c("Reference size")}
              inline
              error={resolutionError}
            >
              <Select
                id="edit-resolution"
                compact
                value={resolution}
                onChange={onResolutionChange}
                options={[
                  { value: "1024", label: "1024 px" },
                  { value: "2048", label: "2048 px" },
                  { value: "0", label: c("Original size") },
                ]}
              />
            </Field>
            <Field id="edit-canvas-size" label={c("Output size")} inline>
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
            </Field>
            {backend?.output_alpha && mode === "instruction" && (
              <button
                type="button"
                id="edit-transparent-png"
                className="button button--ghost button--sm"
                onClick={onAddTransparentPng}
              >
                <Sparkles size={14} aria-hidden="true" />
                {c("Add transparent PNG")}
              </button>
            )}
          </>
        )}
        {backend?.edit_mask && (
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
        {mode !== "instruction" && mode !== "remove_background" && (
          <Field id="edit-strength" label={c("Strength")} inline error={strengthError}>
            <input
              id="edit-strength"
              type="number"
              min="0"
              max="1"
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
