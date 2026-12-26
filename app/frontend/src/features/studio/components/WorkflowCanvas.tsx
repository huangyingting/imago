import { ImagePlus, Scissors, Sparkles, Upload, X } from "lucide-react";

import { useDropZone } from "../../../hooks/useDropZone";
import { ImageFileInput } from "../../../components/ImageFileInput";
import { Select } from "../../../components/Select";
import { Badge, Dropzone } from "../../../components/ui";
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
  // A mode whose result keeps alpha is a cutout of one source image.
  const isCutout = Boolean(referenceMode?.alpha_output);
  const multiRef = maxReferences > 1;
  const supportsSizing = maxReferences > 1 || Boolean(backend?.output_alpha);

  const { dragActive, dropHandlers } = useDropZone((files) => {
    if (!uploadBusy) onUploadSource(files);
  });

  return (
    <section
      className={`workflow-canvas ${isCutout ? "workflow-canvas--cutout" : ""} ${dragActive ? "is-dragging" : ""}`.trim()}
      aria-label={c(isCutout ? "Remove background" : "Image editing")}
      {...dropHandlers}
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
            <Badge tone="neutral" mono>RGBA PNG</Badge>
          )}
          {multiRef && (
            <span className="badge badge--neutral badge--mono workflow-canvas__count">
              {references.length} / {maxReferences}
            </span>
          )}
        </div>
        <label className="button button--compact workflow-canvas__upload-btn">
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
          <ImageFileInput
            id="edit-source"
            multiple={multiRef}
            disabled={uploadBusy || (multiRef && references.length >= maxReferences)}
            onFiles={onUploadSource}
          />
        </label>
      </div>

      {sourceError && (
        <p className="field__error" role="alert">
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
          <Dropzone as="label" htmlFor="edit-source" className="workflow-canvas__dropzone">
            <Upload size={22} aria-hidden="true" />
            <strong>{c("Upload image")}</strong>
            <span>
              {c(
                "Upload a source image to extract its subject onto a transparent PNG background. Prompt is optional.",
              )}
            </span>
          </Dropzone>
        )
      ) : references.length > 0 ? (
        <div className="workflow-canvas__strip">
          {references.map((refId, index) => (
            <div className="surface-card workflow-canvas__card" key={`${refId}-${index}`}>
              <img
                className="media-cover"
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
                      className="button button--compact workflow-canvas__chip"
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
        <Dropzone as="label" htmlFor="edit-source" compact className="workflow-canvas__dropzone">
          <ImagePlus size={18} aria-hidden="true" />
          <span>
            {c(
              "Upload up to {max} reference images and reference them in your instruction as <image1>, <image2>, etc.",
              { max: maxReferences },
            )}
          </span>
        </Dropzone>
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
                className="button button--compact workflow-canvas__action-chip"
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
            <ImageFileInput
              id="edit-mask"
              className="structure-control__file"
              onFiles={onUploadMask}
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
