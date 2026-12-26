import { ImagePlus, Scissors, Sparkles, Upload, X } from "lucide-react";

import { useDropZone } from "../../../hooks/useDropZone";
import { ImageFileInput } from "../../../components/ImageFileInput";
import { Select } from "../../../components/Select";
import { Badge, Button, Dropzone, FileButton, IconButton } from "../../../components/ui";
import { maskRole } from "../../../lib/generation/references";
import type { ComposerLimits, ModelBackend, ReferenceMode } from "../../../types/api";
import type { ComposerTranslate } from "../text";
import { CanvasControl, CanvasReferenceCard } from "./CanvasParts";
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
      className={`workflow-canvas flex flex-col gap-2.5 py-3 px-3.5 rounded-sm border transition-[border-color,background-color] duration-140 ease-(--ease) ${
        dragActive ? "is-dragging border-accent bg-accent-soft" : "border-line bg-surface"
      } ${isCutout ? "flex-1 min-h-[300px]" : ""}`.trim()}
      aria-label={c(isCutout ? "Remove background" : "Image editing")}
      {...dropHandlers}
    >
      <div className="flex items-center justify-between gap-2.5 flex-wrap">
        <div className="flex items-center gap-[7px] text-xs font-semibold text-ink">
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
            <Badge tone="neutral" mono className="workflow-canvas__count">
              {references.length} / {maxReferences}
            </Badge>
          )}
        </div>
        <FileButton
          variant="secondary"
          size="compact"
          className="workflow-canvas__upload-btn h-[var(--compact-control-height,_28px)] border-line-strong text-ink text-[length:var(--compact-control-font-size,var(--step-1))]"
          icon={<Upload size={13} aria-hidden="true" />}
          inputId="edit-source"
          multiple={multiRef}
          disabled={uploadBusy || (multiRef && references.length >= maxReferences)}
          onFiles={onUploadSource}
        >
          <span>
            {uploadBusy
              ? c("Uploading…")
              : multiRef
                ? c("Add references")
                : references.length > 0
                  ? c("Replace image")
                  : c("Upload image")}
          </span>
        </FileButton>
      </div>

      {sourceError && (
        <p className="field__error" role="alert">
          {sourceError}
        </p>
      )}

      {isCutout ? (
        references.length > 0 ? (
          <div className="media-checkerboard relative grid place-items-center flex-1 min-h-[220px] p-3 border border-line rounded-sm overflow-hidden">
            <img className="max-w-full max-h-[360px] object-contain rounded-xs"
              src={`/v1/identity-references/${encodeURIComponent(references[0])}`}
              alt={c("Source image")}
            />
            <IconButton
              className="workflow-canvas__cutout-remove top-2 right-2 absolute"
              label={c("Remove")}
              tooltip={false}
              onClick={() => onRemoveReference(0)}
            >
              <X size={15} aria-hidden="true" />
            </IconButton>
          </div>
        ) : (
          <Dropzone as="label" htmlFor="edit-source" className="workflow-canvas__dropzone flex-1 min-h-[200px] p-6">
            <Upload size={22} aria-hidden="true" />
            <strong className="text-ink text-sm font-semibold">{c("Upload image")}</strong>
            <span className="max-w-[440px] text-xs leading-[1.5]">
              {c(
                "Upload a source image to extract its subject onto a transparent PNG background. Prompt is optional.",
              )}
            </span>
          </Dropzone>
        )
      ) : references.length > 0 ? (
        <div className="flex gap-2.5 overflow-x-auto pb-0.5">
          {references.map((refId, index) => (
            <CanvasReferenceCard
              key={`${refId}-${index}`}
              src={`/v1/identity-references/${encodeURIComponent(refId)}/thumbnail`}
              alt={multiRef ? `<image${index + 1}>` : c("Source image")}
              caption={multiRef ? `<image${index + 1}>` : c("Source image")}
              actions={
                <>
                  {multiRef && (
                    <Button
                      size="compact"
                      className="workflow-canvas__chip border-line-strong text-ink min-h-5.5 h-5.5 py-0 px-1.5 text-2xs"
                      onClick={() => onInsertTag(`<image${index + 1}>`)}
                    >
                      {c("Insert")}
                    </Button>
                  )}
                  <IconButton
                    label={c("Remove")}
                    tooltip={false}
                    onClick={() => onRemoveReference(index)}
                  >
                    <X size={13} aria-hidden="true" />
                  </IconButton>
                </>
              }
            />
          ))}
        </div>
      ) : (
        <Dropzone as="label" htmlFor="edit-source" compact className="workflow-canvas__dropzone">
          <ImagePlus size={18} aria-hidden="true" />
          <span className="text-xs leading-[1.5]">
            {c(
              "Upload up to {max} reference images and reference them in your instruction as <image1>, <image2>, etc.",
              { max: maxReferences },
            )}
          </span>
        </Dropzone>
      )}

      <div className="workflow-canvas__controls pt-2 border-t border-t-line flex flex-wrap items-center gap-y-2 gap-x-4">
        {supportsSizing && (
          <>
            {referenceResolution && (
            <CanvasControl htmlFor="edit-resolution" label={c("Reference size")}>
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
            </CanvasControl>
            )}
            <CanvasControl htmlFor="edit-canvas-size" label={c("Output size")}>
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
            </CanvasControl>
            {backend?.output_alpha && !isCutout && (
              <Button
                id="edit-transparent-png"
                size="compact"
                className="workflow-canvas__action-chip h-[var(--compact-control-height,_28px)] border-line-strong text-ink text-[length:var(--compact-control-font-size,var(--step-1))]"
                icon={<Sparkles size={13} aria-hidden="true" />}
                onClick={onAddTransparentPng}
              >
                <span>{c("Add transparent PNG")}</span>
              </Button>
            )}
          </>
        )}
        {maskRole(referenceMode) && (
          <Field id="edit-mask" label={c("Mask")} inline error={maskError}>
            <ImageFileInput
              id="edit-mask"
              className="structure-control__file w-full text-muted font-[inherit] text-xs disabled:opacity-65 disabled:cursor-progress"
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
