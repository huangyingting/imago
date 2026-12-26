import {
  AlertTriangle,
  Brush,
  GitBranch,
  ImagePlus,
  Images,
  LoaderCircle,
  Send,
  X,
} from "lucide-react";
import type { RefObject } from "react";

import { ImageQualityNotice } from "../../../components/ImageQualityNotice";
import { useI18n } from "../../../i18n";
import type { EditSessionTurn, IdentityReference } from "../../../types/api";
import { Notice, Tooltip } from "../../../ui";
import { referenceThumbnailUrl } from "../../../lib/images";

export interface EditTurnComposerProps {
  composerInputRef: RefObject<HTMLTextAreaElement | null>;
  instruction: string;
  onInstructionChange: (value: string) => void;
  effectiveParentTurn: EditSessionTurn | null;
  depthWarningMessage: string | null;
  onBranchFromOriginal: () => void;
  maskRef: IdentityReference | null;
  extraRefs: IdentityReference[];
  extraBudget: number;
  uploadingExtra: boolean;
  sendingTurn: boolean;
  composerError: string | null;
  onOpenMaskPainter: () => void;
  onClearMask: () => void;
  onInsertToken: (token: string) => void;
  onRemoveExtraRef: (refId: string) => void;
  onUploadExtraRef: (file: File) => void;
  onOpenExtraRefGallery: () => void;
  onSubmit: () => void;
}

export function EditTurnComposer({
  composerInputRef,
  instruction,
  onInstructionChange,
  effectiveParentTurn,
  depthWarningMessage,
  onBranchFromOriginal,
  maskRef,
  extraRefs,
  extraBudget,
  uploadingExtra,
  sendingTurn,
  composerError,
  onOpenMaskPainter,
  onClearMask,
  onInsertToken,
  onRemoveExtraRef,
  onUploadExtraRef,
  onOpenExtraRefGallery,
  onSubmit,
}: EditTurnComposerProps) {
  const { t } = useI18n();

  return (
    <form
      className="edit-composer"
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      <div className="edit-composer__context">
        <div className="edit-composer__target-group">
          <span className="edit-composer__target">
            <GitBranch size={13} aria-hidden="true" />
            <span>
              {effectiveParentTurn
                ? t("Editing Turn #{index}", {
                    index: effectiveParentTurn.index,
                  })
                : t("Editing Original photo")}
            </span>
          </span>
          {depthWarningMessage && (
            <Tooltip label={depthWarningMessage} placement="top" openOnClick>
              <button
                type="button"
                className="chip chip--sm chip--amber edit-composer__depth-badge"
                aria-label={depthWarningMessage}
              >
                <AlertTriangle size={12} aria-hidden="true" />
                <span>
                  {t("Depth {depth}", {
                    depth: effectiveParentTurn?.chain_depth ?? 0,
                  })}
                </span>
              </button>
            </Tooltip>
          )}
        </div>
        {effectiveParentTurn && (
          <button
            type="button"
            className="text-button"
            onClick={onBranchFromOriginal}
          >
            {t("Branch from Original")}
          </button>
        )}
      </div>

      {(extraRefs.length > 0 || maskRef) && (
        <div className="surface-row surface-row--wrap surface-row--tight edit-composer__refs">
          {maskRef && (
            <span className="chip chip--sm edit-composer__ref-pill edit-composer__ref-pill--mask">
              <img
                className="media-cover"
                src={
                  maskRef.thumbnail_url || referenceThumbnailUrl(maskRef.id)
                }
                alt={t("Masked region")}
              />
              <button
                type="button"
                className="text-button"
                onClick={onOpenMaskPainter}
              >
                {t("Masked region")}
              </button>
              <button
                type="button"
                className="edit-composer__ref-remove"
                aria-label={t("Clear mask")}
                onClick={onClearMask}
              >
                <X size={12} aria-hidden="true" />
              </button>
            </span>
          )}
          {extraRefs.map((ref, idx) => {
            const token = `{{ref${idx + 2}}}`;
            return (
              <span key={ref.id} className="chip chip--sm edit-composer__ref-pill">
                <img
                  className="media-cover"
                  src={ref.thumbnail_url || referenceThumbnailUrl(ref.id)}
                  alt={token}
                />
                <Tooltip
                  label={t("Insert {token} into instruction", { token })}
                  placement="top"
                >
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => onInsertToken(token)}
                  >
                    {token}
                  </button>
                </Tooltip>
                <button
                  type="button"
                  className="edit-composer__ref-remove"
                  aria-label={t("Remove reference")}
                  onClick={() => onRemoveExtraRef(ref.id)}
                >
                  <X size={12} aria-hidden="true" />
                </button>
              </span>
            );
          })}
          {extraRefs.map((ref, idx) =>
            ref.quality && ref.quality.warnings.length > 0 ? (
              <ImageQualityNotice
                key={`extra-quality-${ref.id}`}
                quality={ref.quality}
                badge
                label={`{{ref${idx + 2}}}`}
              />
            ) : null,
          )}
        </div>
      )}

      {composerError && (
        <Notice tone="danger" compact role="alert">
          {composerError}
        </Notice>
      )}

      <textarea
        ref={composerInputRef}
        className="field-control edit-composer__input"
        rows={2}
        value={instruction}
        onChange={(event) => onInstructionChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.nativeEvent.isComposing || event.keyCode === 229) {
            return;
          }
          if (
            event.key === "Enter" &&
            (!event.shiftKey || event.metaKey || event.ctrlKey)
          ) {
            event.preventDefault();
            onSubmit();
          }
        }}
        placeholder={t(
          "Describe what to change… e.g. \"Change the jacket to beige linen and make the lighting warmer\"",
        )}
        aria-label={t("Edit instruction")}
      />

      <div className="surface-row surface-row--between edit-composer__foot">
        <div className="edit-composer__attach">
          <Tooltip label={t("Add ref")} placement="top">
            <label
              className={`icon-button edit-file-trigger ${
                uploadingExtra || extraRefs.length >= extraBudget
                  ? "is-disabled"
                  : ""
              }`}
              aria-label={t("Add ref")}
            >
              {uploadingExtra ? (
                <LoaderCircle size={15} className="spin" aria-hidden="true" />
              ) : (
                <ImagePlus size={15} aria-hidden="true" />
              )}
              <input
                type="file"
                accept="image/*"
                disabled={uploadingExtra || extraRefs.length >= extraBudget}
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) {
                    onUploadExtraRef(file);
                    event.target.value = "";
                  }
                }}
              />
            </label>
          </Tooltip>
          <Tooltip
            label={maskRef ? t("Edit mask") : t("Paint mask")}
            placement="top"
          >
            <button
              type="button"
              className={`icon-button ${maskRef ? "is-active" : ""}`}
              aria-label={maskRef ? t("Edit mask") : t("Paint mask")}
              onClick={onOpenMaskPainter}
            >
              <Brush size={15} aria-hidden="true" />
            </button>
          </Tooltip>
          <Tooltip label={t("From Gallery")} placement="top">
            <button
              type="button"
              className="icon-button"
              aria-label={t("From Gallery")}
              disabled={extraRefs.length >= extraBudget}
              onClick={onOpenExtraRefGallery}
            >
              <Images size={15} aria-hidden="true" />
            </button>
          </Tooltip>
        </div>

        <Tooltip
          label={t("Enter to send · Shift+Enter for newline")}
          placement="top"
        >
          <button
            type="submit"
            className="button button--primary button--small"
            disabled={sendingTurn || !instruction.trim()}
          >
            {sendingTurn ? (
              <LoaderCircle size={14} className="spin" aria-hidden="true" />
            ) : (
              <Send size={14} aria-hidden="true" />
            )}
            <span>{sendingTurn ? t("Sending…") : t("Send edit")}</span>
          </button>
        </Tooltip>
      </div>
    </form>
  );
}
