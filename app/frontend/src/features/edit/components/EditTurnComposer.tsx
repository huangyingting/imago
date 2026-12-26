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
      className="flex flex-none flex-col gap-[7px] py-2.5 px-3 border-t border-t-line bg-surface"
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      <div className="flex items-center justify-between gap-1.5 text-2xs text-muted">
        <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
          <span className="inline-flex items-center gap-[5px] font-medium">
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
                className="chip chip--sm chip--amber edit-composer__depth-badge gap-1 min-h-0 py-px px-[7px]"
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
        <div className="surface-row surface-row--wrap surface-row--tight">
          {maskRef && (
            <span className="chip chip--sm chip--accent pt-0.5 pr-[7px] pb-0.5 pl-[3px] font-mono cursor-default">
              <img
                className="media-cover size-[22px] rounded-full"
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
                className="inline-flex p-0.5 border-0 bg-transparent text-muted cursor-pointer"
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
              <span key={ref.id} className="chip chip--sm pt-0.5 pr-[7px] pb-0.5 pl-[3px] font-mono cursor-default">
                <img
                  className="media-cover size-[22px] rounded-full"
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
                  className="inline-flex p-0.5 border-0 bg-transparent text-muted cursor-pointer"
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
        className="field-control edit-composer__input min-h-[54px] max-h-[150px] py-2 px-2.5 rounded-md text-xs leading-[1.48] resize-y"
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

      <div className="surface-row surface-row--between">
        <div className="flex items-center gap-[5px]">
          <Tooltip label={t("Add ref")} placement="top">
            <label
              className={`icon-button relative overflow-hidden cursor-pointer [&>input[type=file]]:absolute [&>input[type=file]]:inset-0 [&>input[type=file]]:opacity-0 [&>input[type=file]]:cursor-pointer ${
                uploadingExtra || extraRefs.length >= extraBudget
                  ? "opacity-45 pointer-events-none"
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
