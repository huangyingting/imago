import {
  Brush,
  Check,
  Columns2,
  LoaderCircle,
  Save,
  ScanFace,
  X,
} from "lucide-react";
import { createPortal } from "react-dom";

import { Tooltip } from "../../components/Tooltip";
import type { NotificationInput } from "../../hooks/useNotifications";
import type { ImageRecord } from "../../types/api";

import { useRedrawEditor } from "./useRedrawEditor";
import { RedrawHistory, RedrawInspector, RedrawStage, RedrawToolbars } from "./RedrawEditorParts";

export interface RedrawEditorModalProps {
  image: ImageRecord;
  initialPrompt?: string;
  onClose: () => void;
  onSaved?: (saved: ImageRecord) => void;
  onNotify: (notification: NotificationInput) => void;
}

export function RedrawEditorModal(props: RedrawEditorModalProps) {
  const editor = useRedrawEditor(props);
  const {
    onClose,
    t,
    stageMode,
    setStageMode,
    saving,
    activeStep,
    handleSaveToGallery,
    activeStepSaved,
  } = editor;

  const modal = (
    <div
      className="modal-layer redraw-editor__backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <section
        className="modal redraw-editor"
        role="dialog"
        aria-modal="true"
        aria-label={t("Region redraw editor")}
      >
        <header className="redraw-editor__head">
          <div className="redraw-editor__title-wrap">
            <span className="redraw-editor__emblem" aria-hidden="true">
              <ScanFace size={15} />
            </span>
            <h2 className="redraw-editor__title">{t("Region redraw editor")}</h2>
            <span className="redraw-editor__meta">
              {activeStep.width} × {activeStep.height}
              {activeStep.totalMs ? ` · ${(activeStep.totalMs / 1000).toFixed(1)}s` : ""}
            </span>
          </div>

          <div className="redraw-editor__head-actions">
            {activeStep.previewId && (
              <div className="segmented segmented--tight redraw-editor__stage-tabs" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={stageMode === "compare"}
                  className={`segmented__option ${stageMode === "compare" ? "is-active" : ""}`}
                  onClick={() => setStageMode("compare")}
                >
                  <Columns2 size={13} aria-hidden="true" />
                  <span>{t("Compare")}</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={stageMode === "edit"}
                  className={`segmented__option ${stageMode === "edit" ? "is-active" : ""}`}
                  onClick={() => setStageMode("edit")}
                >
                  <Brush size={13} aria-hidden="true" />
                  <span>{t("Continue editing")}</span>
                </button>
              </div>
            )}

            <button
              type="button"
              className="button button--primary button--small redraw-editor__save-btn"
              disabled={!activeStep.previewId || saving || activeStepSaved}
              aria-busy={saving}
              onClick={() => void handleSaveToGallery()}
            >
              {saving ? (
                <LoaderCircle size={14} className="spin" aria-hidden="true" />
              ) : activeStepSaved ? (
                <Check size={14} aria-hidden="true" />
              ) : (
                <Save size={14} aria-hidden="true" />
              )}
              <span>{activeStepSaved ? t("Saved") : t("Save to Gallery")}</span>
            </button>

            <span className="redraw-editor__divider" aria-hidden="true" />

            <Tooltip label={t("Close")} placement="bottom">
              <button
                type="button"
                className="icon-button icon-button--quiet redraw-editor__close"
                aria-label={t("Close")}
                onClick={onClose}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          </div>
        </header>

        <div className="redraw-editor__body">
          {/* Left: Toolbar + Interactive Darkroom Stage + Timeline */}
          <div className="redraw-editor__workspace">
            <RedrawToolbars editor={editor} />

            {/* Canvas or Before/After Comparison Stage */}
            <RedrawStage editor={editor} />

            {/* Footer status & non-destructive history strip */}
            <RedrawHistory editor={editor} />
          </div>

          {/* Right: Imago Studio Inspector Rail */}
          <RedrawInspector editor={editor} />
        </div>
      </section>
    </div>
  );

  return createPortal(modal, document.body);
}
