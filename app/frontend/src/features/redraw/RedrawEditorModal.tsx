import {
  Brush,
  Check,
  Columns2,
  LoaderCircle,
  Save,
  ScanFace,
  X,
} from "lucide-react";
import { useRef } from "react";
import { createPortal } from "react-dom";

import { SegmentedControl } from "../../components/SegmentedControl";
import { Tooltip } from "../../components/Tooltip";
import type { NotificationInput } from "../../hooks/useNotifications";
import { useDialogFocus, useScrollLock } from "../../hooks/useOverlay";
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
  const dialogRef = useRef<HTMLElement>(null);
  // The editor joins the shared dialog stack above the image viewer: it
  // traps Tab, closes on Escape, and hands focus back to its opener.
  useScrollLock(true);
  useDialogFocus(true, onClose, dialogRef);

  const modal = (
    <div
      className="modal-layer p-[clamp(10px,2vw,24px)] z-[var(--z-modal-top)]"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <section
        className="modal surface-panel redraw-editor w-[min(1380px,_96vw)] h-[min(92vh,_920px)] max-w-[96vw] p-0 flex flex-col overflow-hidden border-line-strong shadow-lg"
        role="dialog"
        aria-modal="true"
        aria-label={t("Region redraw editor")}
        ref={dialogRef}
      >
        <header className="flex items-center justify-between gap-3 min-h-[50px] pt-0 pr-3 pb-0 pl-4 border-b border-b-line bg-panel shrink-0">
          <div className="flex items-center gap-[9px] min-w-0">
            <span className="size-[26px] inline-grid place-items-center rounded-sm bg-accent-soft border border-accent-line text-accent flex-none" aria-hidden="true">
              <ScanFace size={15} />
            </span>
            <h2 className="m-0 text-base font-semibold text-ink tracking-[-0.015em] whitespace-nowrap">{t("Region redraw editor")}</h2>
            <span className="badge badge--neutral badge--mono text-muted tabular-nums whitespace-nowrap">
              {activeStep.width} × {activeStep.height}
              {activeStep.totalMs ? ` · ${(activeStep.totalMs / 1000).toFixed(1)}s` : ""}
            </span>
          </div>

          <div className="inline-flex items-center gap-2 shrink-0">
            {activeStep.previewId && (
              <SegmentedControl
                className="segmented--tight"
                ariaLabel={t("Viewer mode")}
                value={stageMode}
                onChange={setStageMode}
                options={[
                  {
                    id: "compare",
                    label: (
                      <>
                        <Columns2 size={13} aria-hidden="true" />
                        <span>{t("Compare")}</span>
                      </>
                    ),
                  },
                  {
                    id: "edit",
                    label: (
                      <>
                        <Brush size={13} aria-hidden="true" />
                        <span>{t("Continue editing")}</span>
                      </>
                    ),
                  },
                ]}
              />
            )}

            <button
              type="button"
              className="button button--primary button--small min-h-[30px] px-[11px]"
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

            <span className="w-px h-4.5 bg-line flex-none" aria-hidden="true" />

            <Tooltip label={t("Close")} placement="bottom">
              <button
                type="button"
                className="icon-button icon-button--quiet icon-button--sm flex-none"
                aria-label={t("Close")}
                onClick={onClose}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          </div>
        </header>

        <div className="grid grid-cols-[minmax(0,1fr)_var(--side-panel-width)] flex-auto min-h-0 overflow-hidden max-desktop:grid-cols-1 max-desktop:overflow-y-auto">
          {/* Left: Toolbar + Interactive Darkroom Stage + Timeline */}
          <div className="flex flex-col min-w-0 min-h-0 bg-media">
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
