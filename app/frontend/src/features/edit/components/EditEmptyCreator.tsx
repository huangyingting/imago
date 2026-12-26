import {
  Images,
  LoaderCircle,
  MessagesSquare,
  PanelLeft,
  Upload,
} from "lucide-react";

import { useI18n } from "../../../i18n";
import { HelpTip, Notice } from "../../../ui";

export interface EditEmptyCreatorProps {
  sessionCount: number;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  editTipsSummary: string;
  composerError: string | null;
  uploadingSource: boolean;
  hasActiveSession: boolean;
  onUploadSource: (file: File) => void;
  onPickFromGallery: () => void;
  onBackToActiveSession: () => void;
}

export function EditEmptyCreator({
  sessionCount,
  sidebarOpen,
  onToggleSidebar,
  editTipsSummary,
  composerError,
  uploadingSource,
  hasActiveSession,
  onUploadSource,
  onPickFromGallery,
  onBackToActiveSession,
}: EditEmptyCreatorProps) {
  const { t } = useI18n();

  return (
    <section className="surface-panel relative flex items-center justify-center p-4 rounded-lg">
      {sessionCount > 0 && !sidebarOpen && (
        <div className="top-3 left-3 absolute inline-flex items-center gap-1.5">
          <button
            type="button"
            className="button button--secondary button--small"
            onClick={onToggleSidebar}
            aria-expanded={sidebarOpen}
          >
            <PanelLeft size={14} aria-hidden="true" />
            <span>
              {t("Sessions")} ({sessionCount})
            </span>
          </button>
        </div>
      )}
      <div className="flex flex-col items-center gap-3 max-w-[480px] text-center">
        <div className="size-14 inline-flex items-center justify-center rounded-lg border border-[color-mix(in_srgb,var(--accent-fill)_32%,var(--line))] bg-[color-mix(in_srgb,var(--accent-fill)_14%,var(--surface))] text-ink">
          <MessagesSquare size={26} aria-hidden="true" />
        </div>
        <div className="inline-flex items-center justify-center gap-1.5">
          <h2 className="m-0 text-base">{t("Conversational image editing")}</h2>
          <HelpTip
            label={editTipsSummary}
            ariaLabel={t("How Chat edit works")}
            placement="bottom"
            iconSize={14}
          />
        </div>
        <p className="m-0 text-2xs text-muted leading-[1.6]">
          {t("Upload a photo or pick one from Gallery to start chatting edits.")}
        </p>

        {composerError && (
          <Notice tone="danger" compact role="alert">
            {composerError}
          </Notice>
        )}

        <div className="flex flex-wrap items-center justify-center gap-2.5 mt-1">
          <label className="button button--primary relative overflow-hidden [&>input[type=file]]:absolute [&>input[type=file]]:inset-0 [&>input[type=file]]:opacity-0 [&>input[type=file]]:cursor-pointer">
            {uploadingSource ? (
              <LoaderCircle size={16} className="spin" aria-hidden="true" />
            ) : (
              <Upload size={16} aria-hidden="true" />
            )}
            <span>{uploadingSource ? t("Uploading…") : t("Upload photo")}</span>
            <input
              type="file"
              accept="image/*"
              disabled={uploadingSource}
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) {
                  onUploadSource(file);
                  event.target.value = "";
                }
              }}
            />
          </label>

          <button
            type="button"
            className="button button--secondary"
            disabled={uploadingSource}
            onClick={onPickFromGallery}
          >
            <Images size={16} aria-hidden="true" />
            <span>{t("Pick from Gallery")}</span>
          </button>

          {hasActiveSession && (
            <button
              type="button"
              className="text-button"
              onClick={onBackToActiveSession}
            >
              {t("Back to active session")}
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
