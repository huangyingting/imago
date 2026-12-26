import {
  Images,
  Info,
  LoaderCircle,
  MessagesSquare,
  PanelLeft,
  Upload,
} from "lucide-react";

import { useI18n } from "../../../i18n";
import { Notice, Tooltip } from "../../../ui";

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
    <section className="surface-panel edit-creator">
      {sessionCount > 0 && !sidebarOpen && (
        <div className="edit-creator__toolbar">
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
      <div className="edit-creator__card">
        <div className="edit-creator__icon">
          <MessagesSquare size={26} aria-hidden="true" />
        </div>
        <div className="edit-creator__heading">
          <h2>{t("Conversational image editing")}</h2>
          <Tooltip label={editTipsSummary} placement="bottom">
            <button
              type="button"
              className="field__info"
              aria-label={t("How Chat edit works")}
            >
              <Info size={14} aria-hidden="true" />
            </button>
          </Tooltip>
        </div>
        <p className="edit-creator__lead">
          {t("Upload a photo or pick one from Gallery to start chatting edits.")}
        </p>

        {composerError && (
          <Notice tone="danger" compact role="alert">
            {composerError}
          </Notice>
        )}

        <div className="edit-creator__actions">
          <label className="button button--primary edit-file-trigger">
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
