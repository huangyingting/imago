import {
  Images,
  MessagesSquare,
  PanelLeft,
  Upload,
} from "lucide-react";

import { useI18n } from "../../../i18n";
import { Button, FileButton, HelpTip, Notice } from "../../../ui";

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
          <Button
            variant="secondary"
            size="small"
            icon={<PanelLeft size={14} aria-hidden="true" />}
            onClick={onToggleSidebar}
            aria-expanded={sidebarOpen}
          >
            <span>
              {t("Sessions")} ({sessionCount})
            </span>
          </Button>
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
          <FileButton
            variant="primary"
            accept="image/*"
            busy={uploadingSource}
            icon={<Upload size={16} aria-hidden="true" />}
            onFiles={(files) => onUploadSource(files[0])}
          >
            <span>{uploadingSource ? t("Uploading…") : t("Upload photo")}</span>
          </FileButton>

          <Button
            variant="secondary"
            disabled={uploadingSource}
            icon={<Images size={16} aria-hidden="true" />}
            onClick={onPickFromGallery}
          >
            <span>{t("Pick from Gallery")}</span>
          </Button>

          {hasActiveSession && (
            <Button variant="text" onClick={onBackToActiveSession}>
              {t("Back to active session")}
            </Button>
          )}
        </div>
      </div>
    </section>
  );
}
