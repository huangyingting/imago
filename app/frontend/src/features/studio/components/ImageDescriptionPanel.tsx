import {
  ClipboardPaste,
  LoaderCircle,
  RotateCcw,
  Sparkles,
  Upload,
} from "lucide-react";
import {
  useEffect,
  useRef,
  useState,
} from "react";
import { useDropZone } from "../../../hooks/useDropZone";
import { fileName, formatBytes } from "../../../lib/format";
import {
  clipboardImage,
} from "../../../lib/imageDescription";
import { useI18n } from "../../../i18n";
import { Modal } from "../../../components/Modal";
import { Button, Dropzone, FileButton, Notice, Textarea } from "../../../components/ui";

export interface ImageDescriptionSession {
  file: File | null;
  description: string;
  loading: boolean;
  error: string | null;
}

interface ImageDescriptionPanelProps {
  session: ImageDescriptionSession;
  hasPrompt: boolean;
  /** The service's prompt length limit; unknown until its options load. */
  maxPromptLength?: number;
  onClose: () => void;
  onFile: (file: File) => void;
  onDescriptionChange: (description: string) => void;
  onRetry: () => void;
  onUse: () => void;
}

export function ImageDescriptionPanel({
  session,
  hasPrompt,
  maxPromptLength,
  onClose,
  onFile,
  onDescriptionChange,
  onRetry,
  onUse,
}: ImageDescriptionPanelProps) {
  const { t } = useI18n();
  const pickerRef = useRef<HTMLInputElement>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  // A dropped image replaces the current one anywhere in the panel.
  const { dragActive, dropHandlers } = useDropZone((files) => {
    const image = [...files].find((file) => file.type.startsWith("image/"));
    if (image) onFile(image);
  }, !session.loading);
  const state = !session.file
    ? "empty"
    : session.loading
      ? "loading"
      : session.description
        ? "result"
        : session.error
          ? "error"
          : "ready";

  useEffect(() => {
    if (!session.file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(session.file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [session.file]);

  const picker = (
    <FileButton
      variant="secondary"
      className={`image-description__picker aria-disabled:opacity-55 aria-disabled:cursor-progress min-h-[38px] py-2 px-3.5 gap-[7px] text-sm ${session.file ? "mt-0 max-tablet:col-span-full max-tablet:w-full" : "mt-3.5"}`}
      disabled={session.loading}
      icon={<Upload size={16} aria-hidden="true" />}
      inputRef={pickerRef}
      onFiles={(files) => onFile(files[0])}
    >
      <span>{session.file ? t("Choose another") : t("Choose image")}</span>
    </FileButton>
  );

  return (
    <Modal
      title={t("Describe an image")}
      eyebrow={t("Image to prompt")}
      onClose={onClose}
      closeLabel={t("Close image description")}
      size="lg"
      className="image-description-modal w-[min(720px,_100%)] h-[min(480px,_calc(100dvh_-_32px))]"
      contentClassName="overflow-hidden"
      initialFocusRef={pickerRef}
    >
      <div
        className="image-description size-full grid grid-rows-[minmax(0,1fr)_auto] flex-none"
        data-state={state}
        id="image-description"
        {...dropHandlers}
        onPaste={(event) => {
          const file = clipboardImage(event.clipboardData);
          if (!file) return;
          event.preventDefault();
          if (!session.loading) onFile(file);
        }}
      >
        <div className="grid content-start gap-3 min-h-0 p-4 overflow-y-auto overscroll-contain [scrollbar-gutter:stable]">
          {!session.file ? (
            <Dropzone dragging={dragActive} className="image-description__dropzone min-h-[116px] p-3.5 bg-surface-2 border text-ink cursor-default hover:border-line-strong hover:bg-surface-2 hover:text-ink">
              <span className="image-description__drop-icon hidden">
                <ClipboardPaste size={26} aria-hidden="true" />
              </span>
              <strong className="text-base">{t("Paste an image here")}</strong>
              <span className="mt-[5px] text-muted text-xs">{t("or drop a file anywhere in this panel")}</span>
              {picker}
            </Dropzone>
          ) : (
            <>
              <div className="surface-card surface-card--compact surface-card--flat image-description__source grid grid-cols-[88px_minmax(0,1fr)_auto] items-center gap-3 p-2 rounded-md max-tablet:grid-cols-[76px_minmax(0,1fr)]">
                <span
                  className="block w-[88px] h-[68px] overflow-hidden bg-surface-3 rounded-sm max-tablet:w-[76px] max-tablet:h-[68px] text-muted font-mono text-2xs tracking-[0.04em]"
                  aria-hidden="true"
                >
                  {previewUrl && <img className="media-cover" src={previewUrl} alt="" />}
                </span>
                <div className="grid gap-1 min-w-0">
                  <strong className="u-truncate text-xs">
                    {fileName(session.file.name) || t("Pasted image")}
                  </strong>
                  <span className="u-truncate text-muted font-mono text-2xs tracking-[0.04em]">{formatBytes(session.file.size)}</span>
                </div>
                {picker}
              </div>

              {session.loading && (
                <div className="image-description__status flex items-center gap-2.5 min-h-[88px] p-3.5 text-accent bg-accent-soft border border-accent-line rounded-md" role="status">
                  <LoaderCircle className="spin" size={20} aria-hidden="true" />
                  <div className="grid gap-[3px]">
                    <strong className="text-ink text-sm">{t("Describing image")}</strong>
                    <span className="text-muted text-xs">
                      {t(
                        "Runs after any active render, then extracts subject, composition, lighting, and style…",
                      )}
                    </span>
                  </div>
                </div>
              )}

              {!session.loading && session.description && (
                <div className="image-description__result grid gap-[7px]">
                  <div className="field__label-row">
                    <label htmlFor="image-description-result">
                      {t("Reusable prompt")}
                    </label>
                    <span>{t("Editable")}</span>
                  </div>
                  <Textarea
                    id="image-description-result"
                    translucent
                    className="min-h-[160px] py-[11px] px-3 leading-[1.55]"
                    rows={8}
                    maxLength={maxPromptLength}
                    value={session.description}
                    onChange={(event) =>
                      onDescriptionChange(event.target.value)
                    }
                  />
                </div>
              )}
            </>
          )}

          {session.error && (
            <Notice
              tone="danger"
              role="alert"
              action={
                session.file ? (
                  <Button
                    variant="text"
                    className="text-xs"
                    icon={<RotateCcw size={14} aria-hidden="true" />}
                    onClick={onRetry}
                  >
                    {t("Retry")}
                  </Button>
                ) : undefined
              }
            >
              <span>{session.error}</span>
            </Notice>
          )}
        </div>

        <footer className="image-description__footer flex items-center justify-between gap-3 py-3 px-4 border-t border-t-line max-tablet:items-stretch max-tablet:flex-col">
          <p className="text-muted text-2xs">
            {t("The image stays local and is never saved by the service.")}
          </p>
          <Button
            variant="primary"
            className="min-h-[38px] py-2 px-3.5 gap-[7px] text-sm max-tablet:w-full"
            disabled={!session.description.trim() || session.loading}
            icon={<Sparkles size={17} aria-hidden="true" />}
            onClick={onUse}
          >
            {hasPrompt ? t("Replace prompt") : t("Use as prompt")}
          </Button>
        </footer>
      </div>
    </Modal>
  );
}
