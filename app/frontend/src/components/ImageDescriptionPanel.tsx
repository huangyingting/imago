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
import { ImageFileInput } from "./ImageFileInput";
import { useDropZone } from "../hooks/useDropZone";
import { fileName, formatBytes } from "../lib/format";
import {
  clipboardImage,
} from "../lib/imageDescription";
import { useI18n } from "../i18n";
import { Modal } from "./Modal";
import { Dropzone, Notice } from "./ui";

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
    <label
      className="button button--secondary image-description__picker"
      aria-disabled={session.loading}
    >
      <Upload size={16} aria-hidden="true" />
      <span>{session.file ? t("Choose another") : t("Choose image")}</span>
      <ImageFileInput
        ref={pickerRef}
        disabled={session.loading}
        onFiles={(files) => onFile(files[0])}
      />
    </label>
  );

  return (
    <Modal
      title={t("Describe an image")}
      eyebrow={t("Image to prompt")}
      onClose={onClose}
      closeLabel={t("Close image description")}
      size="lg"
      className="image-description-modal"
      initialFocusRef={pickerRef}
    >
      <div
        className="image-description"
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
        <div className="image-description__body">
          {!session.file ? (
            <Dropzone dragging={dragActive} className="image-description__dropzone">
              <span className="image-description__drop-icon">
                <ClipboardPaste size={26} aria-hidden="true" />
              </span>
              <strong>{t("Paste an image here")}</strong>
              <span>{t("or drop a file anywhere in this panel")}</span>
              {picker}
            </Dropzone>
          ) : (
            <>
              <div className="surface-card surface-card--compact surface-card--flat image-description__source">
                <span
                  className="image-description__preview"
                  aria-hidden="true"
                >
                  {previewUrl && <img className="media-cover" src={previewUrl} alt="" />}
                </span>
                <div>
                  <strong className="u-truncate">
                    {fileName(session.file.name) || t("Pasted image")}
                  </strong>
                  <span className="u-truncate">{formatBytes(session.file.size)}</span>
                </div>
                {picker}
              </div>

              {session.loading && (
                <div className="image-description__status" role="status">
                  <LoaderCircle className="spin" size={20} aria-hidden="true" />
                  <div>
                    <strong>{t("Describing image")}</strong>
                    <span>
                      {t(
                        "Runs after any active render, then extracts subject, composition, lighting, and style…",
                      )}
                    </span>
                  </div>
                </div>
              )}

              {!session.loading && session.description && (
                <div className="image-description__result">
                  <div className="field__label-row">
                    <label htmlFor="image-description-result">
                      {t("Reusable prompt")}
                    </label>
                    <span>{t("Editable")}</span>
                  </div>
                  <textarea
                    id="image-description-result"
                    className="field-control"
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
                  <button
                    type="button"
                    className="text-button"
                    onClick={onRetry}
                  >
                    <RotateCcw size={14} aria-hidden="true" />
                    {t("Retry")}
                  </button>
                ) : undefined
              }
            >
              <span>{session.error}</span>
            </Notice>
          )}
        </div>

        <footer className="image-description__footer">
          <p>
            {t("The image stays local and is never saved by the service.")}
          </p>
          <button
            type="button"
            className="button button--primary"
            disabled={!session.description.trim() || session.loading}
            onClick={onUse}
          >
            <Sparkles size={17} aria-hidden="true" />
            {hasPrompt ? t("Replace prompt") : t("Use as prompt")}
          </button>
        </footer>
      </div>
    </Modal>
  );
}
