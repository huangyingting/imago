import {
  ClipboardPaste,
  ImagePlus,
  LoaderCircle,
  RotateCcw,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import {
  type DragEvent,
  useEffect,
  useRef,
  useState,
} from "react";
import { fileName, formatBytes } from "../lib/format";
import {
  clipboardImage,
} from "../lib/imageDescription";
import { MAX_PROMPT_LENGTH } from "../lib/generation";
import { useI18n } from "../i18n";

export interface ImageDescriptionSession {
  file: File | null;
  description: string;
  loading: boolean;
  error: string | null;
  image: { width: number; height: number } | null;
}

interface ImageDescriptionPanelProps {
  session: ImageDescriptionSession;
  hasPrompt: boolean;
  onClose: () => void;
  onFile: (file: File) => void;
  onDescriptionChange: (description: string) => void;
  onRetry: () => void;
  onUse: () => void;
}

export function ImageDescriptionPanel({
  session,
  hasPrompt,
  onClose,
  onFile,
  onDescriptionChange,
  onRetry,
  onUse,
}: ImageDescriptionPanelProps) {
  const { t } = useI18n();
  const panelRef = useRef<HTMLElement>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    panelRef.current?.querySelector<HTMLInputElement>('input[type="file"]')?.focus();
  }, []);

  useEffect(() => {
    if (!session.file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(session.file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [session.file]);

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    if (session.loading) {
      return;
    }
    const file = clipboardImage(event.dataTransfer);
    if (file) {
      onFile(file);
    }
  };

  const picker = (
    <label className="button button--secondary image-description__picker">
      <Upload size={16} aria-hidden="true" />
      <span>{session.file ? t("Choose another") : t("Choose image")}</span>
      <input
        className="sr-only"
        type="file"
        accept="image/png,image/jpeg,image/webp"
        disabled={session.loading}
        onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = "";
          if (file) {
            onFile(file);
          }
        }}
      />
    </label>
  );

  return (
      <section
        className="image-description"
        id="image-description"
        aria-labelledby="image-description-title"
        ref={panelRef}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            event.stopPropagation();
            onClose();
          }
        }}
        onPaste={(event) => {
          const file = clipboardImage(event.clipboardData);
          if (!file) return;
          event.preventDefault();
          if (!session.loading) onFile(file);
        }}
      >
        <header className="image-description__head">
          <div className="image-description__heading">
            <span className="image-description__mark">
              <ImagePlus size={20} aria-hidden="true" />
            </span>
            <div>
              <p className="eyebrow">{t("Image to prompt")}</p>
              <h2 id="image-description-title">{t("Describe an image")}</h2>
            </div>
          </div>
          <button
            type="button"
            className="icon-button"
            onClick={onClose}
            aria-label={t("Close image description")}
          >
            <X size={18} aria-hidden="true" />
          </button>
        </header>

        <div className="image-description__body">
          {!session.file ? (
            <div
              className={`image-description__dropzone ${
                dragging ? "is-dragging" : ""
              }`}
              onDragEnter={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragOver={(event) => event.preventDefault()}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
            >
              <span className="image-description__drop-icon">
                <ClipboardPaste size={26} aria-hidden="true" />
              </span>
              <strong>{t("Paste an image here")}</strong>
              <span>{t("or drop a file anywhere in this panel")}</span>
              {picker}
            </div>
          ) : (
            <>
              <div className="image-description__source">
                {previewUrl && (
                  <img src={previewUrl} alt="" />
                )}
                <div>
                  <strong>
                    {fileName(session.file.name) || t("Pasted image")}
                  </strong>
                  <span>
                    {session.image
                      ? `${session.image.width} × ${session.image.height} · `
                      : ""}
                    {formatBytes(session.file.size)}
                  </span>
                </div>
                {!session.loading && picker}
              </div>

              {session.loading && (
                <div className="image-description__status" role="status">
                  <LoaderCircle className="spin" size={20} aria-hidden="true" />
                  <div>
                    <strong>{t("Describing with Qwen")}</strong>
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
                    rows={8}
                    maxLength={MAX_PROMPT_LENGTH}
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
            <div className="image-description__error" role="alert">
              <span>{session.error}</span>
              {session.file && (
                <button
                  type="button"
                  className="text-button"
                  onClick={onRetry}
                >
                  <RotateCcw size={14} aria-hidden="true" />
                  {t("Retry")}
                </button>
              )}
            </div>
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
      </section>
  );
}
