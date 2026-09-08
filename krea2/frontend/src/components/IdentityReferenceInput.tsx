import {
  ClipboardPaste,
  ImagePlus,
  LoaderCircle,
  Upload,
  X,
} from "lucide-react";
import {
  type DragEvent,
  type ClipboardEvent,
  useEffect,
  useState,
} from "react";

import { fileName, formatBytes } from "../lib/format";
import { clipboardImage } from "../lib/imageDescription";
import { useI18n } from "../i18n";
import type { IdentityReference } from "../types/api";
import { Tooltip } from "./Tooltip";

interface IdentityReferenceInputProps {
  id: string;
  label: string;
  description: string;
  notice?: string;
  optional?: boolean;
  file: File | null;
  reference: IdentityReference | null;
  loading: boolean;
  error: string | null;
  references: IdentityReference[];
  onFile: (file: File) => void;
  onSelect: (reference: IdentityReference) => void;
  onClear: () => void;
}

export function IdentityReferenceInput({
  id,
  label,
  description,
  notice,
  optional = false,
  file,
  reference,
  loading,
  error,
  references,
  onFile,
  onSelect,
  onClear,
}: IdentityReferenceInputProps) {
  const { t } = useI18n();
  const [dragging, setDragging] = useState(false);
  const [localPreview, setLocalPreview] = useState<string | null>(null);

  useEffect(() => {
    if (!file) {
      setLocalPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setLocalPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const choose = (candidate: File | null) => {
    if (candidate && !loading) {
      onFile(candidate);
    }
  };
  const preview = localPreview ?? reference?.url ?? null;

  return (
    <section
      className={`identity-reference${dragging ? " is-dragging" : ""}${
        error ? " has-error" : ""
      }`}
      aria-labelledby={`${id}-label`}
      onPaste={(event: ClipboardEvent<HTMLElement>) => {
        const image = clipboardImage(event.clipboardData);
        if (!image) return;
        event.preventDefault();
        choose(image);
      }}
      onDragEnter={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragOver={(event) => event.preventDefault()}
      onDragLeave={() => setDragging(false)}
      onDrop={(event: DragEvent<HTMLElement>) => {
        event.preventDefault();
        setDragging(false);
        choose(clipboardImage(event.dataTransfer));
      }}
    >
      <div className="identity-reference__head">
        <div>
          <strong id={`${id}-label`}>{label}</strong>
          <span>{optional ? t("Optional") : t("Required")}</span>
        </div>
        {(file || reference) && !loading && (
          <button
            type="button"
            className="icon-button icon-button--quiet icon-button--danger"
            onClick={onClear}
            aria-label={t("Remove {label}", { label })}
          >
            <X size={14} aria-hidden="true" />
          </button>
        )}
      </div>

      {preview ? (
        <div className="identity-reference__preview">
          <img src={preview} alt="" />
          <div>
            <strong>
              {file
                ? fileName(file.name) || t("Pasted image")
                : t("Prepared reference")}
            </strong>
            <span>
              {loading
                ? t("Preparing locally…")
                : reference?.width && reference.height
                  ? `${reference.width} × ${reference.height}${
                      reference.resized ? ` · ${t("resized")}` : ""
                    }`
                  : reference
                    ? t("Stored on this machine")
                  : file
                    ? formatBytes(file.size)
                    : ""}
            </span>
          </div>
          {loading ? (
            <span
              className="icon-button icon-button--quiet"
              role="status"
              aria-label={t("Preparing locally…")}
            >
              <LoaderCircle className="spin" size={17} aria-hidden="true" />
            </span>
          ) : (
            <label
              className="icon-button icon-button--quiet"
              aria-label={t("Replace {label}", { label })}
            >
              <ImagePlus size={15} aria-hidden="true" />
              <input
                id={id}
                className="sr-only"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                aria-invalid={Boolean(error)}
                aria-describedby={error ? `${id}-error` : undefined}
                onChange={(event) => {
                  choose(event.currentTarget.files?.[0] ?? null);
                  event.currentTarget.value = "";
                }}
              />
            </label>
          )}
        </div>
      ) : (
        <label className="identity-reference__drop" htmlFor={id}>
          <span className="identity-reference__icon">
            <ClipboardPaste size={18} aria-hidden="true" />
          </span>
          <span>
            <strong>{t("Choose, paste, or drop")}</strong>
            <small>{description}</small>
          </span>
          <Upload size={15} aria-hidden="true" />
          <input
            id={id}
            className="sr-only"
            type="file"
            accept="image/png,image/jpeg,image/webp"
            aria-invalid={Boolean(error)}
            aria-describedby={error ? `${id}-error` : undefined}
            onChange={(event) => {
              choose(event.currentTarget.files?.[0] ?? null);
              event.currentTarget.value = "";
            }}
          />
        </label>
      )}
      {error && (
        <p className="field__error" id={`${id}-error`}>
          {error}
        </p>
      )}
      {notice && (
        <p className="identity-reference__notice">{notice}</p>
      )}
      {references.length > 0 && (
        <div className="identity-reference__library">
          <span id={`${id}-recent-label`}>{t("Recent references")}</span>
          <div
            className="identity-reference__choices"
            role="listbox"
            aria-labelledby={`${id}-recent-label`}
          >
            {references.map((candidate, index) => {
              const selected = candidate.id === reference?.id;
              const dimensions =
                candidate.width && candidate.height
                  ? `${candidate.width} × ${candidate.height}`
                  : t("stored image");
              return (
                <Tooltip
                  label={dimensions}
                  placement="top"
                  key={candidate.id}
                >
                  <button
                    type="button"
                    role="option"
                    className="identity-reference__choice"
                    aria-selected={selected}
                    aria-label={t(
                      "Use recent reference {index}, {dimensions}",
                      { index: index + 1, dimensions },
                    )}
                    disabled={loading}
                    onClick={() => onSelect(candidate)}
                  >
                    <img
                      src={candidate.thumbnail_url ?? candidate.url}
                      alt=""
                      loading="lazy"
                    />
                    {selected && <span aria-hidden="true">✓</span>}
                  </button>
                </Tooltip>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
