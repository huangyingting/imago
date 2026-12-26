import {
  ChevronRight,
  Copy,
  FileJson2,
  ImageIcon,
  Info,
  LoaderCircle,
  MessageSquareText,
  Sparkles,
  X,
} from "lucide-react";
import type { PointerEvent as ReactPointerEvent } from "react";

import { Tooltip } from "../../components/Tooltip";
import { Badge } from "../../components/ui";
import { useI18n } from "../../i18n";
import { fileName, formatBytes, formatDate } from "../../lib/format";
import type { GenerationRemix } from "../../lib/generation";
import type { GenerationData, ImageRecord } from "../../types/api";
import {
  type DetailSection,
  type MetadataSummary,
  PROMPT_TABS,
  type PromptTab,
} from "./metadata";

export interface LightboxInfoPanelProps {
  image: ImageRecord;
  imageRevision: string;
  preview: { width: number; height: number };
  fullLoaded: boolean;
  summary: MetadataSummary;
  metadata: GenerationData | null;
  metadataLoading: boolean;
  metadataMissing: boolean;
  metadataError: string | null;
  openSections: ReadonlySet<DetailSection>;
  onSetSectionOpen: (section: DetailSection, open: boolean) => void;
  infoOpen: boolean;
  isMobile: boolean;
  onCloseInfo: () => void;
  onSheetHandlePointerDown: (event: ReactPointerEvent<HTMLButtonElement>) => void;
  onSheetHandlePointerUp: (event: ReactPointerEvent<HTMLButtonElement>) => void;
  onSheetHandlePointerCancel: () => void;
  hasDescription: boolean;
  activePromptTab: PromptTab;
  onSelectPromptTab: (tab: PromptTab) => void;
  promptCopyValue: string | null;
  onCopyText: (value: string, label: string) => void;
  describing: boolean;
  description: string | null;
  descriptionError: string | null;
  onChangeDescription: (value: string) => void;
  onDescribe: () => void;
  onRemix?: (remix: GenerationRemix) => void;
}

export function LightboxInfoPanel({
  image,
  imageRevision,
  preview,
  fullLoaded,
  summary,
  metadata,
  metadataLoading,
  metadataMissing,
  metadataError,
  openSections,
  onSetSectionOpen,
  infoOpen,
  isMobile,
  onCloseInfo,
  onSheetHandlePointerDown,
  onSheetHandlePointerUp,
  onSheetHandlePointerCancel,
  hasDescription,
  activePromptTab,
  onSelectPromptTab,
  promptCopyValue,
  onCopyText,
  describing,
  description,
  descriptionError,
  onChangeDescription,
  onDescribe,
  onRemix,
}: LightboxInfoPanelProps) {
  const { locale, t } = useI18n();

  return (
    <aside
      className="image-detail__drawer"
      aria-hidden={!infoOpen || undefined}
      inert={!infoOpen || undefined}
    >
      <div className="image-detail__drawer-inner">
        {isMobile && (
          <button
            type="button"
            className="image-detail__sheet-handle"
            aria-label={t("Hide details")}
            onClick={onCloseInfo}
            onPointerDown={onSheetHandlePointerDown}
            onPointerUp={onSheetHandlePointerUp}
            onPointerCancel={onSheetHandlePointerCancel}
          >
            <span className="image-detail__sheet-pill" aria-hidden="true" />
          </button>
        )}
        <header className="image-detail__head">
          <div className="image-detail__head-heading">
            <Info size={15} aria-hidden="true" />
            <span>{t("Details")}</span>
          </div>
          <Tooltip label={t("Hide details")} placement="bottom">
            <button
              type="button"
              className="icon-button icon-button--quiet image-detail__drawer-close"
              onClick={onCloseInfo}
              aria-label={t("Hide details")}
            >
              <X size={16} aria-hidden="true" />
            </button>
          </Tooltip>
        </header>

        <div className="image-detail__scroll">
          <section
            key={`information-${imageRevision}`}
            className={`image-detail__section image-information ${
              openSections.has("information") ? "is-open" : ""
            }`.trim()}
          >
            <button
              type="button"
              className="image-detail__section-head"
              aria-expanded={openSections.has("information")}
              aria-controls="image-detail-information-content"
              onClick={() =>
                onSetSectionOpen(
                  "information",
                  !openSections.has("information"),
                )
              }
            >
              <ImageIcon size={15} aria-hidden="true" />
              <span>{t("Image information")}</span>
              <ChevronRight
                size={15}
                className="image-detail__section-chevron"
                aria-hidden="true"
              />
            </button>
            <div
              id="image-detail-information-content"
              className="image-detail__section-content scroll-thin image-information__content"
              hidden={!openSections.has("information")}
            >
              <div className="image-information__identity">
                <div className="surface-row image-detail__headline">
                  <h3>
                    <Tooltip
                      label={t("{path} · click to copy", { path: image.path })}
                      placement="left"
                    >
                      <button
                        type="button"
                        className="u-truncate image-detail__path"
                        onClick={() => onCopyText(image.path, t("Path"))}
                      >
                        {fileName(image.path)}
                      </button>
                    </Tooltip>
                  </h3>
                </div>
                <div className="image-information__badges">
                  <span
                    className={`origin-badge origin-badge--${image.origin}`}
                  >
                    {image.origin === "job"
                      ? t("Studio")
                      : image.origin === "idle"
                        ? t("Idle")
                        : t("Source")}
                  </span>
                  <Tooltip
                    label={
                      fullLoaded
                        ? t("Showing the original file")
                        : t("Showing a {width} × {height} WebP preview", {
                            width: preview.width,
                            height: preview.height,
                          })
                    }
                    placement="left"
                  >
                    <span
                      className={`image-detail__layer ${
                        fullLoaded ? "is-full" : ""
                      }`.trim()}
                    >
                      {fullLoaded ? t("Full") : t("Preview")}
                    </span>
                  </Tooltip>
                </div>
              </div>

              <dl
                className="image-information__facts"
                aria-label={t("Image information")}
              >
                <div className="image-information__fact">
                  <dt>{t("Dimensions")}</dt>
                  <dd>{image.width} × {image.height}</dd>
                </div>
                <div className="image-information__fact">
                  <dt>{t("Format")}</dt>
                  <dd>{image.format.toUpperCase()}</dd>
                </div>
                <div className="image-information__fact">
                  <dt>{t("File size")}</dt>
                  <dd>{formatBytes(image.size)}</dd>
                </div>
                <div className="image-information__fact">
                  <dt>{t("Modified time")}</dt>
                  <dd>{formatDate(image.modified_at, {}, locale)}</dd>
                </div>
                {summary.renderedSize && (
                  <div className="image-information__fact image-information__fact--wide">
                    <dt>{t("Rendered at")}</dt>
                    <dd>{summary.renderedSize}</dd>
                  </div>
                )}
              </dl>

              <section
                className={`image-information__group ${
                  metadataError ? "is-error" : ""
                }`.trim()}
                aria-label={t("Generation settings")}
              >
                <h3>{t("Generation settings")}</h3>
                {metadataLoading ? (
                  <span className="skeleton skeleton--line image-information__loading" />
                ) : metadataMissing ? (
                  <p className="surface-card surface-card--compact surface-card--flat image-information__status">
                    {t("No embedded generation data")}
                  </p>
                ) : metadataError ? (
                  <p className="surface-card surface-card--compact surface-card--flat image-information__status">{metadataError}</p>
                ) : (
                  <dl className="image-information__facts image-information__facts--generation">
                    {summary.rows
                      .filter((row) => row.value !== "—")
                      .map((row) => (
                        <div
                          key={row.label}
                          className={`image-information__fact ${
                            row.wide ? "image-information__fact--wide" : ""
                          }`.trim()}
                        >
                          <dt>{row.label}</dt>
                          <dd>{row.value}</dd>
                        </div>
                      ))}
                  </dl>
                )}
              </section>
            </div>
          </section>

          <section
            key={`prompt-${imageRevision}`}
            className={`image-detail__section prompt-panel ${
              openSections.has("prompt") ? "is-open" : ""
            }`.trim()}
            aria-label={t("Prompt")}
          >
            <div className="prompt-panel__bar">
              <button
                type="button"
                className="prompt-panel__head"
                aria-expanded={openSections.has("prompt")}
                aria-controls="image-detail-prompt-content"
                onClick={() =>
                  onSetSectionOpen("prompt", !openSections.has("prompt"))
                }
              >
                <MessageSquareText size={15} aria-hidden="true" />
                <span>{t("Prompt")}</span>
                <ChevronRight
                  size={15}
                  className="prompt-panel__chevron"
                  aria-hidden="true"
                />
              </button>
              {promptCopyValue && (
                <Tooltip label={t("Copy")} placement="left">
                  <button
                    type="button"
                    className="icon-button prompt-panel__copy"
                    onClick={() => onCopyText(promptCopyValue, t("Prompt"))}
                    aria-label={t("Copy")}
                  >
                    <Copy size={15} aria-hidden="true" />
                  </button>
                </Tooltip>
              )}
            </div>
            <div
              id="image-detail-prompt-content"
              className="image-detail__section-content scroll-thin prompt-panel__content"
              hidden={!openSections.has("prompt")}
            >
              {hasDescription && (
                <div
                  className="segmented segmented--tight"
                  role="group"
                  aria-label={t("Prompt source")}
                >
                  {PROMPT_TABS.map((tab) => (
                    <button
                      type="button"
                      key={tab.id}
                      className={`segmented__option ${
                        activePromptTab === tab.id ? "is-active" : ""
                      }`}
                      onClick={() => onSelectPromptTab(tab.id)}
                      aria-pressed={activePromptTab === tab.id}
                    >
                      {t(tab.label)}
                    </button>
                  ))}
                </div>
              )}

              {activePromptTab === "described" ? (
                describing ? (
                  <p className="prompt-panel__status">
                    <LoaderCircle
                      size={15}
                      className="spin"
                      aria-hidden="true"
                    />
                    {t("Reading this image… Runs after any active render.")}
                  </p>
                ) : descriptionError ? (
                  <>
                    <p className="field__error">{descriptionError}</p>
                    <div className="surface-row surface-row--wrap surface-row--tight prompt-panel__actions">
                      <button
                        type="button"
                        className="button button--secondary button--small"
                        onClick={onDescribe}
                      >
                        {t("Try again")}
                      </button>
                    </div>
                  </>
                ) : (
                  <>
                    <textarea
                      className="field-control prompt-panel__text"
                      value={description ?? ""}
                      onChange={(event) => onChangeDescription(event.target.value)}
                      rows={7}
                      aria-label={t("Described prompt")}
                    />
                    <div className="surface-row surface-row--wrap surface-row--tight prompt-panel__actions">
                      {onRemix && (
                        <button
                          type="button"
                          className="button button--primary button--small"
                          onClick={() =>
                            onRemix({
                              source: image.path,
                              values: {
                                prompt: description ?? "",
                              },
                            })
                          }
                          disabled={!description?.trim()}
                        >
                          <Sparkles size={15} aria-hidden="true" />
                          {t("Use as prompt")}
                        </button>
                      )}
                      <button
                        type="button"
                        className="button button--secondary button--small"
                        onClick={onDescribe}
                      >
                        {t("Describe again")}
                      </button>
                    </div>
                  </>
                )
              ) : metadataLoading ? (
                <div className="skeleton skeleton--block" />
              ) : (
                <>
                  <p className="prompt-panel__body">
                    {summary.positivePrompt ??
                      t("No prompt recorded with this image.")}
                  </p>
                  {summary.negativePrompt && (
                    <div className="prompt-panel__negative">
                      <div className="surface-row surface-row--between prompt-panel__label">
                        <small className="u-eyebrow">{t("Negative prompt")}</small>
                        <Badge
                          tone={summary.negativeApplied ? "accent" : "neutral"}
                          mono
                        >
                          {summary.negativeApplied
                            ? t("Applied")
                            : t("Not applied")}
                        </Badge>
                      </div>
                      <p className="prompt-panel__note">
                        {summary.negativeDetail}
                      </p>
                      <p
                        className={
                          summary.negativeApplied ? undefined : "is-inactive"
                        }
                      >
                        {summary.negativePrompt}
                      </p>
                    </div>
                  )}
                  {!hasDescription && (
                    <div className="prompt-panel__actions">
                      <button
                        type="button"
                        className="button button--secondary button--small"
                        onClick={onDescribe}
                        disabled={describing}
                        aria-busy={describing}
                      >
                        <MessageSquareText size={14} aria-hidden="true" />
                        {t("Describe this image")}
                      </button>
                    </div>
                  )}
                </>
              )}
            </div>
          </section>

          <section
            key={`raw-metadata-${imageRevision}`}
            className={`image-detail__section raw-metadata ${
              openSections.has("raw") ? "is-open" : ""
            }`.trim()}
          >
            <button
              type="button"
              className="image-detail__section-head"
              aria-expanded={openSections.has("raw")}
              aria-controls="image-detail-raw-content"
              onClick={() => onSetSectionOpen("raw", !openSections.has("raw"))}
            >
              <FileJson2 size={15} aria-hidden="true" />
              <span>{t("Raw generation data")}</span>
              <ChevronRight
                size={15}
                className="raw-metadata__chevron"
                aria-hidden="true"
              />
            </button>
            <div
              id="image-detail-raw-content"
              className="image-detail__section-content scroll-thin raw-metadata__content"
              hidden={!openSections.has("raw")}
            >
              {metadataLoading ? (
                <div className="skeleton skeleton--block" />
              ) : metadataMissing ? (
                <p>{t("No embedded generation data")}</p>
              ) : metadataError ? (
                <p className="field__error">{metadataError}</p>
              ) : (
                <pre>{JSON.stringify(metadata, null, 2)}</pre>
              )}
            </div>
          </section>
        </div>
      </div>
    </aside>
  );
}
