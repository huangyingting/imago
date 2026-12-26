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
      <div className="image-detail__drawer-inner grid h-full min-h-0 min-w-0">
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
          <div className="image-detail__head-heading inline-flex items-center gap-2 min-w-0 text-ink text-xs font-semibold">
            <Info className="flex-none text-muted" size={15} aria-hidden="true" />
            <span>{t("Details")}</span>
          </div>
          <Tooltip label={t("Hide details")} placement="bottom">
            <button
              type="button"
              className="icon-button icon-button--quiet image-detail__drawer-close flex-none"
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
              className="image-detail__section-head grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-2 w-full min-h-9 py-[7px] px-[9px] bg-transparent border-0 text-ink-soft font-mono text-2xs font-semibold tracking-[0.08em] text-left uppercase cursor-pointer"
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
              <div className="image-information__identity grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-2 min-w-0">
                <div className="surface-row image-detail__headline col-[1/3]">
                  <h3 className="min-w-0 flex-1 font-mono text-xs font-semibold leading-[1.3]">
                    <Tooltip
                      label={t("{path} · click to copy", { path: image.path })}
                      placement="left"
                    >
                      <button
                        type="button"
                        className="u-truncate image-detail__path font-[inherit] focus-visible:outline-2 focus-visible:outline-accent-fill focus-visible:outline-offset-2 block max-w-full p-0 bg-transparent border-0 text-inherit text-left cursor-pointer hover:text-accent focus-visible:rounded-xs"
                        onClick={() => onCopyText(image.path, t("Path"))}
                      >
                        {fileName(image.path)}
                      </button>
                    </Tooltip>
                  </h3>
                </div>
                <div className="image-information__badges flex [grid-column:3] items-center gap-[5px]">
                  <span
                    className={`media-pill border-0 tracking-[0.12em] ${
                      image.origin === "job"
                        ? "bg-accent text-accent-contrast"
                        : image.origin === "idle"
                          ? "bg-ink text-paper"
                          : "bg-[color-mix(in_srgb,var(--mat)_72%,transparent)]"
                    }`}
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
                <div className="image-information__fact min-w-0 py-[9px] px-2.5 bg-surface-2">
                  <dt className="text-muted font-mono text-2xs font-semibold tracking-[0.1em] uppercase">{t("Dimensions")}</dt>
                  <dd className="mt-1 mx-0 mb-0 text-ink font-mono text-2xs leading-[1.4] wrap-anywhere">{image.width} × {image.height}</dd>
                </div>
                <div className="image-information__fact min-w-0 py-[9px] px-2.5 bg-surface-2">
                  <dt className="text-muted font-mono text-2xs font-semibold tracking-[0.1em] uppercase">{t("Format")}</dt>
                  <dd className="mt-1 mx-0 mb-0 text-ink font-mono text-2xs leading-[1.4] wrap-anywhere">{image.format.toUpperCase()}</dd>
                </div>
                <div className="image-information__fact min-w-0 py-[9px] px-2.5 bg-surface-2">
                  <dt className="text-muted font-mono text-2xs font-semibold tracking-[0.1em] uppercase">{t("File size")}</dt>
                  <dd className="mt-1 mx-0 mb-0 text-ink font-mono text-2xs leading-[1.4] wrap-anywhere">{formatBytes(image.size)}</dd>
                </div>
                <div className="image-information__fact min-w-0 py-[9px] px-2.5 bg-surface-2">
                  <dt className="text-muted font-mono text-2xs font-semibold tracking-[0.1em] uppercase">{t("Modified time")}</dt>
                  <dd className="mt-1 mx-0 mb-0 text-ink font-mono text-2xs leading-[1.4] wrap-anywhere">{formatDate(image.modified_at, {}, locale)}</dd>
                </div>
                {summary.renderedSize && (
                  <div className="image-information__fact min-w-0 py-[9px] px-2.5 bg-surface-2 col-span-full">
                    <dt className="text-muted font-mono text-2xs font-semibold tracking-[0.1em] uppercase">{t("Rendered at")}</dt>
                    <dd className="mt-1 mx-0 mb-0 text-ink font-mono text-2xs leading-[1.4] wrap-anywhere">{summary.renderedSize}</dd>
                  </div>
                )}
              </dl>

              <section
                className={`image-information__group grid gap-[7px] ${
                  metadataError ? "is-error" : ""
                }`.trim()}
                aria-label={t("Generation settings")}
              >
                <h3 className="px-0.5 text-muted font-mono text-2xs font-semibold tracking-[0.1em] uppercase">{t("Generation settings")}</h3>
                {metadataLoading ? (
                  <span className="skeleton skeleton--line w-full" />
                ) : metadataMissing ? (
                  <p className="surface-card surface-card--compact surface-card--flat image-information__status text-muted p-2.5 text-xs">
                    {t("No embedded generation data")}
                  </p>
                ) : metadataError ? (
                  <p className="surface-card surface-card--compact surface-card--flat image-information__status text-hot p-2.5 text-xs">{metadataError}</p>
                ) : (
                  <dl className="image-information__facts image-information__facts--generation">
                    {summary.rows
                      .filter((row) => row.value !== "—")
                      .map((row) => (
                        <div
                          key={row.label}
                          className={`image-information__fact min-w-0 py-[9px] px-2.5 bg-surface-2 ${
                            row.wide ? "col-span-full" : ""
                          }`.trim()}
                        >
                          <dt className="text-muted font-mono text-2xs font-semibold tracking-[0.1em] uppercase">{row.label}</dt>
                          <dd className="mt-1 mx-0 mb-0 text-ink font-mono text-2xs leading-[1.4] wrap-anywhere">{row.value}</dd>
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
                className="prompt-panel__head grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-2 w-full min-h-9 py-[7px] px-[9px] bg-transparent border-0 text-ink-soft font-mono text-2xs font-semibold tracking-[0.08em] text-left uppercase cursor-pointer"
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
                    className="icon-button size-7"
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
              className="image-detail__section-content scroll-thin prompt-panel__content grid p-2.5 max-tablet:p-[9px] content-start gap-2 border-t border-t-line"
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
                  <p className="flex items-center gap-[9px] text-sm text-ink-soft">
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
                      className="field-control prompt-panel__text bg-[color-mix(in_srgb,var(--surface)_82%,transparent)] leading-[1.5] min-h-[82px] max-h-[min(20dvh,_180px)] py-[9px] px-2.5 text-xs"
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
                  <p className="[&.is-inactive]:text-muted [&.is-inactive]:opacity-75 text-xs leading-[1.55] whitespace-pre-wrap">
                    {summary.positivePrompt ??
                      t("No prompt recorded with this image.")}
                  </p>
                  {summary.negativePrompt && (
                    <div className="prompt-panel__negative grid gap-1 pt-2 border-t border-t-line">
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
                      <p className="text-muted font-mono text-2xs leading-[1.5] [&.is-inactive]:text-muted [&.is-inactive]:opacity-75 text-xs">
                        {summary.negativeDetail}
                      </p>
                      <p
                        className={
                          [summary.negativeApplied ? undefined : "is-inactive", "[&.is-inactive]:text-muted [&.is-inactive]:opacity-75 text-muted text-xs"].filter(Boolean).join(" ")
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
              className="image-detail__section-head grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-2 w-full min-h-9 py-[7px] px-[9px] bg-transparent border-0 text-ink-soft font-mono text-2xs font-semibold tracking-[0.08em] text-left uppercase cursor-pointer"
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
              className="image-detail__section-content scroll-thin raw-metadata__content bg-surface border-t border-t-line"
              hidden={!openSections.has("raw")}
            >
              {metadataLoading ? (
                <div className="skeleton skeleton--block m-2.5" />
              ) : metadataMissing ? (
                <p className="m-2.5">{t("No embedded generation data")}</p>
              ) : metadataError ? (
                <p className="field__error m-2.5">{metadataError}</p>
              ) : (
                <pre className="m-0 p-2.5 font-mono text-2xs leading-[1.6] whitespace-pre-wrap break-words">{JSON.stringify(metadata, null, 2)}</pre>
              )}
            </div>
          </section>
        </div>
      </div>
    </aside>
  );
}
