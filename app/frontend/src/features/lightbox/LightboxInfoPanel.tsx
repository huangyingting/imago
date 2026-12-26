import {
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

import { SegmentedControl } from "../../components/SegmentedControl";
import { Tooltip } from "../../components/Tooltip";
import { Badge, Button, Disclosure, IconButton, KeyValueGrid } from "../../components/ui";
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

const DETAIL_SECTION_CLASS =
  "image-detail__section min-h-0 flex-none bg-[color-mix(in_srgb,var(--control-surface)_92%,transparent)] border border-line rounded-sm overflow-hidden";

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
      <div className="image-detail__drawer-inner grid size-full min-h-0 min-w-0">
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
            <span
              className="w-[38px] h-1 rounded-full bg-[color-mix(in_srgb,var(--ink)_26%,transparent)]"
              aria-hidden="true"
            />
          </button>
        )}
        <header className="image-detail__head">
          <div className="image-detail__head-heading inline-flex items-center gap-2 min-w-0 text-ink text-xs font-semibold">
            <Info className="flex-none text-muted" size={15} aria-hidden="true" />
            <span>{t("Details")}</span>
          </div>
          <IconButton
            variant="quiet"
            label={t("Hide details")}
            tooltipPlacement="bottom"
            className="image-detail__drawer-close flex-none"
            onClick={onCloseInfo}
          >
            <X size={16} aria-hidden="true" />
          </IconButton>
        </header>

        <div className="image-detail__scroll">
          <Disclosure
            as="section"
            key={`information-${imageRevision}`}
            id="image-detail-information-content"
            title={t("Image information")}
            icon={<ImageIcon size={15} aria-hidden="true" />}
            open={openSections.has("information")}
            onToggle={(next) => onSetSectionOpen("information", next)}
            className={`${DETAIL_SECTION_CLASS} image-information`}
            toggleClassName="image-detail__section-head min-h-9 py-[7px] px-[9px] text-ink-soft font-mono text-2xs font-semibold tracking-[0.08em] uppercase"
            contentClassName="image-detail__section-content scroll-thin image-information__content"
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

              <KeyValueGrid
                columns="two"
                className="image-information__facts"
                ariaLabel={t("Image information")}
                itemClassName="image-information__fact py-[9px] px-2.5"
                valueClassName="mt-1 font-mono text-2xs leading-[1.4] whitespace-normal wrap-anywhere"
                items={[
                  { label: t("Dimensions"), value: `${image.width} × ${image.height}` },
                  { label: t("Format"), value: image.format.toUpperCase() },
                  { label: t("File size"), value: formatBytes(image.size) },
                  { label: t("Modified time"), value: formatDate(image.modified_at, {}, locale) },
                  summary.renderedSize
                    ? { label: t("Rendered at"), value: summary.renderedSize, wide: true }
                    : null,
                ]}
              />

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
                  <KeyValueGrid
                    columns="two"
                    className="image-information__facts image-information__facts--generation"
                    itemClassName="image-information__fact py-[9px] px-2.5"
                    valueClassName="mt-1 font-mono text-2xs leading-[1.4] whitespace-normal wrap-anywhere"
                    items={summary.rows
                      .filter((row) => row.value !== "—")
                      .map((row) => ({
                        key: row.label,
                        label: row.label,
                        value: row.value,
                        wide: row.wide,
                      }))}
                  />
                )}
              </section>
          </Disclosure>

          <Disclosure
            as="section"
            key={`prompt-${imageRevision}`}
            id="image-detail-prompt-content"
            ariaLabel={t("Prompt")}
            title={t("Prompt")}
            icon={<MessageSquareText size={15} aria-hidden="true" />}
            open={openSections.has("prompt")}
            onToggle={(next) => onSetSectionOpen("prompt", next)}
            className={`${DETAIL_SECTION_CLASS} prompt-panel`}
            headerClassName="prompt-panel__bar"
            toggleClassName="prompt-panel__head min-h-9 py-[7px] px-[9px] text-ink-soft font-mono text-2xs font-semibold tracking-[0.08em] uppercase"
            contentClassName="image-detail__section-content scroll-thin prompt-panel__content grid p-2.5 max-tablet:p-[9px] content-start gap-2 border-t border-t-line"
            action={
              promptCopyValue ? (
                <IconButton
                  size="sm"
                  label={t("Copy")}
                  tooltipPlacement="left"
                  onClick={() => onCopyText(promptCopyValue, t("Prompt"))}
                >
                  <Copy size={15} aria-hidden="true" />
                </IconButton>
              ) : undefined
            }
          >
              {hasDescription && (
                <SegmentedControl
                  mode="toggle"
                  className="segmented--tight"
                  ariaLabel={t("Prompt source")}
                  value={activePromptTab}
                  onChange={onSelectPromptTab}
                  options={PROMPT_TABS.map((tab) => ({
                    id: tab.id,
                    label: t(tab.label),
                  }))}
                />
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
                      <Button variant="secondary" size="small" onClick={onDescribe}>
                        {t("Try again")}
                      </Button>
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
                        <Button
                          variant="primary"
                          size="small"
                          icon={<Sparkles size={15} aria-hidden="true" />}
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
                          {t("Use as prompt")}
                        </Button>
                      )}
                      <Button variant="secondary" size="small" onClick={onDescribe}>
                        {t("Describe again")}
                      </Button>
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
                      <Button
                        variant="secondary"
                        size="small"
                        busy={describing}
                        icon={<MessageSquareText size={14} aria-hidden="true" />}
                        onClick={onDescribe}
                      >
                        {t("Describe this image")}
                      </Button>
                    </div>
                  )}
                </>
              )}
          </Disclosure>

          <Disclosure
            as="section"
            key={`raw-metadata-${imageRevision}`}
            id="image-detail-raw-content"
            title={t("Raw generation data")}
            icon={<FileJson2 size={15} aria-hidden="true" />}
            open={openSections.has("raw")}
            onToggle={(next) => onSetSectionOpen("raw", next)}
            className={`${DETAIL_SECTION_CLASS} raw-metadata`}
            toggleClassName="image-detail__section-head min-h-9 py-[7px] px-[9px] text-ink-soft font-mono text-2xs font-semibold tracking-[0.08em] uppercase"
            contentClassName="image-detail__section-content scroll-thin raw-metadata__content bg-surface border-t border-t-line"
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
          </Disclosure>
        </div>
      </div>
    </aside>
  );
}
