import {
  Check,
  ChevronLeft,
  ChevronRight,
  Download,
  Ellipsis,
  GalleryHorizontalEnd,
  Heart,
  ImagePlus,
  Info,
  LoaderCircle,
  Maximize,
  Maximize2,
  MessageSquareText,
  MessagesSquare,
  Minimize,
  ScanFace,
  Scissors,
  Sparkles,
  Trash2,
  Wand2,
  X,
} from "lucide-react";
import type {
  FocusEvent as ReactFocusEvent,
  KeyboardEvent as ReactKeyboardEvent,
  ReactNode,
  RefObject,
} from "react";

import { LightboxFilmstrip } from "../../components/LightboxFilmstrip";
import { Tooltip } from "../../components/Tooltip";
import { IconButton, MenuDivider, MenuItem, PopoverMenu, ZoomHud } from "../../components/ui";
import { serviceLabel, useI18n } from "../../i18n";
import { fileName, formatBytes } from "../../lib/format";
import type { ImageRecord, StudioWorkflowDefinition } from "../../types/api";

export interface LightboxStageHudProps {
  image: ImageRecord;
  infoOpen: boolean;
  isMobile: boolean;
  deleting: boolean;
  onToggleInfo: () => void;
  onClose: () => void;
  onPrevious?: (() => void) | null;
  onNext?: (() => void) | null;
  position?: number;
  total?: number;
  onToggleFavorite?: (image: ImageRecord) => void;
  favoritePending?: boolean;
  fullscreenSupported: boolean;
  isFullscreen: boolean;
  onToggleFullscreen: () => void;
  items?: readonly ImageRecord[];
  onSelectImage?: (image: ImageRecord) => void;
  filmstripOpen: boolean;
  onToggleFilmstrip: () => void;
  closeButtonRef?: RefObject<HTMLButtonElement | null>;
  onOpenChatEdit?: () => void;
  onRemix?: () => void;
  onOpenRedraw?: () => void;
  editWorkflows: readonly StudioWorkflowDefinition[];
  sendingEdit: string | null;
  onSelectEditWorkflow?: (workflowId: string) => void;
  onSendToWorkflow?: () => void;
  onDescribe?: () => void;
  describing: boolean;
  onRequestDelete?: () => void;
  draftPromote?: ReactNode;
  moreMenuOpen: boolean;
  onSetMoreMenuOpen: (open: boolean | ((current: boolean) => boolean)) => void;
  moreContainerRef: RefObject<HTMLDivElement | null>;
  moreTriggerRef: RefObject<HTMLButtonElement | null>;
  onMoreBlur: (event: ReactFocusEvent<HTMLDivElement>) => void;
  onMoreTriggerKeyDown: (event: ReactKeyboardEvent<HTMLButtonElement>) => void;
  clearIdleTimer: () => void;
  scheduleIdle: () => void;
  isZoomed: boolean;
  isActualSize: boolean;
  zoomPercent: string;
  zoomOut: () => void;
  zoomIn: () => void;
  resetZoom: () => void;
  toggleActualSize: () => void;
  canLoadFull: boolean;
  fullRequested: boolean;
  fullLoaded: boolean;
  onRequestFull: () => void;
  hasNavigation: boolean;
  hasFilmstripItems: boolean;
  showFilmstrip: boolean;
  hasMoreItems: boolean;
  hasCreativeRailGroup: boolean;
}

export function LightboxStageHud({
  image,
  infoOpen,
  isMobile,
  deleting,
  onToggleInfo,
  onClose,
  onPrevious,
  onNext,
  position,
  total,
  onToggleFavorite,
  favoritePending = false,
  fullscreenSupported,
  isFullscreen,
  onToggleFullscreen,
  items,
  onSelectImage,
  filmstripOpen,
  onToggleFilmstrip,
  closeButtonRef,
  onOpenChatEdit,
  onRemix,
  onOpenRedraw,
  editWorkflows,
  sendingEdit,
  onSelectEditWorkflow,
  onSendToWorkflow,
  onDescribe,
  describing,
  onRequestDelete,
  draftPromote,
  moreMenuOpen,
  onSetMoreMenuOpen,
  moreContainerRef,
  moreTriggerRef,
  onMoreBlur,
  onMoreTriggerKeyDown,
  clearIdleTimer,
  scheduleIdle,
  isZoomed,
  isActualSize,
  zoomPercent,
  zoomOut,
  zoomIn,
  resetZoom,
  toggleActualSize,
  canLoadFull,
  fullRequested,
  fullLoaded,
  onRequestFull,
  hasNavigation,
  hasFilmstripItems,
  showFilmstrip,
  hasMoreItems,
  hasCreativeRailGroup,
}: LightboxStageHudProps) {
  const { locale, t } = useI18n();
  const hudTooltipPlacement = isMobile ? "bottom" : "left";

  return (
    <>
      {/* Right-edge slim vertical HUD on desktop (compact top-right bar on mobile) */}
      <div
        className="image-detail__stage-hud absolute z-7 flex"
        data-lightbox-hud="true"
      >
        <div
          className="image-detail__stage-close pointer-events-auto flex-none"
          onPointerEnter={clearIdleTimer}
          onPointerLeave={scheduleIdle}
        >
          <IconButton
            ref={closeButtonRef}
            variant="media"
            tooltip={t("Close")}
            tooltipPlacement={hudTooltipPlacement}
            className="image-detail__stage-btn shadow-media active:enabled:scale-[0.92]"
            onClick={onClose}
            disabled={deleting}
            label={t("Close image detail")}
          >
            <X size={16} aria-hidden="true" />
          </IconButton>
        </div>

        <div
          className="media-panel image-detail__stage-rail hover:border-media-line-strong focus-within:border-media-line-strong flex items-center rounded-full"
          role="toolbar"
          aria-label={t("Image actions")}
          onPointerEnter={clearIdleTimer}
          onPointerLeave={scheduleIdle}
        >
          <IconButton
            variant="rail"
            tooltip={infoOpen ? t("Hide details") : t("Show details")}
            tooltipPlacement={hudTooltipPlacement}
            className="image-detail__info-toggle"
            active={infoOpen}
            onClick={onToggleInfo}
            aria-pressed={infoOpen}
            aria-keyshortcuts="I"
            label={t("Details")}
          >
            <Info size={16} aria-hidden="true" />
          </IconButton>

          {!isMobile && fullscreenSupported && (
            <IconButton
              variant="rail"
              tooltip={isFullscreen ? t("Exit fullscreen") : t("Enter fullscreen")}
              tooltipPlacement={hudTooltipPlacement}
              active={isFullscreen}
              onClick={onToggleFullscreen}
              aria-pressed={isFullscreen}
              label={
                isFullscreen ? t("Exit fullscreen") : t("Enter fullscreen")
              }
            >
              {isFullscreen ? (
                <Minimize size={16} aria-hidden="true" />
              ) : (
                <Maximize size={16} aria-hidden="true" />
              )}
            </IconButton>
          )}

          <span className="image-detail__rail-sep bg-media-line" aria-hidden="true" />

          {onToggleFavorite && (
            <IconButton
              variant="rail"
              tooltip={
                image.favorite ? t("Remove from saved") : t("Save this image")
              }
              tooltipPlacement={hudTooltipPlacement}
              className={image.favorite ? "is-favorite" : ""}
              onClick={() => onToggleFavorite(image)}
              disabled={favoritePending}
              aria-busy={favoritePending}
              aria-pressed={image.favorite === true}
              aria-keyshortcuts="F"
              label={
                image.favorite
                  ? t("Remove from saved")
                  : t("Save this image")
              }
            >
              <Heart size={16} aria-hidden="true" />
            </IconButton>
          )}

          <Tooltip label={t("Download original")} placement={hudTooltipPlacement}>
            <a
              className="image-detail__rail-btn"
              href={image.urls.image}
              download={fileName(image.path)}
              aria-label={t("Download original")}
            >
              <Download size={16} aria-hidden="true" />
            </a>
          </Tooltip>

          {!isMobile && onRequestDelete && (
            <IconButton
              variant="rail"
              danger
              tooltipPlacement={hudTooltipPlacement}
              onClick={onRequestDelete}
              disabled={deleting}
              label={t("Delete image")}
              aria-keyshortcuts="Delete"
            >
              <Trash2 size={16} aria-hidden="true" />
            </IconButton>
          )}

          {hasCreativeRailGroup && (
            <span className="image-detail__rail-sep bg-media-line" aria-hidden="true" />
          )}

          {!isMobile && onOpenChatEdit && (
            <IconButton
              variant="rail"
              tooltipPlacement={hudTooltipPlacement}
              onClick={onOpenChatEdit}
              label={t("Chat edit")}
            >
              <MessagesSquare size={16} aria-hidden="true" />
            </IconButton>
          )}

          {!isMobile && onRemix && (
            <IconButton
              variant="rail"
              tooltipPlacement={hudTooltipPlacement}
              onClick={onRemix}
              label={t("Remix in Studio")}
            >
              <Sparkles size={16} aria-hidden="true" />
            </IconButton>
          )}

          {!isMobile && onOpenRedraw && (
            <IconButton
              variant="rail"
              tooltipPlacement={hudTooltipPlacement}
              onClick={onOpenRedraw}
              label={t("Region redraw")}
            >
              <ScanFace size={16} aria-hidden="true" />
            </IconButton>
          )}

          {hasMoreItems && (
            <div
              ref={moreContainerRef}
              className="relative inline-flex"
              onBlur={onMoreBlur}
            >
              <IconButton
                ref={moreTriggerRef}
                variant="rail"
                tooltipPlacement={hudTooltipPlacement}
                active={moreMenuOpen}
                onClick={() => onSetMoreMenuOpen((open) => !open)}
                onKeyDown={onMoreTriggerKeyDown}
                aria-haspopup="menu"
                aria-expanded={moreMenuOpen}
                label={t("More actions")}
              >
                <Ellipsis size={16} aria-hidden="true" />
              </IconButton>
              {moreMenuOpen && (
                <PopoverMenu
                  media
                  className="image-detail__more-menu absolute min-w-[196px]"
                  aria-label={t("More actions")}
                >
                  {isMobile && onOpenChatEdit && (
                    <MenuItem
                      className="image-detail__more-item whitespace-nowrap"
                      icon={<MessagesSquare size={15} aria-hidden="true" />}
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onOpenChatEdit();
                      }}
                    >
                      <span>{t("Chat edit")}</span>
                    </MenuItem>
                  )}
                  {isMobile && onRemix && (
                    <MenuItem
                      className="image-detail__more-item whitespace-nowrap"
                      icon={<Sparkles size={15} aria-hidden="true" />}
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onRemix();
                      }}
                    >
                      <span>{t("Remix in Studio")}</span>
                    </MenuItem>
                  )}
                  {isMobile && onOpenRedraw && (
                    <MenuItem
                      className="image-detail__more-item whitespace-nowrap"
                      icon={<ScanFace size={15} aria-hidden="true" />}
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onOpenRedraw();
                      }}
                    >
                      <span>{t("Region redraw")}</span>
                    </MenuItem>
                  )}
                  {onSelectEditWorkflow &&
                    editWorkflows.map((workflow) => {
                      const label = serviceLabel(workflow.label, locale, t);
                      return (
                        <MenuItem
                          key={workflow.id}
                          className="image-detail__more-item whitespace-nowrap"
                          disabled={sendingEdit !== null}
                          busy={sendingEdit === workflow.id}
                          icon={
                            workflow.canvas === "single-source-cutout" ? (
                              <Scissors size={15} aria-hidden="true" />
                            ) : (
                              <ImagePlus size={15} aria-hidden="true" />
                            )
                          }
                          onClick={() => {
                            onSetMoreMenuOpen(false);
                            onSelectEditWorkflow(workflow.id);
                          }}
                        >
                          <span>{label}</span>
                        </MenuItem>
                      );
                    })}
                  {onSendToWorkflow && (
                    <MenuItem
                      className="image-detail__more-item whitespace-nowrap"
                      icon={<Wand2 size={15} aria-hidden="true" />}
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onSendToWorkflow();
                      }}
                    >
                      <span>{t("Run in Workflows")}</span>
                    </MenuItem>
                  )}
                  {onDescribe && (
                    <MenuItem
                      className="image-detail__more-item whitespace-nowrap"
                      busy={describing}
                      icon={<MessageSquareText size={15} aria-hidden="true" />}
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onDescribe();
                      }}
                    >
                      <span>{t("Describe this image")}</span>
                    </MenuItem>
                  )}
                  {isMobile && fullscreenSupported && (
                    <MenuItem
                      className="image-detail__more-item whitespace-nowrap"
                      icon={
                        isFullscreen ? (
                          <Minimize size={15} aria-hidden="true" />
                        ) : (
                          <Maximize size={15} aria-hidden="true" />
                        )
                      }
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onToggleFullscreen();
                      }}
                    >
                      <span>
                        {isFullscreen
                          ? t("Exit fullscreen")
                          : t("Enter fullscreen")}
                      </span>
                    </MenuItem>
                  )}
                  {isMobile && onRequestDelete && (
                    <>
                      <MenuDivider />
                      <MenuItem
                        danger
                        className="image-detail__more-item whitespace-nowrap"
                        icon={<Trash2 size={15} aria-hidden="true" />}
                        disabled={deleting}
                        onClick={() => {
                          onSetMoreMenuOpen(false);
                          onRequestDelete();
                        }}
                      >
                        <span>{t("Delete image")}</span>
                      </MenuItem>
                    </>
                  )}
                </PopoverMenu>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Bottom unified floating dock: navigation + zoom + opt-in original + optional filmstrip */}
      <div
        className="image-detail__stage-bottom pointer-events-none left-3 right-3 bottom-[max(12px,_env(safe-area-inset-bottom))] absolute z-6 flex flex-col items-center gap-2"
        data-lightbox-hud="true"
      >
        {draftPromote && (
          <div
            onPointerEnter={clearIdleTimer}
            onPointerLeave={scheduleIdle}
          >
            {draftPromote}
          </div>
        )}
        <ZoomHud
          className="lightbox-zoom-bar pointer-events-auto"
          role="toolbar"
          dataZoomHud={false}
          readoutMode="toggle"
          readoutClassName="lightbox-zoom-bar__readout"
          zoomPercent={zoomPercent}
          isZoomed={isZoomed}
          actualSizeActive={isActualSize}
          actualSizeClassName="max-mobile:hidden"
          shortcuts
          ariaLabel={t("Zoom controls")}
          zoomOutLabel={t("Zoom out")}
          zoomInLabel={t("Zoom in")}
          actualSizeLabel={t("Actual size (1:1)")}
          resetLabel={t("Reset zoom")}
          fitLabel={t("Fit")}
          onZoomOut={zoomOut}
          onZoomIn={zoomIn}
          onActualSize={() => toggleActualSize()}
          onResetZoom={resetZoom}
          onPointerEnter={clearIdleTimer}
          onPointerLeave={scheduleIdle}
          leading={
            hasNavigation ? (
              <>
                <Tooltip label={t("Previous image")} placement="top">
                  <button
                    type="button"
                    className="media-hud__btn image-detail__stage-nav image-detail__stage-nav--prev"
                    onClick={onPrevious ?? undefined}
                    disabled={!onPrevious}
                    aria-label={t("Previous image")}
                    aria-keyshortcuts="ArrowLeft"
                  >
                    <ChevronLeft size={15} aria-hidden="true" />
                  </button>
                </Tooltip>
                {position !== undefined && total !== undefined && total > 0 && (
                  <span className="py-0 px-[5px] text-media-muted font-mono text-2xs tabular-nums leading-none whitespace-nowrap select-none image-detail__stage-counter">
                    {position} / {total}
                  </span>
                )}
                <Tooltip label={t("Next image")} placement="top">
                  <button
                    type="button"
                    className="media-hud__btn image-detail__stage-nav image-detail__stage-nav--next"
                    onClick={onNext ?? undefined}
                    disabled={!onNext}
                    aria-label={t("Next image")}
                    aria-keyshortcuts="ArrowRight"
                  >
                    <ChevronRight size={15} aria-hidden="true" />
                  </button>
                </Tooltip>
                <span className="media-hud__sep" aria-hidden="true" />
              </>
            ) : undefined
          }
          trailing={
            <>
              {(canLoadFull || fullLoaded) && (
                <>
                  <span className="media-hud__sep" aria-hidden="true" />
                  {canLoadFull ? (
                    <Tooltip
                      label={t("Load full resolution · {size}", {
                        size: formatBytes(image.size),
                      })}
                      placement="top"
                    >
                      <button
                        type="button"
                        className={`media-hud__chip lightbox-zoom-bar__original border disabled:opacity-70 disabled:cursor-default ${
                          isZoomed && !fullRequested
                            ? "is-hinted border-[color-mix(in_srgb,var(--accent)_55%,var(--media-line))] bg-[color-mix(in_srgb,var(--accent)_16%,transparent)]"
                            : "border-transparent"
                        }`.trim()}
                        onClick={onRequestFull}
                        disabled={fullRequested}
                        aria-busy={fullRequested}
                        aria-keyshortcuts="O"
                        aria-label={t("Load full resolution, {size}", {
                          size: formatBytes(image.size),
                        })}
                      >
                        {fullRequested ? (
                          <LoaderCircle
                            size={12}
                            className="spin"
                            aria-hidden="true"
                          />
                        ) : (
                          <Maximize2 size={12} aria-hidden="true" />
                        )}
                        <span>
                          {fullRequested ? t("Loading original") : t("Full")}
                        </span>
                        {!fullRequested && image.size != null && image.size > 0 && (
                          <span className="text-media-muted tabular-nums max-mobile:hidden">
                            {formatBytes(image.size)}
                          </span>
                        )}
                      </button>
                    </Tooltip>
                  ) : (
                    <Tooltip label={t("Showing the original file")} placement="top">
                      <span className="lightbox-zoom-bar__badge inline-flex items-center gap-1 h-[26px] py-0 px-2 rounded-full font-mono text-2xs font-medium leading-none whitespace-nowrap select-none text-accent is-full">
                        <Check size={12} aria-hidden="true" />
                        <span>{t("Full")}</span>
                      </span>
                    </Tooltip>
                  )}
                </>
              )}

              {hasFilmstripItems && (
                <>
                  <span className="media-hud__sep" aria-hidden="true" />
                  <Tooltip
                    label={
                      filmstripOpen ? t("Hide filmstrip") : t("Show filmstrip")
                    }
                    placement="top"
                  >
                    <button
                      type="button"
                      className={`media-hud__btn ${
                        filmstripOpen ? "is-active" : ""
                      }`.trim()}
                      onClick={onToggleFilmstrip}
                      aria-pressed={filmstripOpen}
                      aria-keyshortcuts="G T"
                      aria-label={
                        filmstripOpen ? t("Hide filmstrip") : t("Show filmstrip")
                      }
                    >
                      <GalleryHorizontalEnd size={14} aria-hidden="true" />
                    </button>
                  </Tooltip>
                </>
              )}
            </>
          }
        />

        {showFilmstrip && items && onSelectImage && (
          <LightboxFilmstrip
            items={items}
            activeId={image.id}
            onSelect={onSelectImage}
            onPointerEnter={clearIdleTimer}
            onPointerLeave={scheduleIdle}
          />
        )}
      </div>
    </>
  );
}
