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
import { ZoomHud } from "../../components/ui";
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
          <Tooltip label={t("Close")} placement={hudTooltipPlacement}>
            <button
              ref={closeButtonRef}
              type="button"
              className="media-btn media-btn--md image-detail__stage-btn shadow-media image-detail__stage-btn--close"
              onClick={onClose}
              disabled={deleting}
              aria-label={t("Close image detail")}
            >
              <X size={16} aria-hidden="true" />
            </button>
          </Tooltip>
        </div>

        <div
          className="media-panel image-detail__stage-rail hover:border-media-line-strong focus-within:border-media-line-strong flex items-center rounded-full"
          role="toolbar"
          aria-label={t("Image actions")}
          onPointerEnter={clearIdleTimer}
          onPointerLeave={scheduleIdle}
        >
          <Tooltip
            label={infoOpen ? t("Hide details") : t("Show details")}
            placement={hudTooltipPlacement}
          >
            <button
              type="button"
              className={`image-detail__rail-btn not-disabled:active:scale-92 inline-flex items-center justify-center p-0 rounded-full no-underline cursor-pointer disabled:opacity-[0.36] disabled:cursor-default image-detail__info-toggle ${
                infoOpen ? "is-active" : ""
              }`.trim()}
              onClick={onToggleInfo}
              aria-pressed={infoOpen}
              aria-keyshortcuts="I"
              aria-label={t("Details")}
            >
              <Info size={16} aria-hidden="true" />
            </button>
          </Tooltip>

          {!isMobile && fullscreenSupported && (
            <Tooltip
              label={isFullscreen ? t("Exit fullscreen") : t("Enter fullscreen")}
              placement={hudTooltipPlacement}
            >
              <button
                type="button"
                className={`image-detail__rail-btn not-disabled:active:scale-92 inline-flex items-center justify-center p-0 rounded-full no-underline cursor-pointer disabled:opacity-[0.36] disabled:cursor-default ${
                  isFullscreen ? "is-active" : ""
                }`.trim()}
                onClick={onToggleFullscreen}
                aria-pressed={isFullscreen}
                aria-label={
                  isFullscreen ? t("Exit fullscreen") : t("Enter fullscreen")
                }
              >
                {isFullscreen ? (
                  <Minimize size={16} aria-hidden="true" />
                ) : (
                  <Maximize size={16} aria-hidden="true" />
                )}
              </button>
            </Tooltip>
          )}

          <span className="image-detail__rail-sep bg-media-line" aria-hidden="true" />

          {onToggleFavorite && (
            <Tooltip
              label={
                image.favorite ? t("Remove from saved") : t("Save this image")
              }
              placement={hudTooltipPlacement}
            >
              <button
                type="button"
                className={`image-detail__rail-btn not-disabled:active:scale-92 inline-flex items-center justify-center p-0 rounded-full no-underline cursor-pointer disabled:opacity-[0.36] disabled:cursor-default ${
                  image.favorite ? "is-favorite" : ""
                }`.trim()}
                onClick={() => onToggleFavorite(image)}
                disabled={favoritePending}
                aria-busy={favoritePending}
                aria-pressed={image.favorite === true}
                aria-keyshortcuts="F"
                aria-label={
                  image.favorite
                    ? t("Remove from saved")
                    : t("Save this image")
                }
              >
                <Heart size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          )}

          <Tooltip label={t("Download original")} placement={hudTooltipPlacement}>
            <a
              className="image-detail__rail-btn not-disabled:active:scale-92 inline-flex items-center justify-center p-0 rounded-full no-underline cursor-pointer disabled:opacity-[0.36] disabled:cursor-default"
              href={image.urls.image}
              download={fileName(image.path)}
              aria-label={t("Download original")}
            >
              <Download size={16} aria-hidden="true" />
            </a>
          </Tooltip>

          {!isMobile && onRequestDelete && (
            <Tooltip label={t("Delete image")} placement={hudTooltipPlacement}>
              <button
                type="button"
                className="image-detail__rail-btn not-disabled:active:scale-92 inline-flex items-center justify-center p-0 rounded-full no-underline cursor-pointer disabled:opacity-[0.36] disabled:cursor-default image-detail__rail-btn--danger"
                onClick={onRequestDelete}
                disabled={deleting}
                aria-label={t("Delete image")}
                aria-keyshortcuts="Delete"
              >
                <Trash2 size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          )}

          {hasCreativeRailGroup && (
            <span className="image-detail__rail-sep bg-media-line" aria-hidden="true" />
          )}

          {!isMobile && onOpenChatEdit && (
            <Tooltip label={t("Chat edit")} placement={hudTooltipPlacement}>
              <button
                type="button"
                className="image-detail__rail-btn not-disabled:active:scale-92 inline-flex items-center justify-center p-0 rounded-full no-underline cursor-pointer disabled:opacity-[0.36] disabled:cursor-default"
                onClick={onOpenChatEdit}
                aria-label={t("Chat edit")}
              >
                <MessagesSquare size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          )}

          {!isMobile && onRemix && (
            <Tooltip label={t("Remix in Studio")} placement={hudTooltipPlacement}>
              <button
                type="button"
                className="image-detail__rail-btn not-disabled:active:scale-92 inline-flex items-center justify-center p-0 rounded-full no-underline cursor-pointer disabled:opacity-[0.36] disabled:cursor-default"
                onClick={onRemix}
                aria-label={t("Remix in Studio")}
              >
                <Sparkles size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          )}

          {!isMobile && onOpenRedraw && (
            <Tooltip label={t("Region redraw")} placement={hudTooltipPlacement}>
              <button
                type="button"
                className="image-detail__rail-btn not-disabled:active:scale-92 inline-flex items-center justify-center p-0 rounded-full no-underline cursor-pointer disabled:opacity-[0.36] disabled:cursor-default"
                onClick={onOpenRedraw}
                aria-label={t("Region redraw")}
              >
                <ScanFace size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          )}

          {hasMoreItems && (
            <div
              ref={moreContainerRef}
              className="relative inline-flex"
              onBlur={onMoreBlur}
            >
              <Tooltip label={t("More actions")} placement={hudTooltipPlacement}>
                <button
                  ref={moreTriggerRef}
                  type="button"
                  className={`image-detail__rail-btn not-disabled:active:scale-92 inline-flex items-center justify-center p-0 rounded-full no-underline cursor-pointer disabled:opacity-[0.36] disabled:cursor-default ${
                    moreMenuOpen ? "is-active" : ""
                  }`.trim()}
                  onClick={() => onSetMoreMenuOpen((open) => !open)}
                  onKeyDown={onMoreTriggerKeyDown}
                  aria-haspopup="menu"
                  aria-expanded={moreMenuOpen}
                  aria-label={t("More actions")}
                >
                  <Ellipsis size={16} aria-hidden="true" />
                </button>
              </Tooltip>
              {moreMenuOpen && (
                <div
                  className="popover-menu popover-menu--media image-detail__more-menu absolute min-w-[196px]"
                  role="menu"
                  aria-label={t("More actions")}
                >
                  {isMobile && onOpenChatEdit && (
                    <button
                      type="button"
                      role="menuitem"
                      className="popover-menu__item image-detail__more-item whitespace-nowrap"
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onOpenChatEdit();
                      }}
                    >
                      <MessagesSquare size={15} aria-hidden="true" />
                      <span>{t("Chat edit")}</span>
                    </button>
                  )}
                  {isMobile && onRemix && (
                    <button
                      type="button"
                      role="menuitem"
                      className="popover-menu__item image-detail__more-item whitespace-nowrap"
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onRemix();
                      }}
                    >
                      <Sparkles size={15} aria-hidden="true" />
                      <span>{t("Remix in Studio")}</span>
                    </button>
                  )}
                  {isMobile && onOpenRedraw && (
                    <button
                      type="button"
                      role="menuitem"
                      className="popover-menu__item image-detail__more-item whitespace-nowrap"
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onOpenRedraw();
                      }}
                    >
                      <ScanFace size={15} aria-hidden="true" />
                      <span>{t("Region redraw")}</span>
                    </button>
                  )}
                  {onSelectEditWorkflow &&
                    editWorkflows.map((workflow) => {
                      const label = serviceLabel(workflow.label, locale, t);
                      return (
                        <button
                          key={workflow.id}
                          type="button"
                          role="menuitem"
                          className="popover-menu__item image-detail__more-item whitespace-nowrap"
                          disabled={sendingEdit !== null}
                          aria-busy={sendingEdit === workflow.id}
                          onClick={() => {
                            onSetMoreMenuOpen(false);
                            onSelectEditWorkflow(workflow.id);
                          }}
                        >
                          {sendingEdit === workflow.id ? (
                            <LoaderCircle
                              size={15}
                              className="spin"
                              aria-hidden="true"
                            />
                          ) : workflow.canvas === "single-source-cutout" ? (
                            <Scissors size={15} aria-hidden="true" />
                          ) : (
                            <ImagePlus size={15} aria-hidden="true" />
                          )}
                          <span>{label}</span>
                        </button>
                      );
                    })}
                  {onSendToWorkflow && (
                    <button
                      type="button"
                      role="menuitem"
                      className="popover-menu__item image-detail__more-item whitespace-nowrap"
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onSendToWorkflow();
                      }}
                    >
                      <Wand2 size={15} aria-hidden="true" />
                      <span>{t("Run in Workflows")}</span>
                    </button>
                  )}
                  {onDescribe && (
                    <button
                      type="button"
                      role="menuitem"
                      className="popover-menu__item image-detail__more-item whitespace-nowrap"
                      disabled={describing}
                      aria-busy={describing}
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onDescribe();
                      }}
                    >
                      {describing ? (
                        <LoaderCircle
                          size={15}
                          className="spin"
                          aria-hidden="true"
                        />
                      ) : (
                        <MessageSquareText size={15} aria-hidden="true" />
                      )}
                      <span>{t("Describe this image")}</span>
                    </button>
                  )}
                  {isMobile && fullscreenSupported && (
                    <button
                      type="button"
                      role="menuitem"
                      className="popover-menu__item image-detail__more-item whitespace-nowrap"
                      onClick={() => {
                        onSetMoreMenuOpen(false);
                        onToggleFullscreen();
                      }}
                    >
                      {isFullscreen ? (
                        <Minimize size={15} aria-hidden="true" />
                      ) : (
                        <Maximize size={15} aria-hidden="true" />
                      )}
                      <span>
                        {isFullscreen
                          ? t("Exit fullscreen")
                          : t("Enter fullscreen")}
                      </span>
                    </button>
                  )}
                  {isMobile && onRequestDelete && (
                    <>
                      <span
                        className="popover-menu__sep"
                        role="separator"
                      />
                      <button
                        type="button"
                        role="menuitem"
                        className="popover-menu__item popover-menu__item--danger image-detail__more-item whitespace-nowrap"
                        disabled={deleting}
                        onClick={() => {
                          onSetMoreMenuOpen(false);
                          onRequestDelete();
                        }}
                      >
                        <Trash2 size={15} aria-hidden="true" />
                        <span>{t("Delete image")}</span>
                      </button>
                    </>
                  )}
                </div>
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
                        className={`media-hud__chip lightbox-zoom-bar__original ${
                          isZoomed && !fullRequested ? "is-hinted" : ""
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
                      <span className="lightbox-zoom-bar__badge inline-flex items-center gap-1 h-[26px] py-0 px-2 rounded-full font-mono text-2xs font-medium leading-none whitespace-nowrap select-none is-full">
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
