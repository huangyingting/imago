import {
  CircleAlert,
  LoaderCircle,
  Trash2,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { PointerEvent as ReactPointerEvent } from "react";

import { createPortal } from "react-dom";

import { Select, type SelectOption } from "./Select";
import type { NotificationInput } from "../hooks/useNotifications";
import { useDialogFocus, useScrollLock } from "../hooks/useOverlay";
import { zoomKeyAction } from "../hooks/useZoomPan";
import {
  serviceLabel,
  useI18n,
} from "../i18n";
import { ApiError, api, errorMessage, isAbortError } from "../lib/api";
import {
  fetchGenerationData,
  prefetchGenerationData,
} from "../lib/queries";
import { enhancementTypeFields } from "../features/studio/domain/presentation";
import {
  INITIAL_GENERATION_FORM,
  generationRemixFromMetadata,
  type GenerationRemix,
} from "../lib/generation";
import { fileName } from "../lib/format";
import {
  hasFullResolution,
  placeholderSource,
  previewSource,
} from "../lib/images";
import { isEditableTarget } from "../lib/keyboard";
import type {
  GenerationData,
  ImageRecord,
  StudioWorkflowDefinition,
} from "../types/api";
import { LightboxInfoPanel } from "../features/lightbox/LightboxInfoPanel";
import {
  type DetailSection,
  preloadImagePreview,
  type PromptTab,
  summarizeMetadata,
} from "../features/lightbox/metadata";
import { RedrawEditorModal } from "../features/redraw/LazyRedrawEditorModal";
import { LightboxStage, type LightboxStageHandle } from "./LightboxStage";
import { Modal } from "./Modal";

export { describeNegativeUse } from "../features/lightbox/metadata";

const MOBILE_LIGHTBOX_QUERY =
  "(max-width: 820px), (hover: none) and (max-height: 500px)";

function matchesMobileLightbox(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia(MOBILE_LIGHTBOX_QUERY).matches;
}

export interface ImageDetailDrawerProps {
  image: ImageRecord;
  items?: readonly ImageRecord[];
  onSelectImage?: (image: ImageRecord) => void;
  onClose: () => void;
  onRestoreFocus?: () => void;
  deleteRequested?: boolean;
  onDeleteRequestHandled?: () => void;
  onDeleted: (image: ImageRecord) => void;
  onToggleFavorite?: (image: ImageRecord) => void;
  favoritePending?: boolean;
  onRemix?: (remix: GenerationRemix) => void;
  onSendToWorkflow?: (imageIds: string[]) => void;
  onOpenChatEdit?: (imageId: string) => void;
  onNotify: (input: NotificationInput) => void;
  onPrevious?: (() => void) | null;
  onNext?: (() => void) | null;
  position?: number;
  total?: number;
}

export function ImageDetailDrawer({
  image,
  items,
  onSelectImage,
  onClose,
  onRestoreFocus,
  deleteRequested = false,
  onDeleteRequestHandled,
  onDeleted,
  onToggleFavorite,
  favoritePending = false,
  onRemix,
  onSendToWorkflow,
  onOpenChatEdit,
  onNotify,
  onPrevious = null,
  onNext = null,
  position,
  total,
}: ImageDetailDrawerProps) {
  const { locale, t } = useI18n();
  const [metadata, setMetadata] = useState<GenerationData | null>(null);
  const [promoting, setPromoting] = useState(false);
  const [sendingEdit, setSendingEdit] = useState<string | null>(null);
  const [redrawOpen, setRedrawOpen] = useState(false);
  // The installed workflows that edit an existing image, as the service publishes them.
  const [editWorkflows, setEditWorkflows] = useState<StudioWorkflowDefinition[]>([]);
  useEffect(() => {
    if (!onRemix) return undefined;
    let live = true;
    void (async () => {
      const defaults = await api.currentDefaults();
      if (live) {
        setEditWorkflows(defaults.options.workflows.filter((item) => item.edit_mode && item.models.length > 0));
      }
    })().catch(() => undefined);
    return () => { live = false; };
  }, [onRemix]);
  // "refine:<model>" refines the draft with that installed refinement model.
  const [promoteMode, setPromoteMode] = useState<string>("default");
  const [refineModels, setRefineModels] = useState<Array<{ id: string; label: string }>>([]);
  // The service's enhancement presets that upscale without a redraw; redraws
  // are offered per refinement model.
  const [finishPresets, setFinishPresets] = useState<Array<{ id: string; label: string }>>([]);
  useEffect(() => {
    if (metadata?.draft !== true) return undefined;
    let live = true;
    void (async () => {
      const defaults = await api.currentDefaults();
      if (!live) return;
      const backends = defaults.options.model_backends;
      setRefineModels(defaults.options.enhancement.refinement_models.map((id) => ({
        id,
        label: backends[id].model_label,
      })));
      setFinishPresets(defaults.options.enhancement.presets
        .filter(({ settings }) =>
          !settings.tiled_redraw.enabled &&
          (settings.seedvr2.enabled || settings.model_upscale.enabled))
        .map(({ id, label }) => ({ id, label })));
    })().catch(() => undefined);
    return () => { live = false; };
  }, [metadata?.draft]);

  const sendToEditWorkflow = async (workflowId: string) => {
    if (!onRemix) return;
    setSendingEdit(workflowId);
    try {
      // The Studio workflow names the edit mode; its model comes from the
      // installed workflows, which differ per node.
      const defaults = await api.currentDefaults();
      const workflow = defaults.options.workflows.find((item) => item.id === workflowId);
      const model = workflow?.models[0];
      const mode = workflow?.edit_mode;
      if (!model || !mode) {
        throw new Error(t("No installed model supports this edit"));
      }
      const blob = await api.fetchImageBlob(image.urls.image);
      const file = new File(
        [blob],
        image.path.split("/").pop() || "source.png",
        { type: blob.type || "image/png" },
      );
      const uploaded = await api.uploadEditReference(file, "source");
      const stages = {
        tiledRedrawEnabled: false,
        colorMatchEnabled: false,
        seedvr2Enabled: false,
        blendEnabled: false,
        modelUpscaleEnabled: false,
      };
      onRemix({
        source: image.path,
        values: {
          prompt: "",
          // Steps, CFG, sampler, and scheduler come from this model's
          // published presets when the Studio loads it.
          model,
          // Features of the default recipe's model do not carry over to
          // the edit model (mirrors the Studio's model-switch reset).
          loras: [],
          negativeGuidanceStrength: "0",
          promptAdherenceStrength: "0",
          workflow: "standard",
          visualRelayMode: "off",
          editMode: mode,
          editSource: uploaded.reference.id,
          editReferences: [],
          editResolution: String(defaults.options.limits.reference_resolution.default),
          editUseSourceSize: true,
          outputFormat: workflow.forces_png
            ? defaults.options.limits.alpha_output_format
            : defaults.output.format,
          ...stages,
          ...enhancementTypeFields(
            defaults.options.enhancement.presets,
            { ...INITIAL_GENERATION_FORM, ...stages },
          ),
          negativePrompt: "",
          // A workflow without finishing hides those controls; none may run unseen.
          ...(!workflow.supports_finishing
            ? {
                finalCleanup: false,
                restorationMode: "off" as const,
                tonalBalance: false,
                dlss5Enabled: false,
              }
            : {}),
        },
        // The session's Style Reference cannot combine with an edit.
        styleReference: { enabled: false, references: [] },
      });
    } catch (error) {
      onNotify?.({
        tone: "error",
        title: t("Could not send image to Studio"),
        description: errorMessage(error, locale),
      });
    } finally {
      setSendingEdit(null);
    }
  };
  const [metadataLoading, setMetadataLoading] = useState(true);
  const [metadataMissing, setMetadataMissing] = useState(false);
  const [metadataError, setMetadataError] = useState<string | null>(null);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [previewLoadedFor, setPreviewLoadedFor] = useState<string | null>(null);
  const [previewFailedFor, setPreviewFailedFor] = useState<string | null>(null);
  const [fullRequestedFor, setFullRequestedFor] = useState<string | null>(null);
  const [fullLoadedFor, setFullLoadedFor] = useState<string | null>(null);
  const [describing, setDescribing] = useState(false);
  const [description, setDescription] = useState<string | null>(null);
  const [descriptionError, setDescriptionError] = useState<string | null>(null);
  const [promptTab, setPromptTab] = useState<PromptTab>("recorded");
  const [openSections, setOpenSections] = useState<Set<DetailSection>>(
    () => new Set<DetailSection>(["information", "prompt"]),
  );
  const [isMobile, setIsMobile] = useState<boolean>(() => matchesMobileLightbox());
  const [infoOpen, setInfoOpen] = useState<boolean>(false);
  const [filmstripOpen, setFilmstripOpen] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const lightboxRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<LightboxStageHandle>(null);
  const sheetDragOriginYRef = useRef<number | null>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const cancelDeleteRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLElement>(null);
  const descriptionControllerRef = useRef<AbortController | null>(null);
  const descriptionRequestRef = useRef(0);
  const deletingRef = useRef(false);
  const hasFilmstrip = Boolean(items && items.length > 1 && onSelectImage);
  const fullscreenSupported =
    typeof document !== "undefined" &&
    Boolean(document.fullscreenEnabled) &&
    typeof HTMLElement !== "undefined" &&
    typeof HTMLElement.prototype.requestFullscreen === "function";

  const toggleInfoPanel = useCallback(() => {
    setInfoOpen((open) => !open);
  }, []);

  const toggleFilmstrip = useCallback(() => {
    setFilmstripOpen((open) => !open);
  }, []);

  const toggleFullscreen = useCallback(() => {
    if (!fullscreenSupported || typeof document === "undefined") {
      return;
    }
    const target = lightboxRef.current;
    if (!target) {
      return;
    }
    if (document.fullscreenElement) {
      void document.exitFullscreen?.().catch(() => undefined);
    } else {
      void target.requestFullscreen?.().catch(() => undefined);
    }
  }, [fullscreenSupported]);

  const handlersRef = useRef({
    onClose,
    onPrevious,
    onNext,
    onRestoreFocus,
    onToggleFavorite,
    favoritePending,
    image,
    hasFilmstrip,
    toggleFilmstrip,
    isMobile,
    infoOpen,
    canRequestFull: false,
    requestFull: () => {},
  });
  handlersRef.current = {
    onClose,
    onPrevious,
    onNext,
    onRestoreFocus,
    onToggleFavorite,
    favoritePending,
    image,
    hasFilmstrip,
    toggleFilmstrip,
    isMobile,
    infoOpen,
    canRequestFull: false,
    requestFull: () => {},
  };

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return undefined;
    }
    const media = window.matchMedia(MOBILE_LIGHTBOX_QUERY);
    const update = () => setIsMobile(media.matches);
    update();
    if (typeof media.addEventListener === "function") {
      media.addEventListener("change", update);
      return () => media.removeEventListener("change", update);
    }
    media.addListener?.(update);
    return () => media.removeListener?.(update);
  }, []);

  useEffect(() => {
    if (!fullscreenSupported || typeof document === "undefined") {
      return undefined;
    }
    const onFullscreenChange = () => {
      setIsFullscreen(document.fullscreenElement === lightboxRef.current);
    };
    document.addEventListener("fullscreenchange", onFullscreenChange);
    return () => {
      document.removeEventListener("fullscreenchange", onFullscreenChange);
    };
  }, [fullscreenSupported]);

  // Preload adjacent preview images so ArrowLeft/ArrowRight navigation feels instantaneous.
  useEffect(() => {
    if (!items || items.length <= 1) {
      return;
    }
    const index = items.findIndex((entry) => entry.id === image.id);
    if (index < 0) {
      return;
    }
    preloadImagePreview(items[index - 1]);
    preloadImagePreview(items[index + 1]);
    preloadImagePreview(items[index + 2]);
    const prevRecord = items[index - 1];
    if (prevRecord) {
      prefetchGenerationData(prevRecord.urls.generation_data, prevRecord.revision);
    }
    const nextRecord = items[index + 1];
    if (nextRecord) {
      prefetchGenerationData(nextRecord.urls.generation_data, nextRecord.revision);
    }
  }, [image.id, items]);
  const summary = useMemo(
    () => summarizeMetadata(metadata, image, locale, t),
    [image, locale, metadata, t],
  );
  const remix = useMemo(
    () =>
      metadata
        ? generationRemixFromMetadata(metadata, image.path)
        : null,
    [image.path, metadata],
  );
  const placeholder = useMemo(() => placeholderSource(image), [image]);
  const preview = useMemo(() => previewSource(image), [image]);
  const offersFullResolution = hasFullResolution(image);
  const imageRevision = `${image.id}:${image.revision}`;
  const previewLoaded = previewLoadedFor === imageRevision;
  const previewFailed = previewFailedFor === imageRevision;
  const fullRequested = fullRequestedFor === imageRevision;
  const fullLoaded = fullLoadedFor === imageRevision;
  handlersRef.current.canRequestFull =
    (offersFullResolution || previewFailed) && !fullRequested && !fullLoaded;
  handlersRef.current.requestFull = () => setFullRequestedFor(imageRevision);
  const hasDescription =
    describing || description !== null || descriptionError !== null;
  const activePromptTab: PromptTab = hasDescription ? promptTab : "recorded";
  const promptCopyValue =
    activePromptTab === "described"
      ? !describing && !descriptionError && description?.trim()
        ? description
        : null
      : !metadataLoading
        ? summary.positivePrompt
        : null;

  useEffect(() => {
    descriptionRequestRef.current += 1;
    descriptionControllerRef.current?.abort();
    descriptionControllerRef.current = null;
    setDescribing(false);
    setConfirmingDelete(false);
    setDeleteError(null);
    setDescription(null);
    setDescriptionError(null);
    setPromptTab("recorded");
    setOpenSections(new Set<DetailSection>(["information", "prompt"]));
    return () => {
      descriptionRequestRef.current += 1;
      descriptionControllerRef.current?.abort();
      descriptionControllerRef.current = null;
    };
  }, [imageRevision]);

  useEffect(() => {
    if (!deleteRequested) {
      return;
    }
    setConfirmingDelete(true);
    onDeleteRequestHandled?.();
  }, [deleteRequested, onDeleteRequestHandled]);

  const copyText = (value: string, label: string) => {
    void navigator.clipboard
      ?.writeText(value)
      .then(() =>
        onNotify({
          tone: "success",
          title: t("{label} copied", { label }),
        }),
      )
      .catch(() =>
        onNotify({
          tone: "error",
          title: t("Could not copy {label}", { label }),
        }),
      );
  };

  const handleDescribe = async () => {
    descriptionControllerRef.current?.abort();
    const controller = new AbortController();
    const request = descriptionRequestRef.current + 1;
    descriptionRequestRef.current = request;
    descriptionControllerRef.current = controller;
    setDescribing(true);
    setDescriptionError(null);
    // Open the floating glass details overlay so progress and results are immediately visible.
    setInfoOpen(true);
    setPromptTab("described");
    setOpenSections((current) => new Set<DetailSection>([...current, "prompt"]));
    try {
      const response = await api.describeCatalogImage(
        image.id,
        controller.signal,
      );
      if (descriptionRequestRef.current !== request) return;
      setDescription(response.description);
    } catch (error) {
      if (
        descriptionRequestRef.current !== request
        || isAbortError(error)
      ) {
        return;
      }
      setDescriptionError(errorMessage(error, locale));
    } finally {
      if (descriptionRequestRef.current === request) {
        descriptionControllerRef.current = null;
        setDescribing(false);
      }
    }
  };

  useEffect(() => {
    const controller = new AbortController();
    setMetadataLoading(true);
    setMetadata(null);
    setMetadataMissing(false);
    setMetadataError(null);
    void fetchGenerationData(image.urls.generation_data, image.revision, {
      signal: controller.signal,
    })
      .then(setMetadata)
      .catch((error: unknown) => {
        if (isAbortError(error)) {
          return;
        }
        if (
          error instanceof ApiError &&
          (error.code === "generation_data_not_found" || error.status === 404)
        ) {
          setMetadataMissing(true);
          return;
        }
        setMetadataError(errorMessage(error, locale));
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setMetadataLoading(false);
        }
      });
    return () => controller.abort();
  }, [imageRevision, image.urls.generation_data]);

  useEffect(() => {
    deletingRef.current = deleting;
  }, [deleting]);

  // Shortcuts the lightbox handles while it is the top dialog; nested
  // dialogs (delete confirmation, redraw editor) sit above it in the shared
  // dialog stack and own the keyboard while open.
  const handleDialogKeyDown = useCallback((event: KeyboardEvent): boolean => {
    const { onPrevious: previous, onNext: next } = handlersRef.current;
    if (deletingRef.current) {
      return true;
    }
    if (event.key === "Escape") {
      if (
        document.fullscreenElement &&
        document.fullscreenElement === lightboxRef.current
      ) {
        void document.exitFullscreen?.().catch(() => undefined);
        return true;
      }
      if (handlersRef.current.infoOpen) {
        setInfoOpen(false);
        dialogRef.current?.focus({ preventScroll: true });
        return true;
      }
      return false;
    }
    const editable = isEditableTarget(event.target);
    const unmodified = !event.metaKey && !event.ctrlKey && !event.altKey;
    if (
      (
        event.key === "ArrowLeft"
        || event.key === "ArrowRight"
        || event.key === "PageUp"
        || event.key === "PageDown"
        || event.key === "Delete"
      )
      && editable
    ) {
      return true;
    }
    if (
      (event.key === "ArrowLeft" || event.key === "PageUp")
      && previous
    ) {
      event.preventDefault();
      previous();
      return true;
    }
    if (
      (event.key === "ArrowRight" || event.key === "PageDown")
      && next
    ) {
      event.preventDefault();
      next();
      return true;
    }
    if (event.key === "Delete") {
      event.preventDefault();
      setConfirmingDelete(true);
      return true;
    }
    if (!editable && unmodified) {
      if (event.key === "h" || event.key === "H") {
        event.preventDefault();
        stageRef.current?.toggleHud();
        return true;
      }
      if (
        (event.key === "o" || event.key === "O") &&
        handlersRef.current.canRequestFull
      ) {
        event.preventDefault();
        stageRef.current?.wakeHud();
        handlersRef.current.requestFull();
        return true;
      }
      if (event.key === "i" || event.key === "I") {
        event.preventDefault();
        setInfoOpen((open) => !open);
        return true;
      }
      if (
        (event.key === "f" || event.key === "F") &&
        handlersRef.current.onToggleFavorite &&
        !handlersRef.current.favoritePending
      ) {
        event.preventDefault();
        stageRef.current?.wakeHud();
        handlersRef.current.onToggleFavorite(handlersRef.current.image);
        return true;
      }
      if (
        (event.key === "t" || event.key === "T" || event.key === "g" || event.key === "G") &&
        handlersRef.current.hasFilmstrip
      ) {
        event.preventDefault();
        stageRef.current?.wakeHud();
        handlersRef.current.toggleFilmstrip();
        return true;
      }
      const zoom = zoomKeyAction(event.key);
      if (zoom) {
        event.preventDefault();
        stageRef.current?.wakeHud();
        stageRef.current?.[zoom]();
        return true;
      }
    }
    return false;
  }, []);
  const restoreFocus = useCallback(() => {
    handlersRef.current.onRestoreFocus?.();
  }, []);
  const closeDialog = useCallback(() => {
    handlersRef.current.onClose();
  }, []);
  useScrollLock(true);
  useDialogFocus(true, closeDialog, dialogRef, dialogRef, {
    onKeyDown: handleDialogKeyDown,
    onRestoreFocus: restoreFocus,
  });

  const cancelDelete = () => {
    setConfirmingDelete(false);
    setDeleteError(null);
  };

  const deleteImage = async () => {
    setDeleting(true);
    setDeleteError(null);
    try {
      await api.deleteImage(image.id);
      setConfirmingDelete(false);
      onNotify({
        tone: "success",
        title: t("Image deleted"),
      });
      onDeleted(image);
    } catch (error) {
      const message = errorMessage(error, locale);
      setDeleteError(message);
      onNotify({
        tone: "error",
        title: t("Could not delete that image"),
      });
    } finally {
      setDeleting(false);
    }
  };

  const setSectionOpen = (section: DetailSection, open: boolean) => {
    setOpenSections((current) => {
      const next = new Set(current);
      if (open) {
        next.add(section);
      } else {
        next.delete(section);
      }
      return next;
    });
  };

  const promoteOptions: SelectOption[] = [
    { value: "default", label: t("Default 4K") },
    ...finishPresets.map((preset) => ({
      value: `preset:${preset.id}`,
      label: serviceLabel(preset.label, locale, t),
    })),
    ...refineModels.map((model) => ({
      value: `refine:${model.id}`,
      label: t("Refine with {model} + 4K", { model: model.label }),
    })),
  ];

  const draftPromoteControl =
    metadata?.draft === true && typeof metadata.job_id === "string" ? (
      <div className="media-panel image-detail__stage-promote">
        <Select
          id="promote-pipeline"
          compact
          ariaLabel={t("Refinish pipeline")}
          value={promoteMode}
          disabled={promoting}
          options={promoteOptions}
          onChange={setPromoteMode}
          className="image-detail__promote-select"
        />
        <button
          type="button"
          className="media-btn media-btn--pill image-detail__stage-action image-detail__stage-action--accent"
          disabled={promoting}
          onClick={async () => {
            setPromoting(true);
            try {
              const enhancement =
                promoteMode === "default"
                  ? undefined
                  : promoteMode.startsWith("preset:")
                    ? { preset: promoteMode.slice("preset:".length) }
                    : {
                        preset: "custom",
                        model_upscale: { enabled: false },
                        tiled_redraw: {
                          enabled: true,
                          model: promoteMode.slice("refine:".length),
                          loras: [],
                          upscale_by: 1,
                          seed: "random",
                        },
                        seedvr2: { enabled: true },
                        blend: { enabled: true },
                      };
              await api.promoteJob(metadata.job_id as string, enhancement);
              onNotify({ tone: "success", title: t("Final queued") });
            } catch (error) {
              onNotify({
                tone: "error",
                title: t("Could not promote draft"),
                description: errorMessage(error, locale),
              });
            } finally {
              setPromoting(false);
            }
          }}
        >
          {t("Make final")}
        </button>
      </div>
    ) : null;

  const handleSheetHandlePointerDown = (
    event: ReactPointerEvent<HTMLButtonElement>,
  ) => {
    sheetDragOriginYRef.current = event.clientY;
  };

  const handleSheetHandlePointerUp = (
    event: ReactPointerEvent<HTMLButtonElement>,
  ) => {
    const startY = sheetDragOriginYRef.current;
    sheetDragOriginYRef.current = null;
    if (startY !== null && event.clientY - startY > 44) {
      setInfoOpen(false);
    }
  };

  /* Portalled to the body because the view wrapper animates a transform, and a
     transformed ancestor makes `position: fixed` resolve against that ancestor
     instead of the viewport — which parked this dialog below the fold and
     stretched it to the height of the gallery. */
  return createPortal(
    <div
      ref={lightboxRef}
      className="lightbox"
      aria-hidden={confirmingDelete || undefined}
      inert={confirmingDelete || undefined}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !deleting) {
          onClose();
        }
      }}
    >
      <section
        className="image-detail"
        data-info-open={infoOpen ? "true" : "false"}
        data-mobile={isMobile ? "true" : "false"}
        role="dialog"
        aria-modal="true"
        aria-labelledby="image-detail-title"
        tabIndex={-1}
        ref={dialogRef}
      >
        <h2 id="image-detail-title" className="sr-only">
          {fileName(image.path)}
        </h2>
        {confirmingDelete && (
          <Modal
            title={t("Delete this image permanently?")}
            onClose={cancelDelete}
            closeLabel={t("Cancel")}
            closeDisabled={deleting}
            size="sm"
            className="image-delete-modal"
            initialFocusRef={cancelDeleteRef}
          >
            <div className="modal__body image-delete-dialog">
              <div className="image-delete-dialog__message">
                <span className="image-delete-dialog__icon" aria-hidden="true">
                  <CircleAlert size={20} />
                </span>
                <p>{t("This removes the local file and cannot be undone.")}</p>
              </div>
              {deleteError && <p className="field__error">{deleteError}</p>}
              <div className="modal__footer modal__footer--stack image-delete-dialog__actions">
                <button
                  type="button"
                  className="button button--secondary"
                  onClick={cancelDelete}
                  disabled={deleting}
                  ref={cancelDeleteRef}
                >
                  {t("Cancel")}
                </button>
                <button
                  type="button"
                  className="button button--danger"
                  onClick={() => void deleteImage()}
                  disabled={deleting}
                  aria-busy={deleting}
                >
                  {deleting ? (
                    <LoaderCircle
                      size={16}
                      className="spin"
                      aria-hidden="true"
                    />
                  ) : (
                    <Trash2 size={16} aria-hidden="true" />
                  )}
                  {t("Delete permanently")}
                </button>
              </div>
            </div>
          </Modal>
        )}

        <LightboxStage
          ref={stageRef}
          image={image}
          imageRevision={imageRevision}
          placeholder={placeholder}
          preview={preview}
          altText={summary.positivePrompt ?? image.path}
          previewLoaded={previewLoaded}
          previewFailed={previewFailed}
          fullRequested={fullRequested}
          fullLoaded={fullLoaded}
          offersFullResolution={offersFullResolution}
          onPreviewLoad={() => {
            setPreviewFailedFor((current) =>
              current === imageRevision ? null : current,
            );
            setPreviewLoadedFor(imageRevision);
          }}
          onPreviewError={() => setPreviewFailedFor(imageRevision)}
          onFullLoad={() => setFullLoadedFor(imageRevision)}
          onFullError={() => {
            setFullRequestedFor((current) =>
              current === imageRevision ? null : current,
            );
            setFullLoadedFor((current) =>
              current === imageRevision ? null : current,
            );
            onNotify({
              tone: "error",
              title: t("Could not load the full-resolution image"),
            });
          }}
          onRequestFull={() => setFullRequestedFor(imageRevision)}
          infoOpen={infoOpen}
          isMobile={isMobile}
          deleting={deleting}
          interactionDisabled={deleting || confirmingDelete || redrawOpen}
          onToggleInfo={toggleInfoPanel}
          onClose={onClose}
          onPrevious={onPrevious}
          onNext={onNext}
          position={position}
          total={total}
          onToggleFavorite={onToggleFavorite}
          favoritePending={favoritePending}
          fullscreenSupported={fullscreenSupported}
          isFullscreen={isFullscreen}
          onToggleFullscreen={toggleFullscreen}
          items={items}
          onSelectImage={onSelectImage}
          filmstripOpen={filmstripOpen}
          onToggleFilmstrip={toggleFilmstrip}
          closeButtonRef={closeRef}
          onOpenChatEdit={
            onOpenChatEdit
              ? () => {
                  onClose();
                  onOpenChatEdit(image.id);
                }
              : undefined
          }
          onRemix={remix && onRemix ? () => onRemix(remix) : undefined}
          onOpenRedraw={() => setRedrawOpen(true)}
          editWorkflows={onRemix ? editWorkflows : []}
          sendingEdit={sendingEdit}
          onSelectEditWorkflow={
            onRemix
              ? (workflowId) => {
                  void sendToEditWorkflow(workflowId);
                }
              : undefined
          }
          onSendToWorkflow={
            onSendToWorkflow
              ? () => {
                  onClose();
                  onSendToWorkflow([image.id]);
                }
              : undefined
          }
          onDescribe={() => {
            void handleDescribe();
          }}
          describing={describing}
          onRequestDelete={() => setConfirmingDelete(true)}
          draftPromote={draftPromoteControl}
        />

        {isMobile && infoOpen && (
          <div
            className="image-detail__sheet-scrim"
            aria-hidden="true"
            onClick={() => setInfoOpen(false)}
          />
        )}

        <LightboxInfoPanel
          image={image}
          imageRevision={imageRevision}
          preview={preview}
          fullLoaded={fullLoaded}
          summary={summary}
          metadata={metadata}
          metadataLoading={metadataLoading}
          metadataMissing={metadataMissing}
          metadataError={metadataError}
          openSections={openSections}
          onSetSectionOpen={setSectionOpen}
          infoOpen={infoOpen}
          isMobile={isMobile}
          onCloseInfo={() => {
            setInfoOpen(false);
            dialogRef.current?.focus({ preventScroll: true });
          }}
          onSheetHandlePointerDown={handleSheetHandlePointerDown}
          onSheetHandlePointerUp={handleSheetHandlePointerUp}
          onSheetHandlePointerCancel={() => {
            sheetDragOriginYRef.current = null;
          }}
          hasDescription={hasDescription}
          activePromptTab={activePromptTab}
          onSelectPromptTab={setPromptTab}
          promptCopyValue={promptCopyValue}
          onCopyText={copyText}
          describing={describing}
          description={description}
          descriptionError={descriptionError}
          onChangeDescription={setDescription}
          onDescribe={() => {
            void handleDescribe();
          }}
          onRemix={onRemix}
        />
      </section>
      {redrawOpen && (
        <RedrawEditorModal
          image={image}
          initialPrompt={summary.positivePrompt ?? ""}
          onClose={() => setRedrawOpen(false)}
          onNotify={onNotify}
        />
      )}
    </div>,
    document.body,
  );
}
