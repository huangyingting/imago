import {
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Copy,
  FileJson2,
  Heart,
  ImageIcon,
  ImagePlus,
  LoaderCircle,
  Maximize2,
  MessageSquareText,
  MessagesSquare,
  ScanFace,
  Scissors,
  Sparkles,
  Trash2,
  Wand2,
  X,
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

import type { NotificationInput } from "../hooks/useNotifications";
import {
  getFocusableElements,
  lockScroll,
  unlockScroll,
  useDialogLayer,
} from "../hooks/useOverlay";
import {
  type Locale,
  type MessageKey,
  serviceLabel,
  type Translate,
  translate,
  useI18n,
  workflowLabel,
} from "../i18n";
import { ApiError, api, errorMessage } from "../lib/api";
import { enhancementTypeFields } from "../features/studio/domain/presentation";
import {
  INITIAL_GENERATION_FORM,
  generationRemixFromMetadata,
  type GenerationRemix,
} from "../lib/generation";
import {
  fileName,
  formatBytes,
  formatDate,
  formatSeed,
} from "../lib/format";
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
import { RedrawEditorModal } from "../features/redraw/RedrawEditorModal";
import { LightboxStage, type LightboxStageHandle } from "./LightboxStage";
import { Modal } from "./Modal";
import { Tooltip } from "./Tooltip";

const MOBILE_LIGHTBOX_QUERY =
  "(max-width: 820px), (hover: none) and (max-height: 500px)";
const preloadedPreviewUrls = new Set<string>();

function preloadImagePreview(record: ImageRecord | undefined) {
  if (!record || typeof window === "undefined" || typeof Image === "undefined") {
    return;
  }
  const url = previewSource(record).src;
  if (preloadedPreviewUrls.has(url)) {
    return;
  }
  if (preloadedPreviewUrls.size >= 120) {
    const oldest = preloadedPreviewUrls.values().next().value;
    if (oldest) {
      preloadedPreviewUrls.delete(oldest);
    }
  }
  preloadedPreviewUrls.add(url);
  const img = new Image();
  img.decoding = "async";
  img.src = url;
}

function matchesMobileLightbox(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia(MOBILE_LIGHTBOX_QUERY).matches;
}

interface ImageDetailDrawerProps {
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

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function stringValue(value: unknown): string | null {
  if (typeof value === "string" && value.trim()) {
    return value;
  }
  return null;
}

function displayValue(value: unknown, locale: string, t: Translate): string {
  if (value === null || value === undefined || value === "") {
    return "—";
  }
  if (typeof value === "boolean") {
    return value ? t("On") : t("Off");
  }
  if (typeof value === "number") {
    return value.toLocaleString(locale);
  }
  if (typeof value === "string") {
    return value;
  }
  return JSON.stringify(value);
}

type PromptTab = "recorded" | "described";
type DetailSection = "information" | "prompt" | "raw";

const PROMPT_TABS: Array<{ id: PromptTab; label: MessageKey }> = [
  { id: "recorded", label: "Recorded" },
  { id: "described", label: "Described" },
];

interface MetadataSummary {
  positivePrompt: string | null;
  negativePrompt: string | null;
  negativeApplied: boolean;
  negativeDetail: string;
  renderedSize: string | null;
  rows: Array<{ label: string; value: string; wide?: boolean }>;
}

function numberValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function describeNegativeUse(
  base: Record<string, unknown> | null,
  t: Translate = (key, params) => translate("en-US", key, params),
): {
  applied: boolean;
  detail: string;
} {
  const guidance =
    base && isRecord(base.negative_guidance) ? base.negative_guidance : null;
  const cfg = numberValue(base?.cfg);
  const strength = numberValue(guidance?.strength) ?? 0;
  const steps = numberValue(guidance?.effective_steps) ?? 0;

  if (guidance?.enabled === true && strength > 0 && steps > 0) {
    return {
      applied: true,
      detail: t(
        steps === 1
          ? "Negative guidance {strength} for the first {steps} step"
          : "Negative guidance {strength} for the first {steps} steps",
        { strength, steps },
      ),
    };
  }
  if (cfg !== null && cfg > 1) {
    return {
      applied: true,
      detail: t("Classifier-free guidance at CFG {cfg}", { cfg }),
    };
  }
  return {
    applied: false,
    detail: t(
      "Stored with the image but not applied: CFG is 1 and negative guidance is off.",
    ),
  };
}

function summarizeMetadata(
  data: GenerationData | null,
  image: ImageRecord,
  locale: Locale,
  t: Translate,
): MetadataSummary {
  const prompt = data && isRecord(data.prompt) ? data.prompt : null;
  const base = data && isRecord(data.base) ? data.base : null;
  const models = data && isRecord(data.models) ? data.models : null;
  const imageData = data && isRecord(data.image) ? data.image : null;
  const executionPlan =
    data && isRecord(data.execution_plan) ? data.execution_plan : null;
  const intent =
    executionPlan && isRecord(executionPlan.intent)
      ? executionPlan.intent
      : null;
  const seed = base?.seed;
  const width = imageData?.width ?? base?.width ?? image.width;
  const height = imageData?.height ?? base?.height ?? image.height;
  const negative = describeNegativeUse(base, t);
  const references =
    base && isRecord(base.references) ? base.references : null;
  const referenceCount = isRecord(references?.images)
    ? Object.keys(references.images).length
    : 0;
  const referenceLabel = typeof references?.label === "string" ? references.label : "";

  return {
    positivePrompt: stringValue(prompt?.positive),
    negativePrompt: stringValue(prompt?.negative),
    negativeApplied: negative.applied,
    negativeDetail: negative.detail,
    renderedSize:
      width !== image.width || height !== image.height
        ? `${width} × ${height}`
        : null,
    rows: [
      ...(typeof intent?.workflow === "string"
        ? [
            {
              label: t("Workflow"),
              value: workflowLabel(intent.workflow, locale, t),
            },
          ]
        : []),
      ...(referenceLabel && referenceCount
        ? [
            {
              label: t("Conditioning"),
              value: t(
                referenceCount === 1 ? "{mode} · {count} reference" : "{mode} · {count} references",
                { mode: serviceLabel(referenceLabel, locale, t), count: referenceCount },
              ),
            },
          ]
        : []),
      {
        label: t("Seed"),
        value:
          typeof seed === "number" || typeof seed === "string"
            ? formatSeed(seed)
            : "—",
      },
      { label: t("Steps"), value: displayValue(base?.steps, locale, t) },
      { label: t("CFG"), value: displayValue(base?.cfg, locale, t) },
      { label: t("Sampler"), value: displayValue(base?.sampler, locale, t) },
      { label: t("Scheduler"), value: displayValue(base?.scheduler, locale, t) },
      {
        label: t("Model"),
        value: displayValue(models?.diffusion, locale, t),
        wide: true,
      },
    ],
  };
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
  const redrawOpenRef = useRef(false);
  redrawOpenRef.current = redrawOpen;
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
      const resp = await fetch(image.urls.image);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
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
          outputFormat: defaults.options.limits.alpha_output_format,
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
  const [openSection, setOpenSection] =
    useState<DetailSection | null>("information");
  const [isMobile, setIsMobile] = useState<boolean>(() => matchesMobileLightbox());
  const [infoOpen, setInfoOpen] = useState<boolean>(() => !matchesMobileLightbox());
  const [filmstripOverride, setFilmstripOverride] = useState<boolean | null>(null);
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
  const confirmingDeleteRef = useRef(false);
  const dialogLayer = useDialogLayer(true);
  const isTopLayerRef = useRef(dialogLayer.isTop);
  isTopLayerRef.current = dialogLayer.isTop;
  const filmstripOpen =
    filmstripOverride !== null ? filmstripOverride : !isMobile && infoOpen;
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
    setFilmstripOverride((current) => {
      const effective = current !== null ? current : !isMobile && infoOpen;
      return !effective;
    });
  }, [infoOpen, isMobile]);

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
  };
  confirmingDeleteRef.current = confirmingDelete;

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
    setOpenSection("information");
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
    // Keep progress and the result visible when Describe is launched elsewhere.
    setPromptTab("described");
    setOpenSection("prompt");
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
        || (error instanceof DOMException && error.name === "AbortError")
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
    void api
      .generationData(image.urls.generation_data, controller.signal)
      .then(setMetadata)
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") {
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

  useEffect(() => {
    const previousFocus =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    lockScroll();
    closeRef.current?.focus({ preventScroll: true });
    const handleKeyDown = (event: KeyboardEvent) => {
      const { onClose: close, onPrevious: previous, onNext: next } =
        handlersRef.current;
      if (deletingRef.current) {
        return;
      }
      // Nested modals own Escape, arrows, and their own focus handling while open.
      if (
        event.defaultPrevented ||
        !isTopLayerRef.current() ||
        confirmingDeleteRef.current ||
        redrawOpenRef.current
      ) {
        return;
      }
      if (event.key === "Escape") {
        if (
          typeof document !== "undefined" &&
          document.fullscreenElement &&
          document.fullscreenElement === lightboxRef.current
        ) {
          void document.exitFullscreen?.().catch(() => undefined);
          return;
        }
        if (handlersRef.current.isMobile && handlersRef.current.infoOpen) {
          setInfoOpen(false);
          return;
        }
        close();
        return;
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
        return;
      }
      if (
        (event.key === "ArrowLeft" || event.key === "PageUp")
        && previous
      ) {
        event.preventDefault();
        stageRef.current?.wakeHud();
        previous();
        return;
      }
      if (
        (event.key === "ArrowRight" || event.key === "PageDown")
        && next
      ) {
        event.preventDefault();
        stageRef.current?.wakeHud();
        next();
        return;
      }
      if (event.key === "Delete") {
        event.preventDefault();
        setConfirmingDelete(true);
        return;
      }
      if (!editable && unmodified) {
        if (event.key === "i" || event.key === "I") {
          event.preventDefault();
          setInfoOpen((open) => !open);
          return;
        }
        if (
          (event.key === "f" || event.key === "F") &&
          handlersRef.current.onToggleFavorite &&
          !handlersRef.current.favoritePending
        ) {
          event.preventDefault();
          stageRef.current?.wakeHud();
          handlersRef.current.onToggleFavorite(handlersRef.current.image);
          return;
        }
        if (
          (event.key === "t" || event.key === "T") &&
          handlersRef.current.hasFilmstrip
        ) {
          event.preventDefault();
          stageRef.current?.wakeHud();
          handlersRef.current.toggleFilmstrip();
          return;
        }
        if (event.key === "+" || event.key === "=") {
          event.preventDefault();
          stageRef.current?.wakeHud();
          stageRef.current?.zoomIn();
          return;
        }
        if (event.key === "-" || event.key === "_") {
          event.preventDefault();
          stageRef.current?.wakeHud();
          stageRef.current?.zoomOut();
          return;
        }
        if (event.key === "0") {
          event.preventDefault();
          stageRef.current?.wakeHud();
          stageRef.current?.resetZoom();
          return;
        }
        if (event.key === "1") {
          event.preventDefault();
          stageRef.current?.wakeHud();
          stageRef.current?.toggleActualSize();
          return;
        }
        if (event.key === "z" || event.key === "Z") {
          event.preventDefault();
          stageRef.current?.wakeHud();
          stageRef.current?.toggleQuickZoom();
          return;
        }
      }
      if (event.key !== "Tab") {
        return;
      }
      const focusable = getFocusableElements(dialogRef.current);
      if (focusable.length === 0) {
        event.preventDefault();
        return;
      }
      const first = focusable[0];
      const last = focusable.at(-1);
      if (
        event.shiftKey &&
        (document.activeElement === first ||
          !dialogRef.current?.contains(document.activeElement))
      ) {
        event.preventDefault();
        last?.focus({ preventScroll: true });
      } else if (
        !event.shiftKey &&
        (document.activeElement === last ||
          !dialogRef.current?.contains(document.activeElement))
      ) {
        event.preventDefault();
        first?.focus({ preventScroll: true });
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      unlockScroll();
      document.removeEventListener("keydown", handleKeyDown);
      if (previousFocus?.isConnected) {
        previousFocus.focus({ preventScroll: true });
      } else {
        handlersRef.current.onRestoreFocus?.();
      }
    };
  }, []);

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
    setOpenSection((current) => {
      if (open) return section;
      return current === section ? null : current;
    });
  };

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
        ref={dialogRef}
      >
        {confirmingDelete && (
          <Modal
            title={t("Delete this image permanently?")}
            onClose={cancelDelete}
            closeLabel={t("Cancel")}
            closeDisabled={deleting}
            className="image-delete-modal"
            initialFocusRef={cancelDeleteRef}
          >
            <div className="image-delete-dialog">
              <div className="image-delete-dialog__message">
                <span className="image-delete-dialog__icon" aria-hidden="true">
                  <CircleAlert size={20} />
                </span>
                <p>{t("This removes the local file and cannot be undone.")}</p>
              </div>
              {deleteError && <p className="field__error">{deleteError}</p>}
              <div className="image-delete-dialog__actions">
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
        />

        {isMobile && infoOpen && (
          <div
            className="image-detail__sheet-scrim"
            aria-hidden="true"
            onClick={() => setInfoOpen(false)}
          />
        )}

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
                onClick={() => setInfoOpen(false)}
                onPointerDown={handleSheetHandlePointerDown}
                onPointerUp={handleSheetHandlePointerUp}
                onPointerCancel={() => {
                  sheetDragOriginYRef.current = null;
                }}
              >
                <span className="image-detail__sheet-pill" aria-hidden="true" />
              </button>
            )}
            <header className="image-detail__head">
            <div className="image-detail__tools">
              {metadata?.draft === true && typeof metadata.job_id === "string" && (
                <div className="image-detail__promote">
                  <select
                    id="promote-pipeline"
                    aria-label={t("Refinish pipeline")}
                    value={promoteMode}
                    disabled={promoting}
                    onChange={(event) => setPromoteMode(event.target.value)}
                    className="image-detail__promote-select"
                  >
                    <option value="default">{t("Default 4K")}</option>
                    {finishPresets.map((preset) => (
                      <option key={preset.id} value={`preset:${preset.id}`}>
                        {serviceLabel(preset.label, locale, t)}
                      </option>
                    ))}
                    {refineModels.map((model) => (
                      <option key={model.id} value={`refine:${model.id}`}>
                        {t("Refine with {model} + 4K", { model: model.label })}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    disabled={promoting}
                    onClick={async () => {
                      setPromoting(true);
                      try {
                        // A preset without a revision runs the service's current one.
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
                                      // The service fills steps, denoise, sampler,
                                      // scheduler and CFG from the refine model's
                                      // published preset.
                                      model: promoteMode.slice("refine:".length),
                                      // The default recipe's Refine LoRAs may belong
                                      // to another family; refine without them.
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
                        onNotify({ tone: "error", title: t("Could not promote draft"), description: errorMessage(error, locale) });
                      } finally {
                        setPromoting(false);
                      }
                    }}
                  >
                    {t("Make final")}
                  </button>
                </div>
              )}

              <div className="image-detail__head-row image-detail__head-row--primary">
                {remix && onRemix ? (
                  <Tooltip label={t("Remix in Studio")} placement="bottom">
                    <button
                      type="button"
                      className="button button--primary button--small image-detail__remix"
                      onClick={() => onRemix(remix)}
                      aria-label={t("Remix in Studio")}
                    >
                      <Sparkles size={14} aria-hidden="true" />
                      <span>{t("Remix")}</span>
                    </button>
                  </Tooltip>
                ) : (
                  <span className="image-detail__head-title" title={fileName(image.path)}>
                    {fileName(image.path)}
                  </span>
                )}

                <div className="image-detail__head-utilities">
                  {onToggleFavorite && (
                    <Tooltip
                      label={
                        image.favorite ? t("Remove from saved") : t("Save this image")
                      }
                      placement="bottom"
                    >
                      <button
                        type="button"
                        className={`icon-button icon-button--quiet ${
                          image.favorite ? "is-favorite" : ""
                        }`.trim()}
                        onClick={() => onToggleFavorite(image)}
                        disabled={favoritePending}
                        aria-busy={favoritePending}
                        aria-pressed={image.favorite === true}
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
                  {(offersFullResolution || previewFailed) && !fullLoaded && (
                    <Tooltip
                      label={t("Load full resolution · {size}", {
                        size: formatBytes(image.size),
                      })}
                      placement="bottom"
                    >
                      <button
                        type="button"
                        className="icon-button icon-button--quiet"
                        onClick={() => setFullRequestedFor(imageRevision)}
                        disabled={fullRequested}
                        aria-busy={fullRequested}
                        aria-label={t("Load full resolution, {size}", {
                          size: formatBytes(image.size),
                        })}
                      >
                        {fullRequested ? (
                          <LoaderCircle
                            size={16}
                            className="spin"
                            aria-hidden="true"
                          />
                        ) : (
                          <Maximize2 size={16} aria-hidden="true" />
                        )}
                      </button>
                    </Tooltip>
                  )}
                  <Tooltip label={t("Delete image")} placement="bottom">
                    <button
                      type="button"
                      className="icon-button icon-button--quiet icon-button--danger"
                      onClick={() => setConfirmingDelete(true)}
                      disabled={deleting}
                      aria-label={t("Delete image")}
                      aria-keyshortcuts="Delete"
                    >
                      <Trash2 size={16} aria-hidden="true" />
                    </button>
                  </Tooltip>
                </div>
              </div>

              <div className="image-detail__head-row image-detail__head-row--studio">
                {onOpenChatEdit && (
                  <button
                    type="button"
                    className="button button--primary button--small"
                    aria-label={t("Chat edit")}
                    onClick={() => {
                      onClose();
                      onOpenChatEdit(image.id);
                    }}
                  >
                    <MessagesSquare size={14} aria-hidden="true" />
                    <span>{t("Chat edit")}</span>
                  </button>
                )}
                <button
                  type="button"
                  className="button button--secondary button--small image-detail__redraw-btn"
                  aria-label={t("Region redraw")}
                  onClick={() => setRedrawOpen(true)}
                >
                  <ScanFace size={14} aria-hidden="true" />
                  <span>{t("Region redraw")}</span>
                </button>

                <div className="image-detail__studio-icons">
                  {onRemix &&
                    editWorkflows.map((workflow) => {
                      const label = serviceLabel(workflow.label, locale, t);
                      return (
                        <Tooltip key={workflow.id} label={label} placement="bottom">
                          <button
                            type="button"
                            className="icon-button icon-button--quiet"
                            disabled={sendingEdit !== null}
                            aria-busy={sendingEdit === workflow.id}
                            aria-label={label}
                            onClick={() => void sendToEditWorkflow(workflow.id)}
                          >
                            {sendingEdit === workflow.id ? (
                              <LoaderCircle className="spin" size={15} aria-hidden="true" />
                            ) : workflow.canvas === "single-source-cutout" ? (
                              <Scissors size={15} aria-hidden="true" />
                            ) : (
                              <ImagePlus size={15} aria-hidden="true" />
                            )}
                          </button>
                        </Tooltip>
                      );
                    })}
                  {onSendToWorkflow && (
                    <Tooltip label={t("Run in Workflows")} placement="bottom">
                      <button
                        type="button"
                        className="icon-button icon-button--quiet"
                        aria-label={t("Run in Workflows")}
                        onClick={() => {
                          onClose();
                          onSendToWorkflow([image.id]);
                        }}
                      >
                        <Wand2 size={15} aria-hidden="true" />
                      </button>
                    </Tooltip>
                  )}
                  <Tooltip label={t("Describe this image")} placement="bottom">
                    <button
                      type="button"
                      className="icon-button icon-button--quiet"
                      onClick={handleDescribe}
                      disabled={describing}
                      aria-busy={describing}
                      aria-label={t("Describe this image")}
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
                    </button>
                  </Tooltip>
                </div>
              </div>
            </div>

            <button
              type="button"
              className="icon-button icon-button--quiet image-detail__close"
              onClick={onClose}
              aria-label={t("Close image detail")}
              ref={closeRef}
              disabled={deleting}
            >
              <X size={16} aria-hidden="true" />
            </button>
          </header>

          <div className="image-detail__scroll">
            <section
              key={`information-${imageRevision}`}
              className={`image-detail__section image-information ${
                openSection === "information" ? "is-open" : ""
              }`.trim()}
            >
              <button
                type="button"
                className="image-detail__section-head"
                aria-expanded={openSection === "information"}
                aria-controls="image-detail-information-content"
                onClick={() =>
                  setSectionOpen(
                    "information",
                    openSection !== "information",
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
                className="image-detail__section-content image-information__content"
                hidden={openSection !== "information"}
              >
                <div className="image-information__identity">
                  <div className="image-detail__headline">
                    <h2 id="image-detail-title">
                      <Tooltip
                        label={t("{path} · click to copy", { path: image.path })}
                        placement="left"
                      >
                        <button
                          type="button"
                          className="image-detail__path"
                          onClick={() => copyText(image.path, t("Path"))}
                        >
                          {fileName(image.path)}
                        </button>
                      </Tooltip>
                    </h2>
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
                    <p className="image-information__status">
                      {t("No embedded generation data")}
                    </p>
                  ) : metadataError ? (
                    <p className="image-information__status">{metadataError}</p>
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
                openSection === "prompt" ? "is-open" : ""
              }`.trim()}
              aria-label={t("Prompt")}
            >
              <div className="prompt-panel__bar">
                <button
                  type="button"
                  className="prompt-panel__head"
                  aria-expanded={openSection === "prompt"}
                  aria-controls="image-detail-prompt-content"
                  onClick={() =>
                    setSectionOpen("prompt", openSection !== "prompt")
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
                      onClick={() => copyText(promptCopyValue, t("Prompt"))}
                      aria-label={t("Copy")}
                    >
                      <Copy size={15} aria-hidden="true" />
                    </button>
                  </Tooltip>
                )}
              </div>
              <div
                id="image-detail-prompt-content"
                className="image-detail__section-content prompt-panel__content"
                hidden={openSection !== "prompt"}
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
                        onClick={() => setPromptTab(tab.id)}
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
                      {t("Reading this image. It takes about a minute.")}
                    </p>
                  ) : descriptionError ? (
                    <>
                      <p className="field__error">{descriptionError}</p>
                      <div className="prompt-panel__actions">
                        <button
                          type="button"
                          className="button button--secondary button--small"
                          onClick={handleDescribe}
                        >
                          {t("Try again")}
                        </button>
                      </div>
                    </>
                  ) : (
                    <>
                      <textarea
                        className="prompt-panel__text"
                        value={description ?? ""}
                        onChange={(event) => setDescription(event.target.value)}
                        rows={7}
                        aria-label={t("Described prompt")}
                      />
                      <div className="prompt-panel__actions">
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
                          onClick={handleDescribe}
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
                        <div className="prompt-panel__label">
                          <small>{t("Negative prompt")}</small>
                          <span
                            className={`prompt-tag ${
                              summary.negativeApplied
                                ? "prompt-tag--active"
                                : "prompt-tag--idle"
                            }`}
                          >
                            {summary.negativeApplied
                              ? t("Applied")
                              : t("Not applied")}
                          </span>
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
                  </>
                )}
              </div>
            </section>

            <section
              key={`raw-metadata-${imageRevision}`}
              className={`image-detail__section raw-metadata ${
                openSection === "raw" ? "is-open" : ""
              }`.trim()}
            >
              <button
                type="button"
                className="image-detail__section-head"
                aria-expanded={openSection === "raw"}
                aria-controls="image-detail-raw-content"
                onClick={() => setSectionOpen("raw", openSection !== "raw")}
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
                className="image-detail__section-content raw-metadata__content"
                hidden={openSection !== "raw"}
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

          <footer className="image-detail__controls">
            <nav
              className="image-detail__navigation"
              aria-label={t("Image navigation")}
            >
              <button
                type="button"
                className="image-detail__nav-button"
                onClick={() => onPrevious?.()}
                disabled={!onPrevious || deleting}
                aria-label={t("Previous image")}
                aria-keyshortcuts="ArrowLeft PageUp"
              >
                <ChevronLeft size={18} aria-hidden="true" />
              </button>
              <span className="image-detail__count">
                {position !== undefined && total !== undefined && total > 0
                  ? `${position} / ${total}`
                  : null}
              </span>
              <button
                type="button"
                className="image-detail__nav-button"
                onClick={() => onNext?.()}
                disabled={!onNext || deleting}
                aria-label={t("Next image")}
                aria-keyshortcuts="ArrowRight PageDown"
              >
                <ChevronRight size={18} aria-hidden="true" />
              </button>
            </nav>
          </footer>
          </div>
        </aside>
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
