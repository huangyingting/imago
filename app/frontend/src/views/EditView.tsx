import {
  AlertTriangle,
  Brush,
  Check,
  GitBranch,
  ImagePlus,
  Images,
  Info,
  LoaderCircle,
  MessagesSquare,
  PanelLeft,
  Pencil,
  Plus,
  RotateCcw,
  Send,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { ImageQualityNotice } from "../components/ImageQualityNotice";
import { Select, type SelectOption } from "../components/Select";
import { Tooltip } from "../components/Tooltip";
import { useJobRefresh } from "../hooks/useJobRefresh";
import type { NotificationInput } from "../hooks/useNotifications";
import { serviceLabel, useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import { STORAGE_KEYS } from "../lib/storageKeys";
import { formatDate } from "../lib/format";
import type {
  EditSession,
  EditSessionTurn,
  IdentityReference,
  ImageRecord,
  ModelBackend,
  ReferenceMode,
} from "../types/api";
import { EditCompareStage } from "../features/edit/EditCompareStage";
import { RedrawEditorModal } from "../features/redraw/LazyRedrawEditorModal";
import { GalleryPickerModal } from "../features/workflows/components/GalleryPickerModal";
import { MaskPainterModal } from "../features/workflows/components/MaskPainterModal";
import {
  modelDisplayName,
  referenceFullUrl,
  referenceThumbnailUrl,
} from "../features/workflows/domain";
import { useSelectedRecords } from "../hooks/useSelectedRecords";
import { isActiveState } from "../lib/jobs";
import { editResolutionSelectOptions } from "../components/EditResolutionOptions";
import { asImageBlob } from "../lib/images";

export interface EditLaunch {
  imageId?: string;
  sessionId?: string;
  token: number;
}

interface EditViewProps {
  jobsVersion: number;
  changedSessionId?: string | null;
  streamLive?: boolean;
  launch: EditLaunch | null;
  onLaunchHandled: (token: number) => void;
  onOpenGallery: (outputPath: string) => void;
  onSendToWorkflow?: (imageIds: string[]) => void;
  onActiveSessionChange?: (sessionId: string | null) => void;
  onNotify: (input: NotificationInput) => void;
}

const STORAGE_SESSION_KEY = STORAGE_KEYS.editSession;
const NO_BACKENDS: Record<string, ModelBackend> = {};
/** Chained edits from this depth on may drift in small details. */
const DRIFT_WARNING_DEPTH = 4;

const loadSessionList = (signal?: AbortSignal) =>
  api.editSessions(40, signal).then((response) => response.sessions);
const loadSessionRecord = (id: string, signal?: AbortSignal) =>
  api.editSession(id, signal).then((response) => response.session);


/** How many images besides the source a mode takes: its second image
 * role's, or else the rest of the source role's (as the server assigns them). */
function extraReferenceBudget(mode: ReferenceMode | undefined): number {
  const roles = (mode?.roles ?? []).filter((role) => !role.mask);
  if (roles.length === 0) return 0;
  return roles.length >= 2 ? roles[1].max : roles[0].max - 1;
}

function editModesForBackend(backend: ModelBackend | undefined): ReferenceMode[] {
  const modes = (backend?.reference_modes ?? []).filter(
    (mode) => mode.task === "edit",
  );
  // Keep primary full-image edit modes before specialized cutout modes.
  return [...modes].sort(
    (a, b) => Number(a.alpha_output) - Number(b.alpha_output),
  );
}

const QUICK_EDIT_PROMPTS = [
  {
    key: "Golden hour light",
    prompt:
      "Change the lighting to warm golden hour sunlight with soft natural rim light while keeping the subject and pose unchanged",
  },
  {
    key: "Studio background",
    prompt:
      "Replace the background with a clean soft neutral editorial studio backdrop while keeping the subject identical",
  },
  {
    key: "Clean clutter",
    prompt:
      "Remove background distractions and clutter cleanly while preserving the main subject, lighting, and framing",
  },
  {
    key: "Cinematic film grade",
    prompt:
      "Apply a refined cinematic film color grade with natural skin tones, gentle contrast, and rich shadows without changing the subject",
  },
  {
    key: "Change outfit",
    prompt:
      "Change the outfit to a tailored minimalist charcoal coat over a crisp white shirt while keeping the face, hair, and background unchanged",
  },
] as const;

export function EditView({
  jobsVersion,
  changedSessionId = null,
  streamLive = false,
  launch,
  onLaunchHandled,
  onOpenGallery,
  onSendToWorkflow,
  onActiveSessionChange,
  onNotify,
}: EditViewProps) {
  const { locale, t } = useI18n();
  const [defaults, setDefaults] = useState(() => api.cachedDefaults());
  const modelBackends: Record<string, ModelBackend> = defaults?.options.model_backends ?? NO_BACKENDS;
  const finishPresets = defaults?.options.enhancement.presets ?? [];
  const toggleLabels = defaults?.options.limits.toggle_labels ?? {};
  const editResolution = defaults?.options.limits.edit_resolution;

  const [creatingNew, setCreatingNew] = useState(false);
  const sessionList = useSelectedRecords<EditSession>({
    list: loadSessionList,
    detail: loadSessionRecord,
    storageKey: STORAGE_SESSION_KEY,
    autoSelect: !creatingNew && !launch,
  });
  const {
    records: sessions, loading: sessionsLoading, selectedId: selectedSessionId, select: selectSession,
    active: activeSession, show: showSession, upsert: upsertSession, remove: removeSession, refresh: refreshSessions,
  } = sessionList;

  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);
  const [replyParentTurnId, setReplyParentTurnId] = useState<
    string | null | undefined
  >(undefined);

  // Per-turn composer controls
  const [instruction, setInstruction] = useState("");
  const [extraRefs, setExtraRefs] = useState<IdentityReference[]>([]);
  const [maskRef, setMaskRef] = useState<IdentityReference | null>(null);
  const [maskPainterOpen, setMaskPainterOpen] = useState(false);
  const [selectedModel, setSelectedModel] = useState("");
  const [selectedMode, setSelectedMode] = useState("");
  // null renders at the server's default edit size.
  const [chosenResolution, setReferenceResolution] = useState<number | null>(null);
  const referenceResolution = chosenResolution ?? editResolution?.default ?? null;
  const [toggles, setToggles] = useState<Record<string, boolean>>({});
  const [showSettings, setShowSettings] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [promotePreset, setPromotePreset] = useState("default");

  const [uploadingSource, setUploadingSource] = useState(false);
  const [uploadingExtra, setUploadingExtra] = useState(false);
  const [sendingTurn, setSendingTurn] = useState(false);
  const [promotingTurnId, setPromotingTurnId] = useState<string | null>(null);
  const [deletingTurnId, setDeletingTurnId] = useState<string | null>(null);
  const [confirmDeleteTurnId, setConfirmDeleteTurnId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [renamingSession, setRenamingSession] = useState(false);
  const [renameDraft, setRenameDraft] = useState("");
  const [renamingBusy, setRenamingBusy] = useState(false);
  const [composerError, setComposerError] = useState<string | null>(null);

  const [galleryPickerMode, setGalleryPickerMode] = useState<
    "new-session" | "extra-ref" | null
  >(null);
  const [redrawState, setRedrawState] = useState<{
    image: ImageRecord;
    prompt?: string;
  } | null>(null);

  const composerInputRef = useRef<HTMLTextAreaElement | null>(null);
  const renameInputRef = useRef<HTMLInputElement | null>(null);
  const settingsWrapRef = useRef<HTMLDivElement | null>(null);
  const prevTurnCountRef = useRef<number>(0);

  const editCapableModels = useMemo(
    () =>
      Object.entries(modelBackends)
        .filter(([, backend]) => editModesForBackend(backend).length > 0)
        .map(([id]) => id),
    [modelBackends],
  );

  const activeBackend = selectedModel ? modelBackends[selectedModel] : undefined;
  const availableModes = useMemo(
    () => editModesForBackend(activeBackend),
    [activeBackend],
  );
  const extraBudget = extraReferenceBudget(availableModes.find((mode) => mode.id === selectedMode));

  // The models, finishing presets and edit limits the server publishes.
  useEffect(() => {
    if (defaults) return;
    const controller = new AbortController();
    api.currentDefaults(controller.signal)
      .then((loaded) => {
        if (!controller.signal.aborted) setDefaults(loaded);
      })
      .catch(() => {
        // Non-fatal: the server applies its default edit model and size.
      });
    return () => controller.abort();
  }, []);

  // Sync composer settings whenever switching sessions.
  const activeSessionId = activeSession?.id ?? null;

  useEffect(() => {
    onActiveSessionChange?.(activeSessionId);
  }, [activeSessionId, onActiveSessionChange]);
  useEffect(() => {
    if (!activeSession) return;
    setSelectedModel(activeSession.model);
    setSelectedMode(activeSession.mode);
    // 0 keeps the source's own size; it must not become the default.
    setReferenceResolution(activeSession.reference_resolution);
    setToggles({ ...activeSession.toggles });
    setReplyParentTurnId(undefined);
    setExtraRefs([]);
    setMaskRef(null);
    setMaskPainterOpen(false);
    setRenamingSession(false);
    setComposerError(null);
    const turns = activeSession.turns ?? [];
    prevTurnCountRef.current = turns.length;
    setSelectedTurnId(turns.length > 0 ? turns[turns.length - 1].id : null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeSessionId]);

  // Auto-focus newly created turns as they arrive.
  useEffect(() => {
    const turns = activeSession?.turns ?? [];
    if (turns.length > prevTurnCountRef.current) {
      setSelectedTurnId(turns[turns.length - 1].id);
    }
    prevTurnCountRef.current = turns.length;
  }, [activeSession?.turns]);

  // Keep selected mode valid when changing model.
  useEffect(() => {
    if (!selectedModel || availableModes.length === 0) return;
    if (!availableModes.some((mode) => mode.id === selectedMode)) {
      setSelectedMode(availableModes[0].id);
    }
  }, [selectedModel, availableModes, selectedMode]);

  // Refresh active session whenever edit job SSE updates arrive.
  // Gentle fallback poll while any turn or 4K promotion is active.
  const hasActiveWork = useMemo(() => {
    if (sessions.some((item) => item.active_count > 0)) return true;
    const turns = activeSession?.turns ?? [];
    return turns.some(
      (turn) => isActiveState(turn.state) || turn.promoted_jobs.some((job) => isActiveState(job.state)),
    );
  }, [sessions, activeSession]);

  useJobRefresh(
    (source) => refreshSessions(source === "event" ? changedSessionId : null),
    { jobsVersion, active: hasActiveWork, intervalMs: 3_000, live: streamLive },
  );

  const startSessionFromPayload = useCallback(
    async (
      payload: {
        source_image_id?: string;
        source_reference_id?: string;
        title?: string;
      },
    ) => {
      setUploadingSource(true);
      setComposerError(null);
      try {
        const response = await api.createEditSession({
          ...payload,
          ...(selectedModel ? { model: selectedModel } : {}),
          ...(selectedMode ? { mode: selectedMode } : {}),
          ...(referenceResolution !== null ? { reference_resolution: referenceResolution } : {}),
        });
        const created = response.session;
        upsertSession(created, { first: true });
        selectSession(created.id);
        showSession(created);
        setCreatingNew(false);
        setSelectedTurnId(null);
        setReplyParentTurnId(undefined);
        onNotify({
          tone: "success",
          title: created.base_recovered
            ? t("Base canvas recovered for chat editing")
            : created.source_downscaled
              ? t("High-res input scaled for fast editing")
              : t("Edit session started"),
        });
        window.requestAnimationFrame(() => composerInputRef.current?.focus());
      } catch (error) {
        const msg = errorMessage(error, locale);
        setComposerError(msg);
        onNotify({
          tone: "error",
          title: t("Could not start edit session"),
          description: msg,
        });
      } finally {
        setUploadingSource(false);
      }
    },
    [locale, onNotify, referenceResolution, selectedMode, selectedModel, t, upsertSession, selectSession, showSession],
  );

  // Handle cross-view handoffs (e.g. Gallery ImageDetailDrawer -> Chat Edit, or SSE toast -> session).
  useEffect(() => {
    if (!launch) return;
    onLaunchHandled(launch.token);
    if (launch.sessionId) {
      setCreatingNew(false);
      selectSession(launch.sessionId);
      return;
    }
    if (launch.imageId) {
      void startSessionFromPayload({ source_image_id: launch.imageId });
    }
  }, [launch, onLaunchHandled, startSessionFromPayload]);

  const handleUploadNewSource = async (file: File) => {
    setUploadingSource(true);
    setComposerError(null);
    try {
      const uploaded = await api.uploadEditReference(await asImageBlob(file), "source");
      const title = file.name.replace(/\.[^.]+$/, "").slice(0, 60);
      await startSessionFromPayload({
        source_reference_id: uploaded.reference.id,
        title: title || undefined,
      });
    } catch (error) {
      const msg = errorMessage(error, locale);
      setComposerError(msg);
      onNotify({
        tone: "error",
        title: t("Could not upload source photo"),
        description: msg,
      });
      setUploadingSource(false);
    }
  };

  const handleUploadExtraRef = async (file: File) => {
    setUploadingExtra(true);
    setComposerError(null);
    try {
      const uploaded = await api.uploadEditReference(await asImageBlob(file), "source");
      setExtraRefs((prev) =>
        prev.some((item) => item.id === uploaded.reference.id)
          ? prev
          : [...prev, uploaded.reference].slice(0, extraBudget),
      );
    } catch (error) {
      setComposerError(errorMessage(error, locale));
    } finally {
      setUploadingExtra(false);
    }
  };

  const turns = activeSession?.turns ?? [];

  // Effective parent turn when sending the next message:
  // explicit branch target if set, otherwise the currently selected succeeded turn (or latest succeeded turn).
  const effectiveParentTurn = useMemo((): EditSessionTurn | null => {
    if (replyParentTurnId === null) return null;
    if (typeof replyParentTurnId === "string") {
      return turns.find((item) => item.id === replyParentTurnId) ?? null;
    }
    if (selectedTurnId) {
      const selected = turns.find((item) => item.id === selectedTurnId);
      if (selected && selected.state === "succeeded") {
        return selected;
      }
    }
    for (let i = turns.length - 1; i >= 0; i -= 1) {
      if (turns[i].state === "succeeded") {
        return turns[i];
      }
    }
    return null;
  }, [replyParentTurnId, selectedTurnId, turns]);

  const submitInstruction = async (
    text: string,
    overrideParentId?: string | null,
    overrideExtraIds?: string[],
  ) => {
    if (!activeSession) return;
    const trimmed = text.trim();
    if (!trimmed) return;
    setSendingTurn(true);
    setComposerError(null);
    try {
      const parentId =
        overrideParentId !== undefined
          ? overrideParentId
          : effectiveParentTurn?.id ?? null;
      const backendToggleIds = activeBackend?.backend_params ?? [];
      const activeToggles: Record<string, boolean> = {};
      for (const key of backendToggleIds) {
        if (typeof toggles[key] === "boolean") {
          activeToggles[key] = toggles[key];
        }
      }
      const response = await api.submitEditTurn(activeSession.id, {
        instruction: trimmed,
        parent_turn_id: parentId,
        extra_reference_ids:
          overrideExtraIds ?? extraRefs.map((ref) => ref.id),
        ...(maskRef ? { mask_reference_id: maskRef.id } : {}),
        ...(selectedModel ? { model: selectedModel } : {}),
        ...(selectedMode ? { mode: selectedMode } : {}),
        ...(referenceResolution !== null ? { reference_resolution: referenceResolution } : {}),
        toggles: activeToggles,
        draft: true,
      });
      upsertSession(response.session, { first: true });
      setSelectedTurnId(response.turn.id);
      if (overrideParentId === undefined) {
        setInstruction("");
        setExtraRefs([]);
        setMaskRef(null);
        setReplyParentTurnId(undefined);
      }
    } catch (error) {
      const msg = errorMessage(error, locale);
      setComposerError(msg);
      onNotify({
        tone: "error",
        title: t("Could not submit edit"),
        description: msg,
      });
    } finally {
      setSendingTurn(false);
    }
  };

  const handleRetryTurn = async (turn: EditSessionTurn) => {
    if (!activeSession) return;
    setSendingTurn(true);
    setComposerError(null);
    try {
      const response = await api.retryEditTurn(activeSession.id, turn.id, {});
      upsertSession(response.session, { first: true });
      setSelectedTurnId(response.turn.id);
    } catch (error) {
      const msg = errorMessage(error, locale);
      setComposerError(msg);
      onNotify({
        tone: "error",
        title: t("Could not retry turn"),
        description: msg,
      });
    } finally {
      setSendingTurn(false);
    }
  };

  const handlePromoteTurn = async (turn: EditSessionTurn) => {
    if (!activeSession) return;
    setPromotingTurnId(turn.id);
    try {
      const enhancement =
        promotePreset === "default" ? undefined : { preset: promotePreset };
      const response = await api.promoteEditTurn(
        activeSession.id,
        turn.id,
        enhancement ? { enhancement } : {},
      );
      upsertSession(response.session);
      onNotify({
        tone: "success",
        title: t("4K finish queued"),
        description: t("Turn #{index}", { index: turn.index }),
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: t("Could not promote draft"),
        description: errorMessage(error, locale),
      });
    } finally {
      setPromotingTurnId(null);
    }
  };

  const handleDeleteTurn = async (turn: EditSessionTurn) => {
    if (!activeSession || deletingTurnId) return;
    setDeletingTurnId(turn.id);
    try {
      const remainingBefore = turns.filter((item) => item.id !== turn.id);
      const deletedIdx = turns.findIndex((item) => item.id === turn.id);
      const response = await api.deleteEditTurn(activeSession.id, turn.id);
      setConfirmDeleteTurnId(null);
      upsertSession(response.session);
      if (selectedTurnId === turn.id) {
        const fallback =
          remainingBefore[Math.max(0, deletedIdx - 1)] ??
          remainingBefore[0] ??
          null;
        setSelectedTurnId(fallback ? fallback.id : null);
      }
      if (replyParentTurnId === turn.id) {
        setReplyParentTurnId(undefined);
      }
      onNotify({ tone: "info", title: t("Turn deleted") });
    } catch (error) {
      onNotify({
        tone: "error",
        title: t("Could not delete turn"),
        description: errorMessage(error, locale),
      });
    } finally {
      setDeletingTurnId(null);
    }
  };

  const startRenameSession = () => {
    if (!activeSession) return;
    setRenameDraft(activeSession.title);
    setRenamingSession(true);
    window.requestAnimationFrame(() => {
      renameInputRef.current?.focus();
      renameInputRef.current?.select();
    });
  };

  const commitRenameSession = async () => {
    if (!activeSession || renamingBusy) return;
    const trimmed = renameDraft.trim();
    if (!trimmed || trimmed === activeSession.title) {
      setRenamingSession(false);
      return;
    }
    setRenamingBusy(true);
    try {
      const response = await api.renameEditSession(activeSession.id, trimmed);
      upsertSession(response.session);
      setRenamingSession(false);
      onNotify({ tone: "success", title: t("Edit session renamed") });
    } catch (error) {
      onNotify({
        tone: "error",
        title: t("Could not rename edit session"),
        description: errorMessage(error, locale),
      });
    } finally {
      setRenamingBusy(false);
    }
  };

  const handleDeleteSession = async (sessionId: string) => {
    try {
      await api.deleteEditSession(sessionId);
      setConfirmDeleteId(null);
      removeSession(sessionId);
      onNotify({ tone: "info", title: t("Edit session deleted") });
    } catch (error) {
      onNotify({
        tone: "error",
        title: t("Could not delete edit session"),
        description: errorMessage(error, locale),
      });
    }
  };

  const insertToken = (token: string) => {
    const el = composerInputRef.current;
    if (!el) {
      setInstruction((prev) => (prev ? `${prev} ${token}` : token));
      return;
    }
    const start = el.selectionStart ?? instruction.length;
    const end = el.selectionEnd ?? instruction.length;
    const next = `${instruction.slice(0, start)}${token}${instruction.slice(end)}`;
    setInstruction(next);
    window.requestAnimationFrame(() => {
      el.focus();
      const caret = start + token.length;
      el.setSelectionRange(caret, caret);
    });
  };

  const showingEmptyCreator = creatingNew || !activeSession;
  const toggleSidebar = () => setSidebarOpen((prev) => !prev);

  useEffect(() => {
    if (!sidebarOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setSidebarOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [sidebarOpen]);

  useEffect(() => {
    if (!showSettings) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (!target) return;
      if (settingsWrapRef.current?.contains(target)) return;
      if (target instanceof Element && target.closest(".select__menu")) return;
      setShowSettings(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setShowSettings(false);
      }
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [showSettings]);

  const modelOptions = useMemo<SelectOption[]>(
    () =>
      editCapableModels.map((modelId) => ({
        value: modelId,
        label: modelDisplayName(modelId, modelBackends),
      })),
    [editCapableModels, modelBackends],
  );

  const modeOptions = useMemo<SelectOption[]>(
    () =>
      availableModes.map((mode) => ({
        value: mode.id,
        label: serviceLabel(mode.label, locale, t),
      })),
    [availableModes, locale, t],
  );

  const resolutionOptions = useMemo<SelectOption[]>(() => {
    const base = editResolution
      ? editResolutionSelectOptions(editResolution, t)
      : [];
    if (referenceResolution === 0) {
      return [...base, { value: "0", label: t("Source size") }];
    }
    return base;
  }, [editResolution, referenceResolution, t]);

  const editTipsSummary = [
    editResolution
      ? t("Fast base-resolution turns ({low}–{high}px)", {
          low: editResolution.choices[0],
          high: editResolution.default,
        })
      : t("Fast base-resolution turns"),
    t("Automatic pre-upscale recovery for 4K images"),
    t("On-demand 4K finish & local region redraw"),
  ].join(" · ");

  const depthWarningMessage =
    (effectiveParentTurn?.chain_depth ?? 0) >= DRIFT_WARNING_DEPTH
      ? t(
          "Turn depth {depth} — after several chained edits, small details can drift. Branch from Original or an earlier turn to stay sharp.",
          { depth: effectiveParentTurn?.chain_depth ?? 0 },
        )
      : null;

  return (
    <div
      className="edit-view"
      data-sidebar-open={sidebarOpen ? "true" : "false"}
    >
      <h1 className="sr-only">{t("Chat edit")}</h1>
      {sidebarOpen && (
        <div
          className="edit-sidebar__backdrop"
          aria-hidden="true"
          onClick={() => setSidebarOpen(false)}
        />
      )}
      <aside
        className="edit-sidebar"
        aria-label={t("Edit sessions")}
        hidden={!sidebarOpen}
      >
        <div className="edit-sidebar__head">
          <div className="edit-sidebar__title-wrap">
            <MessagesSquare size={16} aria-hidden="true" />
            <h2>{t("Sessions")}</h2>
          </div>
          <div className="edit-sidebar__head-actions">
            <button
              type="button"
              className="button button--primary button--small"
              onClick={() => {
                setCreatingNew(true);
                setComposerError(null);
                setSidebarOpen(false);
              }}
            >
              <Plus size={14} aria-hidden="true" />
              <span>{t("New session")}</span>
            </button>
            <Tooltip label={t("Toggle sessions")} placement="bottom">
              <button
                type="button"
                className="icon-button icon-button--quiet"
                aria-label={t("Toggle sessions")}
                onClick={toggleSidebar}
              >
                <X size={15} aria-hidden="true" />
              </button>
            </Tooltip>
          </div>
        </div>

        {sessionsLoading && sessions.length === 0 ? (
          <p className="edit-sidebar__empty">{t("Loading sessions…")}</p>
        ) : sessions.length === 0 ? (
          <p className="edit-sidebar__empty">
            {t("Upload a photo or pick one from Gallery to start chatting edits.")}
          </p>
        ) : (
          <ul className="edit-session-list">
            {sessions.map((item) => {
              const selected = !creatingNew && item.id === selectedSessionId;
              const thumb =
                item.latest_image?.urls.thumbnail ??
                referenceThumbnailUrl(item.source_reference_id);
              return (
                <li key={item.id} className="edit-session-list__row">
                  <button
                    type="button"
                    className={`edit-session-card ${selected ? "is-selected" : ""}`}
                    onClick={() => {
                      setCreatingNew(false);
                      selectSession(item.id);
                      setSidebarOpen(false);
                    }}
                  >
                    <img
                      className="edit-session-card__thumb"
                      src={thumb}
                      alt={item.title}
                    />
                    <div className="edit-session-card__body">
                      <strong className="edit-session-card__title">
                        {item.title}
                      </strong>
                      <span className="edit-session-card__meta">
                        {t("{count} turn(s)", { count: item.turn_count })}
                        {item.active_count > 0
                          ? ` · ${t("Running")}`
                          : ""}
                      </span>
                      <span className="edit-session-card__time">
                        {formatDate(item.updated_at, {}, locale)}
                      </span>
                    </div>
                  </button>
                  {confirmDeleteId === item.id ? (
                    <button
                      type="button"
                      className="button button--danger button--small edit-session-card__confirm"
                      onClick={() => void handleDeleteSession(item.id)}
                    >
                      {t("Delete")}
                    </button>
                  ) : (
                    <Tooltip label={t("Delete session")} placement="left">
                      <button
                        type="button"
                        className="icon-button edit-session-card__delete"
                        aria-label={t("Delete session")}
                        onClick={() => setConfirmDeleteId(item.id)}
                      >
                        <Trash2 size={14} aria-hidden="true" />
                      </button>
                    </Tooltip>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </aside>

      {showingEmptyCreator ? (
        <section className="edit-creator">
          {sessions.length > 0 && !sidebarOpen && (
            <div className="edit-creator__toolbar">
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={toggleSidebar}
                aria-expanded={sidebarOpen}
              >
                <PanelLeft size={14} aria-hidden="true" />
                <span>{t("Sessions")} ({sessions.length})</span>
              </button>
            </div>
          )}
          <div className="edit-creator__card">
            <div className="edit-creator__icon">
              <MessagesSquare size={26} aria-hidden="true" />
            </div>
            <div className="edit-creator__heading">
              <h2>{t("Conversational image editing")}</h2>
              <Tooltip label={editTipsSummary} placement="bottom">
                <button
                  type="button"
                  className="field__info"
                  aria-label={t("How Chat edit works")}
                >
                  <Info size={14} aria-hidden="true" />
                </button>
              </Tooltip>
            </div>
            <p className="edit-creator__lead">
              {t(
                "Upload a photo or pick one from Gallery to start chatting edits.",
              )}
            </p>

            {composerError && (
              <p className="workflow-inline-error" role="alert">
                {composerError}
              </p>
            )}

            <div className="edit-creator__actions">
              <label className="button button--primary edit-file-trigger">
                {uploadingSource ? (
                  <LoaderCircle size={16} className="spin" aria-hidden="true" />
                ) : (
                  <Upload size={16} aria-hidden="true" />
                )}
                <span>
                  {uploadingSource ? t("Uploading…") : t("Upload photo")}
                </span>
                <input
                  type="file"
                  accept="image/*"
                  disabled={uploadingSource}
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    if (file) {
                      void handleUploadNewSource(file);
                      event.target.value = "";
                    }
                  }}
                />
              </label>

              <button
                type="button"
                className="button button--secondary"
                disabled={uploadingSource}
                onClick={() => setGalleryPickerMode("new-session")}
              >
                <Images size={16} aria-hidden="true" />
                <span>{t("Pick from Gallery")}</span>
              </button>

              {activeSession && (
                <button
                  type="button"
                  className="text-button"
                  onClick={() => setCreatingNew(false)}
                >
                  {t("Back to active session")}
                </button>
              )}
            </div>
          </div>
        </section>
      ) : (
        <div className="edit-workspace">
          <EditCompareStage
            session={activeSession}
            turns={turns}
            selectedTurnId={selectedTurnId}
            onSelectTurn={setSelectedTurnId}
            sessionCount={sessions.length}
            sidebarOpen={sidebarOpen}
            onToggleSidebar={toggleSidebar}
            finishPresets={finishPresets}
            promotePreset={promotePreset}
            onPromotePresetChange={setPromotePreset}
            promoting={promotingTurnId === selectedTurnId}
            onPromoteTurn={(turn) => void handlePromoteTurn(turn)}
            deletingTurn={deletingTurnId === selectedTurnId}
            onDeleteTurn={(turn) => void handleDeleteTurn(turn)}
            onOpenRedraw={(image, initialPrompt) =>
              setRedrawState({ image, prompt: initialPrompt })
            }
            onOpenGallery={onOpenGallery}
            onSendToWorkflow={
              onSendToWorkflow ? (imageId) => onSendToWorkflow([imageId]) : undefined
            }
          />

          <section className="edit-chat" aria-label={t("Edit conversation")}>
            <div className="edit-chat__head-wrap" ref={settingsWrapRef}>
              <header className="edit-chat__head">
                <div className="edit-chat__head-left">
                  <div className="edit-chat__head-meta">
                    {renamingSession ? (
                      <form
                        className="edit-chat__rename-form"
                        onSubmit={(event) => {
                          event.preventDefault();
                          void commitRenameSession();
                        }}
                      >
                        <input
                          ref={renameInputRef}
                          type="text"
                          className="edit-chat__rename-input"
                          aria-label={t("Session title")}
                          value={renameDraft}
                          maxLength={80}
                          disabled={renamingBusy}
                          onChange={(event) => setRenameDraft(event.target.value)}
                          onKeyDown={(event) => {
                            if (event.key === "Escape") {
                              event.preventDefault();
                              setRenamingSession(false);
                            }
                          }}
                        />
                        <Tooltip label={t("Save")} placement="bottom">
                          <button
                            type="submit"
                            className="icon-button icon-button--quiet edit-chat__rename-btn"
                            aria-label={t("Save")}
                            disabled={renamingBusy || !renameDraft.trim()}
                          >
                            <Check size={14} aria-hidden="true" />
                          </button>
                        </Tooltip>
                        <Tooltip label={t("Cancel")} placement="bottom">
                          <button
                            type="button"
                            className="icon-button icon-button--quiet edit-chat__rename-btn"
                            aria-label={t("Cancel")}
                            disabled={renamingBusy}
                            onClick={() => setRenamingSession(false)}
                          >
                            <X size={14} aria-hidden="true" />
                          </button>
                        </Tooltip>
                      </form>
                    ) : (
                      <div className="edit-chat__title-row">
                        <h2 className="edit-chat__title">{activeSession.title}</h2>
                        <Tooltip label={t("Rename session")} placement="bottom">
                          <button
                            type="button"
                            className="icon-button icon-button--quiet edit-chat__rename-btn"
                            aria-label={t("Rename session")}
                            onClick={startRenameSession}
                          >
                            <Pencil size={13} aria-hidden="true" />
                          </button>
                        </Tooltip>
                      </div>
                    )}
                    <span className="edit-chat__subtitle">
                      {modelDisplayName(
                        selectedModel || activeSession.model,
                        modelBackends,
                      )}{" "}
                      · {referenceResolution === 0 ? t("Source size") : `${referenceResolution}px`}
                    </span>
                  </div>
                </div>
                <Tooltip label={t("Settings")} placement="bottom">
                  <button
                    type="button"
                    className={`icon-button ${showSettings ? "is-active" : ""}`}
                    aria-expanded={showSettings}
                    aria-label={t("Settings")}
                    onClick={() => setShowSettings((prev) => !prev)}
                  >
                    <SlidersHorizontal size={15} aria-hidden="true" />
                  </button>
                </Tooltip>
              </header>

              {showSettings && (
                <div className="edit-chat__settings" role="dialog" aria-label={t("Settings")}>
                  {editCapableModels.length > 0 && (
                    <div className="workflow-field">
                      <label htmlFor="edit-settings-model">{t("Edit model")}</label>
                      <Select
                        id="edit-settings-model"
                        compact
                        value={selectedModel}
                        options={modelOptions}
                        onChange={setSelectedModel}
                      />
                    </div>
                  )}

                  {availableModes.length > 1 && (
                    <div className="workflow-field">
                      <label htmlFor="edit-settings-mode">{t("Edit mode")}</label>
                      <Select
                        id="edit-settings-mode"
                        compact
                        value={selectedMode}
                        options={modeOptions}
                        onChange={setSelectedMode}
                      />
                    </div>
                  )}

                  <div className="workflow-field">
                    <label htmlFor="edit-settings-resolution">
                      {t("Edit working resolution")}
                    </label>
                    <Select
                      id="edit-settings-resolution"
                      compact
                      value={String(referenceResolution ?? "")}
                      options={resolutionOptions}
                      onChange={(next) => setReferenceResolution(Number(next))}
                    />
                  </div>

                  {(activeBackend?.backend_params ?? []).length > 0 && (
                    <div className="workflow-toggles">
                      {(activeBackend?.backend_params ?? []).map((paramId) => (
                        <label key={paramId} className="workflow-check">
                          <input
                            type="checkbox"
                            checked={Boolean(toggles[paramId])}
                            onChange={(event) =>
                              setToggles((prev) => ({
                                ...prev,
                                [paramId]: event.target.checked,
                              }))
                            }
                          />
                          <span>
                            {serviceLabel(
                              toggleLabels[paramId] ?? paramId,
                              locale,
                              t,
                            )}
                          </span>
                        </label>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="edit-thread">
              {turns.length === 0 ? (
                <div className="edit-thread__welcome">
                  <p>
                    {t(
                      "Describe how you want to modify this image. Each turn builds on your active version, or you can branch from the original at any time.",
                    )}
                  </p>
                  <div className="edit-quick-chips">
                    {QUICK_EDIT_PROMPTS.map((chip) => (
                      <button
                        key={chip.key}
                        type="button"
                        className="workflow-token-chip"
                        onClick={() => {
                          setInstruction(chip.prompt);
                          composerInputRef.current?.focus();
                        }}
                      >
                        {t(chip.key)}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                turns.map((turn) => {
                  const selected = selectedTurnId === turn.id;
                  const parentTurn = turn.parent_turn_id
                    ? turns.find((item) => item.id === turn.parent_turn_id)
                    : null;
                  const retriedFromTurn = turn.retried_from_turn_id
                    ? turns.find((item) => item.id === turn.retried_from_turn_id)
                    : null;
                  const promotedOk = turn.promoted_jobs.some(
                    (job) => job.state === "succeeded",
                  );
                  return (
                    <article
                      key={turn.id}
                      className={`edit-turn ${selected ? "is-selected" : ""} is-${turn.state}`}
                      onClick={() => setSelectedTurnId(turn.id)}
                    >
                      <div className="edit-turn__head">
                        <div className="edit-turn__meta-group">
                          <span className="edit-turn__badge">
                            {t("Turn #{index}", { index: turn.index })}
                          </span>
                          <span className="edit-turn__origin">
                            {parentTurn
                              ? t("from #{index}", { index: parentTurn.index })
                              : t("from Original")}
                          </span>
                          {retriedFromTurn && (
                            <span className="edit-turn__meta">
                              {t("Retried from #{index}", {
                                index: retriedFromTurn.index,
                              })}
                            </span>
                          )}
                          <span className="edit-turn__meta">
                            {turn.reference_resolution}px
                          </span>
                          {turn.chain_depth >= DRIFT_WARNING_DEPTH && (
                            <span className="edit-turn__meta">
                              {t("Depth {depth}", {
                                depth: turn.chain_depth,
                              })}
                            </span>
                          )}
                          {turn.mask_reference_id && (
                            <span className="edit-turn__meta">
                              {t("Masked")}
                            </span>
                          )}
                          {promotedOk && (
                            <span className="workflow-status-pill workflow-status-pill--ok">
                              4K
                            </span>
                          )}
                        </div>

                        <div
                          className="edit-turn__actions"
                          onClick={(event) => event.stopPropagation()}
                        >
                          {turn.state === "succeeded" && (
                            <Tooltip label={t("Continue from here")} placement="top">
                              <button
                                type="button"
                                className="edit-turn__icon-btn"
                                aria-label={t("Continue from here")}
                                onClick={() => {
                                  setReplyParentTurnId(turn.id);
                                  setSelectedTurnId(turn.id);
                                  composerInputRef.current?.focus();
                                }}
                              >
                                <GitBranch size={13} aria-hidden="true" />
                              </button>
                            </Tooltip>
                          )}
                          <Tooltip label={t("Retry with new seed")} placement="top">
                            <button
                              type="button"
                              className="edit-turn__icon-btn"
                              aria-label={t("Retry with new seed")}
                              disabled={sendingTurn}
                              onClick={() => void handleRetryTurn(turn)}
                            >
                              <RotateCcw size={13} aria-hidden="true" />
                            </button>
                          </Tooltip>
                          {turn.state === "succeeded" &&
                            turn.draft &&
                            !promotedOk && (
                              <Tooltip label={t("Finish 4K")} placement="top">
                                <button
                                  type="button"
                                  className="edit-turn__icon-btn"
                                  aria-label={t("Finish 4K")}
                                  disabled={promotingTurnId === turn.id}
                                  onClick={() => void handlePromoteTurn(turn)}
                                >
                                  <Sparkles size={13} aria-hidden="true" />
                                </button>
                              </Tooltip>
                            )}
                          {confirmDeleteTurnId === turn.id ? (
                            <button
                              type="button"
                              className="button button--danger button--small edit-turn__delete-confirm"
                              disabled={deletingTurnId === turn.id}
                              onBlur={() => setConfirmDeleteTurnId(null)}
                              onClick={() => void handleDeleteTurn(turn)}
                            >
                              {t("Delete")}
                            </button>
                          ) : (
                            <Tooltip label={t("Delete turn")} placement="top">
                              <button
                                type="button"
                                className="edit-turn__icon-btn edit-turn__icon-btn--danger"
                                aria-label={t("Delete turn")}
                                disabled={deletingTurnId === turn.id}
                                onClick={() => setConfirmDeleteTurnId(turn.id)}
                              >
                                <Trash2 size={13} aria-hidden="true" />
                              </button>
                            </Tooltip>
                          )}
                        </div>
                      </div>

                      <p className="edit-turn__instruction">
                        {turn.instruction}
                      </p>

                      {turn.extra_reference_ids.length > 0 && (
                        <div className="edit-turn__refs">
                          {turn.extra_reference_ids.map((refId, idx) => (
                            <span key={refId} className="edit-turn__ref-chip">
                              <img
                                src={referenceThumbnailUrl(refId)}
                                alt={`ref ${idx + 2}`}
                              />
                              <span>{`{{ref${idx + 2}}}`}</span>
                            </span>
                          ))}
                        </div>
                      )}

                      {isActiveState(turn.state) ? (
                        <div className="edit-turn__status">
                          <LoaderCircle
                            size={13}
                            className="spin"
                            aria-hidden="true"
                          />
                          <span>
                            {turn.state === "running"
                              ? t("Generating edit…")
                              : t("Queued…")}
                          </span>
                        </div>
                      ) : turn.error ? (
                        <p className="workflow-inline-error" role="alert">
                          {turn.error}
                        </p>
                      ) : null}
                    </article>
                  );
                })
              )}
            </div>

            <form
              className="edit-composer"
              onSubmit={(event) => {
                event.preventDefault();
                void submitInstruction(instruction);
              }}
            >
              <div className="edit-composer__context">
                <div className="edit-composer__target-group">
                  <span className="edit-composer__target">
                    <GitBranch size={13} aria-hidden="true" />
                    <span>
                      {effectiveParentTurn
                        ? t("Editing Turn #{index}", {
                            index: effectiveParentTurn.index,
                          })
                        : t("Editing Original photo")}
                    </span>
                  </span>
                  {depthWarningMessage && (
                    <Tooltip label={depthWarningMessage} placement="top" openOnClick>
                      <button
                        type="button"
                        className="edit-composer__depth-badge"
                        aria-label={depthWarningMessage}
                      >
                        <AlertTriangle size={12} aria-hidden="true" />
                        <span>
                          {t("Depth {depth}", {
                            depth: effectiveParentTurn?.chain_depth ?? 0,
                          })}
                        </span>
                      </button>
                    </Tooltip>
                  )}
                </div>
                {effectiveParentTurn && (
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => setReplyParentTurnId(null)}
                  >
                    {t("Branch from Original")}
                  </button>
                )}
              </div>

              {(extraRefs.length > 0 || maskRef) && (
                <div className="edit-composer__refs">
                  {maskRef && (
                    <span className="edit-composer__ref-pill edit-composer__ref-pill--mask">
                      <img
                        src={maskRef.thumbnail_url || referenceThumbnailUrl(maskRef.id)}
                        alt={t("Masked region")}
                      />
                      <button
                        type="button"
                        className="text-button"
                        onClick={() => setMaskPainterOpen(true)}
                      >
                        {t("Masked region")}
                      </button>
                      <button
                        type="button"
                        className="edit-composer__ref-remove"
                        aria-label={t("Clear mask")}
                        onClick={() => setMaskRef(null)}
                      >
                        <X size={12} aria-hidden="true" />
                      </button>
                    </span>
                  )}
                  {extraRefs.map((ref, idx) => {
                    const token = `{{ref${idx + 2}}}`;
                    return (
                      <span key={ref.id} className="edit-composer__ref-pill">
                        <img
                          src={ref.thumbnail_url || referenceThumbnailUrl(ref.id)}
                          alt={token}
                        />
                        <Tooltip
                          label={t("Insert {token} into instruction", { token })}
                          placement="top"
                        >
                          <button
                            type="button"
                            className="text-button"
                            onClick={() => insertToken(token)}
                          >
                            {token}
                          </button>
                        </Tooltip>
                        <button
                          type="button"
                          className="edit-composer__ref-remove"
                          aria-label={t("Remove reference")}
                          onClick={() =>
                            setExtraRefs((prev) =>
                              prev.filter((item) => item.id !== ref.id),
                            )
                          }
                        >
                          <X size={12} aria-hidden="true" />
                        </button>
                      </span>
                    );
                  })}
                  {extraRefs.map((ref, idx) =>
                    ref.quality && ref.quality.warnings.length > 0 ? (
                      <ImageQualityNotice
                        key={`extra-quality-${ref.id}`}
                        quality={ref.quality}
                        badge
                        label={`{{ref${idx + 2}}}`}
                      />
                    ) : null,
                  )}
                </div>
              )}

              {composerError && (
                <p className="workflow-inline-error" role="alert">
                  {composerError}
                </p>
              )}

              <textarea
                ref={composerInputRef}
                className="edit-composer__input"
                rows={2}
                value={instruction}
                onChange={(event) => setInstruction(event.target.value)}
                onKeyDown={(event) => {
                  if (event.nativeEvent.isComposing || event.keyCode === 229) {
                    return;
                  }
                  if (
                    event.key === "Enter" &&
                    (!event.shiftKey || event.metaKey || event.ctrlKey)
                  ) {
                    event.preventDefault();
                    void submitInstruction(instruction);
                  }
                }}
                placeholder={t(
                  "Describe what to change… e.g. \"Change the jacket to beige linen and make the lighting warmer\"",
                )}
                aria-label={t("Edit instruction")}
              />

              <div className="edit-composer__foot">
                <div className="edit-composer__attach">
                  <Tooltip label={t("Add ref")} placement="top">
                    <label
                      className={`icon-button edit-file-trigger ${
                        uploadingExtra || extraRefs.length >= extraBudget
                          ? "is-disabled"
                          : ""
                      }`}
                      aria-label={t("Add ref")}
                    >
                      {uploadingExtra ? (
                        <LoaderCircle
                          size={15}
                          className="spin"
                          aria-hidden="true"
                        />
                      ) : (
                        <ImagePlus size={15} aria-hidden="true" />
                      )}
                      <input
                        type="file"
                        accept="image/*"
                        disabled={uploadingExtra || extraRefs.length >= extraBudget}
                        onChange={(event) => {
                          const file = event.target.files?.[0];
                          if (file) {
                            void handleUploadExtraRef(file);
                            event.target.value = "";
                          }
                        }}
                      />
                    </label>
                  </Tooltip>
                  <Tooltip
                    label={maskRef ? t("Edit mask") : t("Paint mask")}
                    placement="top"
                  >
                    <button
                      type="button"
                      className={`icon-button ${maskRef ? "is-active" : ""}`}
                      aria-label={maskRef ? t("Edit mask") : t("Paint mask")}
                      onClick={() => setMaskPainterOpen(true)}
                    >
                      <Brush size={15} aria-hidden="true" />
                    </button>
                  </Tooltip>
                  <Tooltip label={t("From Gallery")} placement="top">
                    <button
                      type="button"
                      className="icon-button"
                      aria-label={t("From Gallery")}
                      disabled={extraRefs.length >= extraBudget}
                      onClick={() => setGalleryPickerMode("extra-ref")}
                    >
                      <Images size={15} aria-hidden="true" />
                    </button>
                  </Tooltip>
                </div>

                <Tooltip
                  label={t("Enter to send · Shift+Enter for newline")}
                  placement="top"
                >
                  <button
                    type="submit"
                    className="button button--primary button--small"
                    disabled={sendingTurn || !instruction.trim()}
                  >
                    {sendingTurn ? (
                      <LoaderCircle size={14} className="spin" aria-hidden="true" />
                    ) : (
                      <Send size={14} aria-hidden="true" />
                    )}
                    <span>{sendingTurn ? t("Sending…") : t("Send edit")}</span>
                  </button>
                </Tooltip>
              </div>
            </form>
          </section>
        </div>
      )}

      {galleryPickerMode === "new-session" && (
        <GalleryPickerModal
          open={true}
          kind="source"
          multiple={false}
          maxSelect={1}
          slotTitle={t("Source photo")}
          onClose={() => setGalleryPickerMode(null)}
          onImported={() => {}}
          onSelectImages={(chosen) => {
            const first = chosen[0];
            if (first) {
              void startSessionFromPayload({ source_image_id: first.id });
            }
          }}
        />
      )}

      {galleryPickerMode === "extra-ref" && (
        <GalleryPickerModal
          open={true}
          kind="source"
          multiple={true}
          maxSelect={Math.max(1, extraBudget - extraRefs.length)}
          slotTitle={t("Reference image")}
          onClose={() => setGalleryPickerMode(null)}
          onImported={(references) => {
            setExtraRefs((prev) => {
              const merged = [...prev];
              for (const ref of references) {
                if (!merged.some((item) => item.id === ref.id)) {
                  merged.push(ref);
                }
              }
              return merged.slice(0, extraBudget);
            });
          }}
        />
      )}

      {activeSession && maskPainterOpen && (
        <MaskPainterModal
          open={true}
          sourceRefId={
            effectiveParentTurn?.result_reference_id ??
            activeSession.source_reference_id
          }
          sourceUrl={
            effectiveParentTurn?.outputs[0]?.image?.urls.image ??
            (effectiveParentTurn?.result_reference_id
              ? referenceFullUrl(effectiveParentTurn.result_reference_id)
              : referenceFullUrl(activeSession.source_reference_id))
          }
          onClose={() => setMaskPainterOpen(false)}
          onSaved={(reference) => {
            setMaskRef(reference);
            setMaskPainterOpen(false);
          }}
        />
      )}

      {redrawState && (
        <RedrawEditorModal
          image={redrawState.image}
          initialPrompt={redrawState.prompt}
          onClose={() => setRedrawState(null)}
          onSaved={(saved) => {
            onNotify({
              tone: "success",
              title: t("Region redraw saved"),
              action: {
                label: t("Open gallery"),
                onSelect: () => onOpenGallery(saved.path),
              },
            });
          }}
          onNotify={onNotify}
        />
      )}
    </div>
  );
}
