import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { editResolutionSelectOptions } from "../components/EditResolutionOptions";
import type { SelectOption } from "../components/ui/Select";
import { EditCompareStage } from "../features/edit/EditCompareStage";
import { EditChatHeader } from "../features/edit/components/EditChatHeader";
import { EditEmptyCreator } from "../features/edit/components/EditEmptyCreator";
import { EditSessionSidebar } from "../features/edit/components/EditSessionSidebar";
import { EditTurnComposer } from "../features/edit/components/EditTurnComposer";
import { EditTurnThread } from "../features/edit/components/EditTurnThread";
import {
  DRIFT_WARNING_DEPTH,
  NO_BACKENDS,
  STORAGE_SESSION_KEY,
  editModesForBackend,
  extraReferenceBudget,
  loadSessionList,
  loadSessionRecord,
} from "../features/edit/domain";
import { RedrawEditorModal } from "../features/redraw/LazyRedrawEditorModal";
import { GalleryPickerModal } from "../features/workflows/components/GalleryPickerModal";
import { MaskPainterModal } from "../features/workflows/components/MaskPainterModal";
import {
  modelDisplayName,
  referenceFullUrl,
} from "../features/workflows/domain";
import { useJobRefresh } from "../hooks/useJobRefresh";
import type { NotificationInput } from "../hooks/useNotifications";
import { useSelectedRecords } from "../hooks/useSelectedRecords";
import { serviceLabel, useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import { asImageBlob } from "../lib/images";
import { isActiveState } from "../lib/jobs";
import { queryKeys } from "../lib/queryKeys";
import type {
  EditSession,
  EditSessionTurn,
  IdentityReference,
  ImageRecord,
  ModelBackend,
} from "../types/api";
import type { EditLaunch } from "../types/workspace";

export type { EditLaunch };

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
    listKey: queryKeys.editSessions.list(40),
    detailKey: queryKeys.editSessions.detail,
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
      className="edit-view relative grid grid-cols-1 items-stretch h-[calc(100dvh_-_var(--topbar-h)_-_var(--main-pad)_*_2)] min-h-[460px] overflow-hidden max-desktop:h-auto max-desktop:min-h-[calc(100dvh_-_var(--topbar-h)_-_var(--main-pad)_*_2)] max-desktop:overflow-visible"
      data-sidebar-open={sidebarOpen ? "true" : "false"}
    >
      <h1 className="sr-only">{t("Chat edit")}</h1>
      <EditSessionSidebar
        open={sidebarOpen}
        creatingNew={creatingNew}
        sessions={sessions}
        loading={sessionsLoading}
        selectedSessionId={selectedSessionId}
        confirmDeleteId={confirmDeleteId}
        onStartNewSession={() => {
          setCreatingNew(true);
          setComposerError(null);
          setSidebarOpen(false);
        }}
        onClose={() => setSidebarOpen(false)}
        onToggle={toggleSidebar}
        onSelectSession={(sessionId) => {
          setCreatingNew(false);
          selectSession(sessionId);
          setSidebarOpen(false);
        }}
        onRequestDeleteSession={(sessionId) => setConfirmDeleteId(sessionId)}
        onConfirmDeleteSession={(sessionId) => void handleDeleteSession(sessionId)}
      />

      {showingEmptyCreator ? (
        <EditEmptyCreator
          sessionCount={sessions.length}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={toggleSidebar}
          editTipsSummary={editTipsSummary}
          composerError={composerError}
          uploadingSource={uploadingSource}
          hasActiveSession={Boolean(activeSession)}
          onUploadSource={(file) => void handleUploadNewSource(file)}
          onPickFromGallery={() => setGalleryPickerMode("new-session")}
          onBackToActiveSession={() => setCreatingNew(false)}
        />
      ) : (
        <div className="grid grid-cols-[minmax(0,1fr)_clamp(336px,31vw,404px)] gap-3 h-full min-h-0 max-desktop:grid-cols-1 max-desktop:h-auto">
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
              onSendToWorkflow
                ? (imageId) => onSendToWorkflow([imageId])
                : undefined
            }
          />

          <section className="surface-panel relative flex flex-col h-full min-h-0 overflow-hidden max-desktop:h-auto max-desktop:overflow-visible" aria-label={t("Edit conversation")}>
            <EditChatHeader
              session={activeSession}
              settingsWrapRef={settingsWrapRef}
              renameInputRef={renameInputRef}
              renamingSession={renamingSession}
              renameDraft={renameDraft}
              renamingBusy={renamingBusy}
              onRenameDraftChange={setRenameDraft}
              onStartRename={startRenameSession}
              onCancelRename={() => setRenamingSession(false)}
              onCommitRename={() => void commitRenameSession()}
              showSettings={showSettings}
              onToggleSettings={() => setShowSettings((prev) => !prev)}
              editCapableModels={editCapableModels}
              modelBackends={modelBackends}
              activeBackend={activeBackend}
              availableModes={availableModes}
              selectedModel={selectedModel}
              onSelectModel={setSelectedModel}
              selectedMode={selectedMode}
              onSelectMode={setSelectedMode}
              referenceResolution={referenceResolution}
              onSelectResolution={setReferenceResolution}
              modelOptions={modelOptions}
              modeOptions={modeOptions}
              resolutionOptions={resolutionOptions}
              toggles={toggles}
              toggleLabels={toggleLabels}
              onToggleParam={(paramId, enabled) =>
                setToggles((prev) => ({
                  ...prev,
                  [paramId]: enabled,
                }))
              }
            />

            <EditTurnThread
              turns={turns}
              selectedTurnId={selectedTurnId}
              sendingTurn={sendingTurn}
              promotingTurnId={promotingTurnId}
              deletingTurnId={deletingTurnId}
              confirmDeleteTurnId={confirmDeleteTurnId}
              onSelectTurn={setSelectedTurnId}
              onPickQuickPrompt={(prompt) => {
                setInstruction(prompt);
                composerInputRef.current?.focus();
              }}
              onContinueFromTurn={(turnId) => {
                setReplyParentTurnId(turnId);
                setSelectedTurnId(turnId);
                composerInputRef.current?.focus();
              }}
              onRetryTurn={(turn) => void handleRetryTurn(turn)}
              onPromoteTurn={(turn) => void handlePromoteTurn(turn)}
              onRequestDeleteTurn={(turnId) => setConfirmDeleteTurnId(turnId)}
              onCancelDeleteTurn={() => setConfirmDeleteTurnId(null)}
              onConfirmDeleteTurn={(turn) => void handleDeleteTurn(turn)}
            />

            <EditTurnComposer
              composerInputRef={composerInputRef}
              instruction={instruction}
              onInstructionChange={setInstruction}
              effectiveParentTurn={effectiveParentTurn}
              depthWarningMessage={depthWarningMessage}
              onBranchFromOriginal={() => setReplyParentTurnId(null)}
              maskRef={maskRef}
              extraRefs={extraRefs}
              extraBudget={extraBudget}
              uploadingExtra={uploadingExtra}
              sendingTurn={sendingTurn}
              composerError={composerError}
              onOpenMaskPainter={() => setMaskPainterOpen(true)}
              onClearMask={() => setMaskRef(null)}
              onInsertToken={insertToken}
              onRemoveExtraRef={(refId) =>
                setExtraRefs((prev) => prev.filter((item) => item.id !== refId))
              }
              onUploadExtraRef={(file) => void handleUploadExtraRef(file)}
              onOpenExtraRefGallery={() => setGalleryPickerMode("extra-ref")}
              onSubmit={() => void submitInstruction(instruction)}
            />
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
