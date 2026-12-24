import {
  AlertTriangle,
  GitBranch,
  ImagePlus,
  Images,
  LoaderCircle,
  MessagesSquare,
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
import type { NotificationInput } from "../hooks/useNotifications";
import { serviceLabel, useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import { formatDate } from "../lib/format";
import type {
  ComposerOptions,
  EditSession,
  EditSessionTurn,
  IdentityReference,
  ImageRecord,
  ModelBackend,
  ReferenceMode,
} from "../types/api";
import { EditCompareStage } from "../features/edit/EditCompareStage";
import { RedrawEditorModal } from "../features/redraw/RedrawEditorModal";
import { GalleryPickerModal } from "../features/workflows/components/GalleryPickerModal";
import {
  modelDisplayName,
  referenceThumbnailUrl,
} from "../features/workflows/domain";

export interface EditLaunch {
  imageId?: string;
  sessionId?: string;
  token: number;
}

interface EditViewProps {
  jobsVersion: number;
  launch: EditLaunch | null;
  onLaunchHandled: (token: number) => void;
  onOpenGallery: (outputPath: string) => void;
  onNotify: (input: NotificationInput) => void;
}

const STORAGE_SESSION_KEY = "imago-studio:edit-session";

function readStoredSessionId(): string | null {
  try {
    return window.localStorage.getItem(STORAGE_SESSION_KEY);
  } catch {
    return null;
  }
}

function writeStoredSessionId(id: string | null) {
  try {
    if (id) {
      window.localStorage.setItem(STORAGE_SESSION_KEY, id);
    } else {
      window.localStorage.removeItem(STORAGE_SESSION_KEY);
    }
  } catch {
    // Ignore storage quota / privacy mode errors.
  }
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
  launch,
  onLaunchHandled,
  onOpenGallery,
  onNotify,
}: EditViewProps) {
  const { locale, t } = useI18n();
  const [modelBackends, setModelBackends] = useState<
    Record<string, ModelBackend>
  >({});
  const [finishPresets, setFinishPresets] = useState<
    ComposerOptions["enhancement"]["presets"]
  >([]);
  const [toggleLabels, setToggleLabels] = useState<Record<string, string>>({});

  const [sessions, setSessions] = useState<EditSession[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(true);
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(
    () => readStoredSessionId(),
  );
  const [activeSession, setActiveSession] = useState<EditSession | null>(null);
  // Numbers detail requests: only the latest one's reply is shown, so a slow
  // poll for another session, or from before a turn was submitted, is dropped.
  const detailRequest = useRef(0);
  const showSession = useCallback((session: EditSession | null) => {
    detailRequest.current += 1;
    setActiveSession(session);
  }, []);
  const [creatingNew, setCreatingNew] = useState(false);

  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);
  const [replyParentTurnId, setReplyParentTurnId] = useState<
    string | null | undefined
  >(undefined);

  // Per-turn composer controls
  const [instruction, setInstruction] = useState("");
  const [extraRefs, setExtraRefs] = useState<IdentityReference[]>([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [selectedMode, setSelectedMode] = useState("");
  const [referenceResolution, setReferenceResolution] = useState(1536);
  const [toggles, setToggles] = useState<Record<string, boolean>>({});
  const [showSettings, setShowSettings] = useState(false);
  const [promotePreset, setPromotePreset] = useState("default");

  const [uploadingSource, setUploadingSource] = useState(false);
  const [uploadingExtra, setUploadingExtra] = useState(false);
  const [sendingTurn, setSendingTurn] = useState(false);
  const [promotingTurnId, setPromotingTurnId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [composerError, setComposerError] = useState<string | null>(null);

  const [galleryPickerMode, setGalleryPickerMode] = useState<
    "new-session" | "extra-ref" | null
  >(null);
  const [redrawState, setRedrawState] = useState<{
    image: ImageRecord;
    prompt?: string;
  } | null>(null);

  const composerInputRef = useRef<HTMLTextAreaElement | null>(null);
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

  // Load model catalog and enhancement presets dynamically from /v1/defaults.
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      api.defaults(controller.signal),
      api.workflowTemplates(controller.signal).catch(() => null),
    ])
      .then(([defaults, wf]) => {
        if (controller.signal.aborted) return;
        setModelBackends(defaults.options.model_backends ?? {});
        setFinishPresets(defaults.options.enhancement?.presets ?? []);
        if (wf?.toggle_labels) {
          setToggleLabels(wf.toggle_labels);
        }
      })
      .catch(() => {
        // Non-fatal: server will apply default edit model if options fail to load.
      });
    return () => controller.abort();
  }, []);

  const loadSessions = useCallback(async (signal?: AbortSignal) => {
    setSessionsLoading(true);
    try {
      const response = await api.editSessions(40, signal);
      if (signal?.aborted) return;
      setSessions(response.sessions);
      // A selected session that no longer exists (deleted elsewhere) is cleared.
      setSelectedSessionId((current) =>
        current && !response.sessions.some((item) => item.id === current) ? null : current,
      );
    } catch {
      // Keep previous list on transient network errors.
    } finally {
      if (!signal?.aborted) setSessionsLoading(false);
    }
  }, []);

  const loadSessionDetail = useCallback(
    async (sessionId: string, signal?: AbortSignal) => {
      const request = ++detailRequest.current;
      try {
        const response = await api.editSession(sessionId, signal);
        if (signal?.aborted || request !== detailRequest.current) return;
        setActiveSession(response.session);
      } catch {
        if (!signal?.aborted && request === detailRequest.current) {
          setActiveSession((prev) => (prev?.id === sessionId ? prev : null));
        }
      }
    },
    [],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadSessions(controller.signal);
    return () => controller.abort();
  }, [loadSessions]);

  // Auto-select first session on initial load if none stored and not launching new.
  useEffect(() => {
    if (creatingNew || launch) return;
    if (selectedSessionId) return;
    if (sessions.length > 0) {
      setSelectedSessionId(sessions[0].id);
      writeStoredSessionId(sessions[0].id);
    }
  }, [sessions, selectedSessionId, creatingNew, launch]);

  useEffect(() => {
    if (!selectedSessionId) {
      showSession(null);
      return;
    }
    const controller = new AbortController();
    void loadSessionDetail(selectedSessionId, controller.signal);
    return () => controller.abort();
  }, [selectedSessionId, loadSessionDetail]);

  // Sync composer settings whenever switching sessions.
  const activeSessionId = activeSession?.id ?? null;
  useEffect(() => {
    if (!activeSession) return;
    setSelectedModel(activeSession.model);
    setSelectedMode(activeSession.mode);
    // 0 keeps the source's own size; it must not become the default.
    setReferenceResolution(activeSession.reference_resolution ?? 1536);
    setToggles({ ...(activeSession.toggles ?? {}) });
    setReplyParentTurnId(undefined);
    setExtraRefs([]);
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
  useEffect(() => {
    if (jobsVersion === 0) return;
    void loadSessions();
    if (selectedSessionId) {
      void loadSessionDetail(selectedSessionId);
    }
  }, [jobsVersion, selectedSessionId, loadSessions, loadSessionDetail]);

  // Gentle fallback poll while any turn or 4K promotion is active.
  const hasActiveWork = useMemo(() => {
    if (sessions.some((item) => item.active_count > 0)) return true;
    const turns = activeSession?.turns ?? [];
    return turns.some(
      (turn) =>
        turn.state === "queued" ||
        turn.state === "running" ||
        turn.promoted_jobs.some(
          (job) => job.state === "queued" || job.state === "running",
        ),
    );
  }, [sessions, activeSession]);

  useEffect(() => {
    if (!hasActiveWork) return;
    const timer = window.setInterval(() => {
      void loadSessions();
      if (selectedSessionId) {
        void loadSessionDetail(selectedSessionId);
      }
    }, 3_000);
    return () => window.clearInterval(timer);
  }, [hasActiveWork, selectedSessionId, loadSessions, loadSessionDetail]);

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
          reference_resolution: referenceResolution,
        });
        const created = response.session;
        setSessions((prev) => [
          created,
          ...prev.filter((item) => item.id !== created.id),
        ]);
        showSession(created);
        setSelectedSessionId(created.id);
        writeStoredSessionId(created.id);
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
    [locale, onNotify, referenceResolution, selectedMode, selectedModel, t],
  );

  // Handle cross-view handoffs (e.g. Gallery ImageDetailDrawer -> Chat Edit, or SSE toast -> session).
  useEffect(() => {
    if (!launch) return;
    onLaunchHandled(launch.token);
    if (launch.sessionId) {
      setCreatingNew(false);
      setSelectedSessionId(launch.sessionId);
      writeStoredSessionId(launch.sessionId);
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
      const blob = file.type
        ? file
        : new Blob([await file.arrayBuffer()], { type: "image/png" });
      const uploaded = await api.uploadEditReference(blob, "source");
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
      const blob = file.type
        ? file
        : new Blob([await file.arrayBuffer()], { type: "image/png" });
      const uploaded = await api.uploadEditReference(blob, "source");
      setExtraRefs((prev) =>
        prev.some((item) => item.id === uploaded.reference.id)
          ? prev
          : [...prev, uploaded.reference].slice(0, 4),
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
        ...(selectedModel ? { model: selectedModel } : {}),
        ...(selectedMode ? { mode: selectedMode } : {}),
        reference_resolution: referenceResolution,
        toggles: activeToggles,
        draft: true,
      });
      showSession(response.session);
      setSessions((prev) => [
        response.session,
        ...prev.filter((item) => item.id !== response.session.id),
      ]);
      setSelectedTurnId(response.turn.id);
      if (overrideParentId === undefined) {
        setInstruction("");
        setExtraRefs([]);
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
      showSession(response.session);
      setSessions((prev) => [
        response.session,
        ...prev.filter((item) => item.id !== response.session.id),
      ]);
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
      showSession(response.session);
      setSessions((prev) =>
        prev.map((item) =>
          item.id === response.session.id ? response.session : item,
        ),
      );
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

  const handleDeleteSession = async (sessionId: string) => {
    try {
      await api.deleteEditSession(sessionId);
      setConfirmDeleteId(null);
      setSessions((prev) => {
        const next = prev.filter((item) => item.id !== sessionId);
        if (selectedSessionId === sessionId) {
          const fallback = next[0]?.id ?? null;
          setSelectedSessionId(fallback);
          writeStoredSessionId(fallback);
          if (!fallback) showSession(null);
        }
        return next;
      });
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

  return (
    <div className="edit-view">
      <aside className="edit-sidebar" aria-label={t("Edit sessions")}>
        <div className="edit-sidebar__head">
          <div className="edit-sidebar__title-wrap">
            <MessagesSquare size={17} aria-hidden="true" />
            <h1>{t("Chat edit")}</h1>
          </div>
          <button
            type="button"
            className="button button--primary button--small"
            onClick={() => {
              setCreatingNew(true);
              setComposerError(null);
            }}
          >
            <Plus size={14} aria-hidden="true" />
            <span>{t("New session")}</span>
          </button>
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
                      setSelectedSessionId(item.id);
                      writeStoredSessionId(item.id);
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
                    <button
                      type="button"
                      className="icon-button edit-session-card__delete"
                      title={t("Delete session")}
                      aria-label={t("Delete session")}
                      onClick={() => setConfirmDeleteId(item.id)}
                    >
                      <Trash2 size={14} aria-hidden="true" />
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </aside>

      {showingEmptyCreator ? (
        <section className="edit-creator">
          <div className="edit-creator__card">
            <div className="edit-creator__icon">
              <MessagesSquare size={28} aria-hidden="true" />
            </div>
            <h2>{t("Conversational image editing")}</h2>
            <p className="edit-creator__lead">
              {t(
                "Iterate naturally turn by turn on a fast base canvas, compare before and after, branch any turn, and finish your favorite result in 4K with one click.",
              )}
            </p>

            <div className="edit-creator__pill-row">
              <span className="edit-creator__pill">
                {t("Fast base-resolution turns (1024–1536px)")}
              </span>
              <span className="edit-creator__pill">
                {t("Automatic pre-upscale recovery for 4K images")}
              </span>
              <span className="edit-creator__pill">
                {t("On-demand 4K finish & local region redraw")}
              </span>
            </div>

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
            finishPresets={finishPresets}
            promotePreset={promotePreset}
            onPromotePresetChange={setPromotePreset}
            promoting={promotingTurnId === selectedTurnId}
            onPromoteTurn={(turn) => void handlePromoteTurn(turn)}
            onOpenRedraw={(image, initialPrompt) =>
              setRedrawState({ image, prompt: initialPrompt })
            }
            onOpenGallery={onOpenGallery}
          />

          <section className="edit-chat" aria-label={t("Edit conversation")}>
            <header className="edit-chat__head">
              <div>
                <h2 className="edit-chat__title">{activeSession.title}</h2>
                <span className="edit-chat__subtitle">
                  {modelDisplayName(
                    selectedModel || activeSession.model,
                    modelBackends,
                  )}{" "}
                  · {referenceResolution ? `${referenceResolution}px` : t("Source size")}
                </span>
              </div>
              <button
                type="button"
                className={`button button--secondary button--small ${showSettings ? "is-active" : ""}`}
                aria-expanded={showSettings}
                onClick={() => setShowSettings((prev) => !prev)}
              >
                <SlidersHorizontal size={14} aria-hidden="true" />
                <span>{t("Settings")}</span>
              </button>
            </header>

            {showSettings && (
              <div className="edit-chat__settings">
                {editCapableModels.length > 0 && (
                  <label className="workflow-field">
                    <span>{t("Edit model")}</span>
                    <select
                      value={selectedModel}
                      onChange={(event) => setSelectedModel(event.target.value)}
                    >
                      {editCapableModels.map((modelId) => (
                        <option key={modelId} value={modelId}>
                          {modelDisplayName(modelId, modelBackends)}
                        </option>
                      ))}
                    </select>
                  </label>
                )}

                {availableModes.length > 1 && (
                  <label className="workflow-field">
                    <span>{t("Edit mode")}</span>
                    <select
                      value={selectedMode}
                      onChange={(event) => setSelectedMode(event.target.value)}
                    >
                      {availableModes.map((mode) => (
                        <option key={mode.id} value={mode.id}>
                          {serviceLabel(mode.label, locale, t)}
                        </option>
                      ))}
                    </select>
                  </label>
                )}

                <label className="workflow-field">
                  <span>{t("Edit working resolution")}</span>
                  <select
                    value={String(referenceResolution)}
                    onChange={(event) =>
                      setReferenceResolution(Number(event.target.value))
                    }
                  >
                    <option value="1024">1024px · {t("Fastest")}</option>
                    <option value="1280">1280px · {t("Balanced")}</option>
                    <option value="1536">1536px · {t("Recommended")}</option>
                    <option value="2048">2048px · {t("High detail")}</option>
                    {referenceResolution === 0 && <option value="0">{t("Source size")}</option>}
                  </select>
                </label>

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
                        {(turn.chain_depth ?? 0) >= 4 && (
                          <span className="edit-turn__meta">
                            {t("Depth {depth}", {
                              depth: turn.chain_depth ?? 0,
                            })}
                          </span>
                        )}
                        {promotedOk && (
                          <span className="workflow-status-pill workflow-status-pill--ok">
                            4K
                          </span>
                        )}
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

                      {turn.state === "queued" || turn.state === "running" ? (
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

                      <div
                        className="edit-turn__actions"
                        onClick={(event) => event.stopPropagation()}
                      >
                        {turn.state === "succeeded" && (
                          <button
                            type="button"
                            className="text-button"
                            onClick={() => {
                              setReplyParentTurnId(turn.id);
                              setSelectedTurnId(turn.id);
                              composerInputRef.current?.focus();
                            }}
                          >
                            <GitBranch size={12} aria-hidden="true" />
                            <span>{t("Continue from here")}</span>
                          </button>
                        )}
                        <button
                          type="button"
                          className="text-button"
                          disabled={sendingTurn}
                          onClick={() => void handleRetryTurn(turn)}
                        >
                          <RotateCcw size={12} aria-hidden="true" />
                          <span>{t("Retry with new seed")}</span>
                        </button>
                        {turn.state === "succeeded" &&
                          turn.draft &&
                          !promotedOk && (
                            <button
                              type="button"
                              className="text-button"
                              disabled={promotingTurnId === turn.id}
                              onClick={() => void handlePromoteTurn(turn)}
                            >
                              <Sparkles size={12} aria-hidden="true" />
                              <span>{t("Finish 4K")}</span>
                            </button>
                          )}
                      </div>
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

              {(effectiveParentTurn?.chain_depth ?? 0) >= 4 && (
                <div className="edit-composer__depth-warn" role="status">
                  <AlertTriangle size={14} aria-hidden="true" />
                  <span>
                    {t(
                      "Turn depth {depth} — after several chained edits, small details can drift. Branch from Original or an earlier turn to stay sharp.",
                      { depth: effectiveParentTurn?.chain_depth ?? 0 },
                    )}
                  </span>
                </div>
              )}

              {extraRefs.length > 0 && (
                <div className="edit-composer__refs">
                  {extraRefs.map((ref, idx) => {
                    const token = `{{ref${idx + 2}}}`;
                    return (
                      <span key={ref.id} className="edit-composer__ref-pill">
                        <img
                          src={ref.thumbnail_url || referenceThumbnailUrl(ref.id)}
                          alt={token}
                        />
                        <button
                          type="button"
                          className="text-button"
                          title={t("Insert {token} into instruction", { token })}
                          onClick={() => insertToken(token)}
                        >
                          {token}
                        </button>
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
                </div>
              )}

              {extraRefs.map((ref, idx) =>
                ref.quality && ref.quality.warnings.length > 0 ? (
                  <ImageQualityNotice
                    key={`extra-quality-${ref.id}`}
                    quality={ref.quality}
                    compact
                    label={`{{ref${idx + 2}}}`}
                  />
                ) : null,
              )}

              {composerError && (
                <p className="workflow-inline-error" role="alert">
                  {composerError}
                </p>
              )}

              <textarea
                ref={composerInputRef}
                className="edit-composer__input"
                rows={3}
                value={instruction}
                onChange={(event) => setInstruction(event.target.value)}
                onKeyDown={(event) => {
                  if (
                    event.key === "Enter" &&
                    (event.metaKey || event.ctrlKey)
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
                  <label className="button button--secondary button--small edit-file-trigger">
                    {uploadingExtra ? (
                      <LoaderCircle
                        size={13}
                        className="spin"
                        aria-hidden="true"
                      />
                    ) : (
                      <ImagePlus size={13} aria-hidden="true" />
                    )}
                    <span>{t("Add ref")}</span>
                    <input
                      type="file"
                      accept="image/*"
                      disabled={uploadingExtra || extraRefs.length >= 4}
                      onChange={(event) => {
                        const file = event.target.files?.[0];
                        if (file) {
                          void handleUploadExtraRef(file);
                          event.target.value = "";
                        }
                      }}
                    />
                  </label>
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    disabled={extraRefs.length >= 4}
                    onClick={() => setGalleryPickerMode("extra-ref")}
                  >
                    <Images size={13} aria-hidden="true" />
                    <span>{t("From Gallery")}</span>
                  </button>
                </div>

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
          maxSelect={Math.max(1, 4 - extraRefs.length)}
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
              return merged.slice(0, 4);
            });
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
