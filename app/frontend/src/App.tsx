import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";

import { AppShell } from "./components/AppShell";
import { HeaderPopover } from "./components/ui/HeaderPopover";
import { preloadImageDetailDrawer } from "./components/LazyImageDetailDrawer";
import { preloadRedrawEditorModal } from "./features/redraw/LazyRedrawEditorModal";
import { NotificationCenter } from "./components/NotificationCenter";
import { QueuePanel } from "./features/queue/QueuePanel";
import { SignInView, authErrorMessageKey } from "./components/SignInView";
import { StatusBar } from "./components/StatusBar";
import { ViewLoadBoundary } from "./components/ViewLoadBoundary";
import {
  serviceInstanceChanged,
  useEventStreamBridge,
} from "./hooks/useEventStreamBridge";
import { type HeaderAlert, useNotifications } from "./hooks/useNotifications";
import { useStudioDraft } from "./features/studio/hooks/useStudioDraft";
import { useViewNavigation } from "./hooks/useViewNavigation";
import { useStudioStatus } from "./features/studio/domain/studioStatus";
import { useI18n } from "./i18n";
import type { GenerationRemix } from "./lib/generation";
import { EnsureQueryProvider, useAuthMeQuery, useDefaultsQuery } from "./lib/queries";
import { useWorkspaceStore } from "./state/workspaceStore";
import type { AuthMeResponse, ViewId } from "./types/api";
import { CreateView } from "./views/CreateView";

export { serviceInstanceChanged };

// The Studio is the landing view; Edit, Workflows, Gallery and Compare load on
// demand, then prefetch while the browser is idle so switching stays instant.
const loadEditView = () => import("./views/EditView");
const loadWorkflowsView = () => import("./views/WorkflowsView");
const loadGalleryView = () => import("./views/GalleryView");
const loadCompareView = () => import("./views/CompareView");
const EditView = lazy(() =>
  loadEditView().then((module) => ({ default: module.EditView })),
);
const WorkflowsView = lazy(() =>
  loadWorkflowsView().then((module) => ({ default: module.WorkflowsView })),
);
const GalleryView = lazy(() =>
  loadGalleryView().then((module) => ({ default: module.GalleryView })),
);
const CompareView = lazy(() =>
  loadCompareView().then((module) => ({ default: module.CompareView })),
);

function prefetchViewsWhenIdle(): () => void {
  const prefetch = () => {
    void loadEditView();
    void loadWorkflowsView();
    void loadGalleryView();
    void loadCompareView();
    // A failed chunk load retries when the component is first opened.
    preloadImageDetailDrawer().catch(() => undefined);
    preloadRedrawEditorModal().catch(() => undefined);
  };
  if (typeof window.requestIdleCallback === "function") {
    const handle = window.requestIdleCallback(prefetch, { timeout: 5_000 });
    return () => window.cancelIdleCallback(handle);
  }
  const handle = window.setTimeout(prefetch, 1_500);
  return () => window.clearTimeout(handle);
}

export default function App() {
  return (
    <EnsureQueryProvider>
      <AuthGate />
    </EnsureQueryProvider>
  );
}

function AuthGate() {
  const authQuery = useAuthMeQuery();
  const auth = authQuery.data;

  if (auth?.auth_enabled && !auth.authenticated) {
    return <SignInView auth={auth} />;
  }

  return (
    <AppWorkspace
      auth={auth}
      onSignedOut={() => {
        void authQuery.refetch();
      }}
    />
  );
}

function AppWorkspace({
  auth,
  onSignedOut,
}: {
  auth?: AuthMeResponse;
  onSignedOut: () => void;
}) {
  const { t } = useI18n();
  const { view, params: routeParams, setView: navigate, updateParams } =
    useViewNavigation();
  const { notifications, notify, dismiss, pause, resume } = useNotifications();
  const {
    draft: studioDraft,
    saveDraft: saveStudioDraft,
    flushDraft: flushStudioDraft,
  } = useStudioDraft(notify);
  const scrollByViewRef = useRef<Partial<Record<ViewId, number>>>({});
  const currentViewRef = useRef<ViewId>(view);
  const [galleryVisited, setGalleryVisited] = useState(view === "gallery");
  const setView = useCallback(
    (
      next: Parameters<typeof navigate>[0],
      nextParams?: Parameters<typeof navigate>[1],
    ) => {
      scrollByViewRef.current[currentViewRef.current] = window.scrollY;
      flushStudioDraft();
      navigate(next, nextParams);
    },
    [flushStudioDraft, navigate],
  );
  const queueOpen = useWorkspaceStore((state) => state.queueOpen);
  const openQueue = useWorkspaceStore((state) => state.openQueue);
  const closeQueue = useWorkspaceStore((state) => state.closeQueue);
  const toggleQueue = useWorkspaceStore((state) => state.toggleQueue);
  const queueEachPromptLine = useWorkspaceStore((state) => state.queueEachPromptLine);
  const setQueueEachPromptLine = useWorkspaceStore(
    (state) => state.setQueueEachPromptLine,
  );
  const galleryFocus = useWorkspaceStore((state) => state.intents.galleryFocus);
  const comparisonFocus = useWorkspaceStore((state) => state.intents.comparisonFocus);
  const workflowFocus = useWorkspaceStore((state) => state.intents.workflowFocus);
  const workflowStaged = useWorkspaceStore((state) => state.intents.workflowStaged);
  const studioRemix = useWorkspaceStore((state) => state.intents.studioRemix);
  const editLaunch = useWorkspaceStore((state) => state.intents.editLaunch);
  const issueIntent = useWorkspaceStore((state) => state.issueIntent);
  const consumeIntent = useWorkspaceStore((state) => state.consumeIntent);
  const clearIntent = useWorkspaceStore((state) => state.clearIntent);
  const queueButtonRef = useRef<HTMLButtonElement>(null);
  const queuePopoverId = useId();

  const handleGalleryFocusHandled = useCallback(
    (token: number) => consumeIntent("galleryFocus", token),
    [consumeIntent],
  );
  const handleComparisonFocusHandled = useCallback(
    (token: number) => consumeIntent("comparisonFocus", token),
    [consumeIntent],
  );
  const handleWorkflowFocusHandled = useCallback(
    (token: number) => consumeIntent("workflowFocus", token),
    [consumeIntent],
  );
  const handleWorkflowStagedHandled = useCallback(
    (token: number) => consumeIntent("workflowStaged", token),
    [consumeIntent],
  );
  const handleRemixHandled = useCallback(
    (token: number) => consumeIntent("studioRemix", token),
    [consumeIntent],
  );
  const handleEditLaunchHandled = useCallback(
    (token: number) => consumeIntent("editLaunch", token),
    [consumeIntent],
  );

  const handleOpenChatEdit = useCallback(
    (target: { imageId?: string; sessionId?: string }) => {
      issueIntent("editLaunch", target);
      closeQueue();
      setView("edit");
    },
    [closeQueue, issueIntent, setView],
  );

  const handleOpenImageChatEdit = useCallback(
    (imageId: string) => {
      handleOpenChatEdit({ imageId });
    },
    [handleOpenChatEdit],
  );

  const handleOpenGallery = useCallback(
    (outputPath?: string) => {
      closeQueue();
      setView("gallery");
      if (outputPath) {
        issueIntent("galleryFocus", { path: outputPath });
      } else {
        clearIntent("galleryFocus");
      }
    },
    [clearIntent, closeQueue, issueIntent, setView],
  );

  const handleOpenComparison = useCallback(
    (runId: string) => {
      issueIntent("comparisonFocus", { runId });
      closeQueue();
      setView("compare");
    },
    [closeQueue, issueIntent, setView],
  );

  const handleOpenWorkflow = useCallback(
    (runId: string) => {
      issueIntent("workflowFocus", { runId });
      closeQueue();
      setView("workflows");
    },
    [closeQueue, issueIntent, setView],
  );

  const handleSendToWorkflow = useCallback(
    (imageIds: string[]) => {
      if (imageIds.length === 0) return;
      issueIntent("workflowStaged", { imageIds });
      closeQueue();
      setView("workflows");
    },
    [closeQueue, issueIntent, setView],
  );

  const handleRemix = useCallback(
    (remix: GenerationRemix) => {
      issueIntent("studioRemix", {
        source: remix.source,
        values: remix.values,
        ...(remix.structureControl
          ? { structureControl: remix.structureControl }
          : {}),
        ...(remix.styleReference
          ? { styleReference: remix.styleReference }
          : {}),
      });
      setView("studio");
    },
    [issueIntent, setView],
  );

  const handleQueueRemix = useCallback(
    (remix: GenerationRemix) => {
      closeQueue();
      handleRemix(remix);
    },
    [closeQueue, handleRemix],
  );

  const {
    status,
    statusError,
    streamState,
    streamLive,
    counts,
    acceptedJobs,
    jobsVersion,
    workflowsChange,
    editSessionsChange,
    comparisonsChange,
    galleryUpdate,
    handleGalleryUpdateHandled,
    handleAccepted,
    handleJobsLoaded,
  } = useEventStreamBridge({
    notify,
    onOpenGallery: handleOpenGallery,
    onOpenChatEdit: handleOpenChatEdit,
    onOpenComparison: handleOpenComparison,
    onOpenWorkflow: handleOpenWorkflow,
  });

  // Warm the shared TanStack Query cache with service defaults and model
  // label translations so every workspace view renders immediately.
  useDefaultsQuery();

  const diskWarning =
    status?.storage?.some((entry) => entry.level !== "ok") ?? false;

  const headerAlerts = useMemo<HeaderAlert[]>(() => {
    const next: HeaderAlert[] = [];
    if (status?.state === "degraded" && status.last_error) {
      next.push({
        id: "system:degraded",
        tone: "error",
        title: t("Degraded"),
        description: status.last_error,
      });
    }
    if (diskWarning) {
      next.push({
        id: "system:disk",
        tone: "warning",
        title: t("Disk space warning"),
      });
    }
    if (streamState === "reconnecting") {
      next.push({
        id: "system:polling",
        tone: "warning",
        title: t("Polling"),
        description: t("Live stream unavailable — polling instead"),
      });
    }
    return next;
  }, [diskWarning, status?.last_error, status?.state, streamState, t]);

  useEffect(() => prefetchViewsWhenIdle(), []);

  useEffect(() => {
    if (typeof window === "undefined" || !window.location.search) return;
    const params = new URLSearchParams(window.location.search);
    const linked = params.get("auth_linked");
    const authError = params.get("auth_error");
    if (!linked && !authError) return;
    if (linked) {
      notify({ tone: "success", title: t("Sign-in method linked") });
    } else if (authError) {
      notify({
        tone: "error",
        title: t("Sign-in failed"),
        description: t(authErrorMessageKey(authError)),
      });
    }
    params.delete("auth_linked");
    params.delete("auth_error");
    const nextSearch = params.toString();
    const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ""}${window.location.hash}`;
    window.history.replaceState(null, "", nextUrl);
  }, [notify, t]);

  useEffect(() => {
    if (view === "gallery") {
      setGalleryVisited(true);
    }
    const previous = currentViewRef.current;
    if (previous !== view) {
      currentViewRef.current = view;
      const savedTop = scrollByViewRef.current[view] ?? 0;
      window.scrollTo({ top: savedTop, behavior: "instant" });
      if (savedTop > 0) {
        requestAnimationFrame(() => {
          window.scrollTo({ top: savedTop, behavior: "instant" });
        });
      }
    }
  }, [view]);

  // Hydrate deep links (`#edit?session=`, `#workflows?run=`, `#compare?run=`)
  // on initial load and browser Back/Forward navigation.
  const deepLinkEditRef = useRef<string | null>(null);
  const deepLinkWorkflowRef = useRef<string | null>(null);
  const deepLinkCompareRef = useRef<string | null>(null);

  useEffect(() => {
    if (view === "edit" && routeParams.session) {
      if (deepLinkEditRef.current !== routeParams.session) {
        deepLinkEditRef.current = routeParams.session;
        issueIntent("editLaunch", { sessionId: routeParams.session });
      }
    } else if (view !== "edit") {
      deepLinkEditRef.current = null;
    }

    if (view === "workflows" && routeParams.run) {
      if (deepLinkWorkflowRef.current !== routeParams.run) {
        deepLinkWorkflowRef.current = routeParams.run;
        issueIntent("workflowFocus", { runId: routeParams.run });
      }
    } else if (view !== "workflows") {
      deepLinkWorkflowRef.current = null;
    }

    if (view === "compare" && routeParams.run) {
      if (deepLinkCompareRef.current !== routeParams.run) {
        deepLinkCompareRef.current = routeParams.run;
        issueIntent("comparisonFocus", { runId: routeParams.run });
      }
    } else if (view !== "compare") {
      deepLinkCompareRef.current = null;
    }
  }, [issueIntent, routeParams.run, routeParams.session, view]);

  const handleEditSessionSync = useCallback(
    (sessionId: string | null) => {
      if (currentViewRef.current !== "edit") return;
      deepLinkEditRef.current = sessionId;
      updateParams({ session: sessionId }, { replace: true });
    },
    [updateParams],
  );

  const handleWorkflowRunSync = useCallback(
    (runId: string | null) => {
      if (currentViewRef.current !== "workflows") return;
      deepLinkWorkflowRef.current = runId;
      updateParams({ run: runId }, { replace: true });
    },
    [updateParams],
  );

  const handleComparisonRunSync = useCallback(
    (runId: string | null) => {
      if (currentViewRef.current !== "compare") return;
      deepLinkCompareRef.current = runId;
      updateParams({ run: runId }, { replace: true });
    },
    [updateParams],
  );

  useEffect(() => {
    if (view !== "gallery") {
      clearIntent("galleryFocus");
    }
  }, [clearIntent, view]);

  const studioStatus = useStudioStatus(status);

  return (
    <AppShell
      view={view}
      onNavigate={setView}
      auth={auth}
      onSignedOut={onSignedOut}
      notices={
        <NotificationCenter
          notifications={notifications}
          alerts={headerAlerts}
          onDismiss={dismiss}
          onPause={pause}
          onResume={resume}
        />
      }
      status={
        <StatusBar
          status={status}
          streamState={streamState}
          counts={counts}
          queueOpen={queueOpen}
          queueButtonRef={queueButtonRef}
          queuePopoverId={queuePopoverId}
          onToggleQueue={toggleQueue}
        />
      }
      overlay={
        <HeaderPopover
          open={queueOpen}
          id={queuePopoverId}
          title={t("Queue")}
          anchorRef={queueButtonRef}
          onClose={closeQueue}
        >
          <QueuePanel
            acceptedJobs={acceptedJobs}
            revision={jobsVersion}
            live={streamLive}
            status={status}
            liveCounts={counts}
            onJobsLoaded={handleJobsLoaded}
            onOpenGallery={handleOpenGallery}
            onRemix={handleQueueRemix}
            onNotify={notify}
            onAccepted={handleAccepted}
          />
        </HeaderPopover>
      }
    >
      {view === "studio" && (
        <ViewLoadBoundary key={`studio-${studioRemix.sequence}`}>
          <CreateView
            key={studioRemix.sequence}
            draft={studioDraft}
            onDraftChange={saveStudioDraft}
            onDraftFlush={flushStudioDraft}
            status={studioStatus}
            serviceUnreachable={statusError !== null}
            acceptedJobs={acceptedJobs}
            galleryUpdate={galleryUpdate}
            queueOpen={queueOpen}
            onOpenQueue={openQueue}
            onCloseQueue={closeQueue}
            onOpenGallery={handleOpenGallery}
            onRemix={handleRemix}
            onOpenChatEdit={handleOpenImageChatEdit}
            onSendToWorkflow={handleSendToWorkflow}
            remix={studioRemix.request}
            onRemixHandled={handleRemixHandled}
            onAccepted={handleAccepted}
            onNotify={notify}
            queueEachLine={queueEachPromptLine}
            onQueueEachLineChange={setQueueEachPromptLine}
          />
        </ViewLoadBoundary>
      )}
      <ViewLoadBoundary key={view === "gallery" ? "gallery" : view}>
        <Suspense fallback={<div className="flex-1 min-h-[60vh]" aria-busy="true" />}>
          {view === "edit" && (
            <EditView
              jobsVersion={editSessionsChange.version}
              changedSessionId={editSessionsChange.id}
              streamLive={streamLive}
              launch={editLaunch.request}
              onLaunchHandled={handleEditLaunchHandled}
              onOpenGallery={handleOpenGallery}
              onSendToWorkflow={handleSendToWorkflow}
              onActiveSessionChange={handleEditSessionSync}
              onNotify={notify}
            />
          )}
          {view === "workflows" && (
            <WorkflowsView
              jobsVersion={workflowsChange.version}
              changedRunId={workflowsChange.id}
              streamLive={streamLive}
              focus={workflowFocus.request}
              onFocusHandled={handleWorkflowFocusHandled}
              stagedImages={workflowStaged.request}
              onStagedImagesHandled={handleWorkflowStagedHandled}
              onOpenGallery={handleOpenGallery}
              onOpenChatEdit={handleOpenImageChatEdit}
              onSelectedRunChange={handleWorkflowRunSync}
              onNotify={notify}
            />
          )}
          {view === "compare" && (
            <CompareView
              jobsVersion={comparisonsChange.version}
              changedRunId={comparisonsChange.id}
              streamLive={streamLive}
              onNotify={notify}
              focus={comparisonFocus.request}
              onFocusHandled={handleComparisonFocusHandled}
              onSelectedRunChange={handleComparisonRunSync}
              queueOpen={queueOpen}
              onCloseQueue={closeQueue}
            />
          )}
        </Suspense>
      </ViewLoadBoundary>
      {galleryVisited && (
        <div className="view-keepalive" hidden={view !== "gallery"}>
          <ViewLoadBoundary>
            <Suspense fallback={<div className="flex-1 min-h-[60vh]" aria-busy="true" />}>
              <GalleryView
                active={view === "gallery"}
                routeParams={view === "gallery" ? routeParams : undefined}
                onUpdateRouteParams={updateParams}
                update={galleryUpdate}
                onUpdateHandled={handleGalleryUpdateHandled}
                focus={galleryFocus.request}
                onFocusHandled={handleGalleryFocusHandled}
                onRemix={handleRemix}
                onSendToWorkflow={handleSendToWorkflow}
                onOpenChatEdit={handleOpenImageChatEdit}
                onNotify={notify}
              />
            </Suspense>
          </ViewLoadBoundary>
        </div>
      )}
    </AppShell>
  );
}
