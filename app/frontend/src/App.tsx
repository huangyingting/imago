import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";

import { AppShell } from "./components/AppShell";
import { HeaderPopover } from "./components/HeaderPopover";
import { preloadImageDetailDrawer } from "./components/LazyImageDetailDrawer";
import { preloadRedrawEditorModal } from "./features/redraw/LazyRedrawEditorModal";
import { NotificationCenter } from "./components/NotificationCenter";
import { QueuePanel } from "./components/QueuePanel";
import { StatusBar } from "./components/StatusBar";
import { ViewLoadBoundary } from "./components/ViewLoadBoundary";
import {
  serviceInstanceChanged,
  useEventStreamBridge,
} from "./hooks/useEventStreamBridge";
import { useNotifications } from "./hooks/useNotifications";
import { useStudioDraft } from "./hooks/useStudioDraft";
import { useOneShot } from "./hooks/useOneShot";
import { useViewNavigation } from "./hooks/useViewNavigation";
import { useStudioStatus } from "./features/studio/domain/studioStatus";
import { useI18n } from "./i18n";
import type { GenerationRemix } from "./lib/generation";
import { EnsureQueryProvider, useDefaultsQuery } from "./lib/queries";
import type { ViewId } from "./types/api";
import { CreateView } from "./views/CreateView";
import type { ComparisonFocus } from "./views/CompareView";
import type { EditLaunch } from "./views/EditView";
import type { GalleryFocus } from "./views/GalleryView";
import type { WorkflowFocus, WorkflowStagedImages } from "./views/WorkflowsView";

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
      <AppWorkspace />
    </EnsureQueryProvider>
  );
}

function AppWorkspace() {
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
  const [queueOpen, setQueueOpen] = useState(false);
  const queueButtonRef = useRef<HTMLButtonElement>(null);
  const queuePopoverId = useId();
  const [queueEachPromptLine, setQueueEachPromptLine] = useState(false);
  const galleryFocus = useOneShot<Omit<GalleryFocus, "token">>();
  const comparisonFocus = useOneShot<Omit<ComparisonFocus, "token">>();
  const workflowFocus = useOneShot<Omit<WorkflowFocus, "token">>();
  const workflowStaged = useOneShot<Omit<WorkflowStagedImages, "token">>();
  const studioRemix = useOneShot<GenerationRemix>();
  const editLaunch = useOneShot<Omit<EditLaunch, "token">>();
  const {
    issue: issueGalleryFocus,
    handled: handleGalleryFocusHandled,
    clear: clearGalleryFocus,
  } = galleryFocus;
  const { issue: issueComparisonFocus, handled: handleComparisonFocusHandled } =
    comparisonFocus;
  const { issue: issueWorkflowFocus, handled: handleWorkflowFocusHandled } = workflowFocus;
  const { issue: issueWorkflowStaged, handled: handleWorkflowStagedHandled } =
    workflowStaged;
  const { issue: issueStudioRemix, handled: handleRemixHandled } = studioRemix;
  const { issue: issueEditLaunch, handled: handleEditLaunchHandled } = editLaunch;

  const openQueue = useCallback(() => setQueueOpen(true), []);
  const closeQueue = useCallback(() => setQueueOpen(false), []);
  const toggleQueue = useCallback(() => setQueueOpen((open) => !open), []);

  const handleOpenChatEdit = useCallback(
    (target: { imageId?: string; sessionId?: string }) => {
      issueEditLaunch(target);
      setQueueOpen(false);
      setView("edit");
    },
    [issueEditLaunch, setView],
  );

  const handleOpenImageChatEdit = useCallback(
    (imageId: string) => {
      handleOpenChatEdit({ imageId });
    },
    [handleOpenChatEdit],
  );

  const handleOpenGallery = useCallback(
    (outputPath?: string) => {
      setQueueOpen(false);
      setView("gallery");
      if (outputPath) {
        issueGalleryFocus({ path: outputPath });
      } else {
        clearGalleryFocus();
      }
    },
    [clearGalleryFocus, issueGalleryFocus, setView],
  );

  const handleOpenComparison = useCallback(
    (runId: string) => {
      issueComparisonFocus({ runId });
      setQueueOpen(false);
      setView("compare");
    },
    [issueComparisonFocus, setView],
  );

  const handleOpenWorkflow = useCallback(
    (runId: string) => {
      issueWorkflowFocus({ runId });
      setQueueOpen(false);
      setView("workflows");
    },
    [issueWorkflowFocus, setView],
  );

  const handleSendToWorkflow = useCallback(
    (imageIds: string[]) => {
      if (imageIds.length === 0) return;
      issueWorkflowStaged({ imageIds });
      setQueueOpen(false);
      setView("workflows");
    },
    [issueWorkflowStaged, setView],
  );

  const handleRemix = useCallback(
    (remix: GenerationRemix) => {
      issueStudioRemix({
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
    [issueStudioRemix, setView],
  );

  const handleQueueRemix = useCallback(
    (remix: GenerationRemix) => {
      setQueueOpen(false);
      handleRemix(remix);
    },
    [handleRemix],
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

  useEffect(() => prefetchViewsWhenIdle(), []);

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
        issueEditLaunch({ sessionId: routeParams.session });
      }
    } else if (view !== "edit") {
      deepLinkEditRef.current = null;
    }

    if (view === "workflows" && routeParams.run) {
      if (deepLinkWorkflowRef.current !== routeParams.run) {
        deepLinkWorkflowRef.current = routeParams.run;
        issueWorkflowFocus({ runId: routeParams.run });
      }
    } else if (view !== "workflows") {
      deepLinkWorkflowRef.current = null;
    }

    if (view === "compare" && routeParams.run) {
      if (deepLinkCompareRef.current !== routeParams.run) {
        deepLinkCompareRef.current = routeParams.run;
        issueComparisonFocus({ runId: routeParams.run });
      }
    } else if (view !== "compare") {
      deepLinkCompareRef.current = null;
    }
  }, [
    issueComparisonFocus,
    issueEditLaunch,
    issueWorkflowFocus,
    routeParams.run,
    routeParams.session,
    view,
  ]);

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
      clearGalleryFocus();
    }
  }, [clearGalleryFocus, view]);

  const studioStatus = useStudioStatus(status);

  return (
    <AppShell
      view={view}
      onNavigate={setView}
      status={
        <StatusBar
          status={status}
          diskWarning={diskWarning}
          streamState={streamState}
          counts={counts}
          queueOpen={queueOpen}
          queueButtonRef={queueButtonRef}
          queuePopoverId={queuePopoverId}
          onToggleQueue={toggleQueue}
        />
      }
      overlay={
        <>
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
          <NotificationCenter
            notifications={notifications}
            onDismiss={dismiss}
            onPause={pause}
            onResume={resume}
          />
        </>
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
        <Suspense fallback={<div className="view-loading" aria-busy="true" />}>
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
            <Suspense fallback={<div className="view-loading" aria-busy="true" />}>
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
