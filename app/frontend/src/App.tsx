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
import { useEventStream } from "./hooks/useEventStream";
import { useNotifications } from "./hooks/useNotifications";
import { usePolling } from "./hooks/usePolling";
import { useStudioDraft } from "./hooks/useStudioDraft";
import { useOneShot } from "./hooks/useOneShot";
import { useViewNavigation } from "./hooks/useViewNavigation";
import { useStudioStatus } from "./features/studio/domain/studioStatus";
import { useI18n } from "./i18n";
import { api } from "./lib/api";
import { reconcileRecentJobs, rememberJob } from "./lib/jobs";
import type { GenerationRemix } from "./lib/generation";
import type {
  ImagesEvent,
  Job,
  JobCounts,
  JobEvent,
  ServiceStatus,
  ViewId,
} from "./types/api";
import { CreateView } from "./views/CreateView";
import type { ComparisonFocus } from "./views/CompareView";
import type { EditLaunch } from "./views/EditView";
import type { GalleryFocus, GalleryUpdate } from "./views/GalleryView";
import type { WorkflowFocus, WorkflowStagedImages } from "./views/WorkflowsView";
import { useCoalescedRefresh } from "./hooks/useCoalescedRefresh";
import { isActiveRunStatus, runCompletedCount } from "./features/workflows/domain";

const FALLBACK_POLL_MS = 5_000;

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

export function serviceInstanceChanged(
  previous: ServiceStatus | null,
  next: ServiceStatus,
): boolean {
  return previous !== null && previous.instance_id !== next.instance_id;
}

/** The comparison, workflow run or edit session a job renders for, by its output folder. */
function ownerId(job: Job, owner: "comparisons" | "workflows" | "edits"): string | null {
  const subdir = job.request.output?.subdir ?? job.effective?.output.subdir ?? "";
  const match = /^(comparisons|workflows|edits)\/([0-9a-f]{32})(?:\/|$)/.exec(subdir);
  return match?.[1] === owner ? match[2] : null;
}

export default function App() {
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
  const [acceptedJobs, setAcceptedJobs] = useState<Job[]>([]);
  const [status, setStatus] = useState<ServiceStatus | null>(null);
  const statusRef = useRef<ServiceStatus | null>(null);
  const [counts, setCounts] = useState<JobCounts | null>(null);
  const [jobsVersion, setJobsVersion] = useState(0);
  const [workflowsChange, setWorkflowsChange] = useState<{ version: number; id: string | null }>({ version: 0, id: null });
  const [editSessionsChange, setEditSessionsChange] = useState<{ version: number; id: string | null }>({ version: 0, id: null });
  const [comparisonsChange, setComparisonsChange] = useState<{ version: number; id: string | null }>({ version: 0, id: null });
  const [queueOpen, setQueueOpen] = useState(false);
  const queueButtonRef = useRef<HTMLButtonElement>(null);
  const queuePopoverId = useId();
  const [queueEachPromptLine, setQueueEachPromptLine] = useState(false);
  const [galleryUpdate, setGalleryUpdate] = useState<GalleryUpdate>({
    token: 0,
    pending: false,
    preserveTail: true,
    deletedIds: [],
  });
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

  const handleOpenComparison = useCallback((runId: string) => {
    issueComparisonFocus({ runId });
    setQueueOpen(false);
    setView("compare");
  }, [issueComparisonFocus, setView]);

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

  const acceptStatus = useCallback((next: ServiceStatus): boolean => {
    if (serviceInstanceChanged(statusRef.current, next)) {
      window.location.reload();
      return false;
    }
    const merged: ServiceStatus = {
      ...next,
      storage: next.storage ?? statusRef.current?.storage,
    };
    statusRef.current = merged;
    setStatus(merged);
    return true;
  }, []);

  const handleStatus = useCallback((next: ServiceStatus) => {
    acceptStatus(next);
  }, [acceptStatus]);

  const handleHello = useCallback(
    (
      next: ServiceStatus,
      resumed: boolean,
      replayComplete: boolean,
      nextCounts?: JobCounts,
    ) => {
      if (!acceptStatus(next)) {
        return;
      }
      if (nextCounts) {
        setCounts(nextCounts);
      }
      if (resumed && !replayComplete) {
        setAcceptedJobs([]);
        setJobsVersion((version) => version + 1);
        setGalleryUpdate((current) => ({
          ...current,
          token: current.token + 1,
          pending: true,
          preserveTail: false,
        }));
      }
    },
    [acceptStatus],
  );

  const handleGalleryUpdateHandled = useCallback((token: number) => {
    setGalleryUpdate((current) =>
      current.token === token
        ? {
            ...current,
            pending: false,
            preserveTail: true,
            deletedIds: [],
          }
        : current,
    );
  }, []);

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

  const refreshComparisonNotification = useCoalescedRefresh(async (runId: string) => {
    try {
      const { run } = await api.comparison(runId);
      const { progress } = run;
      const terminal = progress.state === "succeeded" || progress.state === "failed";
      const statePriority = terminal ? 2 : progress.state === "running" ? 1 : 0;
      notify({
        key: `comparison:${runId}`,
        priority: progress.completed * 4 + statePriority,
        tone: progress.state === "succeeded"
          ? "success"
          : progress.state === "failed"
            ? "error"
            : "progress",
        title: progress.state === "succeeded"
          ? t("Comparison ready")
          : progress.state === "failed"
            ? t("Comparison incomplete")
            : t("Generating comparison"),
        description: t("{completed} of {total} prompts rendered", {
          completed: progress.completed,
          total: progress.total,
        }),
        action: {
          label: t("Compare"),
          onSelect: () => handleOpenComparison(runId),
        },
      });
    } catch (error) {
      console.warn(`Could not refresh comparison ${runId}`, error);
    }
  });

  const refreshWorkflowNotification = useCoalescedRefresh(async (runId: string) => {
    try {
      const { run } = await api.workflowRun(runId);
      const { status: runStatus } = run;
      const completed = runCompletedCount(run);
      const statePriority = !isActiveRunStatus(runStatus) ? 2 : runStatus === "running" ? 1 : 0;
      notify({
        key: `workflow:${runId}`,
        priority: completed * 4 + statePriority,
        tone:
          runStatus === "completed"
            ? "success"
            : runStatus === "failed" || runStatus === "completed_with_errors"
              ? "error"
              : runStatus === "cancelled"
                ? "info"
                : "progress",
        title:
          runStatus === "completed"
            ? t("Workflow ready")
            : runStatus === "failed" || runStatus === "completed_with_errors"
              ? t("Workflow finished with errors")
              : runStatus === "cancelled"
                ? t("Workflow cancelled")
                : t("Running workflow"),
        description: t("{completed} of {total} shots rendered", {
          completed,
          total: run.counts.total,
        }),
        action: {
          label: t("View run"),
          onSelect: () => handleOpenWorkflow(runId),
        },
      });
    } catch (error) {
      console.warn(`Could not refresh workflow run ${runId}`, error);
    }
  });

  const handleJobEvent = useCallback(
    (event: JobEvent) => {
      if (event.counts) {
        setCounts(event.counts);
      }
      const job = event.job;
      const resolveScope = () => {
        if (event.scope) return event.scope;
        if (!job) return null;
        const comparisonId = ownerId(job, "comparisons");
        if (comparisonId) return { kind: "comparison" as const, id: comparisonId };
        const workflowId = ownerId(job, "workflows");
        if (workflowId) return { kind: "workflow" as const, id: workflowId };
        const editId = ownerId(job, "edits");
        if (editId) return { kind: "edit" as const, id: editId };
        return null;
      };
      if (event.event === "cleared") {
        setAcceptedJobs((current) => current.filter((item) => item.state !== "queued"));
        setJobsVersion((version) => version + 1);
        if (!event.workflow_run_ids || event.workflow_run_ids.length > 0) {
          const onlyId = event.workflow_run_ids?.length === 1 ? event.workflow_run_ids[0] : null;
          setWorkflowsChange((prev) => ({ version: prev.version + 1, id: onlyId }));
          for (const wfRunId of event.workflow_run_ids ?? []) {
            refreshWorkflowNotification(wfRunId);
          }
        }
        if (!event.edit_session_ids || event.edit_session_ids.length > 0) {
          const onlyId = event.edit_session_ids?.length === 1 ? event.edit_session_ids[0] : null;
          setEditSessionsChange((prev) => ({ version: prev.version + 1, id: onlyId }));
        }
        if (event.comparison_ids?.length) {
          const onlyId = event.comparison_ids.length === 1 ? event.comparison_ids[0] : null;
          setComparisonsChange((prev) => ({ version: prev.version + 1, id: onlyId }));
        }
        for (const runId of event.comparison_ids ?? []) {
          refreshComparisonNotification(runId);
        }
        return;
      }
      if (!job || event.event === "cancelled") {
        if (job) {
          setAcceptedJobs((current) => current.filter((item) => item.id !== job.id));
          const scope = resolveScope();
          if (scope?.kind === "comparison") {
            setComparisonsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
            refreshComparisonNotification(scope.id);
          } else if (scope?.kind === "workflow") {
            setWorkflowsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
            refreshWorkflowNotification(scope.id);
          } else if (scope?.kind === "edit") {
            setEditSessionsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
          }
        }
        setJobsVersion((version) => version + 1);
        return;
      }
      setAcceptedJobs((current) => rememberJob(current, job));
      const scope = resolveScope();
      if (scope?.kind === "comparison") {
        setComparisonsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
        refreshComparisonNotification(scope.id);
        return;
      }
      if (scope?.kind === "workflow") {
        setWorkflowsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
        refreshWorkflowNotification(scope.id);
        return;
      }
      if (scope?.kind === "edit") {
        const sessionId = scope.id;
        setEditSessionsChange((prev) => ({ version: prev.version + 1, id: sessionId }));
        const notificationKey = `edit:${job.id}`;
        if (event.event === "succeeded") {
          notify({
            key: notificationKey,
            priority: 2,
            tone: "success",
            title: job.request.draft ? t("Edit turn ready") : t("4K edit ready"),
            action: {
              label: t("Open edit"),
              onSelect: () => handleOpenChatEdit({ sessionId }),
            },
          });
        } else if (event.event === "failed") {
          notify({
            key: notificationKey,
            priority: 2,
            tone: "error",
            title: t("Edit turn failed"),
            description: job.error ?? undefined,
            action: {
              label: t("Open edit"),
              onSelect: () => handleOpenChatEdit({ sessionId }),
            },
          });
        }
        return;
      }
      const notificationKey = `job:${job.id}`;
      if (event.event === "running") {
        notify({
          key: notificationKey,
          priority: 1,
          tone: "progress",
          title: t("Generating"),
        });
        return;
      }
      if (event.event === "succeeded") {
        const output = job.result?.paths?.[0] ?? null;
        notify({
          key: notificationKey,
          priority: 2,
          tone: "success",
          title: t("Image ready"),
          action: {
            // The render itself is what the reader wants to see, so the
            // notification opens it rather than dropping them in the grid.
            label: output ? t("View image") : t("Open gallery"),
            onSelect: () => handleOpenGallery(output ?? undefined),
          },
        });
        return;
      }
      if (event.event === "failed") {
        notify({
          key: notificationKey,
          priority: 2,
          tone: "error",
          title: t("Generation failed"),
          description: job.error ?? undefined,
        });
      }
    },
    [
      handleOpenChatEdit,
      handleOpenGallery,
      notify,
      refreshComparisonNotification,
      refreshWorkflowNotification,
      t,
    ],
  );

  const handleImages = useCallback((event: ImagesEvent) => {
    setGalleryUpdate((current) => ({
      token: current.token + 1,
      pending: true,
      preserveTail: current.preserveTail,
      deletedIds: [
        ...new Set([...current.deletedIds, ...(event.deleted ?? [])]),
      ],
    }));
  }, []);

  const stream = useEventStream({
    onHello: handleHello,
    onStatus: handleStatus,
    onJob: handleJobEvent,
    onImages: handleImages,
  });

  // The models' translations of their labels arrive with the defaults; the
  // queue and gallery show those labels on every page.
  useEffect(() => {
    const controller = new AbortController();
    api.defaults(controller.signal).catch(() => {
      // The Studio reports configuration failures where they matter.
    });
    return () => controller.abort();
  }, []);

  const streamLive = stream.state === "live";
  const loadStatus = useCallback(
    (signal: AbortSignal) => api.status(signal),
    [],
  );
  const fallback = usePolling({
    load: loadStatus,
    intervalMs: FALLBACK_POLL_MS,
    enabled: !streamLive,
  });

  useEffect(() => {
    if (fallback.data) {
      acceptStatus(fallback.data);
    }
  }, [acceptStatus, fallback.data]);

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

  // Submitting already raises a notification, so the drawer stays under the
  // reader's control instead of covering the composer they just used.
  const handleAccepted = useCallback((job: Job) => {
    setAcceptedJobs((current) => rememberJob(current, job));
  }, []);

  const handleJobsLoaded = useCallback((jobs: Job[]) => {
    setAcceptedJobs((current) => reconcileRecentJobs(current, jobs));
  }, []);

  const statusError = streamLive ? null : fallback.error;
  const studioStatus = useStudioStatus(status);

  return (
    <AppShell
      view={view}
      onNavigate={setView}
      status={
        <StatusBar
          status={status}
          diskWarning={diskWarning}
          streamState={stream.state}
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
