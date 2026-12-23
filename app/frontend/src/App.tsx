import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import { AppShell } from "./components/AppShell";
import { NotificationCenter } from "./components/NotificationCenter";
import { QueuePanel } from "./components/QueuePanel";
import { SideDrawer } from "./components/SideDrawer";
import { StatusBar } from "./components/StatusBar";
import { ViewLoadBoundary } from "./components/ViewLoadBoundary";
import { useEventStream } from "./hooks/useEventStream";
import { useNotifications } from "./hooks/useNotifications";
import { usePolling } from "./hooks/usePolling";
import { useStudioDraft } from "./hooks/useStudioDraft";
import { useViewNavigation } from "./hooks/useViewNavigation";
import { useI18n } from "./i18n";
import { api } from "./lib/api";
import { reconcileRecentJobs, rememberJob } from "./lib/jobs";
import type {
  GenerationRemix,
  PendingGenerationRemix,
} from "./lib/generation";
import type {
  ImagesEvent,
  Job,
  JobCounts,
  JobEvent,
  ServiceStatus,
} from "./types/api";
import { CreateView } from "./views/CreateView";
import type { ComparisonFocus } from "./views/CompareView";
import type { GalleryFocus, GalleryUpdate } from "./views/GalleryView";

const FALLBACK_POLL_MS = 5_000;

// The Studio is the landing view; Gallery and Compare are large and load on
// demand, then prefetch while the browser is idle so switching stays instant.
const loadGalleryView = () => import("./views/GalleryView");
const loadCompareView = () => import("./views/CompareView");
const GalleryView = lazy(() =>
  loadGalleryView().then((module) => ({ default: module.GalleryView })),
);
const CompareView = lazy(() =>
  loadCompareView().then((module) => ({ default: module.CompareView })),
);

function prefetchViewsWhenIdle(): () => void {
  const prefetch = () => {
    void loadGalleryView();
    void loadCompareView();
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
  if (!previous) {
    return false;
  }
  if (previous.instance_id || next.instance_id) {
    return previous.instance_id !== next.instance_id;
  }
  return next.uptime_seconds + 30 < previous.uptime_seconds;
}

function comparisonRunId(job: Job): string | null {
  const subdir = job.request.output?.subdir ?? job.effective?.output.subdir;
  return /^comparisons\/([0-9a-f]{32})(?:\/|$)/.exec(subdir ?? "")?.[1]
    ?? null;
}

export default function App() {
  const { t } = useI18n();
  const { view, setView: navigate } = useViewNavigation();
  const { notifications, notify, dismiss } = useNotifications();
  const {
    draft: studioDraft,
    saveDraft: saveStudioDraft,
    flushDraft: flushStudioDraft,
  } = useStudioDraft(notify);
  const setView = useCallback((next: Parameters<typeof navigate>[0]) => {
    flushStudioDraft();
    navigate(next);
  }, [flushStudioDraft, navigate]);
  const [acceptedJobs, setAcceptedJobs] = useState<Job[]>([]);
  const [status, setStatus] = useState<ServiceStatus | null>(null);
  const statusRef = useRef<ServiceStatus | null>(null);
  const [counts, setCounts] = useState<JobCounts | null>(null);
  const [jobsVersion, setJobsVersion] = useState(0);
  const [queueOpen, setQueueOpen] = useState(false);
  const [queueEachPromptLine, setQueueEachPromptLine] = useState(false);
  const [galleryUpdate, setGalleryUpdate] = useState<GalleryUpdate>({
    token: 0,
    pending: false,
    preserveTail: true,
    deletedIds: [],
  });
  const [galleryFocus, setGalleryFocus] = useState<GalleryFocus | null>(null);
  const galleryFocusSequence = useRef(0);
  const [comparisonFocus, setComparisonFocus] =
    useState<ComparisonFocus | null>(null);
  const comparisonFocusSequence = useRef(0);
  const comparisonRefreshInFlight = useRef(new Set<string>());
  const comparisonRefreshPending = useRef(new Set<string>());
  const [studioRemix, setStudioRemix] =
    useState<PendingGenerationRemix | null>(null);
  const studioRemixSequence = useRef(0);

  const handleOpenGallery = useCallback(
    (outputPath?: string) => {
      setQueueOpen(false);
      setView("gallery");
      if (outputPath) {
        galleryFocusSequence.current += 1;
        setGalleryFocus({
          path: outputPath,
          token: galleryFocusSequence.current,
        });
      } else {
        setGalleryFocus(null);
      }
    },
    [setView],
  );

  const handleOpenComparison = useCallback((runId: string) => {
    comparisonFocusSequence.current += 1;
    setComparisonFocus({
      runId,
      token: comparisonFocusSequence.current,
    });
    setQueueOpen(false);
    setView("compare");
  }, [setView]);

  const handleComparisonFocusHandled = useCallback((token: number) => {
    setComparisonFocus((current) =>
      current?.token === token ? null : current,
    );
  }, []);

  const acceptStatus = useCallback((next: ServiceStatus): boolean => {
    if (serviceInstanceChanged(statusRef.current, next)) {
      window.location.reload();
      return false;
    }
    statusRef.current = next;
    setStatus(next);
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

  const handleGalleryFocusHandled = useCallback((token: number) => {
    setGalleryFocus((current) =>
      current?.token === token ? null : current,
    );
  }, []);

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
      studioRemixSequence.current += 1;
      setStudioRemix({
        source: remix.source,
        values: remix.values,
        ...(remix.structureControl
          ? { structureControl: remix.structureControl }
          : {}),
        ...(remix.styleReference
          ? { styleReference: remix.styleReference }
          : {}),
        token: studioRemixSequence.current,
      });
      setView("studio");
    },
    [setView],
  );

  const handleRemixHandled = useCallback((token: number) => {
    setStudioRemix((current) =>
      current?.token === token ? null : current,
    );
  }, []);

  const handleQueueRemix = useCallback(
    (remix: GenerationRemix) => {
      setQueueOpen(false);
      handleRemix(remix);
    },
    [handleRemix],
  );

  const refreshComparisonNotification = useCallback((runId: string) => {
    if (comparisonRefreshInFlight.current.has(runId)) {
      comparisonRefreshPending.current.add(runId);
      return;
    }
    comparisonRefreshInFlight.current.add(runId);
    const refresh = async () => {
      try {
        const { run } = await api.comparison(runId);
        const { progress } = run;
        const terminal = progress.state === "succeeded"
          || progress.state === "failed";
        const statePriority = terminal
          ? 2
          : progress.state === "running"
            ? 1
            : 0;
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
      } finally {
        if (comparisonRefreshPending.current.delete(runId)) {
          void refresh();
        } else {
          comparisonRefreshInFlight.current.delete(runId);
        }
      }
    };
    void refresh();
  }, [handleOpenComparison, notify, t]);

  const handleJobEvent = useCallback(
    (event: JobEvent) => {
      if (event.counts) {
        setCounts(event.counts);
      }
      const job = event.job;
      if (event.event === "cleared") {
        setAcceptedJobs((current) => current.filter((item) => item.state !== "queued"));
        setJobsVersion((version) => version + 1);
        for (const runId of event.comparison_ids ?? []) {
          refreshComparisonNotification(runId);
        }
        return;
      }
      if (!job || event.event === "cancelled") {
        if (job) {
          setAcceptedJobs((current) => current.filter((item) => item.id !== job.id));
          const runId = comparisonRunId(job);
          if (runId) {
            refreshComparisonNotification(runId);
          }
        }
        setJobsVersion((version) => version + 1);
        return;
      }
      setAcceptedJobs((current) => rememberJob(current, job));
      const runId = comparisonRunId(job);
      if (runId) {
        refreshComparisonNotification(runId);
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
    [handleOpenGallery, notify, refreshComparisonNotification, t],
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

  const storage = usePolling({load: loadStatus, intervalMs: 60_000});
  useEffect(() => {
    if (storage.data?.storage) setStatus((current) => current ? {...current, storage: storage.data!.storage} : current);
  }, [storage.data]);

  useEffect(() => prefetchViewsWhenIdle(), []);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "instant" });
  }, [view]);

  useEffect(() => {
    if (view !== "gallery") {
      setGalleryFocus(null);
    }
  }, [view]);

  // Submitting already raises a notification, so the drawer stays under the
  // reader's control instead of covering the composer they just used.
  const handleAccepted = useCallback((job: Job) => {
    setAcceptedJobs((current) => rememberJob(current, job));
  }, []);

  const handleJobsLoaded = useCallback((jobs: Job[]) => {
    setAcceptedJobs((current) => reconcileRecentJobs(current, jobs));
  }, []);

  const statusError = streamLive ? null : fallback.error;

  return (
    <AppShell
      view={view}
      onNavigate={setView}
      status={
        <StatusBar
          status={status}
          streamState={stream.state}
          counts={counts}
          queueOpen={queueOpen}
          onToggleQueue={() => setQueueOpen((open) => !open)}
        />
      }
      overlay={
        <SideDrawer
          open={queueOpen}
          eyebrow={t("Live")}
          title={t("Queue")}
          onClose={() => setQueueOpen(false)}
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
        </SideDrawer>
      }
    >
      {view === "studio" && (
        <CreateView
          key={studioRemixSequence.current}
          draft={studioDraft}
          onDraftChange={saveStudioDraft}
          onDraftFlush={flushStudioDraft}
          status={status}
          statusError={statusError}
          remix={studioRemix}
          onRemixHandled={handleRemixHandled}
          onAccepted={handleAccepted}
          onNotify={notify}
          queueEachLine={queueEachPromptLine}
          onQueueEachLineChange={setQueueEachPromptLine}
        />
      )}
      <ViewLoadBoundary key={view}>
        <Suspense fallback={<div className="view-loading" aria-busy="true" />}>
          {view === "gallery" && (
            <GalleryView
              update={galleryUpdate}
              onUpdateHandled={handleGalleryUpdateHandled}
              focus={galleryFocus}
              onFocusHandled={handleGalleryFocusHandled}
              onRemix={handleRemix}
              onNotify={notify}
            />
          )}
          {view === "compare" && (
            <CompareView
              onNotify={notify}
              focus={comparisonFocus}
              onFocusHandled={handleComparisonFocusHandled}
            />
          )}
        </Suspense>
      </ViewLoadBoundary>
      <NotificationCenter
        notifications={notifications}
        onDismiss={dismiss}
      />
    </AppShell>
  );
}
