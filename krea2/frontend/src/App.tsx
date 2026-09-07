import { useCallback, useEffect, useRef, useState } from "react";

import { AppShell } from "./components/AppShell";
import { NotificationCenter } from "./components/NotificationCenter";
import { QueuePanel } from "./components/QueuePanel";
import { SideDrawer } from "./components/SideDrawer";
import { StatusBar } from "./components/StatusBar";
import { useEventStream } from "./hooks/useEventStream";
import { useNotifications } from "./hooks/useNotifications";
import { usePolling } from "./hooks/usePolling";
import {
  FACE_TRANSFER_DRAFT_KEY,
  useStudioDraft,
} from "./hooks/useStudioDraft";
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
import {
  GalleryView,
  type GalleryFocus,
  type GalleryUpdate,
} from "./views/GalleryView";
import { LabelView } from "./views/LabelView";

const FALLBACK_POLL_MS = 5_000;

function jobLabel(job: Job): string {
  const prompt = job.request.prompt.trim();
  if (!prompt) {
    return job.id.slice(0, 8);
  }
  return prompt.length > 72 ? `${prompt.slice(0, 71)}…` : prompt;
}

export default function App() {
  const { t } = useI18n();
  const { view, setView: navigate } = useViewNavigation();
  const { notifications, notify, dismiss, pause, resume } = useNotifications();
  const {
    draft: studioDraft,
    saveDraft: saveStudioDraft,
    flushDraft: flushStudioDraft,
  } = useStudioDraft(notify);
  const {
    draft: faceTransferDraft,
    saveDraft: saveFaceTransferDraft,
    flushDraft: flushFaceTransferDraft,
  } = useStudioDraft(notify, FACE_TRANSFER_DRAFT_KEY);
  const setView = useCallback((next: Parameters<typeof navigate>[0]) => {
    flushStudioDraft();
    flushFaceTransferDraft();
    navigate(next);
  }, [flushFaceTransferDraft, flushStudioDraft, navigate]);
  const [acceptedJobs, setAcceptedJobs] = useState<Job[]>([]);
  const [status, setStatus] = useState<ServiceStatus | null>(null);
  const [counts, setCounts] = useState<JobCounts | null>(null);
  const [jobsVersion, setJobsVersion] = useState(0);
  const [queueOpen, setQueueOpen] = useState(false);
  const [galleryUpdate, setGalleryUpdate] = useState<GalleryUpdate>({
    token: 0,
    pending: false,
    preserveTail: true,
    deletedIds: [],
  });
  const [galleryFocus, setGalleryFocus] = useState<GalleryFocus | null>(null);
  const galleryFocusSequence = useRef(0);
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

  const handleStatus = useCallback((next: ServiceStatus) => {
    setStatus(next);
  }, []);

  const handleHello = useCallback(
    (
      next: ServiceStatus,
      resumed: boolean,
      replayComplete: boolean,
      nextCounts?: JobCounts,
    ) => {
      setStatus(next);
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
    [],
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
        ...remix,
        token: studioRemixSequence.current,
      });
      setView(remix.identity ? "face-transfer" : "studio");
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

  const handleJobEvent = useCallback(
    (event: JobEvent) => {
      if (event.counts) {
        setCounts(event.counts);
      }
      const job = event.job;
      if (event.event === "cleared") {
        setAcceptedJobs((current) => current.filter((item) => item.state !== "queued"));
        setJobsVersion((version) => version + 1);
        return;
      }
      if (!job || event.event === "cancelled") {
        if (job) setAcceptedJobs((current) => current.filter((item) => item.id !== job.id));
        setJobsVersion((version) => version + 1);
        return;
      }
      setAcceptedJobs((current) => rememberJob(current, job));
      const label = jobLabel(job);
      if (event.event === "running") {
        notify({
          key: `job:${job.id}`,
          tone: "progress",
          title: t("Generating"),
          description: label,
        });
        return;
      }
      if (event.event === "succeeded") {
        const output = job.result?.paths?.[0] ?? null;
        notify({
          key: `job:${job.id}`,
          tone: "success",
          title: t("Image ready"),
          description: label,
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
          key: `job:${job.id}`,
          tone: "error",
          title: t("Generation failed"),
          description: job.error ?? label,
        });
      }
    },
    [handleOpenGallery, notify, t],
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
      setStatus(fallback.data);
    }
  }, [fallback.data]);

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
        />
      )}
      {view === "face-transfer" && (
        <CreateView
          key={studioRemixSequence.current}
          mode="face-transfer"
          draft={faceTransferDraft}
          onDraftChange={saveFaceTransferDraft}
          onDraftFlush={flushFaceTransferDraft}
          status={status}
          statusError={statusError}
          remix={studioRemix}
          onRemixHandled={handleRemixHandled}
          onAccepted={handleAccepted}
          onNotify={notify}
        />
      )}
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
      {view === "label" && <LabelView onNotify={notify} />}
      <NotificationCenter
        notifications={notifications}
        onDismiss={dismiss}
        onPause={pause}
        onResume={resume}
      />
    </AppShell>
  );
}
