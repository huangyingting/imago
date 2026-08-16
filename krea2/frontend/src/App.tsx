import { useCallback, useEffect, useState } from "react";

import { AppShell } from "./components/AppShell";
import { NotificationCenter } from "./components/NotificationCenter";
import { useEventStream } from "./hooks/useEventStream";
import { useNotifications } from "./hooks/useNotifications";
import { usePolling } from "./hooks/usePolling";
import { useViewNavigation } from "./hooks/useViewNavigation";
import { api } from "./lib/api";
import type { Job, JobCounts, JobEvent, ServiceStatus } from "./types/api";
import { CreateView } from "./views/CreateView";
import { GalleryView } from "./views/GalleryView";
import { QueueView } from "./views/QueueView";

const FALLBACK_POLL_MS = 5_000;

function jobLabel(job: Job): string {
  const prompt = job.request.prompt.trim();
  if (!prompt) {
    return job.id.slice(0, 8);
  }
  return prompt.length > 72 ? `${prompt.slice(0, 71)}…` : prompt;
}

export default function App() {
  const { view, setView } = useViewNavigation();
  const { notifications, notify, dismiss, pause, resume } = useNotifications();
  const [acceptedJobs, setAcceptedJobs] = useState<Job[]>([]);
  const [status, setStatus] = useState<ServiceStatus | null>(null);
  const [counts, setCounts] = useState<JobCounts | null>(null);
  const [jobsVersion, setJobsVersion] = useState(0);
  const [galleryVersion, setGalleryVersion] = useState(0);

  const handleStatus = useCallback((next: ServiceStatus) => {
    setStatus(next);
  }, []);

  const handleJobEvent = useCallback(
    (event: JobEvent) => {
      setJobsVersion((version) => version + 1);
      if (event.counts) {
        setCounts(event.counts);
      }
      const label = jobLabel(event.job);
      if (event.event === "running") {
        notify({
          key: `job:${event.job.id}`,
          tone: "progress",
          title: "Generating",
          description: label,
        });
        return;
      }
      if (event.event === "succeeded") {
        notify({
          key: `job:${event.job.id}`,
          tone: "success",
          title: "Image ready",
          description: label,
          action: {
            label: "Open gallery",
            onSelect: () => setView("gallery"),
          },
        });
        return;
      }
      if (event.event === "failed") {
        notify({
          key: `job:${event.job.id}`,
          tone: "error",
          title: "Generation failed",
          description: event.job.error ?? label,
        });
      }
    },
    [notify, setView],
  );

  const handleImages = useCallback(() => {
    setGalleryVersion((version) => version + 1);
  }, []);

  const stream = useEventStream({
    onHello: handleStatus,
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

  const handleAccepted = (job: Job) => {
    setAcceptedJobs((current) => [
      job,
      ...current.filter((item) => item.id !== job.id),
    ]);
    setJobsVersion((version) => version + 1);
    setView("queue");
  };

  const statusError = streamLive ? null : fallback.error;
  const serviceReady = status?.ready ?? (statusError ? false : null);

  return (
    <AppShell
      view={view}
      onNavigate={setView}
      serviceReady={serviceReady}
      status={status}
      streamState={stream.state}
      counts={counts}
    >
      {view === "create" && (
        <CreateView
          status={status}
          statusError={statusError}
          onAccepted={handleAccepted}
          onNotify={notify}
        />
      )}
      {view === "queue" && (
        <QueueView
          acceptedJobs={acceptedJobs}
          revision={jobsVersion}
          live={streamLive}
          status={status}
          onOpenGallery={() => setView("gallery")}
        />
      )}
      {view === "gallery" && (
        <GalleryView revision={galleryVersion} onNotify={notify} />
      )}
      <NotificationCenter
        notifications={notifications}
        onDismiss={dismiss}
        onPause={pause}
        onResume={resume}
      />
    </AppShell>
  );
}
