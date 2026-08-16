import { useCallback, useEffect, useState } from "react";

import { AppShell } from "./components/AppShell";
import { ToastRegion } from "./components/ToastRegion";
import { usePolling } from "./hooks/usePolling";
import { useToasts } from "./hooks/useToasts";
import { useViewNavigation } from "./hooks/useViewNavigation";
import { api } from "./lib/api";
import type { Job } from "./types/api";
import { CreateView } from "./views/CreateView";
import { GalleryView } from "./views/GalleryView";
import { QueueView } from "./views/QueueView";

export default function App() {
  const { view, setView } = useViewNavigation();
  const { toasts, pushToast, dismissToast } = useToasts();
  const [acceptedJobs, setAcceptedJobs] = useState<Job[]>([]);
  const loadStatus = useCallback(
    (signal: AbortSignal) => api.status(signal),
    [],
  );
  const status = usePolling({
    load: loadStatus,
    intervalMs: 3_000,
  });

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "instant" });
  }, [view]);

  const handleAccepted = (job: Job) => {
    setAcceptedJobs((current) => [
      job,
      ...current.filter((item) => item.id !== job.id),
    ]);
    setView("queue");
  };

  const serviceReady =
    status.data?.ready ?? (status.error && !status.data ? false : null);

  return (
    <AppShell
      view={view}
      onNavigate={setView}
      serviceReady={serviceReady}
    >
      {view === "create" && (
        <CreateView
          status={status.data}
          statusError={status.error}
          statusLoading={status.loading}
          statusRefreshing={status.refreshing}
          onRefreshStatus={status.refresh}
          onAccepted={handleAccepted}
          onOpenGallery={() => setView("gallery")}
          onToast={pushToast}
        />
      )}
      {view === "queue" && (
        <QueueView
          acceptedJobs={acceptedJobs}
          onOpenGallery={() => setView("gallery")}
        />
      )}
      {view === "gallery" && <GalleryView onToast={pushToast} />}
      <ToastRegion toasts={toasts} onDismiss={dismissToast} />
    </AppShell>
  );
}
