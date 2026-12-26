import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";

import { isActiveRunStatus, runCompletedCount } from "../features/workflows/domain";
import { useI18n } from "../i18n";
import { api, clearDefaultsSnapshot } from "../lib/api";
import { mergeServiceStatus } from "../lib/decoders";
import { reconcileRecentJobs, rememberJob } from "../lib/jobs";
import { useServiceStatusQuery } from "../lib/queries";
import { queryKeys } from "../lib/queryKeys";
import type {
  ImagesEvent,
  Job,
  JobCounts,
  JobEvent,
  ServiceStatus,
  StreamState,
} from "../types/api";
import type { GalleryUpdate } from "../types/workspace";
import { useCoalescedRefresh } from "./useCoalescedRefresh";
import type { NotificationInput } from "./useNotifications";
import { useEventStream } from "./useEventStream";

const FALLBACK_POLL_MS = 5_000;

export function serviceInstanceChanged(
  previous: ServiceStatus | null,
  next: ServiceStatus,
): boolean {
  return previous !== null && previous.instance_id !== next.instance_id;
}

export interface ScopedChange {
  version: number;
  id: string | null;
}

export interface EventStreamBridgeOptions {
  notify: (input: NotificationInput) => void;
  onOpenGallery: (outputPath?: string) => void;
  onOpenChatEdit: (target: { imageId?: string; sessionId?: string }) => void;
  onOpenComparison: (runId: string) => void;
  onOpenWorkflow: (runId: string) => void;
}

export interface EventStreamBridgeResult {
  status: ServiceStatus | null;
  statusError: Error | null;
  streamState: StreamState;
  streamLive: boolean;
  counts: JobCounts | null;
  acceptedJobs: Job[];
  jobsVersion: number;
  workflowsChange: ScopedChange;
  editSessionsChange: ScopedChange;
  comparisonsChange: ScopedChange;
  galleryUpdate: GalleryUpdate;
  handleGalleryUpdateHandled: (token: number) => void;
  handleAccepted: (job: Job) => void;
  handleJobsLoaded: (jobs: Job[]) => void;
}

/**
 * Single root SSE -> TanStack Query bridge.
 *
 * Consumes `/v1/events` once, writes pushed service status directly into the
 * TanStack Query cache, invalidates targeted query families on job/image
 * transitions, falls back to TanStack Query polling only while SSE is offline,
 * and emits progress/completion notifications.
 */
export function useEventStreamBridge({
  notify,
  onOpenGallery,
  onOpenChatEdit,
  onOpenComparison,
  onOpenWorkflow,
}: EventStreamBridgeOptions): EventStreamBridgeResult {
  const { t } = useI18n();
  const queryClient = useQueryClient();

  const [acceptedJobs, setAcceptedJobs] = useState<Job[]>([]);
  const [status, setStatus] = useState<ServiceStatus | null>(null);
  const statusRef = useRef<ServiceStatus | null>(null);
  const [counts, setCounts] = useState<JobCounts | null>(null);
  const [jobsVersion, setJobsVersion] = useState(0);
  const [workflowsChange, setWorkflowsChange] = useState<ScopedChange>({
    version: 0,
    id: null,
  });
  const [editSessionsChange, setEditSessionsChange] = useState<ScopedChange>({
    version: 0,
    id: null,
  });
  const [comparisonsChange, setComparisonsChange] = useState<ScopedChange>({
    version: 0,
    id: null,
  });
  const [galleryUpdate, setGalleryUpdate] = useState<GalleryUpdate>({
    token: 0,
    pending: false,
    preserveTail: true,
    deletedIds: [],
  });

  const acceptStatus = useCallback(
    (next: ServiceStatus): boolean => {
      if (serviceInstanceChanged(statusRef.current, next)) {
        clearDefaultsSnapshot();
        window.location.reload();
        return false;
      }
      const merged = mergeServiceStatus(statusRef.current, next);
      statusRef.current = merged;
      setStatus(merged);
      queryClient.setQueryData(queryKeys.status(), merged);
      return true;
    },
    [queryClient],
  );

  const handleStatus = useCallback(
    (next: ServiceStatus) => {
      acceptStatus(next);
    },
    [acceptStatus],
  );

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
        void queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all() });
        void queryClient.invalidateQueries({ queryKey: queryKeys.images.all() });
        void queryClient.invalidateQueries({ queryKey: queryKeys.workflows.all() });
        void queryClient.invalidateQueries({ queryKey: queryKeys.editSessions.all() });
        void queryClient.invalidateQueries({ queryKey: queryKeys.comparisons.all() });
      }
    },
    [acceptStatus, queryClient],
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

  const refreshComparisonNotification = useCoalescedRefresh(async (runId: string) => {
    try {
      const { run } = await api.comparison(runId);
      const { progress } = run;
      const terminal = progress.state === "succeeded" || progress.state === "failed";
      const statePriority = terminal ? 2 : progress.state === "running" ? 1 : 0;
      notify({
        key: `comparison:${runId}`,
        priority: progress.completed * 4 + statePriority,
        tone:
          progress.state === "succeeded"
            ? "success"
            : progress.state === "failed"
              ? "error"
              : "progress",
        title:
          progress.state === "succeeded"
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
          onSelect: () => onOpenComparison(runId),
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
      const statePriority = !isActiveRunStatus(runStatus)
        ? 2
        : runStatus === "running"
          ? 1
          : 0;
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
          onSelect: () => onOpenWorkflow(runId),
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
      void queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all() });

      const job = event.job;
      const scope = event.scope ?? null;

      if (event.event === "cleared") {
        setAcceptedJobs((current) => current.filter((item) => item.state !== "queued"));
        setJobsVersion((version) => version + 1);
        if (event.workflow_run_ids?.length) {
          const onlyId =
            event.workflow_run_ids.length === 1 ? event.workflow_run_ids[0] : null;
          setWorkflowsChange((prev) => ({ version: prev.version + 1, id: onlyId }));
          void queryClient.invalidateQueries({ queryKey: queryKeys.workflows.all() });
          for (const wfRunId of event.workflow_run_ids) {
            refreshWorkflowNotification(wfRunId);
          }
        }
        if (event.edit_session_ids?.length) {
          const onlyId =
            event.edit_session_ids.length === 1 ? event.edit_session_ids[0] : null;
          setEditSessionsChange((prev) => ({ version: prev.version + 1, id: onlyId }));
          void queryClient.invalidateQueries({ queryKey: queryKeys.editSessions.all() });
        }
        if (event.comparison_ids?.length) {
          const onlyId =
            event.comparison_ids.length === 1 ? event.comparison_ids[0] : null;
          setComparisonsChange((prev) => ({ version: prev.version + 1, id: onlyId }));
          void queryClient.invalidateQueries({ queryKey: queryKeys.comparisons.all() });
          for (const runId of event.comparison_ids) {
            refreshComparisonNotification(runId);
          }
        }
        return;
      }

      if (!job || event.event === "cancelled") {
        if (job) {
          setAcceptedJobs((current) => current.filter((item) => item.id !== job.id));
          if (scope?.kind === "comparison") {
            setComparisonsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
            void queryClient.invalidateQueries({
              queryKey: queryKeys.comparisons.detail(scope.id),
            });
            void queryClient.invalidateQueries({ queryKey: queryKeys.comparisons.list() });
            refreshComparisonNotification(scope.id);
          } else if (scope?.kind === "workflow") {
            setWorkflowsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
            void queryClient.invalidateQueries({
              queryKey: queryKeys.workflows.run(scope.id),
            });
            void queryClient.invalidateQueries({ queryKey: queryKeys.workflows.runs() });
            refreshWorkflowNotification(scope.id);
          } else if (scope?.kind === "edit") {
            setEditSessionsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
            void queryClient.invalidateQueries({
              queryKey: queryKeys.editSessions.detail(scope.id),
            });
            void queryClient.invalidateQueries({
              queryKey: queryKeys.editSessions.list(),
            });
          }
        }
        setJobsVersion((version) => version + 1);
        return;
      }

      setAcceptedJobs((current) => rememberJob(current, job));

      if (scope?.kind === "comparison") {
        setComparisonsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
        void queryClient.invalidateQueries({
          queryKey: queryKeys.comparisons.detail(scope.id),
        });
        void queryClient.invalidateQueries({ queryKey: queryKeys.comparisons.list() });
        refreshComparisonNotification(scope.id);
        return;
      }

      if (scope?.kind === "workflow") {
        setWorkflowsChange((prev) => ({ version: prev.version + 1, id: scope.id }));
        void queryClient.invalidateQueries({
          queryKey: queryKeys.workflows.run(scope.id),
        });
        void queryClient.invalidateQueries({ queryKey: queryKeys.workflows.runs() });
        refreshWorkflowNotification(scope.id);
        return;
      }

      if (scope?.kind === "edit") {
        const sessionId = scope.id;
        setEditSessionsChange((prev) => ({ version: prev.version + 1, id: sessionId }));
        void queryClient.invalidateQueries({
          queryKey: queryKeys.editSessions.detail(sessionId),
        });
        void queryClient.invalidateQueries({ queryKey: queryKeys.editSessions.list() });
        const notificationKey = `edit:${job.id}`;
        if (event.event === "succeeded") {
          notify({
            key: notificationKey,
            priority: 2,
            tone: "success",
            title: job.request.draft ? t("Edit turn ready") : t("4K edit ready"),
            action: {
              label: t("Open edit"),
              onSelect: () => onOpenChatEdit({ sessionId }),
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
              onSelect: () => onOpenChatEdit({ sessionId }),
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
            label: output ? t("View image") : t("Open gallery"),
            onSelect: () => onOpenGallery(output ?? undefined),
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
      notify,
      onOpenChatEdit,
      onOpenGallery,
      queryClient,
      refreshComparisonNotification,
      refreshWorkflowNotification,
      t,
    ],
  );

  const handleImages = useCallback(
    (event: ImagesEvent) => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.images.all() });
      setGalleryUpdate((current) => ({
        token: current.token + 1,
        pending: true,
        preserveTail: current.preserveTail,
        deletedIds: [...new Set([...current.deletedIds, ...(event.deleted ?? [])])],
      }));
    },
    [queryClient],
  );

  const stream = useEventStream({
    onHello: handleHello,
    onStatus: handleStatus,
    onJob: handleJobEvent,
    onImages: handleImages,
  });

  const streamLive = stream.state === "live";
  const statusFallback = useServiceStatusQuery(streamLive, FALLBACK_POLL_MS);

  useEffect(() => {
    if (statusFallback.data && statusFallback.data !== statusRef.current) {
      acceptStatus(statusFallback.data);
    }
  }, [acceptStatus, statusFallback.data]);

  const handleAccepted = useCallback((job: Job) => {
    setAcceptedJobs((current) => rememberJob(current, job));
  }, []);

  const handleJobsLoaded = useCallback((jobs: Job[]) => {
    setAcceptedJobs((current) => reconcileRecentJobs(current, jobs));
  }, []);

  return {
    status,
    statusError: streamLive ? null : statusFallback.error,
    streamState: stream.state,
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
  };
}
