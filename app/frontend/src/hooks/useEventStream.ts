import { useEffect, useRef, useState } from "react";

import { parseApiJson } from "../lib/api";
import type {
  ImagesEvent,
  JobCounts,
  JobEvent,
  ServiceStatus,
  StreamState,
} from "../types/api";

const STREAM_PATH = "/v1/events";
const MIN_RETRY_MS = 1_000;
const MAX_RETRY_MS = 20_000;

export interface EventStreamHandlers {
  onHello?: (
    status: ServiceStatus,
    resumed: boolean,
    replayComplete: boolean,
    counts?: JobCounts,
  ) => void;
  onStatus?: (status: ServiceStatus) => void;
  onJob?: (event: JobEvent) => void;
  onImages?: (event: ImagesEvent) => void;
}

export interface EventStreamResult {
  state: StreamState;
  lastEventId: number | null;
  attempts: number;
}

function parse<T>(raw: string): T | null {
  try {
    return parseApiJson(raw) as T;
  } catch {
    return null;
  }
}

/**
 * Subscribe to the server's event stream.
 *
 * The browser reconnects transient drops on its own; a fatal close (the
 * service restarting, or the stream ceiling being hit) is retried here
 * with exponential backoff. Handlers are held in a ref so a parent
 * re-render never tears the connection down.
 */
export function useEventStream(
  handlers: EventStreamHandlers,
  enabled = true,
): EventStreamResult {
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  const [state, setState] = useState<StreamState>(
    enabled ? "connecting" : "offline",
  );
  const [attempts, setAttempts] = useState(0);
  const lastEventIdRef = useRef<number | null>(null);
  const [lastEventId, setLastEventId] = useState<number | null>(null);

  useEffect(() => {
    if (!enabled || typeof EventSource === "undefined") {
      setState("offline");
      return;
    }

    let disposed = false;
    let source: EventSource | null = null;
    let retryTimer: number | undefined;
    let failures = 0;

    const connect = () => {
      if (disposed) {
        return;
      }
      const resume = lastEventIdRef.current;
      const url =
        resume === null
          ? STREAM_PATH
          : `${STREAM_PATH}?last_event_id=${resume}`;
      source = new EventSource(url);

      source.onopen = () => {
        if (disposed) {
          return;
        }
        failures = 0;
        setAttempts(0);
        setState("live");
      };

      source.onerror = () => {
        if (disposed) {
          return;
        }
        // readyState CONNECTING means the browser is retrying by itself.
        if (source?.readyState === EventSource.CONNECTING) {
          setState("reconnecting");
          return;
        }
        source?.close();
        source = null;
        failures += 1;
        setAttempts(failures);
        setState("reconnecting");
        const delay = Math.min(
          MAX_RETRY_MS,
          MIN_RETRY_MS * 2 ** Math.min(failures, 5),
        );
        retryTimer = window.setTimeout(connect, delay);
      };

      const track = (event: MessageEvent) => {
        const id = Number.parseInt(event.lastEventId, 10);
        if (Number.isFinite(id) && id > 0) {
          lastEventIdRef.current = id;
          setLastEventId(id);
        }
      };

      source.addEventListener("hello", (event) => {
        const message = event as MessageEvent<string>;
        track(message);
        const payload = parse<{
          status: ServiceStatus;
          resumed: boolean;
          last_event_id?: number;
          replay_complete?: boolean;
          counts?: JobCounts;
        }>(message.data);
        if (!payload) {
          return;
        }
        const replayComplete = payload.replay_complete !== false;
        handlersRef.current.onHello?.(
          payload.status,
          payload.resumed,
          replayComplete,
          payload.counts,
        );
      });

      source.addEventListener("status", (event) => {
        const message = event as MessageEvent<string>;
        track(message);
        const payload = parse<ServiceStatus>(message.data);
        if (payload) {
          handlersRef.current.onStatus?.(payload);
        }
      });

      source.addEventListener("jobs", (event) => {
        const message = event as MessageEvent<string>;
        track(message);
        const payload = parse<JobEvent>(message.data);
        if (payload) {
          handlersRef.current.onJob?.(payload);
        }
      });

      source.addEventListener("images", (event) => {
        const message = event as MessageEvent<string>;
        track(message);
        const payload = parse<ImagesEvent>(message.data);
        if (payload) {
          handlersRef.current.onImages?.(payload);
        }
      });
    };

    connect();

    return () => {
      disposed = true;
      if (retryTimer !== undefined) {
        window.clearTimeout(retryTimer);
      }
      source?.close();
    };
  }, [enabled]);

  return { state, lastEventId, attempts };
}
