import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export type NotificationTone = "success" | "error" | "info" | "progress";

export interface NotificationAction {
  label: string;
  onSelect: () => void;
}

export interface NotificationInput {
  title: string;
  description?: string;
  tone?: NotificationTone;
  /** Stable key: a repeat notification updates in place instead of stacking. */
  key?: string;
  /** Lower-priority updates cannot replace a newer phase for the same key. */
  priority?: number;
  /** Milliseconds before auto-dismissal; 0 keeps the message until acted on. */
  duration?: number;
  action?: NotificationAction;
}

export interface NotificationRecord {
  id: number;
  key: string | null;
  title: string;
  description: string | null;
  tone: NotificationTone;
  duration: number;
  action: NotificationAction | null;
  priority: number;
  createdAt: number;
}

export interface NotificationApi {
  notify: (input: NotificationInput) => number;
  dismiss: (id: number) => void;
  pause: (id: number) => void;
  resume: (id: number) => void;
}

const MAX_VISIBLE = 3;
const DEFAULT_DURATION: Record<NotificationTone, number> = {
  success: 5_000,
  info: 5_000,
  error: 9_000,
  progress: 0,
};

/**
 * Notification store with keyed updates, a bounded stack and timers that
 * pause while the user is reading.
 */
export function useNotifications() {
  const [notifications, setNotifications] = useState<NotificationRecord[]>([]);
  const records = useRef<NotificationRecord[]>([]);
  const nextId = useRef(1);
  const timers = useRef(new Map<number, number>());
  const remaining = useRef(new Map<number, number>());
  const startedAt = useRef(new Map<number, number>());

  const commit = useCallback((next: NotificationRecord[]) => {
    records.current = next;
    setNotifications(next);
  }, []);

  const clearTimer = useCallback((id: number) => {
    const timer = timers.current.get(id);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      timers.current.delete(id);
    }
  }, []);

  const forget = useCallback(
    (id: number) => {
      clearTimer(id);
      remaining.current.delete(id);
      startedAt.current.delete(id);
    },
    [clearTimer],
  );

  const dismiss = useCallback(
    (id: number) => {
      forget(id);
      commit(records.current.filter((item) => item.id !== id));
    },
    [commit, forget],
  );

  const arm = useCallback(
    (id: number, duration: number) => {
      clearTimer(id);
      if (duration <= 0) {
        return;
      }
      remaining.current.set(id, duration);
      startedAt.current.set(id, Date.now());
      timers.current.set(
        id,
        window.setTimeout(() => dismiss(id), duration),
      );
    },
    [clearTimer, dismiss],
  );

  const notify = useCallback(
    (input: NotificationInput) => {
      const tone = input.tone ?? "info";
      const duration = input.duration ?? DEFAULT_DURATION[tone];
      const key = input.key ?? null;
      const priority = input.priority ?? 0;
      const current = records.current;
      const existing = key
        ? current.find((item) => item.key === key)
        : undefined;

      if (existing) {
        if (priority < existing.priority) {
          return existing.id;
        }
        commit(
          current.map((item) =>
            item.id === existing.id
              ? {
                  ...item,
                  title: input.title,
                  description: input.description ?? null,
                  tone,
                  duration,
                  action: input.action ?? null,
                  priority,
                }
              : item,
          ),
        );
        arm(existing.id, duration);
        return existing.id;
      }

      const id = nextId.current;
      nextId.current += 1;
      const record: NotificationRecord = {
        id,
        key,
        title: input.title,
        description: input.description ?? null,
        tone,
        duration,
        action: input.action ?? null,
        priority,
        createdAt: Date.now(),
      };
      const next = [...current, record];
      const trimmed =
        next.length > MAX_VISIBLE ? next.slice(next.length - MAX_VISIBLE) : next;
      next
        .slice(0, next.length - trimmed.length)
        .forEach((dropped) => forget(dropped.id));
      commit(trimmed);
      arm(id, duration);
      return id;
    },
    [arm, commit, forget],
  );

  const pause = useCallback(
    (id: number) => {
      const started = startedAt.current.get(id);
      const left = remaining.current.get(id);
      if (started === undefined || left === undefined) {
        return;
      }
      clearTimer(id);
      remaining.current.set(id, Math.max(0, left - (Date.now() - started)));
    },
    [clearTimer],
  );

  const resume = useCallback(
    (id: number) => {
      const left = remaining.current.get(id);
      if (left === undefined || timers.current.has(id) || left <= 0) {
        return;
      }
      arm(id, left);
    },
    [arm],
  );

  useEffect(
    () => () => {
      timers.current.forEach((timer) => window.clearTimeout(timer));
      timers.current.clear();
    },
    [],
  );

  const api = useMemo<NotificationApi>(
    () => ({ notify, dismiss, pause, resume }),
    [notify, dismiss, pause, resume],
  );

  return { notifications, ...api };
}
