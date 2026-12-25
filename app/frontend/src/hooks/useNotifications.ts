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
  /** Stable key used to reject stale lower-priority phase updates. */
  key?: string;
  /** Lower-priority updates cannot replace a newer phase for the same key. */
  priority?: number;
  /** Milliseconds before auto-dismissal; non-positive values use the tone default. */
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
  closing: boolean;
}

export interface NotificationApi {
  notify: (input: NotificationInput) => number;
  dismiss: (id: number) => void;
  pause: (id: number) => void;
  resume: (id: number) => void;
}

const DEFAULT_DURATION: Record<NotificationTone, number> = {
  success: 5_000,
  info: 5_000,
  error: 9_000,
  progress: 8_000,
};
export const MAX_VISIBLE_NOTIFICATIONS = 3;
export const NOTIFICATION_COLLAPSE_MS = 650;

interface NotificationTimers {
  collapse: number | null;
  dismiss: number | null;
  remainingMs: number;
  startedAt: number;
  paused: boolean;
}

/**
 * Timed notification stack holding up to three concurrent toasts.
 * Keyed updates replace their matching item in-place and retain priority
 * ordering for asynchronous job phases; hovering or focusing a toast pauses
 * its auto-dismiss timer.
 */
export function useNotifications() {
  const [notifications, setNotifications] = useState<NotificationRecord[]>([]);
  const records = useRef<NotificationRecord[]>([]);
  const nextId = useRef(1);
  const timers = useRef(new Map<number, NotificationTimers>());
  const keyedPhases = useRef(new Map<string, { id: number; priority: number }>());

  const commit = useCallback((next: NotificationRecord[]) => {
    records.current = next;
    setNotifications(next);
  }, []);

  const clearTimer = useCallback((id: number) => {
    const timer = timers.current.get(id);
    if (timer) {
      if (timer.collapse !== null) window.clearTimeout(timer.collapse);
      if (timer.dismiss !== null) window.clearTimeout(timer.dismiss);
      timers.current.delete(id);
    }
  }, []);

  const forget = useCallback(
    (id: number) => {
      clearTimer(id);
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
      const collapseDelay = Math.max(0, duration - NOTIFICATION_COLLAPSE_MS);
      timers.current.set(id, {
        collapse: window.setTimeout(() => {
          commit(
            records.current.map((item) =>
              item.id === id ? { ...item, closing: true } : item,
            ),
          );
        }, collapseDelay),
        dismiss: window.setTimeout(() => dismiss(id), duration),
        remainingMs: duration,
        startedAt: Date.now(),
        paused: false,
      });
    },
    [clearTimer, commit, dismiss],
  );

  const pause = useCallback(
    (id: number) => {
      const timer = timers.current.get(id);
      if (!timer || timer.paused) {
        return;
      }
      if (timer.collapse !== null) window.clearTimeout(timer.collapse);
      if (timer.dismiss !== null) window.clearTimeout(timer.dismiss);
      const elapsed = Math.max(0, Date.now() - timer.startedAt);
      const remainingMs = Math.max(
        NOTIFICATION_COLLAPSE_MS + 250,
        timer.remainingMs - elapsed,
      );
      timers.current.set(id, {
        collapse: null,
        dismiss: null,
        remainingMs,
        startedAt: Date.now(),
        paused: true,
      });
      if (records.current.some((item) => item.id === id && item.closing)) {
        commit(
          records.current.map((item) =>
            item.id === id ? { ...item, closing: false } : item,
          ),
        );
      }
    },
    [commit],
  );

  const resume = useCallback(
    (id: number) => {
      const timer = timers.current.get(id);
      if (!timer || !timer.paused) {
        return;
      }
      arm(id, timer.remainingMs);
    },
    [arm],
  );

  const notify = useCallback(
    (input: NotificationInput) => {
      const tone = input.tone ?? "info";
      const duration =
        input.duration && input.duration > 0
          ? input.duration
          : DEFAULT_DURATION[tone];
      const key = input.key ?? null;
      const priority = input.priority ?? 0;
      const current = records.current;
      const existingPhase = key ? keyedPhases.current.get(key) : undefined;

      if (existingPhase && priority < existingPhase.priority) {
        return existingPhase.id;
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
        closing: false,
      };
      if (key) {
        keyedPhases.current.delete(key);
        keyedPhases.current.set(key, { id, priority });
        if (keyedPhases.current.size > 500) {
          const oldest = keyedPhases.current.keys().next().value;
          if (oldest !== undefined) keyedPhases.current.delete(oldest);
        }
      }

      const withoutMatchingKey = key
        ? current.filter((item) => {
            if (item.key === key) {
              forget(item.id);
              return false;
            }
            return true;
          })
        : current;

      const nextList = [...withoutMatchingKey, record];
      while (nextList.length > MAX_VISIBLE_NOTIFICATIONS) {
        const evicted = nextList.shift();
        if (evicted) {
          forget(evicted.id);
        }
      }

      commit(nextList);
      arm(id, duration);
      return id;
    },
    [arm, commit, forget],
  );

  useEffect(
    () => () => {
      timers.current.forEach((timer) => {
        if (timer.collapse !== null) window.clearTimeout(timer.collapse);
        if (timer.dismiss !== null) window.clearTimeout(timer.dismiss);
      });
      timers.current.clear();
      keyedPhases.current.clear();
    },
    [],
  );

  const api = useMemo<NotificationApi>(
    () => ({ notify, dismiss, pause, resume }),
    [notify, dismiss, pause, resume],
  );

  return { notifications, ...api };
}
