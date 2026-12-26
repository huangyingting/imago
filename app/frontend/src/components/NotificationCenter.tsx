import {
  CheckCircle2,
  ChevronDown,
  CircleAlert,
  Info,
  LoaderCircle,
  TriangleAlert,
  X,
} from "lucide-react";
import {
  memo,
  type CSSProperties,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";

import {
  MAX_VISIBLE_NOTIFICATIONS,
  type HeaderAlert,
  type NotificationAction,
  type NotificationRecord,
  type NotificationTone,
} from "../hooks/useNotifications";
import { useDialogOpen } from "../hooks/useOverlay";
import { useI18n } from "../i18n";
import { IconButton } from "./ui";

interface NotificationCenterProps {
  notifications: NotificationRecord[];
  /** Persistent system-level alerts (service degraded, low disk, polling fallback). */
  alerts?: HeaderAlert[];
  onDismiss: (id: number) => void;
  onPause?: (id: number) => void;
  onResume?: (id: number) => void;
}

type NotificationStyle = CSSProperties & {
  "--notification-duration": string;
};

type HeaderMessage =
  | {
      kind: "notification";
      key: string;
      notification: NotificationRecord;
      tone: NotificationTone;
      title: string;
      description: string | null;
      action: NotificationAction | null;
    }
  | {
      kind: "alert";
      key: string;
      alert: HeaderAlert;
      tone: NotificationTone;
      title: string;
      description: string | null;
      action: NotificationAction | null;
    };

const ICONS: Record<NotificationTone, typeof Info> = {
  success: CheckCircle2,
  warning: TriangleAlert,
  error: CircleAlert,
  info: Info,
  progress: LoaderCircle,
};

const TONE_SEVERITY: Record<NotificationTone, number> = {
  error: 4,
  warning: 3,
  progress: 2,
  success: 1,
  info: 1,
};

function orderMessages(
  notifications: NotificationRecord[],
  alerts: HeaderAlert[],
): HeaderMessage[] {
  // Timed notifications stay newest-first so fresh user feedback and action
  // links appear immediately; any older severe toast tints the +N toggle.
  const timed: HeaderMessage[] = [...notifications.slice(-MAX_VISIBLE_NOTIFICATIONS)]
    .reverse()
    .map((notification) => ({
      kind: "notification",
      key: `n:${notification.id}`,
      notification,
      tone: notification.tone,
      title: notification.title,
      description: notification.description,
      action: notification.action,
    }));

  const persistent: HeaderMessage[] = [...alerts]
    .map((alert, index) => ({ alert, index }))
    .sort((a, b) => {
      const severityDiff =
        TONE_SEVERITY[b.alert.tone] - TONE_SEVERITY[a.alert.tone];
      return severityDiff !== 0 ? severityDiff : a.index - b.index;
    })
    .map(({ alert }) => ({
      kind: "alert",
      key: `a:${alert.id}`,
      alert,
      tone: alert.tone,
      title: alert.title,
      description: alert.description ?? null,
      action: alert.action ?? null,
    }));

  return [...timed, ...persistent];
}

function NotificationCenterComponent({
  notifications,
  alerts = [],
  onDismiss,
  onPause,
  onResume,
}: NotificationCenterProps) {
  const { t } = useI18n();
  const dialogIsOpen = useDialogOpen();
  const [trayOpen, setTrayOpen] = useState(false);
  const stackRef = useRef<HTMLDivElement>(null);
  const pausedByTrayRef = useRef<Set<number>>(new Set());
  const trayId = useId();

  const headerMessages = useMemo(
    () => orderMessages(notifications, alerts),
    [alerts, notifications],
  );
  const floatingMessages = useMemo(
    () => orderMessages(notifications, []),
    [notifications],
  );

  const visibleMessages = dialogIsOpen ? floatingMessages : headerMessages;
  const primary = visibleMessages[0] ?? null;
  const overflow = visibleMessages.slice(1);
  const overflowCount = overflow.length;

  useEffect(() => {
    if (overflowCount === 0 && trayOpen) {
      setTrayOpen(false);
    }
  }, [overflowCount, trayOpen]);

  useEffect(() => {
    if (!trayOpen) {
      if (pausedByTrayRef.current.size > 0) {
        pausedByTrayRef.current.forEach((id) => onResume?.(id));
        pausedByTrayRef.current.clear();
      }
      return;
    }
    const activeIds = new Set(notifications.map((item) => item.id));
    activeIds.forEach((id) => {
      if (!pausedByTrayRef.current.has(id)) {
        pausedByTrayRef.current.add(id);
        onPause?.(id);
      }
    });
    pausedByTrayRef.current.forEach((id) => {
      if (!activeIds.has(id)) {
        pausedByTrayRef.current.delete(id);
      }
    });
  }, [notifications, onPause, onResume, trayOpen]);

  useEffect(() => {
    return () => {
      pausedByTrayRef.current.forEach((id) => onResume?.(id));
      pausedByTrayRef.current.clear();
    };
  }, [onResume]);

  useEffect(() => {
    if (!trayOpen) return undefined;
    const handlePointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (target instanceof Node && stackRef.current?.contains(target)) {
        return;
      }
      setTrayOpen(false);
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented && !event.isComposing) {
        event.preventDefault();
        event.stopPropagation();
        setTrayOpen(false);
      }
    };
    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [trayOpen]);

  if (!primary) {
    return null;
  }

  const renderCard = (item: HeaderMessage, inTray: boolean) => {
    const Icon = ICONS[item.tone];
    const timed = item.kind === "notification" ? item.notification : null;
    const act = item.action
      ? () => {
          item.action?.onSelect();
          if (timed) {
            onDismiss(timed.id);
          }
          if (inTray) {
            setTrayOpen(false);
          }
        }
      : null;
    const style: NotificationStyle | undefined = timed
      ? { "--notification-duration": `${timed.duration}ms` }
      : undefined;
    const fullText = item.description
      ? `${item.title} — ${item.description}`
      : item.title;

    return (
      <article
        className={`notification notification--${item.tone} ${
          act ? "is-actionable" : ""
        } ${timed?.closing ? "is-collapsing" : ""} ${
          inTray ? "notification--tray" : ""
        }`.trim()}
        key={item.key}
        role={item.tone === "error" ? "alert" : "status"}
        style={style}
        onMouseEnter={timed ? () => onPause?.(timed.id) : undefined}
        onMouseLeave={
          timed && !trayOpen ? () => onResume?.(timed.id) : undefined
        }
        onFocus={timed ? () => onPause?.(timed.id) : undefined}
        onBlur={
          timed && !trayOpen
            ? (event) => {
                if (
                  !event.currentTarget.contains(
                    event.relatedTarget as Node | null,
                  )
                ) {
                  onResume?.(timed.id);
                }
              }
            : undefined
        }
        // The whole card is a click target so the message itself acts on
        // the thing it announces; the button below keeps the keyboard path.
        onClick={act ?? undefined}
      >
        <span
          className={`notification__icon size-[18px] grid place-items-center flex-none ${
            inTray ? "mt-0.5" : ""
          }`.trim()}
          aria-hidden="true"
        >
          <Icon
            size={14}
            className={item.tone === "progress" ? "spin" : undefined}
          />
        </span>
        <div className="notification__body flex items-baseline gap-2 min-w-0 overflow-hidden">
          <p className="notification__message" title={fullText}>
            <span className="notification__title text-xs font-semibold tracking-[-0.01em]">
              {item.title}
            </span>
            {item.description && (
              <>
                <span className="mx-[0.4em] text-muted" aria-hidden="true">
                  ·
                </span>
                <span className="notification__description text-muted text-xs">
                  {item.description}
                </span>
              </>
            )}
          </p>
          {item.action && (
            <button
              type="button"
              className="notification__action truncate flex-none max-w-24 p-0 bg-transparent border-0 text-accent text-xs font-semibold cursor-pointer hover:underline"
              onClick={(event) => {
                event.stopPropagation();
                act?.();
              }}
            >
              {item.action.label}
            </button>
          )}
        </div>
        {timed && (
          <IconButton
            variant="quiet"
            className="notification__close size-[20px] flex-none"
            onClick={(event) => {
              event.stopPropagation();
              onDismiss(timed.id);
            }}
            label={t("Dismiss notification")}
            tooltip={false}
          >
            <X size={13} aria-hidden="true" />
          </IconButton>
        )}
        {timed && !inTray && (
          <span
            key={timed.revision}
            className="notification__timer origin-left absolute left-0 bottom-0 h-[1.5px] w-full opacity-40"
            aria-hidden="true"
          />
        )}
      </article>
    );
  };

  const overflowTone = overflow.some((item) => item.tone === "error")
    ? "is-error"
    : overflow.some((item) => item.tone === "warning")
      ? "is-warning"
      : "";

  const content = (
    <div
      ref={stackRef}
      className={`notification-stack ${
        dialogIsOpen ? "notification-stack--floating" : ""
      }`.trim()}
      role="region"
      aria-label={t("Notifications")}
      aria-live="polite"
    >
      <div className="notification-stack__bar flex items-center gap-1.5 min-w-0 max-w-full">
        {renderCard(primary, false)}
        {overflowCount > 0 && (
          <button
            type="button"
            className={`notification-stack__more ${overflowTone} ${
              trayOpen ? "is-open" : ""
            }`.trim()}
            aria-expanded={trayOpen}
            aria-controls={trayOpen ? trayId : undefined}
            aria-label={
              trayOpen
                ? t("Hide notifications")
                : t("Show {count} more notifications", { count: overflowCount })
            }
            onClick={() => setTrayOpen((open) => !open)}
          >
            <span>+{overflowCount}</span>
            <ChevronDown size={12} aria-hidden="true" />
          </button>
        )}
      </div>
      {trayOpen && overflowCount > 0 && (
        <div
          id={trayId}
          className="notification-stack__tray"
          role="region"
          aria-label={t("Notifications")}
        >
          {visibleMessages.map((item) => renderCard(item, true))}
        </div>
      )}
    </div>
  );

  if (dialogIsOpen && typeof document !== "undefined") {
    return createPortal(content, document.body);
  }
  return content;
}

export const NotificationCenter = memo(NotificationCenterComponent);
