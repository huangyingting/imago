import {
  CheckCircle2,
  CircleAlert,
  Info,
  LoaderCircle,
  X,
} from "lucide-react";
import { memo, type CSSProperties } from "react";

import {
  MAX_VISIBLE_NOTIFICATIONS,
  type NotificationRecord,
  type NotificationTone,
} from "../hooks/useNotifications";
import { useI18n } from "../i18n";
import { IconButton } from "./ui";

interface NotificationCenterProps {
  notifications: NotificationRecord[];
  onDismiss: (id: number) => void;
  onPause?: (id: number) => void;
  onResume?: (id: number) => void;
}

type NotificationStyle = CSSProperties & {
  "--notification-duration": string;
};

const ICONS: Record<NotificationTone, typeof Info> = {
  success: CheckCircle2,
  error: CircleAlert,
  info: Info,
  progress: LoaderCircle,
};

function NotificationCenterComponent({
  notifications,
  onDismiss,
  onPause,
  onResume,
}: NotificationCenterProps) {
  const { t } = useI18n();
  if (notifications.length === 0) {
    return null;
  }

  return (
    <div
      className="notification-stack"
      role="region"
      aria-label={t("Notifications")}
      aria-live="polite"
    >
      {notifications.slice(-MAX_VISIBLE_NOTIFICATIONS).map((notice) => {
        const Icon = ICONS[notice.tone];
        const act = notice.action
          ? () => {
              notice.action?.onSelect();
              onDismiss(notice.id);
            }
          : null;
        const style: NotificationStyle = {
          "--notification-duration": `${notice.duration}ms`,
        };
        return (
          <article
            className={`notification notification--${notice.tone} ${
              act ? "is-actionable" : ""
            } ${notice.closing ? "is-collapsing" : ""}`}
            key={notice.id}
            role={notice.tone === "error" ? "alert" : "status"}
            style={style}
            onMouseEnter={() => onPause?.(notice.id)}
            onMouseLeave={() => onResume?.(notice.id)}
            onFocus={() => onPause?.(notice.id)}
            onBlur={(event) => {
              if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
                onResume?.(notice.id);
              }
            }}
            // The whole card is a click target so the message itself acts on
            // the thing it announces; the button below keeps the keyboard path.
            onClick={act ?? undefined}
          >
            <span className="notification__icon size-7 grid place-items-center flex-none rounded-sm" aria-hidden="true">
              <Icon
                size={17}
                className={notice.tone === "progress" ? "spin" : undefined}
              />
            </span>
            <div className="notification__body flex items-baseline gap-2 min-w-0 max-w-[278px] overflow-hidden">
              <p className="notification__message">
                <span className="notification__title text-sm font-semibold tracking-[-0.01em]">{notice.title}</span>
                {notice.description && (
                  <>
                    <span className="mx-[0.45em] text-muted" aria-hidden="true">
                      ·
                    </span>
                    <span className="notification__description text-muted text-xs">
                      {notice.description}
                    </span>
                  </>
                )}
              </p>
              {notice.action && (
                <button
                  type="button"
                  className="notification__action truncate flex-none max-w-24 p-0 bg-transparent border-0 text-accent text-xs font-semibold cursor-pointer hover:underline"
                  onClick={(event) => {
                    event.stopPropagation();
                    act?.();
                  }}
                >
                  {notice.action.label}
                </button>
              )}
            </div>
            <IconButton
              variant="quiet"
              className="notification__close size-[26px] flex-none"
              onClick={(event) => {
                event.stopPropagation();
                onDismiss(notice.id);
              }}
              label={t("Dismiss notification")}
              tooltip={false}
            >
              <X size={15} aria-hidden="true" />
            </IconButton>
            <span
              key={notice.revision}
              className="notification__timer origin-left absolute left-0 bottom-0 h-0.5 w-full opacity-50"
              aria-hidden="true"
            />
          </article>
        );
      })}
    </div>
  );
}

export const NotificationCenter = memo(NotificationCenterComponent);
