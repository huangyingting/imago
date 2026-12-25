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
            <span className="notification__icon" aria-hidden="true">
              <Icon
                size={17}
                className={notice.tone === "progress" ? "spin" : undefined}
              />
            </span>
            <div className="notification__body">
              <p className="notification__message">
                <span className="notification__title">{notice.title}</span>
                {notice.description && (
                  <>
                    <span className="notification__separator" aria-hidden="true">
                      ·
                    </span>
                    <span className="notification__description">
                      {notice.description}
                    </span>
                  </>
                )}
              </p>
              {notice.action && (
                <button
                  type="button"
                  className="notification__action"
                  onClick={(event) => {
                    event.stopPropagation();
                    act?.();
                  }}
                >
                  {notice.action.label}
                </button>
              )}
            </div>
            <button
              type="button"
              className="icon-button icon-button--quiet notification__close"
              onClick={(event) => {
                event.stopPropagation();
                onDismiss(notice.id);
              }}
              aria-label={t("Dismiss notification")}
            >
              <X size={15} aria-hidden="true" />
            </button>
            <span
              key={notice.revision}
              className="notification__timer"
              aria-hidden="true"
            />
          </article>
        );
      })}
    </div>
  );
}

export const NotificationCenter = memo(NotificationCenterComponent);
