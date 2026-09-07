import {
  CheckCircle2,
  CircleAlert,
  Info,
  LoaderCircle,
  X,
} from "lucide-react";
import { memo } from "react";

import type {
  NotificationRecord,
  NotificationTone,
} from "../hooks/useNotifications";
import { useI18n } from "../i18n";

interface NotificationCenterProps {
  notifications: NotificationRecord[];
  onDismiss: (id: number) => void;
  onPause: (id: number) => void;
  onResume: (id: number) => void;
}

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
  return (
    <div
      className="notification-stack"
      role="region"
      aria-label={t("Notifications")}
      aria-live="polite"
    >
      {notifications.map((notice) => {
        const Icon = ICONS[notice.tone];
        const act = notice.action
          ? () => {
              notice.action?.onSelect();
              onDismiss(notice.id);
            }
          : null;
        return (
          <article
            className={`notification notification--${notice.tone} ${
              act ? "is-actionable" : ""
            }`}
            key={notice.id}
            role={notice.tone === "error" ? "alert" : "status"}
            // The whole card is a click target so the message itself acts on
            // the thing it announces; the button below keeps the keyboard path.
            onClick={act ?? undefined}
            onMouseEnter={() => onPause(notice.id)}
            onMouseLeave={() => onResume(notice.id)}
            onFocusCapture={() => onPause(notice.id)}
            onBlurCapture={() => onResume(notice.id)}
          >
            <span className="notification__icon" aria-hidden="true">
              <Icon
                size={17}
                className={notice.tone === "progress" ? "spin" : undefined}
              />
            </span>
            <div className="notification__body">
              <p className="notification__title">{notice.title}</p>
              {notice.description && (
                <p className="notification__description">{notice.description}</p>
              )}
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
            {notice.duration > 0 && (
              <span className="notification__timer" aria-hidden="true" />
            )}
          </article>
        );
      })}
    </div>
  );
}

export const NotificationCenter = memo(NotificationCenterComponent);
