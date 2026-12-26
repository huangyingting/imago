import { MessagesSquare, Plus, Trash2, X } from "lucide-react";

import { useI18n } from "../../../i18n";
import { formatDate } from "../../../lib/format";
import type { EditSession } from "../../../types/api";
import { EmptyState, Tooltip } from "../../../ui";
import { referenceThumbnailUrl } from "../../../lib/images";

export interface EditSessionSidebarProps {
  open: boolean;
  creatingNew: boolean;
  sessions: EditSession[];
  loading: boolean;
  selectedSessionId: string | null;
  confirmDeleteId: string | null;
  onStartNewSession: () => void;
  onClose: () => void;
  onToggle: () => void;
  onSelectSession: (sessionId: string) => void;
  onRequestDeleteSession: (sessionId: string) => void;
  onConfirmDeleteSession: (sessionId: string) => void;
}

export function EditSessionSidebar({
  open,
  creatingNew,
  sessions,
  loading,
  selectedSessionId,
  confirmDeleteId,
  onStartNewSession,
  onClose,
  onToggle,
  onSelectSession,
  onRequestDeleteSession,
  onConfirmDeleteSession,
}: EditSessionSidebarProps) {
  const { locale, t } = useI18n();

  return (
    <>
      {open && (
        <div
          className="edit-sidebar__backdrop"
          aria-hidden="true"
          onClick={onClose}
        />
      )}
      <aside
        className="surface-panel edit-sidebar"
        aria-label={t("Edit sessions")}
        hidden={!open}
      >
        <div className="surface-row surface-row--between edit-sidebar__head">
          <div className="surface-row edit-sidebar__title-wrap">
            <MessagesSquare size={16} aria-hidden="true" />
            <h2 className="u-truncate">{t("Sessions")}</h2>
          </div>
          <div className="surface-row edit-sidebar__head-actions">
            <button
              type="button"
              className="button button--primary button--small"
              onClick={onStartNewSession}
            >
              <Plus size={14} aria-hidden="true" />
              <span>{t("New session")}</span>
            </button>
            <Tooltip label={t("Toggle sessions")} placement="bottom">
              <button
                type="button"
                className="icon-button icon-button--quiet"
                aria-label={t("Toggle sessions")}
                onClick={onToggle}
              >
                <X size={15} aria-hidden="true" />
              </button>
            </Tooltip>
          </div>
        </div>

        {loading && sessions.length === 0 ? (
          <EmptyState as="div" inline description={t("Loading sessions…")} />
        ) : sessions.length === 0 ? (
          <EmptyState
            as="div"
            inline
            description={t(
              "Upload a photo or pick one from Gallery to start chatting edits.",
            )}
          />
        ) : (
          <ul className="edit-session-list">
            {sessions.map((item) => {
              const selected = !creatingNew && item.id === selectedSessionId;
              const thumb =
                item.latest_image?.urls.thumbnail ??
                referenceThumbnailUrl(item.source_reference_id);
              return (
                <li key={item.id} className="edit-session-list__row">
                  <button
                    type="button"
                    className={`surface-item edit-session-card ${selected ? "is-selected" : ""}`}
                    onClick={() => onSelectSession(item.id)}
                  >
                    <img
                      className="media-cover edit-session-card__thumb"
                      src={thumb}
                      alt={item.title}
                    />
                    <div className="edit-session-card__body">
                      <strong className="u-truncate edit-session-card__title">
                        {item.title}
                      </strong>
                      <span className="edit-session-card__meta">
                        {t("{count} turn(s)", { count: item.turn_count })}
                        {item.active_count > 0 ? ` · ${t("Running")}` : ""}
                      </span>
                      <span className="edit-session-card__time">
                        {formatDate(item.updated_at, {}, locale)}
                      </span>
                    </div>
                  </button>
                  {confirmDeleteId === item.id ? (
                    <button
                      type="button"
                      className="button button--danger button--small edit-session-card__confirm"
                      onClick={() => onConfirmDeleteSession(item.id)}
                    >
                      {t("Delete")}
                    </button>
                  ) : (
                    <Tooltip label={t("Delete session")} placement="left">
                      <button
                        type="button"
                        className="icon-button edit-session-card__delete"
                        aria-label={t("Delete session")}
                        onClick={() => onRequestDeleteSession(item.id)}
                      >
                        <Trash2 size={14} aria-hidden="true" />
                      </button>
                    </Tooltip>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </aside>
    </>
  );
}
