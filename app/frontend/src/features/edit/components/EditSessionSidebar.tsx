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
          className="edit-sidebar__backdrop fixed top-[var(--topbar-h)] right-0 bottom-0 left-[var(--rail-w)] max-tablet:bottom-[60px] max-tablet:left-0 z-[calc(var(--z-drawer)-1)] bg-[color-mix(in_srgb,var(--ink)_12%,transparent)]"
          aria-hidden="true"
          onClick={onClose}
        />
      )}
      <aside
        className="surface-panel edit-sidebar hidden [&:not([hidden])]:flex top-[calc(var(--topbar-h)_+_var(--main-pad)_+_46px)] left-[calc(var(--rail-w)_+_var(--gutter)_+_10px)] max-tablet:top-[calc(var(--topbar-h)_+_52px)] max-tablet:left-2.5 max-tablet:right-2.5 fixed z-[var(--z-drawer)] flex-col gap-2.5 w-[min(308px,_calc(100vw_-_var(--rail-w)_-_var(--gutter)_*_2_-_20px))] max-h-[min(520px,_calc(100dvh_-_var(--topbar-h)_-_var(--main-pad)_*_2_-_76px))] min-h-0 p-3 border-line-strong bg-surface shadow-xl max-tablet:w-[min(320px,_calc(100vw_-_20px))] max-tablet:max-h-[calc(100dvh_-_var(--topbar-h)_-_60px_-_68px)]"
        aria-label={t("Edit sessions")}
        hidden={!open}
      >
        <div className="surface-row surface-row--between edit-sidebar__head">
          <div className="surface-row edit-sidebar__title-wrap gap-[7px] min-w-0">
            <MessagesSquare size={16} aria-hidden="true" />
            <h2 className="u-truncate m-0 text-sm font-semibold">{t("Sessions")}</h2>
          </div>
          <div className="surface-row gap-1 flex-none">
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
          <ul className="flex flex-auto flex-col gap-1.5 m-0 p-0 list-none overflow-y-auto">
            {sessions.map((item) => {
              const selected = !creatingNew && item.id === selectedSessionId;
              const thumb =
                item.latest_image?.urls.thumbnail ??
                referenceThumbnailUrl(item.source_reference_id);
              return (
                <li key={item.id} className="relative flex items-center gap-1">
                  <button
                    type="button"
                    className={`surface-item flex-auto min-w-0 items-center gap-2.5 py-[7px] px-2 ${
                      selected
                        ? "is-selected bg-surface border-line-strong shadow-none"
                        : "border-transparent bg-transparent hover:bg-control hover:border-transparent"
                    }`}
                    onClick={() => onSelectSession(item.id)}
                  >
                    <img
                      className="media-cover size-[42px] shrink-0 rounded-sm bg-control"
                      src={thumb}
                      alt={item.title}
                    />
                    <div className="flex flex-col gap-0.5 min-w-0">
                      <strong className="u-truncate text-2xs font-semibold">
                        {item.title}
                      </strong>
                      <span className="text-muted text-2xs">
                        {t("{count} turn(s)", { count: item.turn_count })}
                        {item.active_count > 0 ? ` · ${t("Running")}` : ""}
                      </span>
                      <span className="text-muted text-2xs">
                        {formatDate(item.updated_at, {}, locale)}
                      </span>
                    </div>
                  </button>
                  {confirmDeleteId === item.id ? (
                    <button
                      type="button"
                      className="button button--danger button--small shrink-0"
                      onClick={() => onConfirmDeleteSession(item.id)}
                    >
                      {t("Delete")}
                    </button>
                  ) : (
                    <Tooltip label={t("Delete session")} placement="left">
                      <button
                        type="button"
                        className="icon-button shrink-0"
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
