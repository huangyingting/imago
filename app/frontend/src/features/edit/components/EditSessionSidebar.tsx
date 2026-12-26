import { MessagesSquare, Plus, Trash2, X } from "lucide-react";

import { useI18n } from "../../../i18n";
import { formatDate } from "../../../lib/format";
import type { EditSession } from "../../../types/api";
import { Button, Drawer, EmptyState, IconButton, InlineConfirmButton, SelectableItem } from "../../../ui";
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
    <Drawer
      open={open}
      onClose={onClose}
      ariaLabel={t("Edit sessions")}
      backdropClassName="edit-sidebar__backdrop"
      className="edit-sidebar"
    >
        <div className="surface-row surface-row--between edit-sidebar__head">
          <div className="surface-row edit-sidebar__title-wrap gap-[7px] min-w-0">
            <MessagesSquare size={16} aria-hidden="true" />
            <h2 className="u-truncate m-0 text-sm font-semibold">{t("Sessions")}</h2>
          </div>
          <div className="surface-row gap-1 flex-none">
            <Button
              variant="primary"
              size="small"
              icon={<Plus size={14} aria-hidden="true" />}
              onClick={onStartNewSession}
            >
              <span>{t("New session")}</span>
            </Button>
            <IconButton
              variant="quiet"
              label={t("Toggle sessions")}
              tooltipPlacement="bottom"
              onClick={onToggle}
            >
              <X size={15} aria-hidden="true" />
            </IconButton>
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
                  <SelectableItem
                    selected={selected}
                    className={`flex-auto min-w-0 items-center gap-2.5 py-[7px] px-2 ${
                      selected
                        ? "bg-surface border-line-strong shadow-none"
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
                  </SelectableItem>
                  <InlineConfirmButton
                    confirming={confirmDeleteId === item.id}
                    onConfirmingChange={(next) => {
                      if (next) onRequestDeleteSession(item.id);
                    }}
                    onConfirm={() => onConfirmDeleteSession(item.id)}
                    label={t("Delete session")}
                    confirmLabel={t("Delete")}
                    tooltipPlacement="left"
                    icon={<Trash2 size={14} aria-hidden="true" />}
                    className="shrink-0"
                    confirmClassName="shrink-0"
                  />
                </li>
              );
            })}
          </ul>
        )}
    </Drawer>
  );
}
