import { type MessageKey, useI18n } from "../i18n";
import { Modal } from "./Modal";

interface ShortcutItem {
  keys: string[];
  label: MessageKey;
  /** True when keys are pressed together as a chord (rendered with `+`). */
  combo?: boolean;
}

interface ShortcutGroup {
  title: MessageKey;
  items: ShortcutItem[];
}

const TOP_GROUPS: ShortcutGroup[] = [
  {
    title: "Global & Navigation",
    items: [
      { keys: ["?"], label: "Open shortcuts help" },
      { keys: ["Esc"], label: "Close dialog or cancel" },
      { keys: ["Ctrl / ⌘", "Enter"], label: "Generate image", combo: true },
      { keys: ["Enter"], label: "Send chat edit" },
    ],
  },
  {
    title: "Gallery Browsing",
    items: [
      { keys: ["←", "→", "↑", "↓"], label: "Move across cards" },
      { keys: ["Home", "End"], label: "Jump to first / last" },
      { keys: ["Shift", "Click"], label: "Range multi-select", combo: true },
    ],
  },
];

const VIEWER_GROUP: ShortcutGroup = {
  title: "Image Viewer & Compare",
  items: [
    { keys: ["←", "→"], label: "Previous / next image" },
    { keys: ["+", "−"], label: "Zoom in / out" },
    { keys: ["0"], label: "Reset zoom to fit" },
    { keys: ["1", "Z"], label: "Actual size (1:1) / quick zoom" },
    { keys: ["O"], label: "Load original" },
    { keys: ["H"], label: "Toggle viewer controls" },
    { keys: ["I"], label: "Toggle details panel" },
    { keys: ["G"], label: "Toggle filmstrip" },
    { keys: ["F"], label: "Save / unsave image" },
    { keys: ["Del"], label: "Delete focused image" },
  ],
};

function ShortcutList({ items }: { items: ShortcutItem[] }) {
  const { t } = useI18n();
  return (
    <dl className="shortcuts-list">
      {items.map((item) => (
        <div className="shortcuts-row" key={item.label}>
          <dt className="shortcuts-row__label">{t(item.label)}</dt>
          <dd className="shortcuts-keys">
            {item.keys.map((key, index) => (
              <span className="shortcuts-key-part" key={key}>
                {item.combo && index > 0 && (
                  <span className="shortcuts-plus" aria-hidden="true">
                    +
                  </span>
                )}
                <kbd className="shortcuts-kbd">
                  {key === "Click" ? t("Click") : key}
                </kbd>
              </span>
            ))}
          </dd>
        </div>
      ))}
    </dl>
  );
}

interface KeyboardShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

export function KeyboardShortcutsModal({
  open,
  onClose,
}: KeyboardShortcutsModalProps) {
  const { t } = useI18n();
  if (!open) {
    return null;
  }

  const viewerMid = Math.ceil(VIEWER_GROUP.items.length / 2);
  const viewerColumns = [
    VIEWER_GROUP.items.slice(0, viewerMid),
    VIEWER_GROUP.items.slice(viewerMid),
  ];

  return (
    <Modal
      title={t("Keyboard shortcuts")}
      onClose={onClose}
      closeLabel={t("Close")}
      className="modal--shortcuts"
    >
      <div className="shortcuts-sections">
        <div className="shortcuts-top-grid">
          {TOP_GROUPS.map((group) => (
            <section className="shortcuts-group" key={group.title}>
              <h3 className="shortcuts-group__title">{t(group.title)}</h3>
              <ShortcutList items={group.items} />
            </section>
          ))}
        </div>

        <section className="shortcuts-group">
          <h3 className="shortcuts-group__title">{t(VIEWER_GROUP.title)}</h3>
          <div className="shortcuts-subgrid">
            {viewerColumns.map((columnItems, index) => (
              <ShortcutList items={columnItems} key={index} />
            ))}
          </div>
        </section>
      </div>
    </Modal>
  );
}
