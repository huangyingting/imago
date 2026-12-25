import { type MessageKey, useI18n } from "../i18n";
import { Modal } from "./Modal";

interface ShortcutItem {
  keys: string[];
  label: MessageKey;
}

interface ShortcutGroup {
  title: MessageKey;
  items: ShortcutItem[];
}

const SHORTCUT_COLUMNS: ShortcutGroup[][] = [
  [
    {
      title: "Global & Navigation",
      items: [
        { keys: ["?"], label: "Open shortcuts help" },
        { keys: ["Esc"], label: "Close dialog or cancel" },
        { keys: ["Ctrl / ⌘", "Enter"], label: "Generate image" },
      ],
    },
    {
      title: "Gallery Browsing",
      items: [
        { keys: ["←", "→", "↑", "↓"], label: "Move across cards" },
        { keys: ["Home", "End"], label: "Jump to first / last" },
        { keys: ["Shift", "Click"], label: "Range multi-select" },
      ],
    },
  ],
  [
    {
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
    },
  ],
];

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

  return (
    <Modal
      title={t("Keyboard shortcuts")}
      onClose={onClose}
      closeLabel={t("Close")}
      className="modal--shortcuts"
    >
      <div className="shortcuts-grid">
        {SHORTCUT_COLUMNS.map((column, colIndex) => (
          <div className="shortcuts-column" key={colIndex}>
            {column.map((group) => (
              <section className="shortcuts-group" key={group.title}>
                <h3 className="shortcuts-group__title">{t(group.title)}</h3>
                <dl className="shortcuts-list">
                  {group.items.map((item) => (
                    <div className="shortcuts-row" key={item.label}>
                      <dt className="shortcuts-row__label">{t(item.label)}</dt>
                      <dd className="shortcuts-keys">
                        {item.keys.map((key) => (
                          <kbd className="shortcuts-kbd" key={key}>
                            {key}
                          </kbd>
                        ))}
                      </dd>
                    </div>
                  ))}
                </dl>
              </section>
            ))}
          </div>
        ))}
      </div>
    </Modal>
  );
}
