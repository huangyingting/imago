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

function ShortcutList({
  items,
  continueOnMobile = false,
}: {
  items: ShortcutItem[];
  continueOnMobile?: boolean;
}) {
  const { t } = useI18n();
  return (
    <dl className="shortcuts-list grid gap-0 m-0">
      {items.map((item) => (
        <div
          className={`shortcuts-row flex items-center justify-between gap-4 min-h-[38px] py-1.5 px-0.5 border-b border-b-[color-mix(in_srgb,var(--line)_70%,transparent)] last:border-b-0 ${
            continueOnMobile
              ? "max-tablet:last:border-b max-tablet:last:border-b-[color-mix(in_srgb,var(--line)_70%,transparent)]"
              : ""
          }`.trim()}
          key={item.label}
        >
          <dt className="min-w-0 text-sm text-ink leading-[1.35]">{t(item.label)}</dt>
          <dd className="inline-flex items-center gap-[5px] m-0 flex-none">
            {item.keys.map((key, index) => (
              <span className="inline-flex items-center gap-[5px]" key={key}>
                {item.combo && index > 0 && (
                  <span className="shortcuts-plus text-muted font-mono text-2xs leading-none select-none" aria-hidden="true">
                    +
                  </span>
                )}
                <kbd className="shortcuts-kbd inline-flex items-center justify-center min-w-6 h-6 py-0 px-[7px] border border-line-strong rounded-xs bg-surface-2 text-ink font-mono text-2xs font-medium leading-none shadow-[inset_0_-1px_0_var(--line),0_1px_1px_color-mix(in_srgb,var(--ink)_6%,transparent)]">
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
      className="modal--shortcuts [&_.modal__header]:py-[15px] [&_.modal__header]:px-6 max-tablet:[&_.modal__header]:py-3.5 max-tablet:[&_.modal__header]:px-4"
    >
      <div className="grid gap-6 pt-5 px-6 pb-6 max-tablet:gap-5 max-tablet:p-4">
        <div className="shortcuts-top-grid grid grid-cols-2 gap-y-5 gap-x-9 items-start max-tablet:grid-cols-1">
          {TOP_GROUPS.map((group) => (
            <section className="shortcuts-group grid content-start gap-2 min-w-0" key={group.title}>
              <h3 className="m-0 pb-[7px] border-b border-b-line text-xs font-semibold text-muted uppercase tracking-[0.05em]">{t(group.title)}</h3>
              <ShortcutList items={group.items} />
            </section>
          ))}
        </div>

        <section className="shortcuts-group grid content-start gap-2 min-w-0">
          <h3 className="m-0 pb-[7px] border-b border-b-line text-xs font-semibold text-muted uppercase tracking-[0.05em]">{t(VIEWER_GROUP.title)}</h3>
          <div className="shortcuts-subgrid grid grid-cols-2 gap-y-5 gap-x-9 items-start max-tablet:grid-cols-1 max-tablet:gap-0">
            {viewerColumns.map((columnItems, index) => (
              <ShortcutList
                items={columnItems}
                continueOnMobile={index < viewerColumns.length - 1}
                key={index}
              />
            ))}
          </div>
        </section>
      </div>
    </Modal>
  );
}
