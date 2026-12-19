import { Children, Fragment, cloneElement, isValidElement, type ReactNode } from "react";

import { STUDIO_SECTION_ORDER } from "../domain/sections";
import type { ComposerTranslate } from "../text";

const SECTION_PHASE: Readonly<Record<string, { id: string; num: string; label: string }>> = {
  "settings-generation": { id: "phase-base", num: "01", label: "Base & composition" },
  "settings-guidance": { id: "phase-base", num: "01", label: "Base & composition" },
  "settings-style": { id: "phase-style", num: "02", label: "Style & controls" },
  "settings-character": { id: "phase-style", num: "02", label: "Style & controls" },
  "settings-human": { id: "phase-style", num: "02", label: "Style & controls" },
  "settings-image": { id: "phase-style", num: "02", label: "Style & controls" },
  "settings-negative": { id: "phase-style", num: "02", label: "Style & controls" },
  "settings-checks": { id: "phase-style", num: "02", label: "Style & controls" },
  "settings-upscale": { id: "phase-pipeline", num: "03", label: "Refine & upscale" },
  "settings-finishing": { id: "phase-finishing", num: "04", label: "Finishing & saving" },
  "settings-delivery": { id: "phase-finishing", num: "04", label: "Finishing & saving" },
};

function flatten(children: ReactNode): ReactNode[] {
  const items: ReactNode[] = [];
  Children.forEach(children, (child) => {
    if (isValidElement<{ children?: ReactNode }>(child) && child.type === Fragment) items.push(...flatten(child.props.children));
    else if (child !== null && child !== undefined && typeof child !== "boolean") items.push(child);
  });
  return items;
}

export function StudioSettingsOrder({
  children,
  text,
}: {
  children: ReactNode;
  text?: ComposerTranslate;
}) {
  const order = (item: ReactNode) => isValidElement<{ id?: string }>(item) ? STUDIO_SECTION_ORDER[item.props.id ?? ""] ?? 999 : 999;
  const sorted = flatten(children).sort((left, right) => order(left) - order(right));
  const groups: Array<{
    phase: { id: string; num: string; label: string } | null;
    items: ReactNode[];
  }> = [];

  sorted.forEach((item, index) => {
    if (isValidElement<{ id?: string }>(item)) {
      const id = item.props.id ?? "";
      const phase = SECTION_PHASE[id] ?? null;
      const keyed = cloneElement(item, { key: id || index });
      const current = groups[groups.length - 1];
      if (phase && current && current.phase?.id === phase.id) {
        current.items.push(keyed);
      } else {
        groups.push({ phase, items: [keyed] });
      }
    } else {
      groups.push({ phase: null, items: [item] });
    }
  });

  return groups.map((group, idx) =>
    group.phase ? (
      <div
        key={group.phase.id}
        className="settings-phase-card"
        data-phase={group.phase.id}
      >
        <div className="settings-phase-card__header">
          <span className="settings-phase-card__num" aria-hidden="true">
            {group.phase.num}
          </span>
          <span className="settings-phase-card__title">
            {text ? text(group.phase.label) : group.phase.label}
          </span>
        </div>
        <div className="settings-phase-card__body">{group.items}</div>
      </div>
    ) : (
      <Fragment key={`ungrouped-${idx}`}>{group.items}</Fragment>
    ),
  );
}
