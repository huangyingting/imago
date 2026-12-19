import { Children, Fragment, cloneElement, isValidElement, type ReactNode } from "react";

import { STUDIO_SECTION_ORDER } from "../domain/sections";
import type { ComposerTranslate } from "../text";

const SECTION_PHASE: Readonly<Record<string, { id: string; label: string }>> = {
  "settings-generation": { id: "phase-base", label: "1. Base & composition" },
  "settings-guidance": { id: "phase-base", label: "1. Base & composition" },
  "settings-style": { id: "phase-style", label: "2. Style & controls" },
  "settings-character": { id: "phase-style", label: "2. Style & controls" },
  "settings-human": { id: "phase-style", label: "2. Style & controls" },
  "settings-image": { id: "phase-style", label: "2. Style & controls" },
  "settings-negative": { id: "phase-style", label: "2. Style & controls" },
  "settings-checks": { id: "phase-style", label: "2. Style & controls" },
  "settings-upscale": { id: "phase-pipeline", label: "3. Refine & upscale pipeline" },
  "settings-finishing": { id: "phase-finishing", label: "4. Finishing & saving" },
  "settings-delivery": { id: "phase-finishing", label: "4. Finishing & saving" },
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
  const result: ReactNode[] = [];
  let lastPhase = "";
  sorted.forEach((item, index) => {
    if (isValidElement<{ id?: string }>(item)) {
      const id = item.props.id ?? "";
      const phase = SECTION_PHASE[id];
      if (phase && phase.id !== lastPhase) {
        lastPhase = phase.id;
        result.push(
          <p
            key={phase.id}
            className="settings-phase-label"
            data-phase={phase.id}
            style={{ order: STUDIO_SECTION_ORDER[id] }}
          >
            {text ? text(phase.label) : phase.label}
          </p>,
        );
      }
      result.push(cloneElement(item, { key: id || index }));
    } else {
      result.push(item);
    }
  });
  return result;
}
