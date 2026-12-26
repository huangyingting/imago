import { Children, Fragment, cloneElement, isValidElement, type ReactNode } from "react";

import { STUDIO_SECTION_ORDER, type StudioSettingsGroup } from "../domain/sections";
import type { ComposerTranslate } from "../text";

export type ParameterTabId =
  | "generation"
  | "style"
  | "character"
  | "upscale"
  | "finishing"
  | "negative"
  | "delivery";

export const PARAM_TAB_GROUPS: Readonly<Record<ParameterTabId, readonly StudioSettingsGroup[]>> = {
  generation: ["generation"],
  style: ["style"],
  character: ["character"],
  upscale: ["upscale"],
  finishing: ["finishing"],
  negative: ["negative"],
  delivery: ["delivery"],
};

const SECTION_TAB: Readonly<Record<string, ParameterTabId>> = {
  "settings-generation": "generation",
  "settings-style": "style",
  "settings-character": "character",
  "settings-upscale": "upscale",
  "settings-finishing": "finishing",
  "settings-negative": "negative",
  "settings-delivery": "delivery",
};

const SECTION_PHASE: Readonly<Record<string, { id: string; num: string; label: string }>> = {
  "settings-generation": { id: "phase-base", num: "01", label: "Base & composition" },
  "settings-style": { id: "phase-style", num: "02", label: "Style & controls" },
  "settings-character": { id: "phase-style", num: "02", label: "Style & controls" },
  "settings-negative": { id: "phase-style", num: "02", label: "Style & controls" },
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
  activeTab,
  showAll = true,
}: {
  children: ReactNode;
  text?: ComposerTranslate;
  activeTab?: ParameterTabId;
  showAll?: boolean;
}) {
  const order = (item: ReactNode) => isValidElement<{ id?: string }>(item) ? STUDIO_SECTION_ORDER[item.props.id ?? ""] ?? 999 : 999;
  const sorted = flatten(children).sort((left, right) => order(left) - order(right));

  if (!showAll && activeTab) {
    return (
      <div className="grid gap-2" data-active-tab={activeTab}>
        {sorted.map((item, index) => {
          if (isValidElement<{ id?: string }>(item)) {
            const id = item.props.id ?? "";
            const tab = SECTION_TAB[id];
            const isVisible = !tab || tab === activeTab;
            return (
              <div
                key={id || index}
                className="param-tab-panel__item min-w-0 border border-line rounded-md bg-surface overflow-hidden"
                data-section={id}
                data-param-tab={tab}
                hidden={!isVisible}
              >
                {item}
              </div>
            );
          }
          return <Fragment key={`ungrouped-${index}`}>{item}</Fragment>;
        })}
      </div>
    );
  }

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
        <div className="settings-phase-card__header flex items-center gap-[7px] py-1.5 px-2.5 bg-[color-mix(in_srgb,var(--surface-2)_70%,transparent)] border-b border-b-[color-mix(in_srgb,var(--line)_65%,transparent)]">
          <span className="inline-flex items-center justify-center py-px px-[5px] rounded-xs bg-accent-soft text-accent-ink font-mono text-2xs font-semibold leading-[1.3]" aria-hidden="true">
            {group.phase.num}
          </span>
          <span className="settings-phase-card__title">
            {text ? text(group.phase.label) : group.phase.label}
          </span>
        </div>
        <div className="grid">{group.items}</div>
      </div>
    ) : (
      <Fragment key={`ungrouped-${idx}`}>{group.items}</Fragment>
    ),
  );
}
