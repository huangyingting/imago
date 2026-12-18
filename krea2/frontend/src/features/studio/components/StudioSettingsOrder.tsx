import { Children, Fragment, cloneElement, isValidElement, type ReactNode } from "react";

import { STUDIO_SECTION_ORDER } from "../domain/sections";

function flatten(children: ReactNode): ReactNode[] {
  const items: ReactNode[] = [];
  Children.forEach(children, (child) => {
    if (isValidElement<{ children?: ReactNode }>(child) && child.type === Fragment) items.push(...flatten(child.props.children));
    else if (child !== null && child !== undefined && typeof child !== "boolean") items.push(child);
  });
  return items;
}

export function StudioSettingsOrder({ children }: { children: ReactNode }) {
  const order = (item: ReactNode) => isValidElement<{ id?: string }>(item) ? STUDIO_SECTION_ORDER[item.props.id ?? ""] ?? 999 : 999;
  return flatten(children).sort((left, right) => order(left) - order(right)).map((item, index) => {
    if (isValidElement<{ id?: string }>(item)) return cloneElement(item, { key: item.props.id ?? index });
    return item;
  });
}
