import type { ButtonHTMLAttributes, ReactNode, Ref } from "react";

export type SelectableItemVariant = "default" | "ghost" | "card";

export interface SelectableItemProps
  extends ButtonHTMLAttributes<HTMLButtonElement> {
  selected?: boolean;
  active?: boolean;
  variant?: SelectableItemVariant;
  ref?: Ref<HTMLButtonElement>;
  children: ReactNode;
}

export function SelectableItem({
  selected = false,
  active = false,
  variant = "default",
  type = "button",
  className = "",
  children,
  ref,
  ...rest
}: SelectableItemProps) {
  const classes = [
    "surface-item",
    variant !== "default" ? `surface-item--${variant}` : "",
    selected ? "is-selected" : "",
    active ? "is-active" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <button ref={ref} type={type} className={classes} {...rest}>
      {children}
    </button>
  );
}
