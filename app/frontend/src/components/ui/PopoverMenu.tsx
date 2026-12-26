import { LoaderCircle } from "lucide-react";
import type { ButtonHTMLAttributes, HTMLAttributes, ReactNode, Ref } from "react";

export interface PopoverMenuProps extends HTMLAttributes<HTMLDivElement> {
  /** Use translucent dark-glass surface for floating media overlays. */
  media?: boolean;
  ref?: Ref<HTMLDivElement>;
}

export function PopoverMenu({
  media = false,
  role = "menu",
  className = "",
  children,
  ref,
  ...rest
}: PopoverMenuProps) {
  const classes = [
    "popover-menu",
    media ? "popover-menu--media" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div ref={ref} role={role} className={classes} {...rest}>
      {children}
    </div>
  );
}

export interface MenuItemProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  danger?: boolean;
  active?: boolean;
  busy?: boolean;
  icon?: ReactNode;
  ref?: Ref<HTMLButtonElement>;
}

export function MenuItem({
  danger = false,
  active = false,
  busy = false,
  icon,
  type = "button",
  role = "menuitem",
  className = "",
  disabled,
  children,
  ref,
  ...rest
}: MenuItemProps) {
  const classes = [
    "popover-menu__item",
    danger ? "popover-menu__item--danger" : "",
    active ? "is-active" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <button
      ref={ref}
      type={type}
      role={role}
      className={classes}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      {...rest}
    >
      {busy ? <LoaderCircle className="spin" size={14} aria-hidden="true" /> : icon}
      {children}
    </button>
  );
}

export function MenuDivider({ className = "" }: { className?: string }) {
  return (
    <div
      role="separator"
      className={`popover-menu__sep ${className}`.trim()}
    />
  );
}
