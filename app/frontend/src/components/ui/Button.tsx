import type { ButtonHTMLAttributes, ReactNode, Ref } from "react";
import { LoaderCircle } from "lucide-react";

export type ButtonVariant =
  | "primary"
  | "secondary"
  | "ghost"
  | "danger"
  | "danger-quiet"
  | "text";

export type ButtonSize = "default" | "small" | "compact" | "generate";

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  active?: boolean;
  busy?: boolean;
  icon?: ReactNode;
  ref?: Ref<HTMLButtonElement>;
}

export function Button({
  variant = "secondary",
  size = "default",
  active = false,
  busy = false,
  icon,
  type = "button",
  className = "",
  disabled,
  children,
  ref,
  ...rest
}: ButtonProps) {
  const classes =
    variant === "text"
      ? ["text-button", active ? "is-active" : "", className]
          .filter(Boolean)
          .join(" ")
      : [
          "button",
          `button--${variant}`,
          size !== "default" ? `button--${size}` : "",
          active ? "is-active" : "",
          className,
        ]
          .filter(Boolean)
          .join(" ");

  return (
    <button
      ref={ref}
      type={type}
      className={classes}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      {...rest}
    >
      {busy ? <LoaderCircle className="spin" size={15} aria-hidden="true" /> : icon}
      {children}
    </button>
  );
}
