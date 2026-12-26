import type { ButtonHTMLAttributes, ReactNode, Ref } from "react";

export interface MediaThumbProps
  extends ButtonHTMLAttributes<HTMLButtonElement> {
  selected?: boolean;
  ref?: Ref<HTMLButtonElement>;
  children: ReactNode;
}

export function MediaThumb({
  selected = false,
  type = "button",
  className = "",
  children,
  ref,
  ...rest
}: MediaThumbProps) {
  const classes = [
    "media-thumb-btn",
    selected ? "is-selected" : "",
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
