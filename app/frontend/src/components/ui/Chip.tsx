import type {
  ButtonHTMLAttributes,
  HTMLAttributes,
  LabelHTMLAttributes,
  ReactNode,
  Ref,
} from "react";

export type ChipVariant = "default" | "surface" | "ghost" | "amber" | "danger";
export type ChipSize = "default" | "sm";

interface ChipBaseProps {
  variant?: ChipVariant;
  size?: ChipSize;
  active?: boolean;
  accent?: boolean;
  mono?: boolean;
  icon?: ReactNode;
}

export type ChipProps =
  | (ChipBaseProps &
      ButtonHTMLAttributes<HTMLButtonElement> & {
        as?: "button";
        ref?: Ref<HTMLButtonElement>;
      })
  | (ChipBaseProps &
      HTMLAttributes<HTMLSpanElement> & {
        as: "span";
        ref?: Ref<HTMLSpanElement>;
      })
  | (ChipBaseProps &
      LabelHTMLAttributes<HTMLLabelElement> & {
        as: "label";
        ref?: Ref<HTMLLabelElement>;
      });

export function Chip(props: ChipProps) {
  const {
    variant = "default",
    size = "default",
    active = false,
    accent = false,
    mono = false,
    icon,
    className = "",
    children,
  } = props;

  const classes = [
    "chip",
    variant !== "default" ? `chip--${variant}` : "",
    size !== "default" ? `chip--${size}` : "",
    accent ? "chip--accent" : "",
    active ? "is-active" : "",
    mono ? "chip--mono" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  if (props.as === "span") {
    const {
      as: _as,
      variant: _v,
      size: _s,
      active: _a,
      accent: _ac,
      mono: _m,
      icon: _i,
      className: _c,
      children: _ch,
      ref,
      ...spanRest
    } = props;
    return (
      <span ref={ref} className={classes} {...spanRest}>
        {icon}
        {children}
      </span>
    );
  }

  if (props.as === "label") {
    const {
      as: _as,
      variant: _v,
      size: _s,
      active: _a,
      accent: _ac,
      mono: _m,
      icon: _i,
      className: _c,
      children: _ch,
      ref,
      ...labelRest
    } = props;
    return (
      <label ref={ref} className={classes} {...labelRest}>
        {icon}
        {children}
      </label>
    );
  }

  const {
    as: _as,
    variant: _v,
    size: _s,
    active: _a,
    accent: _ac,
    mono: _m,
    icon: _i,
    className: _c,
    children: _ch,
    type = "button",
    ref,
    ...buttonRest
  } = props;

  return (
    <button ref={ref} type={type} className={classes} {...buttonRest}>
      {icon}
      {children}
    </button>
  );
}
