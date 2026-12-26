import type {
  InputHTMLAttributes,
  Ref,
  TextareaHTMLAttributes,
} from "react";

export interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  compact?: boolean;
  mono?: boolean;
  ref?: Ref<HTMLInputElement>;
}

export function Input({
  compact = false,
  mono = false,
  className = "",
  ref,
  ...rest
}: InputProps) {
  const classes = [
    "field-control",
    compact ? "field-control--compact" : "",
    mono ? "field-control--mono" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return <input ref={ref} className={classes} {...rest} />;
}

export interface TextareaProps
  extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  compact?: boolean;
  mono?: boolean;
  translucent?: boolean;
  ref?: Ref<HTMLTextAreaElement>;
}

export function Textarea({
  compact = false,
  mono = false,
  translucent = false,
  className = "",
  ref,
  ...rest
}: TextareaProps) {
  const classes = [
    "field-control",
    compact ? "field-control--compact" : "",
    mono ? "field-control--mono" : "",
    translucent ? "field-control--translucent" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return <textarea ref={ref} className={classes} {...rest} />;
}
