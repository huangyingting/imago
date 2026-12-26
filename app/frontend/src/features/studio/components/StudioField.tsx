import {
  Field,
  fieldControlDescription,
  type FieldProps,
} from "../../../components/ui";
import { useI18n } from "../../../i18n";
import { composerText } from "../text";

export type StudioFieldProps = Omit<
  FieldProps,
  "hintAriaLabel" | "optionalLabel"
>;

export function StudioField({
  label,
  hint,
  ...rest
}: StudioFieldProps) {
  const { locale } = useI18n();

  return (
    <Field
      label={label}
      hint={hint}
      hintAriaLabel={
        hint && label ? composerText(locale, "About {label}", { label }) : undefined
      }
      optionalLabel={composerText(locale, "Optional")}
      {...rest}
    />
  );
}

export const studioControlDescription = fieldControlDescription;
