import { useI18n } from "../i18n";
import type { ComposerLimits } from "../types/api";

/** The edit canvas sizes the server offers, its default marked recommended. */
export function EditResolutionOptions({ policy }: { policy: ComposerLimits["edit_resolution"] }) {
  const { t } = useI18n();
  return (
    <>
      {policy.choices.map((side) => (
        <option key={side} value={String(side)}>
          {side === policy.default ? `${side}px · ${t("Recommended")}` : `${side}px`}
        </option>
      ))}
    </>
  );
}
