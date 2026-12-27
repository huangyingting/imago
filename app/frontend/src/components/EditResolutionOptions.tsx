import type { Translate } from "../i18n";
import type { ComposerLimits } from "../types/api";
import type { SelectOption } from "./ui/Select";

/** The edit canvas sizes the server offers, its default marked recommended. */
export function editResolutionSelectOptions(
  policy: ComposerLimits["edit_resolution"],
  t: Translate,
): SelectOption[] {
  return policy.choices.map((side) => ({
    value: String(side),
    label: `${side}px`,
    ...(side === policy.default ? { hint: t("Recommended") } : {}),
  }));
}
