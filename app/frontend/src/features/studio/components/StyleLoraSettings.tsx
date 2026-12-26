import { X } from "lucide-react";
import { Select } from "../../../components/Select";
import { SettingsSection } from "../../../components/SettingsSection";
import { IconButton, LoraStack } from "../../../components/ui";
import type { Locale } from "../../../i18n";
import type { GenerationField } from "../../../lib/generation";
import type { ComposerOptions, LoraSelection } from "../../../types/api";
import type { LocalizedLoraItem } from "../conditioning/catalog";
import { initialLoraTriggers, styleOptionHint } from "../conditioning/triggers";
import type { StudioSettingsGroup } from "../domain/sections";
import type { ComposerTextParams } from "../text";
import {
  StudioField as Field,
  studioControlDescription as controlDescription,
} from "./StudioField";

interface StyleLoraSettingsProps {
  /** DOM id of the section; StudioSettingsOrder groups sections by it. */
  id: string;
  activeStyleItems: LocalizedLoraItem[];
  c: (key: string, params?: ComposerTextParams) => string;
  displayedError: (field: GenerationField) => string | undefined;
  locale: Locale;
  openSettings: Set<StudioSettingsGroup>;
  options: ComposerOptions | null;
  semanticItemsByPath: Map<string, LocalizedLoraItem>;
  setLoras: (update: (stack: LoraSelection[]) => LoraSelection[]) => void;
  stack: LoraSelection[];
  styleHint: string;
  styleReferenceEnabled: boolean;
  styleStack: LoraSelection[];
  styleSummary: string;
  toggleSettings: (group: StudioSettingsGroup) => void;
  unusedStyles: LocalizedLoraItem[];
}

/** Style LoRA stack: add, reorder, weight, and trigger selection. */
export function StyleLoraSettings({
  id,
  activeStyleItems,
  c,
  displayedError,
  locale,
  openSettings,
  options,
  semanticItemsByPath,
  setLoras,
  stack,
  styleHint,
  styleReferenceEnabled,
  styleStack,
  styleSummary,
  toggleSettings,
  unusedStyles,
}: StyleLoraSettingsProps) {
  return (
    <SettingsSection
        id={id}
        title={c("Style")}
        summary={styleSummary}
        open={openSettings.has("style")}
        onToggle={() => toggleSettings("style")}
      >
        <div className="advanced-grid grid pt-0">
          {(
            !styleReferenceEnabled ||
            activeStyleItems.length > 0 ||
            styleStack.length > 0
          ) && (
          <Field
            id="style-stack"
            label={c("Style stack")}
            optional
            groupLabel
            error={displayedError("loras")}
            hint={styleHint}
            className="field--wide"
          >
            <LoraStack
              variant="slider"
              id="style-stack"
              ariaLabelledBy="style-stack-label"
              ariaInvalid={Boolean(displayedError("loras"))}
              ariaDescribedBy={controlDescription(
                "style-stack",
                displayedError("loras"),
                styleHint,
              )}
              emptyText={c(
                "No visual style — the base checkpoint renders on its own.",
              )}
              items={styleStack.map((entry) => {
                const item = semanticItemsByPath.get(entry.name);
                const label = item?.label ?? entry.name.replace(/\.[^.]+$/, "");
                return {
                  id: entry.name,
                  label,
                  tooltip: item?.guidance ?? entry.name,
                  tooltipAriaLabel: item?.guidance
                    ? c("About {label}", { label: item.label ?? entry.name })
                    : undefined,
                  showInfoIcon: Boolean(item?.guidance),
                  strength: entry.strength,
                  min:
                    item?.min_strength ??
                    (options ? -options.limits.max_lora_strength : undefined),
                  max: item?.max_strength ?? options?.limits.max_lora_strength,
                  step: item?.step ?? 0.05,
                  strengthAriaLabel: c("{label} strength", {
                    label: item?.label ?? entry.name,
                  }),
                  lowLabel: item?.low_label,
                  highLabel: item?.high_label,
                  onStrengthChange: (strength) => {
                    setLoras((current) =>
                      current.map((candidate) =>
                        candidate.name === entry.name
                          ? { ...candidate, strength }
                          : candidate,
                      ),
                    );
                  },
                  actions: (
                    <IconButton
                      variant="quiet"
                      danger
                      tooltipPlacement="left"
                      label={c("Remove {label}", {
                        label: item?.label ?? entry.name,
                      })}
                      onClick={() =>
                        setLoras((current) =>
                          current.filter(
                            (candidate) => candidate.name !== entry.name,
                          ),
                        )
                      }
                    >
                      <X size={15} aria-hidden="true" />
                    </IconButton>
                  ),
                };
              })}
              addControl={
                unusedStyles.length > 0 &&
                (!options || stack.length < options.limits.max_loras) ? (
                  <Select
                    id="style-add"
                    compact
                    ariaLabel={c("Add a style")}
                    value=""
                    placeholder={c("Add a style…")}
                    onChange={(path) => {
                      const selected = unusedStyles.find(
                        (item) => item.path === path,
                      );
                      if (selected) {
                        setLoras((current) => [
                          ...current,
                          {
                            name: selected.path,
                            strength: selected.default_strength,
                            triggers: initialLoraTriggers(selected),
                          },
                        ]);
                      }
                    }}
                    options={unusedStyles.map((item) => ({
                      value: item.path,
                      label: item.label,
                      group: item.groupLabel,
                      hint: styleOptionHint(item, locale),
                    }))}
                  />
                ) : undefined
              }
            />
          </Field>
          )}
        </div>
      </SettingsSection>
  );
}
