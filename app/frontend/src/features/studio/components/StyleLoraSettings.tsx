import { Info, X } from "lucide-react";
import { Select } from "../../../components/Select";
import { SettingsSection } from "../../../components/SettingsSection";
import { Tooltip } from "../../../components/Tooltip";
import { EmptyState } from "../../../components/ui";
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
        <div className="advanced-grid">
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
            <div
              className="lora-stack"
              id="style-stack"
              role="group"
              aria-labelledby="style-stack-label"
              tabIndex={-1}
              aria-invalid={Boolean(displayedError("loras"))}
              aria-describedby={controlDescription(
                "style-stack",
                displayedError("loras"),
                styleHint,
              )}
            >
              {styleStack.length === 0 && (
                <EmptyState
                  as="div"
                  inline
                  description={c(
                    "No visual style — the base checkpoint renders on its own.",
                  )}
                />
              )}
              {styleStack.map((entry) => {
                const item = semanticItemsByPath.get(entry.name);
                const metadataHint = item?.guidance;
                return (
                  <div className="lora-row" key={entry.name}>
                    <div className="lora-row__head">
                      {metadataHint ? (
                        <Tooltip label={metadataHint} placement="top">
                          <span
                            className="u-truncate lora-row__name lora-row__name--hint"
                            tabIndex={0}
                            aria-label={c("About {label}", {
                              label: item?.label ?? entry.name,
                            })}
                          >
                            {item?.label ??
                              entry.name.replace(/\.[^.]+$/, "")}
                            <Info size={13} aria-hidden="true" />
                          </span>
                        </Tooltip>
                      ) : (
                        <Tooltip label={entry.name} placement="top">
                          <span
                            className="u-truncate lora-row__name"
                            tabIndex={0}
                          >
                            {item?.label ??
                              entry.name.replace(/\.[^.]+$/, "")}
                          </span>
                        </Tooltip>
                      )}
                      <span className="lora-row__strength">
                        {entry.strength.toFixed(2)}
                      </span>
                      <Tooltip
                        label={c("Remove {label}", {
                          label: item?.label ?? entry.name,
                        })}
                        placement="left"
                      >
                        <button
                          type="button"
                          className="icon-button icon-button--quiet icon-button--danger"
                          aria-label={c("Remove {label}", {
                            label: item?.label ?? entry.name,
                          })}
                          onClick={() =>
                            setLoras((current) =>
                              current.filter(
                                (candidate) =>
                                  candidate.name !== entry.name,
                              ),
                            )
                          }
                        >
                          <X size={15} aria-hidden="true" />
                        </button>
                      </Tooltip>
                    </div>
                    <input
                      className="slider"
                      type="range"
                      min={item?.min_strength ?? (options ? -options.limits.max_lora_strength : undefined)}
                      max={item?.max_strength ?? options?.limits.max_lora_strength}
                      step={item?.step ?? 0.05}
                      value={entry.strength}
                      aria-label={c("{label} strength", {
                        label: item?.label ?? entry.name,
                      })}
                      onChange={(event) => {
                        const strength = Number(event.target.value);
                        setLoras((current) =>
                          current.map((candidate) =>
                            candidate.name === entry.name
                              ? { ...candidate, strength }
                              : candidate,
                          ),
                        );
                      }}
                    />
                    {item?.low_label && item?.high_label && (
                      <div className="lora-row__bounds">
                        <span>{item.low_label}</span>
                        <span>{item.high_label}</span>
                      </div>
                    )}
                  </div>
                );
              })}
              {unusedStyles.length > 0 &&
                (!options || stack.length < options.limits.max_loras) && (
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
                )}
            </div>
          </Field>
          )}
        </div>
      </SettingsSection>
  );
}
