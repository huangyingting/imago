import type { ClipboardEvent } from "react";
import { SettingsSection } from "../../../components/SettingsSection";
import type { GenerationField, GenerationFormValues } from "../../../lib/generation";
import type { ComposerLimits, ModelBackend } from "../../../types/api";
import { NEGATIVE_PROMPT_SUGGESTION } from "../domain/presentation";
import type { StudioSettingsGroup } from "../domain/sections";
import type { ComposerTextParams } from "../text";
import {
  StudioField as Field,
  studioControlDescription as controlDescription,
} from "./StudioField";

interface NegativePromptSettingsProps {
  /** DOM id of the section; StudioSettingsOrder groups sections by it. */
  id: string;
  c: (key: string, params?: ComposerTextParams) => string;
  displayedError: (field: GenerationField) => string | undefined;
  guidanceSummary: string;
  handleNegativePromptPaste: (event: ClipboardEvent<HTMLInputElement>) => void;
  /** The service's bounds; the controls leave them open until it answers. */
  limits: ComposerLimits | undefined;
  negativeGuidanceAvailable: boolean;
  openSettings: Set<StudioSettingsGroup>;
  prefillNegativePrompt: () => void;
  selectedBackend: ModelBackend | undefined;
  setField: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  toggleSettings: (group: StudioSettingsGroup) => void;
  touch: (field: GenerationField) => void;
  values: GenerationFormValues;
}

/** Negative prompt with the backend's built-in filter toggle and negative-guidance controls. */
export function NegativePromptSettings({
  id,
  c,
  displayedError,
  guidanceSummary,
  handleNegativePromptPaste,
  limits,
  negativeGuidanceAvailable,
  openSettings,
  prefillNegativePrompt,
  selectedBackend,
  setField,
  toggleSettings,
  touch,
  values,
}: NegativePromptSettingsProps) {
      const defaultNegGuard = selectedBackend?.default_negative_prompt ?? "";
      const negTrimmed = values.negativePrompt.trim();
      // Match exactly what the toggle inserts and strips, so turning it off
      // always takes effect.
      const guardEnabled = Boolean(
        defaultNegGuard && negTrimmed.includes(defaultNegGuard),
      );
      const toggleNegGuard = (enabled: boolean) => {
        if (!defaultNegGuard) return;
        if (enabled) {
          if (!negTrimmed) {
            setField("negativePrompt", defaultNegGuard);
          } else if (!guardEnabled) {
            setField("negativePrompt", `${defaultNegGuard}, ${negTrimmed}`);
          }
        } else {
          if (negTrimmed === defaultNegGuard) {
            setField("negativePrompt", "");
          } else {
            const stripped = negTrimmed
              .replace(defaultNegGuard, "")
              .replace(/^[,\s]+|[,\s]+$/g, "");
            setField("negativePrompt", stripped);
          }
        }
      };
      const negSummary = defaultNegGuard
        ? `${c(guardEnabled ? "Built-in filter on" : negTrimmed ? "Prompt set" : "No negative prompt")} · CFG ${values.cfg}`
        : `${c(negTrimmed ? "Prompt set" : "No negative prompt")} · ${guidanceSummary}`;
      return (
  <SettingsSection
    id={id}
    title={c("Negative prompt")}
    summary={negSummary}
    open={openSettings.has("negative")}
    onToggle={() => toggleSettings("negative")}
  >
      <div className="advanced-grid">
        {defaultNegGuard && (
          <Field
            id="default-negative-guard"
            label={c("Built-in anatomy filter")}
            inline
            className="field--wide"
            hint={c(
              "Applies the model's tested anti-distortion negative terms automatically on CFG runs (zero extra render time).",
            )}
          >
            <label className="field__switch" htmlFor="default-negative-guard">
              <input
                id="default-negative-guard"
                type="checkbox"
                checked={guardEnabled}
                onChange={(event) => toggleNegGuard(event.target.checked)}
              />
              <span>{c(guardEnabled ? "On" : "Off")}</span>
            </label>
          </Field>
        )}
        <Field
          id="negative-prompt"
          label={c("Content to avoid")}
          optional
          error={displayedError("negativePrompt")}
          className="field--wide"
        >
          <input
            id="negative-prompt"
            type="text"
            value={values.negativePrompt.replace(/[\r\n]+/g, ", ")}
            onChange={(event) =>
              setField("negativePrompt", event.target.value)
            }
            onFocus={prefillNegativePrompt}
            onBlur={() => touch("negativePrompt")}
            onPaste={handleNegativePromptPaste}
            placeholder={defaultNegGuard || c(NEGATIVE_PROMPT_SUGGESTION)}
            aria-invalid={Boolean(displayedError("negativePrompt"))}
            aria-describedby={controlDescription(
              "negative-prompt",
              displayedError("negativePrompt"),
            )}
          />
        </Field>

        {negativeGuidanceAvailable && (
        <>
        <Field
          id="negative-guidance-strength"
          label={c("Negative guidance strength")}
          inline
          error={displayedError("negativeGuidanceStrength")}
          hint={c(
            "Negative guidance strength, 0–1. Values above zero require a negative prompt.",
          )}
        >
          <input
            id="negative-guidance-strength"
            disabled={!negativeGuidanceAvailable}
            type="number"
            inputMode="decimal"
            min={limits?.negative_guidance_strength.min}
            max={limits?.negative_guidance_strength.max}
            step="0.05"
            value={values.negativeGuidanceStrength}
            onChange={(event) =>
              setField(
                "negativeGuidanceStrength",
                event.target.value,
              )
            }
            onBlur={() => touch("negativeGuidanceStrength")}
            placeholder={c("Required")}
            aria-invalid={Boolean(
              displayedError("negativeGuidanceStrength"),
            )}
            aria-describedby={controlDescription(
              "negative-guidance-strength",
              displayedError("negativeGuidanceStrength"),
              c(
                "Range 0–1. Values above zero require a negative prompt.",
              ),
            )}
          />
        </Field>

        <Field
          id="negative-guidance-steps"
          label={c("Steps using negative guidance")}
          inline
          error={displayedError("negativeGuidanceSteps")}
          hint={c(
            "How many leading sampling steps evaluate negative guidance.",
          )}
        >
          <input
            id="negative-guidance-steps"
            disabled={!negativeGuidanceAvailable}
            type="number"
            inputMode="numeric"
            min="1"
            max={limits?.max_steps}
            step="1"
            value={values.negativeGuidanceSteps}
            onChange={(event) =>
              setField("negativeGuidanceSteps", event.target.value)
            }
            onBlur={() => touch("negativeGuidanceSteps")}
            placeholder={c("Required")}
            aria-invalid={Boolean(
              displayedError("negativeGuidanceSteps"),
            )}
            aria-describedby={controlDescription(
              "negative-guidance-steps",
              displayedError("negativeGuidanceSteps"),
              c(
                "How many leading sampling steps evaluate negative guidance.",
              ),
            )}
          />
        </Field>
        </>
        )}
      </div>
  </SettingsSection>
      );
}
