import { RotateCcw } from "lucide-react";

import {
  dlss5PresetForm,
  type GenerationField,
  type GenerationFormValues,
} from "../../../lib/generation";
import { Select } from "../../../components/Select";
import { Badge, Button, RangeField, Switch } from "../../../components/ui";
import type { ComposerLimits, Dlss5Preset, NumericRange } from "../../../types/api";
import type { ComposerTranslate } from "../text";
import { publishedLabel } from "../domain/presentation";
import { StudioField as Field, studioControlDescription as description } from "./StudioField";
import { StudioDisclosure } from "./StudioDisclosure";

interface Props {
  values: GenerationFormValues;
  onChange: (values: Partial<GenerationFormValues>) => void;
  onBlur: (field: GenerationField) => void;
  errorFor: (field: GenerationField) => string | undefined;
  text: ComposerTranslate;
  /** The service's bounds; the controls leave them open until it answers. */
  limits: ComposerLimits | undefined;
  /** The service's recommended DLSS 5 settings, once its options load. */
  brightNatural: Dlss5Preset | undefined;
}

const ADVANCED_FIELDS = [
  "dlss5Style", "dlss5Tone", "dlss5Structure",
  "dlss5Skin", "dlss5AutoMask", "dlss5Seed",
] as const;

export function FinishingControls({
  values, onChange, onBlur, errorFor, text: c, limits, brightNatural,
}: Props) {
  const dlss5 = limits?.enhancement.dlss5;
  const advancedError = ADVANCED_FIELDS.some((field) => errorFor(field));
  const dlssError = errorFor("dlss5Enabled") ?? errorFor("dlss5Intensity") ??
    errorFor("dlss5Position") ?? ADVANCED_FIELDS.map(errorFor).find(Boolean);
  const brightNaturalForm = brightNatural && dlss5PresetForm(brightNatural);
  const recommended = brightNaturalForm !== undefined &&
    Object.entries(brightNaturalForm).every(
      ([field, value]) => values[field as keyof typeof brightNaturalForm] === value,
    );
  const seedHint = brightNatural && dlss5 && c(
    "Use {seed} for bright natural, any integer up to {max}, or generation to follow the image seed. Each batch image increments it.",
    { seed: String(brightNatural.seed), max: String(dlss5.seed.max) },
  );
  const skinHint = dlss5 && c(
    "Negative values use automatic skin conditioning. 0 to {max} sets a fixed response, not skin brightness.",
    { max: dlss5.skin.max },
  );
  // The styles the service accepts; the form's own until it answers.
  const styles = dlss5
    ? Array.from({ length: dlss5.style.max - dlss5.style.min + 1 }, (_, index) => dlss5.style.min + index)
    : [Number(values.dlss5Style)];

  const toggle = (
    id: string,
    field: "finalCleanup" | "tonalBalance" | "dlss5Enabled" | "dlss5AutoMask",
    label: string,
    hint: string,
    error?: string,
  ) => (
    <Field id={id} label={c(label)} hint={c(hint)} error={error} inline>
      <Switch
        id={id}
        checked={values[field]}
        onChange={(checked) => onChange({ [field]: checked })}
        label={c(values[field] ? "On" : "Off")}
        invalid={Boolean(error)}
        describedBy={description(id, error, c(hint))}
      />
    </Field>
  );

  /** ``hint`` is translated text. */
  const strength = (
    id: string,
    field: "finalCleanupStrength" | "restorationStrength" | "dlss5Intensity",
    label: string, range: NumericRange | undefined, hint: string | undefined,
  ) => (
    <Field id={id} label={c(label)} hint={hint} error={errorFor(field)} inline>
      <div className="finishing-strength grid grid-cols-[minmax(0,1fr)_3.25rem] items-center gap-2 min-w-0">
        <RangeField
          bare
          id={`${id}-slider`}
          min={range?.min}
          max={range?.max}
          step="0.05"
          value={values[field]}
          onChange={() => {}}
          onChangeRaw={(raw) => onChange({ [field]: raw })}
          onBlur={() => onBlur(field)}
          ariaLabel={c(label)}
          invalid={Boolean(errorFor(field))}
          describedBy={description(id, errorFor(field), hint)}
        />
        <input
          id={id}
          className="px-1.5 text-center"
          type="number"
          min={range?.min}
          max={range?.max}
          step="0.05"
          value={values[field]}
          onChange={(event) => onChange({ [field]: event.target.value })}
          onBlur={() => onBlur(field)}
          aria-invalid={Boolean(errorFor(field))}
          aria-describedby={description(id, errorFor(field), hint)}
        />
      </div>
    </Field>
  );

  return (
    <div className="grid gap-1">
      <p className="mt-0 mx-0 mb-1 text-muted text-2xs leading-[1.5]">
        {c("Optional enhancements for any recipe. Choose when DLSS runs.")}
      </p>
      <section className="finishing-card rounded-none bg-transparent data-[enabled=true]:border-l-2 data-[enabled=true]:border-l-[color-mix(in_srgb,var(--accent)_60%,transparent)] data-[enabled=true]:rounded-r-sm data-[enabled=true]:bg-[color-mix(in_srgb,var(--surface-2)_65%,transparent)] data-[enabled=true]:pl-2 min-w-0 overflow-hidden" data-enabled={values.finalCleanup} aria-label={c("Artifact cleanup")}>
        <div className="py-1 px-0.5">
          {toggle(
            "final-cleanup", "finalCleanup", "Artifact cleanup",
            "Suppresses low-contrast artifacts in flat regions while protecting hair, facial features, fabric, and structural edges.",
          )}
        </div>
        {(values.finalCleanup || errorFor("finalCleanupStrength")) && (
          <div className="grid gap-1.5 pt-1 px-0.5 pb-1.5">
            {strength(
              "final-cleanup-strength", "finalCleanupStrength", "Cleanup strength",
              limits?.final_cleanup_strength,
              limits && c(
                "{strength} is validated for 4096-pixel output; stronger values may soften fine textures.",
                { strength: String(limits.final_cleanup_strength.recommended) },
              ),
            )}
          </div>
        )}
      </section>
      <section
        className="finishing-card border-t border-t-[color-mix(in_srgb,var(--line)_45%,transparent)] pt-1 rounded-none bg-transparent data-[enabled=true]:border-l-2 data-[enabled=true]:border-l-[color-mix(in_srgb,var(--accent)_60%,transparent)] data-[enabled=true]:rounded-r-sm data-[enabled=true]:bg-[color-mix(in_srgb,var(--surface-2)_65%,transparent)] data-[enabled=true]:pl-2 min-w-0 overflow-hidden"
        data-enabled={values.restorationMode !== "off"}
        aria-label={c("Restoration")}
      >
        <div className="py-1 px-0.5">
          <Field
            id="restoration-mode"
            label={c("Restoration")}
            hint={c("Choose one same-resolution finishing method. Neural modes require locally installed weights.")}
            error={errorFor("restorationMode")}
            inline
          >
            <Select
              id="restoration-mode"
              compact
              value={values.restorationMode}
              onChange={(value) => onChange({
                restorationMode: value as GenerationFormValues["restorationMode"],
              })}
              invalid={Boolean(errorFor("restorationMode"))}
              describedBy={description(
                "restoration-mode",
                errorFor("restorationMode"),
                c("Choose one same-resolution finishing method. Neural modes require locally installed weights."),
              )}
              options={(limits?.restoration_modes ?? [values.restorationMode]).map((mode) => ({
                value: mode,
                label: c(publishedLabel(limits?.restoration_mode_labels, mode)),
              }))}
            />
          </Field>
        </div>
        {(values.restorationMode !== "off" || errorFor("restorationStrength")) && (
          <div className="grid gap-1.5 pt-1 px-0.5 pb-1.5">
            {strength(
              "restoration-strength",
              "restorationStrength",
              "Restoration strength",
              limits?.restoration_strength,
              c("1 applies the full result; lower values blend more of the original image back in."),
            )}
          </div>
        )}
      </section>
      <section className="finishing-card border-t border-t-[color-mix(in_srgb,var(--line)_45%,transparent)] pt-1 rounded-none bg-transparent data-[enabled=true]:border-l-2 data-[enabled=true]:border-l-[color-mix(in_srgb,var(--accent)_60%,transparent)] data-[enabled=true]:rounded-r-sm data-[enabled=true]:bg-[color-mix(in_srgb,var(--surface-2)_65%,transparent)] data-[enabled=true]:pl-2 min-w-0 overflow-hidden" data-enabled={values.tonalBalance} aria-label={c("Automatic tonal correction")}>
        <div className="py-1 px-0.5">
          {toggle(
            "tonal-balance", "tonalBalance", "Automatic tonal correction",
            "Preserves image color while correcting a conservative global cast and mapping perceptual endpoints to deep black and true white.",
          )}
        </div>
      </section>
      <section className="finishing-card border-t border-t-[color-mix(in_srgb,var(--line)_45%,transparent)] pt-1 rounded-none bg-transparent data-[enabled=true]:border-l-2 data-[enabled=true]:border-l-[color-mix(in_srgb,var(--accent)_60%,transparent)] data-[enabled=true]:rounded-r-sm data-[enabled=true]:bg-[color-mix(in_srgb,var(--surface-2)_65%,transparent)] data-[enabled=true]:pl-2 min-w-0 overflow-hidden" data-enabled={values.dlss5Enabled} aria-label="DLSS 5">
        <div className="py-1 px-0.5">
          {toggle(
            "dlss5-enabled", "dlss5Enabled", "DLSS 5",
            "Runs DLSS5NR without changing image size. Requires locally installed weights.",
            values.dlss5Enabled ? errorFor("dlss5Enabled") : dlssError,
          )}
        </div>
        {(values.dlss5Enabled || dlssError) && (
          <div className="grid gap-1.5 pt-1 px-0.5 pb-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Badge tone={recommended ? "accent" : "neutral"}>
                {c(recommended ? "Bright natural" : "Custom")}
              </Badge>
              <Button
                id="dlss5-bright-natural"
                variant="text"
                className="text-accent-ink text-2xs py-[5px] disabled:text-muted disabled:opacity-55"
                disabled={recommended || brightNaturalForm === undefined}
                icon={<RotateCcw size={13} aria-hidden="true" />}
                onClick={() => brightNaturalForm && onChange({ ...brightNaturalForm })}
                aria-label={c("Reset to bright natural")}
              >
                {c("Restore recommended")}
              </Button>
            </div>
            <Field
              id="dlss5-position"
              label={c("Processing order")}
              inline
              error={errorFor("dlss5Position")}
              hint={c("Before upscaling runs once on the base image, after generation checks. Final step runs after upscaling and all other enhancements.")}
            >
              <Select
                id="dlss5-position"
                compact
                value={values.dlss5Position}
                onChange={(value) => onChange({ dlss5Position: value })}
                invalid={Boolean(errorFor("dlss5Position"))}
                describedBy={description(
                  "dlss5-position", errorFor("dlss5Position"),
                  c("Before upscaling runs once on the base image, after generation checks. Final step runs after upscaling and all other enhancements."),
                )}
                options={(dlss5?.positions ?? [values.dlss5Position]).map((position) => ({
                  value: position,
                  label: c(publishedLabel(dlss5?.position_labels, position)),
                }))}
              />
            </Field>
            {strength(
              "dlss5-intensity", "dlss5Intensity", "Intensity", dlss5?.intensity,
              brightNatural && c(
                "{intensity} is the bright-natural default. Lower values preserve more of the source; 0 leaves it unchanged.",
                { intensity: brightNatural.intensity },
              ),
            )}
            <StudioDisclosure
              id="dlss5-advanced"
              title={c("Advanced DLSS settings")}
              forceOpen={advancedError}
            >
              <Field id="dlss5-style" label={c("Style")} inline error={errorFor("dlss5Style")}>
                <Select
                  id="dlss5-style"
                  compact
                  value={values.dlss5Style}
                  onChange={(value) => onChange({ dlss5Style: value })}
                  invalid={Boolean(errorFor("dlss5Style"))}
                  describedBy={description("dlss5-style", errorFor("dlss5Style"))}
                  options={styles.map((style) => ({
                    value: String(style),
                    label: style === brightNatural?.style
                      ? c("Style {style} (recommended)", { style })
                      : c("Style {style}", { style }),
                  }))}
                />
              </Field>
              {([
                {
                  id: "dlss5-tone", field: "dlss5Tone", label: "Tone", range: dlss5?.tone,
                  hint: dlss5 && brightNatural && c(
                    "Tone conditioning from {min} to {max}. Bright natural uses {tone}; this is not an exposure adjustment.",
                    { min: dlss5.tone.min, max: dlss5.tone.max, tone: brightNatural.tone },
                  ),
                },
                {
                  id: "dlss5-structure", field: "dlss5Structure", label: "Structure",
                  range: dlss5?.structure,
                  hint: dlss5 && brightNatural && c(
                    "Structure conditioning from {min} to {max}. Keep {structure} for the recommended natural response.",
                    { min: dlss5.structure.min, max: dlss5.structure.max, structure: brightNatural.structure },
                  ),
                },
              ] as const).map(({ id, field, label, range, hint }) => (
                <Field key={id} id={id} label={c(label)} inline hint={hint} error={errorFor(field)}>
                  <input
                    id={id} type="number" min={range?.min} max={range?.max} step="0.1"
                    value={values[field]}
                    onChange={(event) => onChange({ [field]: event.target.value })}
                    onBlur={() => onBlur(field)}
                    aria-invalid={Boolean(errorFor(field))}
                    aria-describedby={description(id, errorFor(field), hint)}
                  />
                </Field>
              ))}
              {toggle(
                "dlss5-auto-mask", "dlss5AutoMask", "Automatic mask",
                "Uses automatic mask conditioning. Disable for manual structure conditioning; skin response is then ignored.",
              )}
              <Field
                id="dlss5-skin" label={c("Skin response")} inline error={errorFor("dlss5Skin")}
                hint={skinHint}
              >
                <input
                  id="dlss5-skin" type="number" min={dlss5?.skin.min} max={dlss5?.skin.max} step="0.1"
                  disabled={!values.dlss5AutoMask && !errorFor("dlss5Skin")}
                  value={values.dlss5Skin}
                  onChange={(event) => onChange({ dlss5Skin: event.target.value })}
                  onBlur={() => onBlur("dlss5Skin")}
                  aria-invalid={Boolean(errorFor("dlss5Skin"))}
                  aria-describedby={description("dlss5-skin", errorFor("dlss5Skin"), skinHint)}
                />
              </Field>
              <Field
                id="dlss5-seed" label={c("Seed")} inline error={errorFor("dlss5Seed")}
                hint={seedHint}
              >
                <input
                  id="dlss5-seed" type="text" value={values.dlss5Seed}
                  onChange={(event) => onChange({ dlss5Seed: event.target.value })}
                  onBlur={() => onBlur("dlss5Seed")}
                  aria-invalid={Boolean(errorFor("dlss5Seed"))}
                  aria-describedby={description("dlss5-seed", errorFor("dlss5Seed"), seedHint)}
                />
              </Field>
            </StudioDisclosure>
          </div>
        )}
      </section>
    </div>
  );
}
