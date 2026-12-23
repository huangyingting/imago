import { isMessageKey, useI18n } from "../../../i18n";
import type { WorkflowTemplateShot } from "../../../types/api";
import { SHOT_ASPECT_PRESETS, shotAspectPresetId, withShotAspect } from "../domain";

/** A shot's aspect preset. ``allowSourceSize`` offers keeping the source
 * photo's size, which only a source-canvas reference mode can honour. */
export function ShotAspectSelect<T extends WorkflowTemplateShot>({
  shot,
  onChange,
  disabled = false,
  allowSourceSize = true,
}: {
  shot: T;
  onChange: (shot: T) => void;
  disabled?: boolean;
  allowSourceSize?: boolean;
}) {
  const { t } = useI18n();
  return (
    <select
      className="workflow-shot-aspect"
      aria-label={t("Shot aspect ratio")}
      disabled={disabled}
      value={shotAspectPresetId(shot)}
      onChange={(event) => onChange(withShotAspect(shot, event.target.value))}
    >
      {SHOT_ASPECT_PRESETS.filter((preset) => preset.id !== "source" || allowSourceSize).map((preset) => (
        <option key={preset.id} value={preset.id}>
          {isMessageKey(preset.label) ? t(preset.label) : preset.label}
        </option>
      ))}
    </select>
  );
}
