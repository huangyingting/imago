import { Select } from "../../../components/Select";
import { SettingsSection } from "../../../components/SettingsSection";
import type { LoraSelection } from "../../../types/api";
import type { LocalizedLoraItem } from "../conditioning/catalog";
import type { StudioSettingsGroup } from "../domain/sections";
import type { ComposerTextParams } from "../text";
import { StudioField as Field } from "./StudioField";

interface CharacterSettingsProps {
  /** DOM id of the section; StudioSettingsOrder groups sections by it. */
  id: string;
  c: (key: string, params?: ComposerTextParams) => string;
  characterHint: string;
  characterItems: LocalizedLoraItem[];
  characterSummary: string;
  openSettings: Set<StudioSettingsGroup>;
  selectedCharacter: LoraSelection | null;
  selectedCharacterItem: LocalizedLoraItem | undefined;
  setCharacter: (path: string) => void;
  setLoras: (update: (stack: LoraSelection[]) => LoraSelection[]) => void;
  toggleSettings: (group: StudioSettingsGroup) => void;
}

/** Character LoRA picker and its strength and trigger. */
export function CharacterSettings({
  id,
  c,
  characterHint,
  characterItems,
  characterSummary,
  openSettings,
  selectedCharacter,
  selectedCharacterItem,
  setCharacter,
  setLoras,
  toggleSettings,
}: CharacterSettingsProps) {
  return (
    <SettingsSection
      id={id}
      title={c("Character")}
      summary={characterSummary}
      open={openSettings.has("character")}
      onToggle={() => toggleSettings("character")}
    >
      <div className="advanced-grid grid pt-0">
        <Field
          id="character"
          label={c("Character")}
          inline
          hint={characterHint}
          className="field--wide"
        >
          <Select
            id="character"
            compact
            value={selectedCharacter?.name ?? ""}
            placeholder={c("No character")}
            onChange={setCharacter}
            options={[
              { value: "", label: c("No character") },
              ...characterItems.map((item) => ({
                value: item.path,
                label: item.label,
                hint:
                  item.trigger_words?.join(", ") ||
                  item.native_label ||
                  `v${item.version}`,
              })),
            ]}
          />
        </Field>
        {selectedCharacter && selectedCharacterItem && (
          <Field id="character-weight" label={c("Character weight")} inline>
            <div className="generation-settings__steps grid grid-cols-[minmax(0,1fr)_minmax(24px,max-content)] items-center gap-2">
              <input
                id="character-weight"
                className="slider"
                type="range"
                min={selectedCharacterItem.min_strength}
                max={selectedCharacterItem.max_strength}
                step={selectedCharacterItem.step}
                value={selectedCharacter.strength}
                onChange={(event) => {
                  const strength = Number(event.target.value);
                  setLoras((current) => current.map((entry) =>
                    entry.name === selectedCharacter.name
                      ? { ...entry, strength }
                      : entry
                  ));
                }}
              />
              <output className="text-accent font-mono text-2xs font-semibold tabular-nums text-right" htmlFor="character-weight">
                {selectedCharacter.strength}
              </output>
            </div>
          </Field>
        )}
      </div>
    </SettingsSection>
  );
}
