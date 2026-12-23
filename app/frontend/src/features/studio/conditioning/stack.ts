import type { LoraCollectionItem, LoraSelection } from "../../../types/api";
import { initialLoraTriggers } from "./triggers";

export function selectCharacterInStack(
  current: LoraSelection[],
  selected: LoraCollectionItem | undefined,
  characterPaths: Set<string>,
): LoraSelection[] {
  const withoutCharacters = current.filter(
    (entry) => !characterPaths.has(entry.name),
  );
  return selected
    ? [
        {
          name: selected.path,
          strength: selected.default_strength,
          triggers: initialLoraTriggers(selected),
        },
        ...withoutCharacters,
      ]
    : withoutCharacters;
}
