import { MAX_LORAS } from "../../../lib/generation";
import type { LoraCollectionItem, LoraSelection } from "../../../types/api";
import { initialLoraTriggers } from "./triggers";

export interface LoraStackKinds {
  characterPaths: Set<string>;
  humanControlPaths: Set<string>;
  imageControlPaths: Set<string>;
}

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

export function setSemanticStrengthInStack(
  current: LoraSelection[],
  item: LoraCollectionItem,
  strength: number,
  kinds: LoraStackKinds,
): LoraSelection[] {
  const index = current.findIndex((entry) => entry.name === item.path);
  if (strength === 0) {
    return index < 0
      ? current
      : current.filter((_, position) => position !== index);
  }
  if (index >= 0) {
    return current.map((entry, position) =>
      position === index ? { ...entry, strength } : entry,
    );
  }
  if (current.length >= MAX_LORAS) return current;

  const targetRank = kinds.imageControlPaths.has(item.path) ? 2 : 1;
  const insertionIndex = current.findIndex((entry) => {
    if (kinds.characterPaths.has(entry.name)) return 0 > targetRank;
    if (kinds.humanControlPaths.has(entry.name)) return 1 > targetRank;
    if (kinds.imageControlPaths.has(entry.name)) return 2 > targetRank;
    return 3 > targetRank;
  });
  const insertion = insertionIndex < 0 ? current.length : insertionIndex;
  return [
    ...current.slice(0, insertion),
    {
      name: item.path,
      strength,
      triggers: initialLoraTriggers(item),
    },
    ...current.slice(insertion),
  ];
}
