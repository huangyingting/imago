import type { Locale } from "../../../i18n";
import type { LoraCollectionItem } from "../../../types/api";
import { composerText } from "../text";

export function loraMetadataHint(
  item: LoraCollectionItem | undefined,
  locale: Locale,
): string | null {
  if (!item) {
    return null;
  }
  const parts: string[] = [];
  if (item.description) {
    parts.push(item.description);
  }
  if (item.trigger_words?.length) {
    const prefix =
      item.trigger_policy === "required_one"
        ? item.trigger_words.length === 1
          ? composerText(locale, "Automatic prompt trigger")
          : composerText(locale, "Choose one automatic prompt trigger")
        : composerText(
            locale,
            item.trigger_words.length === 1
              ? "Optional trigger"
              : "Optional triggers",
          );
    parts.push(`${prefix}: ${item.trigger_words.join("; ")}.`);
  }
  if (item.guidance) {
    parts.push(item.guidance);
  }
  return parts.length > 0 ? parts.join(" ") : null;
}

export function initialLoraTriggers(item: LoraCollectionItem): string[] {
  return item.trigger_policy === "required_one" && item.trigger_words?.[0]
    ? [item.trigger_words[0]]
    : [];
}

export function styleOptionHint(
  item: LoraCollectionItem,
  locale: Locale,
): string | undefined {
  const trigger =
    item.trigger_policy === "required_one" && item.trigger_words?.length
      ? composerText(locale, "Trigger added by default")
      : undefined;
  return [item.category, trigger].filter(Boolean).join(" · ") || undefined;
}
