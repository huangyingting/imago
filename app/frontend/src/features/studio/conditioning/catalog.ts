import type { Locale } from "../../../i18n";
import type {
  LoraCollection,
  LoraCollectionItem,
  LoraSelection,
} from "../../../types/api";
import { composerText } from "../text";

const LORA_CATEGORY_ORDER = [
  "Photography",
  "Illustration",
  "Effects",
  "Sensitive photography",
  "Sensitive illustration",
  "Adult concepts",
  "Global",
  "Women",
  "Men",
  "Face & hair",
  "Skin & appearance",
  "Body proportions",
  "Adult anatomy",
  "Framing & composition",
  "Lighting & color",
  "Detail",
];

export type LocalizedLoraItem = LoraCollectionItem & {
  categoryOrder?: string;
  topCategory?: string;
  topCategoryLabel?: string;
  groupLabel?: string;
  collectionDescription?: string;
  collectionGuidance?: string;
  kind: LoraCollection["kind"];
};

export interface LoraItemGroup {
  category: string;
  order: string;
  items: LocalizedLoraItem[];
}

export interface LocalizedLoraCatalog {
  items: LocalizedLoraItem[];
  itemsByPath: Map<string, LocalizedLoraItem>;
  characterItems: LocalizedLoraItem[];
  stackableItems: LocalizedLoraItem[];
  controlItems: LocalizedLoraItem[];
  imageControlItems: LocalizedLoraItem[];
  styleItems: LocalizedLoraItem[];
  characterPaths: Set<string>;
  controlPaths: Set<string>;
  humanControlPaths: Set<string>;
  imageControlPaths: Set<string>;
  stylePaths: Set<string>;
  controlGroups: LoraItemGroup[];
  imageControlGroups: LoraItemGroup[];
}

function localizedLoraItem(
  item: LoraCollectionItem,
  locale: Locale,
  inheritedGuidance?: string,
): LoraCollectionItem {
  const translation = item.translations?.[locale];
  return {
    ...item,
    label: translation?.label ?? item.label,
    description: translation?.description ?? item.description,
    category: translation?.category ?? item.category,
    low_label: translation?.low_label ?? item.low_label,
    high_label: translation?.high_label ?? item.high_label,
    guidance: translation?.guidance ?? inheritedGuidance ?? item.guidance,
  };
}

function groupLoraItems(
  items: LocalizedLoraItem[],
  locale: Locale,
): LoraItemGroup[] {
  const groups = new Map<string, LoraItemGroup>();
  for (const item of items) {
    const order = item.categoryOrder ?? "Other";
    const category = item.category ?? composerText(locale, "Other");
    const current = groups.get(order);
    groups.set(order, {
      category,
      order,
      items: [...(current?.items ?? []), item],
    });
  }
  return [...groups.values()].sort((left, right) => {
    const leftIndex = LORA_CATEGORY_ORDER.indexOf(left.order);
    const rightIndex = LORA_CATEGORY_ORDER.indexOf(right.order);
    return (
      (leftIndex < 0 ? LORA_CATEGORY_ORDER.length : leftIndex) -
        (rightIndex < 0 ? LORA_CATEGORY_ORDER.length : rightIndex) ||
      left.order.localeCompare(right.order)
    );
  });
}

export function createLocalizedLoraCatalog(
  collections: LoraCollection[],
  locale: Locale,
): LocalizedLoraCatalog {
  const items = collections.flatMap((collection) => {
    const translation = collection.translations?.[locale];
    const localizedCollection = {
      ...collection,
      label: translation?.label ?? composerText(locale, collection.label),
      category:
        translation?.category ??
        (collection.category
          ? composerText(locale, collection.category)
          : undefined),
      description:
        translation?.description ??
        (collection.description
          ? composerText(locale, collection.description)
          : undefined),
    };
    return collection.items.map((item) => {
      const localized = localizedLoraItem(item, locale, translation?.guidance);
      const topCategory = collection.category ?? collection.label;
      const topCategoryLabel =
        localizedCollection.category ?? localizedCollection.label;
      const groupLabel =
        topCategoryLabel &&
        localized.category &&
        localized.category !== topCategoryLabel
          ? `${topCategoryLabel} · ${localized.category}`
          : localized.category ?? topCategoryLabel;
      return {
        ...localized,
        kind: collection.kind,
        topCategory,
        topCategoryLabel,
        groupLabel,
        collectionDescription: localizedCollection.description,
        collectionGuidance: translation?.guidance,
        categoryOrder: item.category ?? "Other",
      };
    });
  });
  const characterItems = items.filter((item) => item.kind === "character");
  const allControlItems = items.filter((item) => item.kind === "control");
  const imageControlItems = allControlItems.filter(
    (item) => item.topCategory === "Image controls",
  );
  const controlItems = allControlItems.filter(
    (item) => item.topCategory !== "Image controls",
  );
  const styleItems = items.filter((item) => item.kind === "style");
  const otherStackableItems = items.filter(
    (item) => item.kind !== "character" && item.kind !== "style" && item.kind !== "control",
  );
  const stackableItems = [
    ...groupLoraItems(styleItems, locale).flatMap((group) => group.items),
    ...groupLoraItems(controlItems, locale).flatMap((group) => group.items),
    ...groupLoraItems(imageControlItems, locale).flatMap((group) => group.items),
    ...otherStackableItems,
  ];
  const characterPaths = new Set(characterItems.map((item) => item.path));
  const imageControlPaths = new Set(
    imageControlItems.map((item) => item.path),
  );
  const humanControlPaths = new Set(controlItems.map((item) => item.path));
  const controlPaths = new Set(allControlItems.map((item) => item.path));
  const stylePaths = new Set(styleItems.map((item) => item.path));

  return {
    items,
    itemsByPath: new Map(items.map((item) => [item.path, item])),
    characterItems,
    stackableItems,
    controlItems,
    imageControlItems,
    styleItems,
    characterPaths,
    controlPaths,
    humanControlPaths,
    imageControlPaths,
    stylePaths,
    controlGroups: groupLoraItems(controlItems, locale),
    imageControlGroups: groupLoraItems(imageControlItems, locale),
  };
}

export function loraTriggerBuckets(
  stack: LoraSelection[],
  itemsByPath: Map<string, LocalizedLoraItem>,
): Array<{ entry: LoraSelection; item: LocalizedLoraItem }> {
  return stack.flatMap((entry) => {
    const item = itemsByPath.get(entry.name);
    return item?.trigger_words?.length ? [{ entry, item }] : [];
  });
}
