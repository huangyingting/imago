import { Info } from "lucide-react";
import { type CSSProperties, useEffect } from "react";

import { Tooltip } from "../../../components/Tooltip";
import { useI18n } from "../../../i18n";
import { MAX_LORAS } from "../../../lib/generation";
import type {
  LoraCollectionItem,
  LoraSelection,
} from "../../../types/api";
import { useStudioPreferences } from "../state/useStudioPreferences";
import { composerText } from "../text";
import type { LoraItemGroup } from "./catalog";

export interface SemanticControlGroupListProps {
  groups: LoraItemGroup[];
  idPrefix: string;
  stack: LoraSelection[];
  onStrengthChange: (item: LoraCollectionItem, strength: number) => void;
}

type SemanticSliderStyle = CSSProperties & {
  "--recommended-start": string;
  "--recommended-end": string;
};

function toggleSetItem(current: Set<string>, key: string): Set<string> {
  const next = new Set(current);
  if (next.has(key)) {
    next.delete(key);
  } else {
    next.add(key);
  }
  return next;
}

function recommendedStrengthRange(
  item: LoraCollectionItem,
): [number, number] {
  return [
    item.recommended_min_strength ?? item.min_strength,
    item.recommended_max_strength ?? item.max_strength,
  ];
}

function formatStrengthEndpoint(value: number): string {
  return `${value > 0 ? "+" : ""}${value}`;
}

export function SemanticControlGroupList({
  groups,
  idPrefix,
  stack,
  onStrengthChange,
}: SemanticControlGroupListProps) {
  const { locale } = useI18n();
  const [showAllCategories, setShowAllCategories] = useStudioPreferences(`semantic:${idPrefix}:show-all`);
  const [extremeRangeCategories, setExtremeRangeCategories] = useStudioPreferences(`semantic:${idPrefix}:extreme`);

  useEffect(() => {
    const activeExtremeCategories = groups
      .filter(({ items }) =>
        items.some((item) => {
          const strength = stack.find(
            (entry) => entry.name === item.path,
          )?.strength;
          const [recommendedMinimum, recommendedMaximum] =
            recommendedStrengthRange(item);
          return (
            strength !== undefined &&
            (strength < recommendedMinimum || strength > recommendedMaximum)
          );
        }),
      )
      .map(({ category, order }) => `${order}:${category}`);
    if (activeExtremeCategories.length === 0) return;
    setExtremeRangeCategories((current) => {
      const next = new Set(current);
      activeExtremeCategories.forEach((key) => next.add(key));
      return next.size === current.size ? current : next;
    });
  }, [groups, stack, setExtremeRangeCategories]);

  return groups.map(({ category, order, items }) => {
    const categoryKey = `${order}:${category}`;
    const showAll = showAllCategories.has(categoryKey);
    const useExtremeRange = extremeRangeCategories.has(categoryKey);
    const hasUncommon = items.some((item) => item.default_visible === false);
    const hasExtendedRange = items.some((item) => {
      const [recommendedMinimum, recommendedMaximum] =
        recommendedStrengthRange(item);
      return (
        recommendedMinimum > item.min_strength ||
        recommendedMaximum < item.max_strength
      );
    });
    const visibleItems = items.filter(
      (item) =>
        item.default_visible !== false ||
        showAll ||
        stack.some((entry) => entry.name === item.path),
    );

    return (
      <div className="semantic-controls__group" key={order}>
        <div className="semantic-controls__group-heading">
          <span className="semantic-controls__category">{category}</span>
          <span className="semantic-controls__switches">
            {hasUncommon && (
              <button
                type="button"
                className="semantic-controls__switch"
                role="switch"
                aria-checked={showAll}
                aria-label={`${composerText(locale, "Show all")}: ${category}`}
                onClick={() =>
                  setShowAllCategories((current) =>
                    toggleSetItem(current, categoryKey),
                  )
                }
              >
                <span
                  className="semantic-controls__switch-track"
                  aria-hidden="true"
                />
                <span>{composerText(locale, "Show all")}</span>
              </button>
            )}
            {hasExtendedRange && (
              <button
                type="button"
                className="semantic-controls__switch semantic-controls__switch--extreme"
                role="switch"
                aria-checked={useExtremeRange}
                aria-label={`${composerText(
                  locale,
                  "Extreme range",
                )}: ${category}`}
                onClick={() =>
                  setExtremeRangeCategories((current) =>
                    toggleSetItem(current, categoryKey),
                  )
                }
              >
                <span
                  className="semantic-controls__switch-track"
                  aria-hidden="true"
                />
                <span>{composerText(locale, "Extreme range")}</span>
              </button>
            )}
          </span>
        </div>
        {visibleItems.map((item) => {
          const strength =
            stack.find((entry) => entry.name === item.path)?.strength ?? 0;
          const inputId = `${idPrefix}-${item.id}`;
          const [recommendedMinimum, recommendedMaximum] =
            recommendedStrengthRange(item);
          const sliderMinimum = useExtremeRange
            ? item.min_strength
            : recommendedMinimum;
          const sliderMaximum = useExtremeRange
            ? item.max_strength
            : recommendedMaximum;
          const rangeSpan = item.max_strength - item.min_strength;
          const sliderStyle: SemanticSliderStyle = {
            "--recommended-start": `${
              ((recommendedMinimum - item.min_strength) / rangeSpan) * 100
            }%`,
            "--recommended-end": `${
              ((recommendedMaximum - item.min_strength) / rangeSpan) * 100
            }%`,
          };

          return (
            <label
              className="semantic-control"
              key={item.path}
              htmlFor={inputId}
            >
              <span className="semantic-control__label">
                <span>{item.label}</span>
                {item.guidance && (
                  <Tooltip label={item.guidance} placement="top">
                    <span
                      className="field__info"
                      role="img"
                      tabIndex={0}
                      aria-label={composerText(locale, "About {label}", {
                        label: item.label,
                      })}
                    >
                      <Info size={13} aria-hidden="true" />
                    </span>
                  </Tooltip>
                )}
              </span>
              <span
                className={
                  sliderMinimum < recommendedMinimum
                    ? "semantic-control__endpoint semantic-control__endpoint--extreme"
                    : "semantic-control__endpoint"
                }
              >
                {formatStrengthEndpoint(sliderMinimum)}
              </span>
              <input
                id={inputId}
                className={
                  useExtremeRange
                    ? "slider semantic-control__slider semantic-control__slider--extreme"
                    : "slider semantic-control__slider"
                }
                type="range"
                min={sliderMinimum}
                max={sliderMaximum}
                step={item.step}
                value={strength}
                style={sliderStyle}
                list={`${inputId}-ticks`}
                disabled={strength === 0 && stack.length >= MAX_LORAS}
                onChange={(event) =>
                  onStrengthChange(item, Number(event.target.value))
                }
              />
              <datalist id={`${inputId}-ticks`}>
                <option
                  value={0}
                  label={composerText(
                    locale,
                    item.min_strength < 0 && item.max_strength > 0
                      ? "Neutral 0"
                      : "Off 0",
                  )}
                />
              </datalist>
              <span
                className={
                  sliderMaximum > recommendedMaximum
                    ? "semantic-control__endpoint semantic-control__endpoint--extreme"
                    : "semantic-control__endpoint"
                }
              >
                {formatStrengthEndpoint(sliderMaximum)}
              </span>
              <output>{strength.toFixed(1)}</output>
            </label>
          );
        })}
      </div>
    );
  });
}
