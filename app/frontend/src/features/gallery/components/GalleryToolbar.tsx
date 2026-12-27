import {
  CheckSquare,
  Heart,
  RefreshCw,
  Trash2,
} from "lucide-react";
import type { RefObject } from "react";

import { useI18n } from "../../../i18n";
import { Badge, IconButton, SearchInput, SegmentedControl, Select } from "../../../ui";
import {
  ASPECT_OPTIONS,
  DENSITIES,
  ORIGINS,
  SORT_OPTIONS,
  type GalleryAspect,
  type GalleryDensity,
  type GalleryOrigin,
  type GallerySort,
} from "../domain";

export interface GalleryToolbarProps {
  searchRef: RefObject<HTMLInputElement | null>;
  query: string;
  onQueryChange: (next: string) => void;
  onClearQuery: () => void;
  origin: GalleryOrigin;
  onOriginChange: (next: GalleryOrigin) => void;
  total: number | null;
  loadedCount: number;
  hasNextCursor: boolean;
  sortOrder: GallerySort;
  onSortChange: (next: GallerySort) => void;
  aspectMode: GalleryAspect;
  onAspectChange: (next: GalleryAspect) => void;
  density: GalleryDensity;
  onDensityChange: (next: GalleryDensity) => void;
  favoritesOnly: boolean;
  favoriteCount: number | null;
  onToggleFavoritesOnly: () => void;
  selectionMode: boolean;
  selectionModeButtonRef: RefObject<HTMLButtonElement | null>;
  onToggleSelectionMode: () => void;
  loading: boolean;
  onRefresh: () => void;
  onOpenTrash: () => void;
}

export function GalleryToolbar({
  searchRef,
  query,
  onQueryChange,
  onClearQuery,
  origin,
  onOriginChange,
  total,
  loadedCount,
  hasNextCursor,
  sortOrder,
  onSortChange,
  aspectMode,
  onAspectChange,
  density,
  onDensityChange,
  favoritesOnly,
  favoriteCount,
  onToggleFavoritesOnly,
  selectionMode,
  selectionModeButtonRef,
  onToggleSelectionMode,
  loading,
  onRefresh,
  onOpenTrash,
}: GalleryToolbarProps) {
  const { locale, t } = useI18n();

  return (
    <header className="gallery-header min-w-0">
      <div className="gallery-discovery flex items-center gap-2.5 flex-wrap min-w-0 flex-1 max-tablet:items-stretch max-tablet:flex-col max-tablet:gap-1.5 max-tablet:w-full max-tablet:flex-none">
        <SearchInput
          inputRef={searchRef}
          role="search"
          className="min-w-[160px] flex-1 max-tablet:w-full max-tablet:basis-auto"
          value={query}
          onChange={onQueryChange}
          onClear={onClearQuery}
          placeholder={t("Search prompts, filenames, and models")}
          ariaLabel={t("Search gallery")}
          clearLabel={t("Clear gallery search")}
          maxLength={256}
        />
        <div className="flex items-center gap-2 flex-none max-desktop:flex-auto max-desktop:min-w-0 max-desktop:flex-wrap max-tablet:w-full max-tablet:gap-1.5">
          <div className="gallery-origin w-[136px] flex-none max-desktop:w-[120px]">
            <Select
              id="gallery-origin"
              compact
              ariaLabel={t("Filter gallery by origin")}
              value={origin}
              options={ORIGINS.map((option) => ({
                value: option.id,
                label: t(option.label),
              }))}
              onChange={(value) => {
                const option = ORIGINS.find((item) => item.id === value);
                if (option) onOriginChange(option.id);
              }}
            />
          </div>
          {(total !== null || loadedCount > 0) && (
            <Badge
              tone="neutral"
              mono
              className="count-chip py-[5px] px-[11px] border border-line tracking-[0.08em]"
            >
              {total !== null
                ? total.toLocaleString(locale)
                : loadedCount.toLocaleString(locale)}
              {total === null && hasNextCursor ? "+" : ""}
            </Badge>
          )}
          <div className="w-[132px] flex-none max-desktop:w-28">
            <Select
              id="gallery-sort"
              compact
              ariaLabel={t("Sort gallery")}
              value={sortOrder}
              options={SORT_OPTIONS.map((option) => ({
                value: option.id,
                label: t(option.label),
              }))}
              onChange={(value) => {
                const option = SORT_OPTIONS.find((item) => item.id === value);
                if (option) onSortChange(option.id);
              }}
            />
          </div>
          <SegmentedControl
            options={ASPECT_OPTIONS.map((option) => ({
              id: option.id,
              label: t(option.label),
            }))}
            value={aspectMode}
            onChange={onAspectChange}
            ariaLabel={t("Gallery aspect ratio")}
          />
          <div className="gallery-density w-28 flex-none max-desktop:w-24">
            <Select
              id="gallery-density"
              compact
              ariaLabel={t("Gallery tile size")}
              value={density}
              options={DENSITIES.map((option) => ({
                value: option.id,
                label: t(option.label),
              }))}
              onChange={(value) => {
                const option = DENSITIES.find((item) => item.id === value);
                if (option) onDensityChange(option.id);
              }}
            />
          </div>
          <IconButton
            label={t("Show saved images only")}
            tooltip={
              favoritesOnly
                ? t("Show the whole library")
                : favoriteCount === null
                  ? t("Show saved images")
                  : t("Show saved images ({count})", {
                      count: favoriteCount.toLocaleString(locale),
                    })
            }
            active={favoritesOnly}
            aria-pressed={favoritesOnly}
            onClick={onToggleFavoritesOnly}
          >
            <Heart size={17} aria-hidden="true" />
          </IconButton>
          <IconButton
            ref={selectionModeButtonRef}
            label={
              selectionMode ? t("Leave selection mode") : t("Select images")
            }
            active={selectionMode}
            aria-pressed={selectionMode}
            onClick={onToggleSelectionMode}
          >
            <CheckSquare size={17} aria-hidden="true" />
          </IconButton>
          <IconButton
            label={t("Open the trash")}
            tooltip={t("Trash")}
            onClick={onOpenTrash}
          >
            <Trash2 size={17} aria-hidden="true" />
          </IconButton>
          <IconButton
            label={t("Refresh gallery")}
            onClick={onRefresh}
            disabled={loading}
            aria-busy={loading}
          >
            <RefreshCw
              size={17}
              className={loading ? "spin" : undefined}
              aria-hidden="true"
            />
          </IconButton>
        </div>
      </div>
    </header>
  );
}
