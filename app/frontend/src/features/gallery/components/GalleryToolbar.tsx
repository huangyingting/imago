import {
  CheckSquare,
  Heart,
  RefreshCw,
  Search,
  Trash2,
  X,
} from "lucide-react";
import type { RefObject } from "react";

import { useI18n } from "../../../i18n";
import { SegmentedControl, Select, Tooltip } from "../../../ui";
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
    <header className="gallery-header">
      <div className="gallery-discovery">
        <div className="search-input gallery-search" role="search">
          <Search size={16} aria-hidden="true" />
          <input
            ref={searchRef}
            type="search"
            value={query}
            onChange={(event) => onQueryChange(event.target.value)}
            placeholder={t("Search prompts, filenames, and models")}
            aria-label={t("Search gallery")}
            maxLength={256}
          />
          {query && (
            <button
              type="button"
              className="search-input__clear"
              onClick={onClearQuery}
              aria-label={t("Clear gallery search")}
            >
              <X size={14} aria-hidden="true" />
            </button>
          )}
        </div>
        <div className="gallery-discovery__actions">
          <SegmentedControl
            options={ORIGINS.map((option) => ({
              id: option.id,
              label: t(option.label),
            }))}
            value={origin}
            onChange={onOriginChange}
            ariaLabel={t("Filter gallery by origin")}
          />
          {(total !== null || loadedCount > 0) && (
            <span className="badge badge--neutral badge--mono count-chip">
              {total !== null
                ? total.toLocaleString(locale)
                : loadedCount.toLocaleString(locale)}
              {total === null && hasNextCursor ? "+" : ""}
            </span>
          )}
          <div className="gallery-sort">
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
          <div className="gallery-density">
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
          <Tooltip
            label={
              favoritesOnly
                ? t("Show the whole library")
                : favoriteCount === null
                  ? t("Show saved images")
                  : t("Show saved images ({count})", {
                      count: favoriteCount.toLocaleString(locale),
                    })
            }
            placement="bottom"
          >
            <button
              type="button"
              className={`icon-button ${favoritesOnly ? "is-active" : ""}`.trim()}
              onClick={onToggleFavoritesOnly}
              aria-pressed={favoritesOnly}
              aria-label={t("Show saved images only")}
            >
              <Heart size={17} aria-hidden="true" />
            </button>
          </Tooltip>
          <Tooltip
            label={
              selectionMode ? t("Leave selection mode") : t("Select images")
            }
            placement="bottom"
          >
            <button
              type="button"
              className={`icon-button ${selectionMode ? "is-active" : ""}`.trim()}
              onClick={onToggleSelectionMode}
              aria-pressed={selectionMode}
              aria-label={
                selectionMode ? t("Leave selection mode") : t("Select images")
              }
              ref={selectionModeButtonRef}
            >
              <CheckSquare size={17} aria-hidden="true" />
            </button>
          </Tooltip>
          <Tooltip label={t("Trash")} placement="bottom">
            <button
              type="button"
              className="icon-button"
              onClick={onOpenTrash}
              aria-label={t("Open the trash")}
            >
              <Trash2 size={17} aria-hidden="true" />
            </button>
          </Tooltip>
          <Tooltip label={t("Refresh gallery")} placement="bottom">
            <button
              type="button"
              className="icon-button"
              onClick={onRefresh}
              disabled={loading}
              aria-busy={loading}
              aria-label={t("Refresh gallery")}
            >
              <RefreshCw
                size={17}
                className={loading ? "spin" : undefined}
                aria-hidden="true"
              />
            </button>
          </Tooltip>
        </div>
      </div>
    </header>
  );
}
