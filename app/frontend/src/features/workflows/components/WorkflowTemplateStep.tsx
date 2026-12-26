import { FileJson2, Images, Plus } from "lucide-react";

import { serviceLabel } from "../../../i18n";
import type { WorkflowWizardState } from "./useWorkflowWizard";

/** Step 1: choose a template from the catalog. */
export function TemplateStep({ wizard }: { wizard: WorkflowWizardState }) {
  const {
    categories,
    stagedImageIds,
    onClearStagedImages,
    onCreateTemplate,
    onImportTemplate,
    locale,
    t,
    categoryFilter,
    setCategoryFilter,
    favoriteCount,
    searchQuery,
    setSearchQuery,
    handleImportTemplateFile,
    filteredTemplates,
    availableTemplates,
    unavailableTemplates,
    renderTemplateCard,
  } = wizard;
  return (
    <section className="workflow-catalog">
      <div className="workflow-catalog__bar">
        <div
          className="workflow-category-pills"
          role="tablist"
          aria-label={t("Template categories")}
        >
          {[
            { id: "all" as const, label: t("All templates") },
            ...(favoriteCount > 0 || categoryFilter === "favorites"
              ? [
                  {
                    id: "favorites" as const,
                    label: t("Favorites ({count})", { count: favoriteCount }),
                  },
                ]
              : []),
            ...categories.map((cat) => ({
              id: cat.id,
              label: serviceLabel(cat.label, locale, t),
            })),
          ].map((cat) => (
            <button
              key={cat.id}
              type="button"
              role="tab"
              aria-selected={categoryFilter === cat.id}
              className={`workflow-pill ${categoryFilter === cat.id ? "is-active" : ""}`}
              onClick={() => setCategoryFilter(cat.id)}
            >
              {cat.label}
            </button>
          ))}
        </div>
        <div className="workflow-catalog__actions">
          <input
            type="search"
            className="workflow-search"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder={t("Search templates…")}
            aria-label={t("Search templates…")}
          />
          {onImportTemplate && (
            <label className="button button--secondary workflow-file-button">
              <FileJson2 size={15} aria-hidden="true" />
              <span>{t("Import JSON")}</span>
              <input
                type="file"
                accept=".json,application/json"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) {
                    void handleImportTemplateFile(file);
                    event.target.value = "";
                  }
                }}
              />
            </label>
          )}
          <button
            type="button"
            className="button button--primary"
            onClick={onCreateTemplate}
          >
            <Plus size={15} aria-hidden="true" />
            <span>{t("New template")}</span>
          </button>
        </div>
      </div>

      {stagedImageIds.length > 0 && (
        <div className="workflow-staged-banner">
          <div className="workflow-staged-banner__text">
            <Images size={15} aria-hidden="true" />
            <span>
              {t(
                "{count} photo(s) selected from Gallery — pick a template below to auto-fill them.",
                { count: stagedImageIds.length },
              )}
            </span>
          </div>
          {onClearStagedImages && (
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={onClearStagedImages}
            >
              {t("Clear")}
            </button>
          )}
        </div>
      )}

      {filteredTemplates.length === 0 ? (
        <div className="workflow-empty">
          <p>{t("No templates match your filter.")}</p>
        </div>
      ) : (
        <>
          {availableTemplates.length > 0 && (
            <div className="workflow-card-grid">
              {availableTemplates.map((template) =>
                renderTemplateCard(template),
              )}
            </div>
          )}

          {unavailableTemplates.length > 0 && (
            <details
              className="workflow-unavailable-group"
              open={availableTemplates.length === 0}
            >
              <summary className="workflow-unavailable-group__summary">
                <span>
                  {t("Unavailable templates ({count}) — missing required model", {
                    count: unavailableTemplates.length,
                  })}
                </span>
              </summary>
              <div className="workflow-card-grid">
                {unavailableTemplates.map((template) =>
                  renderTemplateCard(template),
                )}
              </div>
            </details>
          )}
        </>
      )}
    </section>
  );
}
