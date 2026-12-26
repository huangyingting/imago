import { FileJson2, Images, Plus } from "lucide-react";

import { SegmentedControl } from "../../../components/SegmentedControl";
import { Button, Disclosure, EmptyState, FileButton, SearchInput } from "../../../components/ui";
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
    <section className="surface-stack workflow-catalog gap-3">
      <div className="surface-row surface-row--between surface-row--wrap gap-2.5 max-tablet:gap-2">
        <SegmentedControl
          mode="tabs"
          bare
          className="surface-row surface-row--wrap surface-row--tight max-tablet:flex-nowrap max-tablet:overflow-x-auto max-tablet:max-w-full max-tablet:pb-0.5 scroll-none [&_.chip]:max-tablet:flex-none"
          optionClassName="chip"
          ariaLabel={t("Template categories")}
          value={categoryFilter}
          onChange={setCategoryFilter}
          options={[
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
          ]}
        />
        <div className="surface-row surface-row--wrap surface-row--tight max-w-full max-tablet:w-full max-tablet:flex-wrap">
          <SearchInput
            className="flex-[1_1_140px] w-[188px] max-w-full max-tablet:flex-[1_1_100%] max-tablet:min-w-0 max-tablet:w-full"
            value={searchQuery}
            onChange={setSearchQuery}
            placeholder={t("Search templates…")}
            ariaLabel={t("Search templates…")}
            clearLabel={t("Clear")}
          />
          {onImportTemplate && (
            <FileButton
              variant="secondary"
              accept=".json,application/json"
              icon={<FileJson2 size={15} aria-hidden="true" />}
              onFiles={(files) => {
                void handleImportTemplateFile(files[0]);
              }}
            >
              <span>{t("Import JSON")}</span>
            </FileButton>
          )}
          <Button
            variant="primary"
            onClick={onCreateTemplate}
          >
            <Plus size={15} aria-hidden="true" />
            <span>{t("New template")}</span>
          </Button>
        </div>
      </div>

      {stagedImageIds.length > 0 && (
        <div className="surface-toolbar surface-toolbar--accent text-sm">
          <div className="inline-flex items-center gap-2 font-medium">
            <Images size={15} aria-hidden="true" />
            <span>
              {t(
                "{count} photo(s) selected from Gallery — pick a template below to auto-fill them.",
                { count: stagedImageIds.length },
              )}
            </span>
          </div>
          {onClearStagedImages && (
            <Button
              variant="secondary"
              size="small"
              onClick={onClearStagedImages}
            >
              {t("Clear")}
            </Button>
          )}
        </div>
      )}

      {filteredTemplates.length === 0 ? (
        <EmptyState as="div" compact description={t("No templates match your filter.")} />
      ) : (
        <>
          {availableTemplates.length > 0 && (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(264px,1fr))] gap-2.5">
              {availableTemplates.map((template) =>
                renderTemplateCard(template),
              )}
            </div>
          )}

          {unavailableTemplates.length > 0 && (
            <Disclosure
              as="details"
              className="workflow-unavailable-group mt-2 border-t border-t-line pt-3"
              toggleClassName="text-xs font-medium text-muted mb-3 hover:text-ink"
              title={t("Unavailable templates ({count}) — missing required model", {
                count: unavailableTemplates.length,
              })}
              open={availableTemplates.length === 0 ? true : undefined}
              contentClassName="grid grid-cols-[repeat(auto-fill,minmax(264px,1fr))] gap-2.5"
            >
              {unavailableTemplates.map((template) =>
                renderTemplateCard(template),
              )}
            </Disclosure>
          )}
        </>
      )}
    </section>
  );
}
