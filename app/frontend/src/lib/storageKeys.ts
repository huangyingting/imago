/** Single registry of browser storage keys used by Imago Studio. */
export const STORAGE_KEYS = {
  theme: "imago-studio:theme",
  view: "imago-studio:view",
  locale: "imago-studio:locale",
  galleryDensity: "imago-studio:gallery-density",
  galleryAspect: "imago-studio:gallery-aspect",
  gallerySort: "imago-studio:gallery-sort",
  editSession: "imago-studio:edit-session",
  selectedComparison: "imago-studio:selected-comparison",
  workflowRun: "imago-studio:workflow-run",
  favoriteTemplates: "imago-studio:favorite-templates",
  /** Session storage: the Studio composer's unsent form. */
  studioDraft: "imago-studio-draft-v16",
  /** Session storage: warm `/v1/defaults` wire snapshot for instant reload hydration. */
  defaultsCache: "imago-studio:defaults-cache:v1",
} as const;

export function studioPreferenceKey(id: string): string {
  return `imago-studio:ui:${id}`;
}
