import { preloadImageDetailDrawer } from "../src/components/LazyImageDetailDrawer";
import { preloadRedrawEditorModal } from "../src/features/redraw/LazyRedrawEditorModal";

// Production preloads the split viewer and redraw editor while the browser is
// idle; tests load them up front so opening one renders on the first pass.
await Promise.all([preloadImageDetailDrawer(), preloadRedrawEditorModal()]);
