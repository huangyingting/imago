import { lazyComponent } from "../../lib/lazyComponent";
import type { RedrawEditorModalProps } from "./RedrawEditorModal";

/** The redraw editor, split into its own chunk; preloaded while the browser is idle. */
const editor = lazyComponent<RedrawEditorModalProps>(() =>
  import("./RedrawEditorModal").then((module) => module.RedrawEditorModal),
);

export const RedrawEditorModal = editor.Component;
export const preloadRedrawEditorModal = editor.preload;
