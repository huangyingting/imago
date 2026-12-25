import { lazyComponent } from "../lib/lazyComponent";
import type { ImageDetailDrawerProps } from "./ImageDetailDrawer";

/**
 * The image detail viewer (lightbox, zoom, redraw entry), split out of the
 * views that list images so the Studio's first load does not ship it. App
 * preloads it while the browser is idle.
 */
const drawer = lazyComponent<ImageDetailDrawerProps>(() =>
  import("./ImageDetailDrawer").then((module) => module.ImageDetailDrawer),
);

export const ImageDetailDrawer = drawer.Component;
export const preloadImageDetailDrawer = drawer.preload;
