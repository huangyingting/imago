export const MAX_DESCRIPTION_IMAGE_BYTES = 20 * 1024 * 1024;

const SUPPORTED_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
]);

export function descriptionImageError(file: File): string | null {
  const locale =
    typeof document !== "undefined" &&
    document.documentElement.lang.toLowerCase().startsWith("zh")
      ? "zh-CN"
      : "en-US";
  if (!SUPPORTED_TYPES.has(file.type)) {
    return translate(locale, "Choose a PNG, JPEG, or WebP image.");
  }
  if (file.size === 0) {
    return translate(locale, "The selected image is empty.");
  }
  if (file.size > MAX_DESCRIPTION_IMAGE_BYTES) {
    return translate(locale, "Choose an image no larger than 20 MB.");
  }
  return null;
}

export function clipboardImage(
  transfer: DataTransfer | null,
): File | null {
  if (!transfer) {
    return null;
  }
  for (let index = 0; index < transfer.items.length; index += 1) {
    const item = transfer.items[index];
    if (item.type.startsWith("image/")) {
      return item.getAsFile();
    }
  }
  for (let index = 0; index < transfer.files.length; index += 1) {
    const file = transfer.files[index];
    if (file.type.startsWith("image/")) {
      return file;
    }
  }
  return null;
}
import { translate } from "../i18n";
