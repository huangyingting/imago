import type { Translate } from "../i18n";
import type { ComposerLimits } from "../types/api";
import { formatBytes } from "./format";

/** Why the service would refuse ``file`` as an uploaded image, by the media
 * types and size it publishes in ``limits``. */
export function imageUploadError(
  file: File,
  limits: Pick<ComposerLimits, "image_upload_types" | "max_image_upload_bytes">,
  t: Translate,
): string | null {
  if (!limits.image_upload_types.includes(file.type)) {
    return t("Choose a PNG, JPEG, or WebP image.");
  }
  if (file.size === 0) {
    return t("The selected image is empty.");
  }
  if (file.size > limits.max_image_upload_bytes) {
    return t("Choose an image no larger than {size}.", {
      size: formatBytes(limits.max_image_upload_bytes),
    });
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
