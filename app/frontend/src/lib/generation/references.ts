import type { ModelBackend, ReferenceMode, ReferenceRole } from "../../types/api";

/**
 * Studio panels (image edit, Style Reference, structure control) show a
 * model's reference modes. Each panel lists its images in one sequence; the
 * mode's declaration decides which role each image fills, so a new model's
 * modes work without Studio changes.
 */

/** The selected model's declaration of reference mode ``modeId``. */
export function referenceMode(
  backend: ModelBackend | undefined,
  modeId: string | undefined,
): ReferenceMode | undefined {
  return modeId ? backend?.reference_modes?.find((mode) => mode.id === modeId) : undefined;
}

/** The selected model's mode that performs ``task``. */
export function referenceModeForTask(
  backend: ModelBackend | undefined,
  task: string,
): ReferenceMode | undefined {
  return backend?.reference_modes?.find((mode) => mode.task === task);
}

/** What the model's Style Reference mode fixes for the base render. */
export function styleReferenceSettings(
  backend: ModelBackend | undefined,
): { workflow?: string; steps?: number; cfg?: number } {
  const settings = referenceModeForTask(backend, "style_reference")?.settings ?? {};
  return {
    workflow: typeof settings.workflow === "string" ? settings.workflow : undefined,
    steps: typeof settings.steps === "number" ? settings.steps : undefined,
    cfg: typeof settings.cfg === "number" ? settings.cfg : undefined,
  };
}

/** The role a panel's first image fills: the mode's first required image. */
export function primaryRole(mode: ReferenceMode): ReferenceRole {
  return mode.roles.find((role) => role.min >= 1 && !role.mask) ?? mode.roles[0];
}

/** The role a panel's further images fill. */
export function secondaryRole(mode: ReferenceMode): ReferenceRole | undefined {
  const primary = primaryRole(mode);
  return mode.roles.find((role) => role !== primary && !role.mask);
}

/** The mode's mask role, when it takes one. */
export function maskRole(mode: ReferenceMode | undefined): ReferenceRole | undefined {
  return mode?.roles.find((role) => role.mask);
}

/** How many images a panel takes for ``mode``. */
export function panelImageLimit(mode: ReferenceMode | undefined): number {
  if (!mode) return 1;
  return primaryRole(mode).max + (secondaryRole(mode)?.max ?? 0);
}

/** A panel's images by the roles ``mode`` declares. */
export function panelImages(
  mode: ReferenceMode,
  images: readonly string[],
  mask?: string,
): Record<string, string[]> {
  const primary = primaryRole(mode);
  const secondary = secondaryRole(mode);
  const result: Record<string, string[]> = { [primary.role]: images.slice(0, primary.max) };
  const further = images.slice(primary.max);
  if (secondary && further.length > 0) result[secondary.role] = further;
  const masked = maskRole(mode);
  if (masked && mask) result[masked.role] = [mask];
  return result;
}

/** A submitted mode's images in panel order, with its mask apart. */
export function panelOrder(
  mode: ReferenceMode,
  images: Record<string, string[]>,
): { images: string[]; mask?: string } {
  const secondary = secondaryRole(mode);
  const masked = maskRole(mode);
  return {
    images: [
      ...(images[primaryRole(mode).role] ?? []),
      ...(secondary ? images[secondary.role] ?? [] : []),
    ],
    ...(masked && images[masked.role]?.[0] ? { mask: images[masked.role][0] } : {}),
  };
}
