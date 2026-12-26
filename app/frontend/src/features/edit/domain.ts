import { api } from "../../lib/api";
import { STORAGE_KEYS } from "../../lib/storageKeys";
import type { ModelBackend, ReferenceMode } from "../../types/api";

export const STORAGE_SESSION_KEY = STORAGE_KEYS.editSession;
export const NO_BACKENDS: Record<string, ModelBackend> = {};
/** Chained edits from this depth on may drift in small details. */
export const DRIFT_WARNING_DEPTH = 4;

export const loadSessionList = (signal?: AbortSignal) =>
  api.editSessions(40, signal).then((response) => response.sessions);

export const loadSessionRecord = (id: string, signal?: AbortSignal) =>
  api.editSession(id, signal).then((response) => response.session);

/** How many images besides the source a mode takes: its second image
 * role's, or else the rest of the source role's (as the server assigns them). */
export function extraReferenceBudget(mode: ReferenceMode | undefined): number {
  const roles = (mode?.roles ?? []).filter((role) => !role.mask);
  if (roles.length === 0) return 0;
  return roles.length >= 2 ? roles[1].max : roles[0].max - 1;
}

export function editModesForBackend(
  backend: ModelBackend | undefined,
): ReferenceMode[] {
  const modes = (backend?.reference_modes ?? []).filter(
    (mode) => mode.task === "edit",
  );
  // Keep primary full-image edit modes before specialized cutout modes.
  return [...modes].sort(
    (a, b) => Number(a.alpha_output) - Number(b.alpha_output),
  );
}

export const QUICK_EDIT_PROMPTS = [
  {
    key: "Golden hour light",
    prompt:
      "Change the lighting to warm golden hour sunlight with soft natural rim light while keeping the subject and pose unchanged",
  },
  {
    key: "Studio background",
    prompt:
      "Replace the background with a clean soft neutral editorial studio backdrop while keeping the subject identical",
  },
  {
    key: "Clean clutter",
    prompt:
      "Remove background distractions and clutter cleanly while preserving the main subject, lighting, and framing",
  },
  {
    key: "Cinematic film grade",
    prompt:
      "Apply a refined cinematic film color grade with natural skin tones, gentle contrast, and rich shadows without changing the subject",
  },
  {
    key: "Change outfit",
    prompt:
      "Change the outfit to a tailored minimalist charcoal coat over a crisp white shirt while keeping the face, hair, and background unchanged",
  },
] as const;
