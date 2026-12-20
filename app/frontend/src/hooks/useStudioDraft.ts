import { useCallback, useEffect, useRef, useState } from "react";

import {
  INITIAL_GENERATION_FORM,
  type GenerationDraft,
} from "../lib/generation";
import type { NotificationInput } from "./useNotifications";

export const STUDIO_DRAFT_KEY = "imago-studio-draft-v7";
export const STUDIO_DRAFT_DELAY_MS = 400;

function isIdentityReference(value: unknown): boolean {
  if (value === null) return true;
  if (
    typeof value !== "object" ||
    !("id" in value) ||
    typeof value.id !== "string" ||
    !/^[0-9a-f]{32}$/.test(value.id) ||
    !("url" in value) ||
    value.url !== `/v1/identity-references/${value.id}`
  ) {
    return false;
  }
  return ["width", "height", "source_width", "source_height"].every(
    (field) =>
      !(field in value) ||
      (
        typeof value[field as keyof typeof value] === "number" &&
        Number.isInteger(value[field as keyof typeof value]) &&
        Number(value[field as keyof typeof value]) > 0
      ),
  );
}

function isDraft(value: unknown): value is GenerationDraft {
  if (
    typeof value !== "object" || value === null ||
    !("recipeId" in value) || typeof value.recipeId !== "string" ||
    !("values" in value) || typeof value.values !== "object" ||
    value.values === null || Array.isArray(value.values)
  ) {
    return false;
  }
  if ("draftOnly" in value && typeof value.draftOnly !== "boolean") return false;
  if (
    "identityEnabled" in value &&
    typeof value.identityEnabled !== "boolean"
  ) {
    return false;
  }
  if (
    "identity" in value &&
    (
      typeof value.identity !== "object" ||
      value.identity === null ||
      !("subject" in value.identity) ||
      !("scene" in value.identity) ||
      !isIdentityReference(value.identity.subject) ||
      !isIdentityReference(value.identity.scene)
    )
  ) {
    return false;
  }
  if (
    "structureControl" in value &&
    (
      typeof value.structureControl !== "object" ||
      value.structureControl === null ||
      !("reference" in value.structureControl) ||
      !isIdentityReference(value.structureControl.reference)
    )
  ) {
    return false;
  }
  if (
    "styleReference" in value &&
    (
      typeof value.styleReference !== "object" ||
      value.styleReference === null ||
      !("enabled" in value.styleReference) ||
      typeof value.styleReference.enabled !== "boolean" ||
      !("references" in value.styleReference) ||
      !Array.isArray(value.styleReference.references) ||
      value.styleReference.references.length > 2 ||
      !value.styleReference.references.every(isIdentityReference)
    )
  ) {
    return false;
  }
  if (
    "visualGuidance" in value &&
    (
      typeof value.visualGuidance !== "object" ||
      value.visualGuidance === null ||
      !("source" in value.visualGuidance) ||
      !["off", "generated", "reference"].includes(
        String(value.visualGuidance.source),
      ) ||
      !("lastSource" in value.visualGuidance) ||
      !["generated", "reference"].includes(
        String(value.visualGuidance.lastSource),
      ) ||
      !("lastRelayMode" in value.visualGuidance) ||
      !["fast", "fidelity"].includes(
        String(value.visualGuidance.lastRelayMode),
      )
    )
  ) {
    return false;
  }
  return Object.entries(value.values).every(([field, entry]) => {
    if (field === "performanceMode") {
      return entry === "standard" || entry === "fast";
    }
    if (field === "accelerationMode") {
      return entry === "standard" || entry === "turbo";
    }
    if (field === "variationMode") {
      return entry === "stable" || entry === "explore";
    }
    if (field === "mossWorkflow") {
      return entry === "standard" || entry === "fast" || entry === "two-pass";
    }
    if (
      field === "workflow" ||
      field === "editMode" ||
      field === "editSource" ||
      field === "editMask" ||
      field === "editStrength" ||
      field === "editResolution"
    ) {
      return typeof entry === "string";
    }
    if (field === "editReferences") {
      return Array.isArray(entry) && entry.every((item) => typeof item === "string");
    }
    if (field === "editUseSourceSize") {
      return typeof entry === "boolean";
    }
    if (field === "structureControlType") {
      return entry === "depth";
    }
    if (field === "structureControlMode") {
      return entry === "fast" || entry === "fidelity";
    }
    if (field === "loras" || field === "tiledRedrawLoras") {
      return (
        Array.isArray(entry) && entry.every((lora: unknown) =>
          typeof lora === "object" && lora !== null &&
          "name" in lora && typeof lora.name === "string" &&
          "strength" in lora && typeof lora.strength === "number" &&
          Number.isFinite(lora.strength) &&
          "triggers" in lora && Array.isArray(lora.triggers) &&
          lora.triggers.every((trigger: unknown) => typeof trigger === "string") &&
          (!("trigger_disabled" in lora) ||
            (typeof lora.trigger_disabled === "boolean" &&
              !(lora.trigger_disabled && lora.triggers.length > 0))),
        )
      );
    }
    return Object.entries(INITIAL_GENERATION_FORM).some(
      ([key, initial]) => key === field && typeof entry === typeof initial,
    );
  });
}

function readDraft(
  storageKey: string,
): { draft: GenerationDraft | null; error: string | null } {
  if (typeof window === "undefined") return { draft: null, error: null };
  try {
    const stored = window.sessionStorage.getItem(storageKey);
    if (stored === null) return { draft: null, error: null };
    const parsed: unknown = JSON.parse(stored);
    return isDraft(parsed)
      ? { draft: parsed, error: null }
      : { draft: null, error: "The saved Studio draft could not be restored." };
  } catch (error) {
    if (!(error instanceof DOMException || error instanceof SyntaxError)) throw error;
    return { draft: null, error: "The browser could not restore the Studio draft." };
  }
}

export function useStudioDraft(
  onNotify: (input: NotificationInput) => void,
  storageKey = STUDIO_DRAFT_KEY,
) {
  const [initial] = useState(() => readDraft(storageKey));
  const draftRef = useRef(initial.draft);
  const dirtyRef = useRef(false);
  const timerRef = useRef<number | undefined>(undefined);
  const unavailableRef = useRef(false);
  const warned = useRef(false);
  const report = useCallback((description: string) => {
    if (warned.current) return;
    warned.current = true;
    onNotify({ key: `${storageKey}:draft`, tone: "error", title: "Draft storage unavailable", description });
  }, [onNotify, storageKey]);

  useEffect(() => {
    if (initial.error) report(initial.error);
  }, [initial.error, report]);

  const flushDraft = useCallback(() => {
    window.clearTimeout(timerRef.current);
    timerRef.current = undefined;
    if (!dirtyRef.current || unavailableRef.current) return;
    dirtyRef.current = false;
    try {
      window.sessionStorage.setItem(storageKey, JSON.stringify(draftRef.current));
    } catch (error) {
      if (!(error instanceof DOMException)) throw error;
      unavailableRef.current = true;
      report("Edits are kept while this page is open, but cannot survive a reload.");
    }
  }, [report, storageKey]);

  const saveDraft = useCallback((next: GenerationDraft) => {
    // The composer owns immediate field state. Updating a ref avoids echoing
    // every keystroke through App while keeping navigation/remixes synchronous.
    draftRef.current = next;
    dirtyRef.current = true;
    window.clearTimeout(timerRef.current);
    if (!unavailableRef.current) {
      timerRef.current = window.setTimeout(flushDraft, STUDIO_DRAFT_DELAY_MS);
    }
  }, [flushDraft]);

  useEffect(() => {
    window.addEventListener("pagehide", flushDraft);
    return () => {
      window.removeEventListener("pagehide", flushDraft);
      flushDraft();
    };
  }, [flushDraft]);

  return { get draft() { return draftRef.current; }, saveDraft, flushDraft };
}
