import { useCallback, useEffect, useRef, useState } from "react";

import {
  INITIAL_GENERATION_FORM,
  type GenerationDraft,
} from "../lib/generation";
import type { NotificationInput } from "./useNotifications";

export const STUDIO_DRAFT_KEY = "krea2-studio-draft-v2";
export const STUDIO_DRAFT_DELAY_MS = 400;

function isDraft(value: unknown): value is GenerationDraft {
  if (
    typeof value !== "object" || value === null ||
    !("templateId" in value) || typeof value.templateId !== "string" ||
    !("values" in value) || typeof value.values !== "object" ||
    value.values === null || Array.isArray(value.values)
  ) {
    return false;
  }
  return Object.entries(value.values).every(([field, entry]) => {
    if (field === "loras") {
      return (
        Array.isArray(entry) && entry.every((lora: unknown) =>
          typeof lora === "object" && lora !== null &&
          "name" in lora && typeof lora.name === "string" &&
          "strength" in lora && typeof lora.strength === "number" &&
          Number.isFinite(lora.strength),
        )
      );
    }
    return Object.entries(INITIAL_GENERATION_FORM).some(
      ([key, initial]) => key === field && typeof entry === typeof initial,
    );
  });
}

function readDraft(): { draft: GenerationDraft | null; error: string | null } {
  if (typeof window === "undefined") return { draft: null, error: null };
  try {
    const stored = window.sessionStorage.getItem(STUDIO_DRAFT_KEY);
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

export function useStudioDraft(onNotify: (input: NotificationInput) => void) {
  const [initial] = useState(readDraft);
  const draftRef = useRef(initial.draft);
  const dirtyRef = useRef(false);
  const timerRef = useRef<number | undefined>(undefined);
  const unavailableRef = useRef(false);
  const warned = useRef(false);
  const report = useCallback((description: string) => {
    if (warned.current) return;
    warned.current = true;
    onNotify({ key: "studio:draft", tone: "error", title: "Draft storage unavailable", description });
  }, [onNotify]);

  useEffect(() => {
    if (initial.error) report(initial.error);
  }, [initial.error, report]);

  const flushDraft = useCallback(() => {
    window.clearTimeout(timerRef.current);
    timerRef.current = undefined;
    if (!dirtyRef.current || unavailableRef.current) return;
    dirtyRef.current = false;
    try {
      window.sessionStorage.setItem(STUDIO_DRAFT_KEY, JSON.stringify(draftRef.current));
    } catch (error) {
      if (!(error instanceof DOMException)) throw error;
      unavailableRef.current = true;
      report("Edits are kept while this page is open, but cannot survive a reload.");
    }
  }, [report]);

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
