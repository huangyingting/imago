import { create } from "zustand";

import type { GenerationRemix } from "../lib/generation";
import type { ComparisonFocus } from "../views/CompareView";
import type { EditLaunch } from "../views/EditView";
import type { GalleryFocus } from "../views/GalleryView";
import type { WorkflowFocus, WorkflowStagedImages } from "../views/WorkflowsView";

/** A cross-view request handed to a target view once; `token` disambiguates repeats. */
export type OneShotIntent<T> = T & { token: number };

export interface IntentSlot<T> {
  request: OneShotIntent<T> | null;
  sequence: number;
}

export interface WorkspaceIntentPayloads {
  galleryFocus: Omit<GalleryFocus, "token">;
  comparisonFocus: Omit<ComparisonFocus, "token">;
  workflowFocus: Omit<WorkflowFocus, "token">;
  workflowStaged: Omit<WorkflowStagedImages, "token">;
  studioRemix: GenerationRemix;
  editLaunch: Omit<EditLaunch, "token">;
}

export type WorkspaceIntentKey = keyof WorkspaceIntentPayloads;

export type WorkspaceIntents = {
  [K in WorkspaceIntentKey]: IntentSlot<WorkspaceIntentPayloads[K]>;
};

function emptySlot<T>(): IntentSlot<T> {
  return { request: null, sequence: 0 };
}

function initialIntents(): WorkspaceIntents {
  return {
    galleryFocus: emptySlot(),
    comparisonFocus: emptySlot(),
    workflowFocus: emptySlot(),
    workflowStaged: emptySlot(),
    studioRemix: emptySlot(),
    editLaunch: emptySlot(),
  };
}

export interface WorkspaceStoreState {
  queueOpen: boolean;
  queueEachPromptLine: boolean;
  intents: WorkspaceIntents;

  openQueue: () => void;
  closeQueue: () => void;
  toggleQueue: () => void;
  setQueueEachPromptLine: (enabled: boolean) => void;

  issueIntent: <K extends WorkspaceIntentKey>(
    key: K,
    payload: WorkspaceIntentPayloads[K],
  ) => number;
  consumeIntent: (key: WorkspaceIntentKey, token: number) => void;
  clearIntent: (key: WorkspaceIntentKey) => void;
}

export const useWorkspaceStore = create<WorkspaceStoreState>((set) => ({
  queueOpen: false,
  queueEachPromptLine: false,
  intents: initialIntents(),

  openQueue: () => set({ queueOpen: true }),
  closeQueue: () => set({ queueOpen: false }),
  toggleQueue: () => set((state) => ({ queueOpen: !state.queueOpen })),
  setQueueEachPromptLine: (enabled) => set({ queueEachPromptLine: enabled }),

  issueIntent: (key, payload) => {
    let issuedToken = 0;
    set((state) => {
      const slot = state.intents[key];
      issuedToken = slot.sequence + 1;
      return {
        intents: {
          ...state.intents,
          [key]: {
            request: { ...payload, token: issuedToken },
            sequence: issuedToken,
          },
        },
      };
    });
    return issuedToken;
  },

  consumeIntent: (key, token) =>
    set((state) => {
      const slot = state.intents[key];
      if (slot.request?.token !== token) {
        return state;
      }
      return {
        intents: {
          ...state.intents,
          [key]: { request: null, sequence: slot.sequence },
        },
      };
    }),

  clearIntent: (key) =>
    set((state) => {
      const slot = state.intents[key];
      if (!slot.request) {
        return state;
      }
      return {
        intents: {
          ...state.intents,
          [key]: { request: null, sequence: slot.sequence },
        },
      };
    }),
}));

export function resetWorkspaceStore(): void {
  useWorkspaceStore.setState({
    queueOpen: false,
    queueEachPromptLine: false,
    intents: initialIntents(),
  });
}
