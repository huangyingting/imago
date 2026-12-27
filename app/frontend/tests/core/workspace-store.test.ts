import { afterEach, describe, expect, it } from "vitest";

import {
  resetWorkspaceStore,
  useWorkspaceStore,
} from "../../src/state/workspaceStore";

afterEach(() => {
  resetWorkspaceStore();
});

describe("useWorkspaceStore", () => {
  it("issues monotonic one-shot intents and ignores stale token acknowledgements", () => {
    const store = useWorkspaceStore.getState();

    const first = store.issueIntent("comparisonFocus", { runId: "cmp-1" });
    expect(first).toBe(1);
    expect(useWorkspaceStore.getState().intents.comparisonFocus).toEqual({
      request: { runId: "cmp-1", token: 1 },
      sequence: 1,
    });

    const second = store.issueIntent("comparisonFocus", { runId: "cmp-2" });
    expect(second).toBe(2);

    // Consuming an outdated token must leave the newer request intact.
    store.consumeIntent("comparisonFocus", first);
    expect(useWorkspaceStore.getState().intents.comparisonFocus.request).toEqual({
      runId: "cmp-2",
      token: 2,
    });

    // Consuming the active token clears request while preserving sequence.
    store.consumeIntent("comparisonFocus", second);
    expect(useWorkspaceStore.getState().intents.comparisonFocus).toEqual({
      request: null,
      sequence: 2,
    });
  });

  it("toggles queue visibility and multiline queue preference cleanly", () => {
    const store = useWorkspaceStore.getState();
    expect(store.queueOpen).toBe(false);
    expect(store.queueEachPromptLine).toBe(false);

    store.openQueue();
    expect(useWorkspaceStore.getState().queueOpen).toBe(true);
    store.toggleQueue();
    expect(useWorkspaceStore.getState().queueOpen).toBe(false);

    store.setQueueEachPromptLine(true);
    expect(useWorkspaceStore.getState().queueEachPromptLine).toBe(true);

    resetWorkspaceStore();
    expect(useWorkspaceStore.getState().queueOpen).toBe(false);
    expect(useWorkspaceStore.getState().queueEachPromptLine).toBe(false);
  });
});
