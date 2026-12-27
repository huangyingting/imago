import { act } from "react";
import { describe, expect, it } from "vitest";

import { useSelectedRecords } from "../../src/hooks/useSelectedRecords";
import { renderHook } from "../harness";

interface Row { id: string }

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

describe("useSelectedRecords", () => {
  it("stays loading until the newest list load settles", async () => {
    const loads = [deferred<Row[]>(), deferred<Row[]>()];
    let call = 0;
    const harness = renderHook(() =>
      useSelectedRecords<Row>({
        list: () => loads[call++].promise,
        detail: async (id) => ({ id }),
        storageKey: "test:selected-records",
        autoSelect: false,
      }),
    );
    expect(harness.current.loading).toBe(true);
    act(() => harness.current.refresh());
    // A local change while both loads are in flight must not strand the flag.
    act(() => harness.current.upsert({ id: "local" }, { first: true }));

    await act(async () => {
      loads[0].resolve([{ id: "stale" }]);
      await loads[0].promise;
    });
    expect(harness.current.loading).toBe(true);

    await act(async () => {
      loads[1].resolve([{ id: "fresh" }]);
      await loads[1].promise;
    });
    expect(harness.current.loading).toBe(false);
    harness.unmount();
  });

  it("refreshes selected detail only when targetId matches or is omitted", async () => {
    const detailCalls: string[] = [];
    const harness = renderHook(() =>
      useSelectedRecords<Row>({
        list: async () => [{ id: "a" }, { id: "b" }],
        detail: async (id) => {
          detailCalls.push(id);
          return { id };
        },
        storageKey: "test:selected-records-scoped",
        autoSelect: true,
      }),
    );

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(harness.current.selectedId).toBe("a");
    expect(detailCalls).toEqual(["a"]);

    // Unrelated targetId refreshes list only, skipping detail fetch.
    await act(async () => {
      harness.current.refresh("b");
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(detailCalls).toEqual(["a"]);

    // Matching targetId refreshes detail.
    await act(async () => {
      harness.current.refresh("a");
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(detailCalls).toEqual(["a", "a"]);

    // Omitted targetId refreshes detail.
    await act(async () => {
      harness.current.refresh();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(detailCalls).toEqual(["a", "a", "a"]);
    harness.unmount();
  });
});
