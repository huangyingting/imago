import { act } from "react";
import { describe, expect, it } from "vitest";

import { useSelectedRecords } from "../src/hooks/useSelectedRecords";
import { renderHook } from "./harness";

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
});
