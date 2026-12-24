import { useCallback, useRef } from "react";

/**
 * ``refresh`` for one id at a time: a call while that id's refresh is in
 * flight runs it once more afterwards instead of overlapping it, however
 * many calls arrive meanwhile.
 */
export function useCoalescedRefresh(refresh: (id: string) => Promise<void>): (id: string) => void {
  const latest = useRef(refresh);
  latest.current = refresh;
  const inFlight = useRef(new Set<string>());
  const pending = useRef(new Set<string>());

  return useCallback((id: string) => {
    if (inFlight.current.has(id)) {
      pending.current.add(id);
      return;
    }
    inFlight.current.add(id);
    const run = async () => {
      try {
        await latest.current(id);
      } finally {
        if (pending.current.delete(id)) {
          void run();
        } else {
          inFlight.current.delete(id);
        }
      }
    };
    void run();
  }, []);
}
