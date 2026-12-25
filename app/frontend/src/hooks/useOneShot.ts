import { useCallback, useRef, useState } from "react";

/** A request handed to a view once; ``token`` tells repeated requests apart. */
export type OneShot<T> = T & { token: number };

export interface OneShotHandle<T> {
  /** The pending request, or null once the receiver handled it. */
  request: OneShot<T> | null;
  /** How many requests were issued; changes with every ``issue``. */
  sequence: number;
  issue: (payload: T) => void;
  /** Clear the request if it is still the one identified by ``token``. */
  handled: (token: number) => void;
  /** Drop any pending request. */
  clear: () => void;
}

/**
 * One-shot cross-view requests (focus an image, open a run, launch an edit).
 *
 * Each ``issue`` carries a fresh token so the receiver can act once and
 * acknowledge it; an acknowledgement for an older token leaves a newer
 * request in place. ``issue`` and ``handled`` are stable.
 */
export function useOneShot<T extends object>(): OneShotHandle<T> {
  const sequenceRef = useRef(0);
  const [state, setState] = useState<{
    request: OneShot<T> | null;
    sequence: number;
  }>({ request: null, sequence: 0 });

  const issue = useCallback((payload: T) => {
    sequenceRef.current += 1;
    const token = sequenceRef.current;
    setState({ request: { ...payload, token }, sequence: token });
  }, []);

  const handled = useCallback((token: number) => {
    setState((current) =>
      current.request?.token === token
        ? { request: null, sequence: current.sequence }
        : current,
    );
  }, []);

  const clear = useCallback(() => {
    setState((current) =>
      current.request ? { request: null, sequence: current.sequence } : current,
    );
  }, []);

  return {
    request: state.request,
    sequence: state.sequence,
    issue,
    handled,
    clear,
  };
}
