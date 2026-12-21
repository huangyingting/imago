"""In-process publish/subscribe hub backing the server-sent event stream.

The HTTP API runs on a threaded ``http.server`` rather than an async
framework, so live updates are delivered as Server-Sent Events: one
long-lived response per browser tab, fed by a bounded queue per
subscriber.  The hub keeps a short replay buffer so a client that
reconnects mid-stream can catch up without polling, and coalesces
high-frequency event types (progress updates arrive per sampling step)
so a slow reader never falls behind on stale snapshots.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

DEFAULT_MAX_SUBSCRIBERS = 32
DEFAULT_REPLAY_SIZE = 128
DEFAULT_MAX_BACKLOG = 256
COALESCED_TYPES = frozenset({"status"})


class SubscriberLimitError(RuntimeError):
    """Raised when the hub already serves the maximum number of clients."""


@dataclass(frozen=True)
class Event:
    """A single broadcast message."""

    id: int
    type: str
    data: dict[str, Any] = field(default_factory=dict)


class Subscription:
    """Bounded, coalescing mailbox for one connected client."""

    def __init__(
        self,
        hub: EventHub,
        *,
        replay: Iterable[Event] = (),
        replay_complete: bool = True,
        cursor: int = 0,
        coalesce: frozenset[str] = COALESCED_TYPES,
        max_backlog: int = DEFAULT_MAX_BACKLOG,
    ):
        self._hub = hub
        self._coalesce = coalesce
        self._max_backlog = max_backlog
        self._condition = threading.Condition()
        self._pending: deque[Event] = deque(replay)
        self._replay_complete = replay_complete
        self._cursor = cursor
        self._closed = False
        self._overflowed = False

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def push(self, event: Event) -> None:
        """Queue an event, replacing any stale entry of a coalesced type."""

        with self._condition:
            if self._closed:
                return
            if event.type in self._coalesce:
                self._pending = deque(
                    item for item in self._pending if item.type != event.type
                )
            self._pending.append(event)
            if len(self._pending) > self._max_backlog:
                # The reader cannot keep up; drop it rather than buffering
                # without bound.  Browsers reconnect and resynchronise from
                # the snapshot sent on connect.
                self._overflowed = True
                self._closed = True
                self._pending.clear()
            self._condition.notify_all()

    def drain(self, timeout: float) -> list[Event] | None:
        """Wait up to ``timeout`` seconds for events.

        Returns the queued events, an empty list when the wait expired, or
        ``None`` once the subscription is closed and fully drained.
        """

        with self._condition:
            if not self._pending and not self._closed:
                self._condition.wait(timeout)
            if self._pending:
                events = list(self._pending)
                self._pending.clear()
                return events
            if self._closed:
                return None
            return []

    def close(self) -> None:
        self.shutdown()
        self._hub.release(self)

    def shutdown(self) -> None:
        """Close the mailbox without touching the hub's registry."""

        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def overflowed(self) -> bool:
        with self._condition:
            return self._overflowed

    @property
    def replay_complete(self) -> bool:
        """Whether every event after the requested cursor can be replayed."""
        return self._replay_complete

    @property
    def cursor(self) -> int:
        """Safe SSE baseline that does not skip this subscription's backlog."""
        return self._cursor

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class EventHub:
    """Fan-out broadcaster shared by every connected event stream."""

    def __init__(
        self,
        *,
        max_subscribers: int = DEFAULT_MAX_SUBSCRIBERS,
        replay_size: int = DEFAULT_REPLAY_SIZE,
        max_backlog: int = DEFAULT_MAX_BACKLOG,
        coalesce: Iterable[str] = COALESCED_TYPES,
        initial_sequence: int = 0,
    ):
        self._lock = threading.Lock()
        self._subscribers: list[Subscription] = []
        self._history: deque[Event] = deque(maxlen=replay_size)
        self._max_subscribers = max_subscribers
        self._max_backlog = max_backlog
        self._coalesce = frozenset(coalesce)
        self._sequence = initial_sequence
        self._closed = False

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    @property
    def last_event_id(self) -> int:
        with self._lock:
            return self._sequence

    def publish(self, event_type: str, data: dict[str, Any] | None = None) -> Event | None:
        """Broadcast an event to every live subscriber."""

        with self._lock:
            if self._closed:
                return None
            self._sequence += 1
            event = Event(self._sequence, event_type, dict(data or {}))
            self._history.append(event)
            # Fan out under the hub lock: concurrent publishers must deliver in
            # sequence order (status events coalesce by arrival), and a reader
            # subscribing mid-publish must not miss the event. push() never
            # blocks, it only takes the subscriber's own condition lock.
            overflowed = False
            for subscriber in self._subscribers:
                subscriber.push(event)
                if subscriber.closed:
                    overflowed = True
            if overflowed:
                # Drop readers that overflowed while we were fanning out.
                self._subscribers = [item for item in self._subscribers if not item.closed]
        return event

    def subscribe(self, last_event_id: int | None = None) -> Subscription:
        """Register a client, optionally replaying missed events."""

        with self._lock:
            if self._closed:
                raise SubscriberLimitError("event hub is shutting down")
            if len(self._subscribers) >= self._max_subscribers:
                raise SubscriberLimitError("too many event stream clients")
            replay: list[Event] = []
            replay_complete = True
            if last_event_id is not None:
                if last_event_id > self._sequence:
                    replay_complete = False
                elif last_event_id < self._sequence:
                    replay_complete = bool(self._history) and (
                        last_event_id >= self._history[0].id - 1
                    )
                if replay_complete:
                    replay = [
                        item
                        for item in self._history
                        if item.id > last_event_id
                    ]
            subscription = Subscription(
                self,
                replay=replay,
                replay_complete=replay_complete,
                cursor=(
                    last_event_id
                    if replay_complete and last_event_id is not None
                    else self._sequence
                ),
                coalesce=self._coalesce,
                max_backlog=self._max_backlog,
            )
            self._subscribers.append(subscription)
            return subscription

    def release(self, subscription: Subscription) -> None:
        with self._lock:
            if subscription in self._subscribers:
                self._subscribers.remove(subscription)

    def close(self) -> None:
        """Close every subscription so streaming threads can exit."""

        with self._lock:
            self._closed = True
            subscribers = list(self._subscribers)
            self._subscribers.clear()
        for subscriber in subscribers:
            subscriber.shutdown()


def encode(event: Event) -> bytes:
    """Render an event using the ``text/event-stream`` wire format."""

    payload = json.dumps(
        event.data,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    lines = [f"id: {event.id}", f"event: {event.type}"]
    lines.extend(f"data: {chunk}" for chunk in payload.split("\n"))
    return ("\n".join(lines) + "\n\n").encode()
