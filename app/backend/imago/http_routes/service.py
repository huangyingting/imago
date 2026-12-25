"""HTTP API routes. Health, status, configuration, and the event stream."""

from __future__ import annotations

import logging
from http import HTTPStatus
from typing import Any

from .. import performance
from ..composer_options import expand_model_backends
from ..events import Event, encode as encode_event
from ..image_catalog import InvalidImageRequest
from ..bundles import backend_for_model, declared_bundles, resolve_bundle
from ..backends.registry import descriptor_for
from ..stages import FINISH_SPECS, PRODUCT_SPECS, RENDER_SPECS
from ..residency import RESIDENCY
from ..components import COMPONENTS


logger = logging.getLogger(__name__)

EVENT_HEARTBEAT_SECONDS = 15.0
EVENT_RETRY_MS = 3_000

class ServiceRoutes:
    """Health, status, configuration, and the event stream."""

    def _get_health(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "health does not accept query parameters"
            )
        snapshot = self.runtime.snapshot()
        status = (
            HTTPStatus.OK
            if snapshot["ready"]
            else HTTPStatus.SERVICE_UNAVAILABLE
        )
        self._json(
            status,
            {
                "status": (
                    "ok"
                    if snapshot["ready"]
                    else snapshot["state"]
                ),
                "ready": snapshot["ready"],
                **({"readiness_error": snapshot["readiness_error"]}
                   if snapshot["readiness_error"] is not None else {}),
            },
        )
        return

    def _get_status(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "status does not accept query parameters"
            )
        snapshot = self.runtime.snapshot()
        snapshot["storage"] = self.api._storage_status_cached(force=True)
        self._json(HTTPStatus.OK, snapshot)
        return

    def _get_performance(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest("performance does not accept query parameters")
        self._json(HTTPStatus.OK, performance.PERFORMANCE.snapshot())
        return

    def _get_memory(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest("memory does not accept query parameters")

        self._json(HTTPStatus.OK, {"residency": RESIDENCY.status(), "components": COMPONENTS.status()})
        return

    def _get_defaults(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "defaults does not accept query parameters"
            )
        with self.api._defaults_lock:
            payload = self.api._generation_defaults_payload(include_options=False)
            snapshot = self.job_config.snapshot()
        payload["options"] = self.api._composer_options_for(snapshot)
        self._json(HTTPStatus.OK, payload, revalidate=True)
        return

    def _get_loras(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "loras does not accept query parameters"
            )
        snapshot = self.api.config_snapshot()
        self._json(HTTPStatus.OK, self.api._loras_for(snapshot), revalidate=True)
        return

    def _get_models(self, target: Any, parts: list[str]) -> None:
        if target.query:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_request", "model catalog unavailable")
            return
        # A snapshot, as a recipe update may replace the live settings meanwhile.
        cfg = self.api.config_snapshot()
        # The composer options' list, cached per model library.
        installed = set(self.api._composer_options_for(cfg)["models"])
        bundles = {bundle.model: bundle for bundle in declared_bundles()}
        for model in installed - bundles.keys():
            backend = backend_for_model(cfg.model_root, model)
            bundles[model] = resolve_bundle(cfg, model, backend)
        models = []
        for model, bundle in sorted(bundles.items()):
            descriptor = descriptor_for(bundle.backend)
            models.append({**bundle.as_json(cfg.model_root), "selectable": model in installed,
                           "tasks": sorted(descriptor.tasks), "reference_modes": [mode.id for mode in descriptor.reference_modes]})
        self._json(HTTPStatus.OK, {"root": cfg.model_root, "models": models}, revalidate=True)

    def _get_capabilities(self, target: Any, parts: list[str]) -> None:
        if target.query:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_request", "capabilities unavailable")
            return
        # Build from a snapshot, as /v1/defaults does: a rebuild after a
        # model-library change must not hold up jobs.
        options = self.api._composer_options_for(self.api.config_snapshot())
        self._json(HTTPStatus.OK, {"schema": 1, "models": expand_model_backends(options),
            "stages": {key: {"id": spec.stage_id, "revision": spec.revision,
                "inputs": [{"name": p.name, "kind": p.kind, "required": p.required} for p in spec.inputs],
                "outputs": [{"name": p.name, "kind": p.kind} for p in spec.outputs]}
                for key, spec in {**RENDER_SPECS, **FINISH_SPECS, **PRODUCT_SPECS}.items()}}, revalidate=True)
        return

    def _get_events(self, target: Any, parts: list[str]) -> None:
        query = self._query(target.query, {"last_event_id"})
        raw_cursor = self.headers.get(
            "Last-Event-ID"
        ) or query.get("last_event_id")
        cursor: int | None = None
        if raw_cursor:
            try:
                cursor = int(raw_cursor)
            except ValueError as exc:
                raise InvalidImageRequest(
                    "last_event_id must be an integer"
                ) from exc
            if cursor < 0:
                raise InvalidImageRequest(
                    "last_event_id must not be negative"
                )
        self._stream_events(cursor)
        return

    def _stream_events(self, last_event_id: int | None) -> None:
        """Serve /v1/events as a long-lived text/event-stream."""

        subscription = self.events.subscribe(last_event_id)
        # Everything after subscribing releases it, even a client that
        # leaves before the headers are out.
        try:
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store, no-transform")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()

            status_snapshot = self.runtime.snapshot()
            status_snapshot["storage"] = self.api._storage_status_cached()
            hello: dict[str, Any] = {
                "status": status_snapshot,
                "last_event_id": subscription.cursor,
                "heartbeat_seconds": EVENT_HEARTBEAT_SECONDS,
                "resumed": last_event_id is not None,
                "replay_complete": subscription.replay_complete,
            }
            if self.submitted_jobs is not None:
                try:
                    hello["counts"] = self.submitted_jobs.counts()
                except Exception:  # pragma: no cover - advisory only
                    logger.debug("job counts unavailable", exc_info=True)
            self.wfile.write(f"retry: {EVENT_RETRY_MS}\n\n".encode())
            self.wfile.write(
                encode_event(Event(subscription.cursor, "hello", hello))
            )
            while True:
                batch = subscription.drain(EVENT_HEARTBEAT_SECONDS)
                if batch is None:
                    break
                if not batch:
                    self.wfile.write(b": keep-alive\n\n")
                    continue
                self.wfile.write(
                    b"".join(encode_event(item) for item in batch)
                )
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            logger.debug("event stream client disconnected")
        except OSError as exc:  # pragma: no cover - socket teardown
            logger.debug("event stream ended: %s", exc)
        finally:
            subscription.close()
