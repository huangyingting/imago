"""HTTP API routes. Health, status, configuration, and the event stream."""

from __future__ import annotations

from dataclasses import replace
from http import HTTPStatus
from typing import Any

from .. import performance
from ..events import Event, SubscriberLimitError, encode as encode_event
from ..http_api import EVENT_HEARTBEAT_SECONDS, EVENT_RETRY_MS, InvalidImageRequest, logger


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
        from ..backup import storage_status
        snapshot = self.runtime.snapshot()
        snapshot["storage"] = storage_status([str(root) for root in self.catalog.output_roots.values()])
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
        from ..components import COMPONENTS
        from ..residency import RESIDENCY

        self._json(HTTPStatus.OK, {"residency": RESIDENCY.status(), "components": COMPONENTS.status()})
        return

    def _get_defaults(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "defaults does not accept query parameters"
            )
        if self.job_config is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "endpoint not found",
            )
            return
        with self.api._defaults_lock:
            payload = self.api._generation_defaults_payload(include_options=False)
            snapshot = replace(self.job_config, loras=list(self.job_config.loras))
        payload["options"] = self.api._composer_options_for(snapshot)
        self._json(HTTPStatus.OK, payload, revalidate=True)
        return

    def _get_models(self, target: Any, parts: list[str]) -> None:
        if target.query or self.job_config is None:
            self._error(HTTPStatus.BAD_REQUEST if target.query else HTTPStatus.NOT_FOUND, "invalid_request" if target.query else "not_found", "model catalog unavailable")
            return
        from ..backends.registry import descriptor_for
        from ..bundles import declared_bundles, resolve_bundle
        from ..loaders import available_generation_models
        installed = set(available_generation_models(self.job_config.model_root))
        bundles = {bundle.model: bundle for bundle in declared_bundles()}
        for model in installed - bundles.keys():
            from ..bundles import backend_for_model
            backend = backend_for_model(self.job_config.model_root, model)
            bundles[model] = resolve_bundle(self.job_config, model, backend)
        models = []
        for model, bundle in sorted(bundles.items()):
            descriptor = descriptor_for(bundle.backend)
            models.append({**bundle.as_json(self.job_config.model_root), "selectable": model in installed,
                           "tasks": sorted(descriptor.tasks), "reference_modes": [mode.id for mode in descriptor.reference_modes],
                           "render_stages": list(descriptor.render_stages)})
        self._json(HTTPStatus.OK, {"root": self.job_config.model_root, "models": models}, revalidate=True)
        return

    def _get_capabilities(self, target: Any, parts: list[str]) -> None:
        if target.query or self.job_config is None:
            self._error(HTTPStatus.BAD_REQUEST if target.query else HTTPStatus.NOT_FOUND,
                        "invalid_request" if target.query else "not_found", "capabilities unavailable")
            return
        from ..stages import FINISH_SPECS, PRODUCT_SPECS, RENDER_SPECS
        with self.api._defaults_lock:
            options = self.api._composer_options_for(self.job_config)
        self._json(HTTPStatus.OK, {"schema": 1, "models": options["model_backends"],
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

        try:
            subscription = self.events.subscribe(last_event_id)
        except SubscriberLimitError as exc:
            self._error(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "too_many_streams",
                str(exc),
            )
            return

        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store, no-transform")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()

        hello: dict[str, Any] = {
            "status": self.runtime.snapshot(),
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
        try:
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
