"""Endpoint handlers of the HTTP API, grouped by domain as handler mixins."""

from __future__ import annotations

import functools
from collections.abc import Callable
from http import HTTPStatus
from typing import Any, TypeVar

H = TypeVar("H", bound=Callable[..., Any])


def requires(*services: str) -> Callable[[H], H]:
    """Serve the endpoint only when every one of ``services`` is configured;
    otherwise it does not exist (404)."""

    def wrap(handler: H) -> H:
        @functools.wraps(handler)
        def checked(self: Any, *args: Any, **kwargs: Any) -> Any:
            if any(getattr(self, service) is None for service in services):
                self._error(HTTPStatus.NOT_FOUND, "not_found", "endpoint not found")
                return None
            return handler(self, *args, **kwargs)

        return checked  # type: ignore[return-value]

    return wrap
